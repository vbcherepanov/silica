package server_test

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	schemaFormat = `{"type":"json_schema","json_schema":{"name":"p","strict":true,"schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}}`
	oneTool      = `"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]`
)

func structuredEnv(t *testing.T, features ...string) *env {
	t.Helper()
	return newEnv(t, envOptions{behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{
			ModelInfo: wire.ModelInfo{Capabilities: &wire.Capabilities{Operations: []string{"generate"}, StructuredOutput: features}},
			Script:    func(wire.Generate) enginetest.Script { return enginetest.TextScript(`{"a":1}`) },
		}
	}})
}

var allFeatures = []string{wire.StructuredJSONObject, wire.StructuredJSONSchema, wire.StructuredGrammar}

func TestStructuredFieldsReachTheEngine(t *testing.T) {
	e := structuredEnv(t, allFeatures...)
	tests := []struct {
		name, path, body string
		check            func(t *testing.T, g wire.Generate)
	}{
		{"json_schema", "/v1/chat/completions", chatBody(`"response_format":` + schemaFormat), func(t *testing.T, g wire.Generate) {
			var rf openai.ResponseFormat
			if err := json.Unmarshal(g.ResponseFormat, &rf); err != nil || rf.Type != "json_schema" || rf.JSONSchema == nil ||
				!strings.Contains(string(rf.JSONSchema.Schema), `"required"`) || rf.JSONSchema.Name != "p" {
				t.Fatalf("%s %v", g.ResponseFormat, err)
			}
		}},
		{"json_object streamed", "/v1/chat/completions", chatBody(`"stream":true,"response_format":{"type":"json_object"}`), func(t *testing.T, g wire.Generate) {
			if string(g.ResponseFormat) != `{"type":"json_object"}` {
				t.Fatalf("%s", g.ResponseFormat)
			}
		}},
		{"text sends nothing", "/v1/chat/completions", chatBody(`"response_format":{"type":"text"}`), func(t *testing.T, g wire.Generate) {
			if g.ResponseFormat != nil || g.Grammar != nil || g.ToolChoice != nil {
				t.Fatalf("%+v", g)
			}
		}},
		{"grammar", "/v1/chat/completions", chatBody(`"grammar":{"syntax":"regex","source":"[0-9]+"}`), func(t *testing.T, g wire.Generate) {
			if g.Grammar == nil || g.Grammar.Syntax != "regex" || g.Grammar.Source != "[0-9]+" {
				t.Fatalf("%+v", g.Grammar)
			}
		}},
		{"completions json_schema", "/v1/completions", `{"model":"m","prompt":"x","response_format":` + schemaFormat + `}`, func(t *testing.T, g wire.Generate) {
			if len(g.ResponseFormat) == 0 {
				t.Fatal("response_format must reach the engine")
			}
		}},
		{"completions grammar", "/v1/completions", `{"model":"m","prompt":"x","grammar":{"syntax":"gbnf","source":"root ::= \"a\""}}`, func(t *testing.T, g wire.Generate) {
			if g.Grammar == nil || g.Grammar.Syntax != "gbnf" {
				t.Fatalf("%+v", g.Grammar)
			}
		}},
		{"tool_choice required", "/v1/chat/completions", chatBody(oneTool + `,"tool_choice":"required"`), func(t *testing.T, g wire.Generate) {
			if string(g.ToolChoice) != `"required"` || len(g.Tools) == 0 {
				t.Fatalf("%s", g.ToolChoice)
			}
		}},
		{"tool_choice named", "/v1/chat/completions", chatBody(oneTool + `,"tool_choice":{"type":"function","function":{"name":"f"}}`), func(t *testing.T, g wire.Generate) {
			if string(g.ToolChoice) != `{"function":{"name":"f"},"type":"function"}` {
				t.Fatalf("%s", g.ToolChoice)
			}
		}},
		{"tool_choice auto sends nothing", "/v1/chat/completions", chatBody(oneTool + `,"tool_choice":"auto"`), func(t *testing.T, g wire.Generate) {
			if g.ToolChoice != nil {
				t.Fatalf("%s", g.ToolChoice)
			}
		}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			before := engineRequests(e)
			resp, body := e.post(tc.path, tc.body)
			if resp.StatusCode != http.StatusOK {
				t.Fatalf("%d %s", resp.StatusCode, body)
			}
			reqs := e.fake.Last("m").Requests()
			if len(reqs) != before+1 {
				t.Fatalf("requests: %d", len(reqs))
			}
			tc.check(t, reqs[len(reqs)-1])
		})
	}
}

func TestStructuredNeedsTheEngineCapability(t *testing.T) {
	e := structuredEnv(t, wire.StructuredJSONObject)
	if resp, body := e.post("/v1/chat/completions", chatBody(`"response_format":{"type":"json_object"}`)); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	before := engineRequests(e)
	for name, extra := range map[string]string{
		"json_schema": `"response_format":` + schemaFormat,
		"grammar":     `"grammar":{"syntax":"regex","source":"a"}`,
	} {
		resp, body := e.post("/v1/chat/completions", chatBody(extra))
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("%s: %d %s", name, resp.StatusCode, body)
		}
		want(t, body, "error.code", wire.CodeUnsupportedFeature)
	}
	if n := engineRequests(e); n != before {
		t.Fatalf("the engine must not see a request it cannot serve: %d", n-before)
	}
}

func TestStructuredRequestsAreValidatedBeforeTheEngine(t *testing.T) {
	e := structuredEnv(t, allFeatures...)
	deep := strings.Repeat(`{"a":`, openai.MaxSchemaDepth+1) + `1` + strings.Repeat(`}`, openai.MaxSchemaDepth+1)
	big := `{"type":"object","description":"` + strings.Repeat("x", openai.MaxSchemaBytes) + `"}`
	tests := []struct{ name, extra, param string }{
		{"schema missing", `"response_format":{"type":"json_schema"}`, "response_format.json_schema.schema"},
		{"schema null", `"response_format":{"type":"json_schema","json_schema":{"schema":null}}`, "response_format.json_schema.schema"},
		{"schema not an object", `"response_format":{"type":"json_schema","json_schema":{"schema":[1]}}`, "response_format.json_schema.schema"},
		{"schema too deep", `"response_format":{"type":"json_schema","json_schema":{"schema":` + deep + `}}`, "response_format.json_schema.schema"},
		{"schema too big", `"response_format":{"type":"json_schema","json_schema":{"schema":` + big + `}}`, "response_format.json_schema.schema"},
		{"unknown type", `"response_format":{"type":"xml"}`, "response_format"},
		{"grammar syntax", `"grammar":{"syntax":"ebnf","source":"a"}`, "grammar.syntax"},
		{"grammar empty", `"grammar":{"syntax":"regex","source":""}`, "grammar.source"},
		{"grammar too big", `"grammar":{"syntax":"regex","source":"` + strings.Repeat("a", openai.MaxSchemaBytes+1) + `"}`, "grammar.source"},
		{"grammar and format", `"grammar":{"syntax":"regex","source":"a"},"response_format":{"type":"json_object"}`, "grammar"},
		{"forced tool and format", oneTool + `,"tool_choice":"required","response_format":{"type":"json_object"}`, "tool_choice"},
		{"forced tool and grammar", oneTool + `,"tool_choice":"required","grammar":{"syntax":"regex","source":"a"}`, "tool_choice"},
		{"required without tools", `"tool_choice":"required"`, "tool_choice"},
		{"named tool missing", oneTool + `,"tool_choice":{"type":"function","function":{"name":"g"}}`, "tool_choice"},
		{"named without name", oneTool + `,"tool_choice":{"type":"function"}`, "tool_choice"},
	}
	before := engineRequests(e)
	for _, tc := range tests {
		resp, body := e.post("/v1/chat/completions", chatBody(tc.extra))
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("%s: %d %s", tc.name, resp.StatusCode, body)
		}
		want(t, body, "error.param", tc.param)
	}
	if n := engineRequests(e); n != before {
		t.Fatalf("invalid requests reached the engine: %d", n-before)
	}
}

func engineRequests(e *env) int {
	if l := e.fake.Last("m"); l != nil {
		return len(l.Requests())
	}
	return 0
}
