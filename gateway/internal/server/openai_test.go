package server_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestHealthVersion(t *testing.T) {
	e := newEnv(t, envOptions{})
	for _, p := range []string{"/health", "/ping"} {
		if resp, _ := e.get(p); resp.StatusCode != 200 {
			t.Fatalf("%s: %d", p, resp.StatusCode)
		}
	}
	resp, body := e.get("/version")
	want(t, body, "version", "test-1.2.3")
	if resp.Header.Get("X-Request-Id") == "" {
		t.Fatal("missing X-Request-Id")
	}
	resp, _ = e.get("/health", func(r *http.Request) { r.Header.Set("X-Request-Id", "custom-id-1") })
	if resp.Header.Get("X-Request-Id") != "custom-id-1" {
		t.Fatal("request id not propagated")
	}
	if resp, _ := e.get("/"); resp.StatusCode != 404 {
		t.Fatalf("the gateway serves no page at /: %d", resp.StatusCode)
	}
}

func TestChatNonStreaming(t *testing.T) {
	e := newEnv(t, envOptions{})
	resp, body := e.post("/v1/chat/completions", chatBody(`"temperature":0.2,"max_tokens":16,"stop":"END","chat_template_kwargs":{"enable_thinking":false}`))
	if resp.StatusCode != 200 || !strings.HasPrefix(resp.Header.Get("Content-Type"), "application/json") {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if id, _ := jget(t, body, "id").(string); !strings.HasPrefix(id, "chatcmpl-") || len(id) != len("chatcmpl-")+32 {
		t.Fatalf("id = %q", id)
	}
	want(t, body, "object", "chat.completion")
	want(t, body, "model", "m")
	want(t, body, "choices.0.index", 0)
	want(t, body, "choices.0.message.role", "assistant")
	want(t, body, "choices.0.message.content", "Hello world")
	want(t, body, "choices.0.finish_reason", "stop")
	want(t, body, "usage.prompt_tokens", 5)
	want(t, body, "usage.completion_tokens", 2)
	want(t, body, "usage.total_tokens", 7)
	want(t, body, "usage.prompt_tokens_details.cached_tokens", 3)

	reqs := e.fake.Last("m").Requests()
	if len(reqs) != 1 {
		t.Fatalf("engine requests: %d", len(reqs))
	}
	g := reqs[0]
	if g.Kind != wire.KindChat || string(g.Messages) != `[{"role":"user","content":"hi"}]` || *g.MaxTokens != 16 ||
		*g.Sampling.Temperature != 0.2 || g.Sampling.TopP != nil || len(g.Stop) != 1 || g.Stop[0] != "END" ||
		string(g.ChatTemplateKwargs) != `{"enable_thinking":false}` {
		t.Fatalf("generate op: %+v", g)
	}
}

func TestChatReasoningEffortIsForwardedNormalized(t *testing.T) {
	e := newEnv(t, envOptions{})
	for _, extra := range []string{`"reasoning_effort":"HIGH"`, `"reasoning":{"effort":"high"}`} {
		if resp, body := e.post("/v1/chat/completions", chatBody(extra+`,"chat_template_kwargs":{"enable_thinking":true}`)); resp.StatusCode != 200 {
			t.Fatalf("%s: %d %s", extra, resp.StatusCode, body)
		}
	}
	if resp, body := e.post("/v1/chat/completions", chatBody(`"reasoning_effort":"off"`)); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if resp, body := e.post("/v1/chat/completions", chatBody(``)); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	reqs := e.fake.Last("m").Requests()
	if len(reqs) != 4 {
		t.Fatalf("engine requests: %d", len(reqs))
	}
	for i, wantEffort := range []string{"high", "high", "none", ""} {
		if reqs[i].ReasoningEffort != wantEffort {
			t.Errorf("request %d: reasoning_effort %q, want %q", i, reqs[i].ReasoningEffort, wantEffort)
		}
	}
	if string(reqs[0].ChatTemplateKwargs) != `{"enable_thinking":true}` {
		t.Fatalf("chat_template_kwargs rewritten: %s", reqs[0].ChatTemplateKwargs)
	}
}

func TestReasoningEffortRejected(t *testing.T) {
	e := newEnv(t, envOptions{})
	msgs := `"messages":[{"role":"user","content":"hi"}]`
	for _, tc := range []struct{ path, body string }{
		{"/v1/chat/completions", `{"model":"m",` + msgs + `,"reasoning_effort":"extreme"}`},
		{"/v1/chat/completions", `{"model":"m",` + msgs + `,"reasoning_effort":"low","reasoning":{"effort":"high"}}`},
		{"/tokenize", `{"model":"m",` + msgs + `,"reasoning_effort":"extreme"}`},
		{"/tokenize", `{"model":"m","prompt":"x","reasoning_effort":"extreme"}`},
	} {
		resp, body := e.post(tc.path, tc.body)
		if resp.StatusCode != 400 {
			t.Fatalf("%s %s: %d %s", tc.path, tc.body, resp.StatusCode, body)
		}
		want(t, body, "error.type", "invalid_request_error")
	}
	if resp, body := e.post("/tokenize", `{"model":"m",`+msgs+`,"reasoning_effort":"low"}`); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
}

func TestChatStreamingExactFraming(t *testing.T) {
	e := newEnv(t, envOptions{})
	resp, body := e.post("/v1/chat/completions", chatBody(`"stream":true,"stream_options":{"include_usage":true}`))
	if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "text/event-stream" || resp.Header.Get("Cache-Control") != "no-cache" {
		t.Fatalf("%d %v", resp.StatusCode, resp.Header)
	}
	events := sseEvents(t, body)
	if len(events) != 6 || events[5] != "[DONE]" {
		t.Fatalf("events: %q", events)
	}
	role, c1, c2, fin, usage := []byte(events[0]), []byte(events[1]), []byte(events[2]), []byte(events[3]), []byte(events[4])
	want(t, role, "object", "chat.completion.chunk")
	want(t, role, "choices.0.delta.role", "assistant")
	want(t, role, "choices.0.delta.content", "")
	want(t, role, "choices.0.finish_reason", "<nil>")
	want(t, c1, "choices.0.delta.content", "Hello")
	want(t, c1, "choices.0.delta.role", "<nil>")
	want(t, c2, "choices.0.delta.content", " world")
	want(t, fin, "choices.0.finish_reason", "stop")
	want(t, fin, "choices.0.delta", "map[]")
	want(t, usage, "choices", "[]")
	want(t, usage, "usage.prompt_tokens", 5)
	want(t, usage, "usage.completion_tokens", 2)
	want(t, usage, "usage.prompt_tokens_details.cached_tokens", 3)
	if jget(t, role, "id") != jget(t, usage, "id") {
		t.Fatal("chunks of one response must share the id")
	}
}

func TestChatStreamingWithoutUsageOption(t *testing.T) {
	e := newEnv(t, envOptions{})
	_, body := e.post("/v1/chat/completions", chatBody(`"stream":true`))
	events := sseEvents(t, body)
	if len(events) != 5 || events[4] != "[DONE]" || strings.Contains(string(body), `"usage"`) {
		t.Fatalf("events: %q", events)
	}
}

func TestChatMultipleChoices(t *testing.T) {
	e := newEnv(t, envOptions{})
	resp, body := e.post("/v1/chat/completions", chatBody(`"n":2,"seed":10`))
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "choices.0.index", 0)
	want(t, body, "choices.1.index", 1)
	want(t, body, "choices.1.message.content", "Hello world")
	want(t, body, "usage.prompt_tokens", 5)
	want(t, body, "usage.completion_tokens", 4)
	reqs := e.fake.Last("m").Requests()
	if len(reqs) != 2 || reqs[0].ID == reqs[1].ID {
		t.Fatalf("requests: %+v", reqs)
	}
	seeds := map[int64]bool{*reqs[0].Sampling.Seed: true, *reqs[1].Sampling.Seed: true}
	if !seeds[10] || !seeds[11] {
		t.Fatalf("seeds %v, want 10 and 11", seeds)
	}
	_, stream := e.post("/v1/chat/completions", chatBody(`"n":2,"stream":true`))
	seen := map[string]int{}
	for _, ev := range sseEvents(t, stream) {
		if ev == "[DONE]" {
			continue
		}
		if f, _ := jget(t, []byte(ev), "choices.0.finish_reason").(string); f == "stop" {
			seen[fmtIndex(jget(t, []byte(ev), "choices.0.index"))]++
		}
	}
	if seen["0"] != 1 || seen["1"] != 1 {
		t.Fatalf("each choice needs one finish chunk: %v", seen)
	}
}

func fmtIndex(v any) string {
	if f, ok := v.(float64); ok {
		return map[float64]string{0: "0", 1: "1"}[f]
	}
	return ""
}

func TestCompletionsPromptShapes(t *testing.T) {
	tests := []struct {
		name    string
		prompt  string
		choices int
		prompts int
		tokens  bool
	}{
		{"string", `"hello"`, 1, 1, false},
		{"list of strings", `["a","b","c"]`, 3, 3, false},
		{"token ids", `[1,2,3]`, 1, 1, true},
		{"list of token id lists", `[[1,2],[3,4]]`, 2, 2, true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			e := newEnv(t, envOptions{})
			resp, body := e.post("/v1/completions", `{"model":"m","prompt":`+tc.prompt+`,"max_tokens":8,"echo":true}`)
			if resp.StatusCode != 200 {
				t.Fatalf("%d %s", resp.StatusCode, body)
			}
			want(t, body, "object", "text_completion")
			if n := len(jget(t, body, "choices").([]any)); n != tc.choices {
				t.Fatalf("choices = %d", n)
			}
			want(t, body, "choices.0.text", "Hello world")
			want(t, body, "usage.prompt_tokens", 5*tc.prompts)
			want(t, body, "usage.completion_tokens", 2*tc.choices)
			if id, _ := jget(t, body, "id").(string); !strings.HasPrefix(id, "cmpl-") {
				t.Fatalf("id %q", id)
			}
			reqs := e.fake.Last("m").Requests()
			if len(reqs) != tc.choices || reqs[0].Kind != wire.KindCompletion || !reqs[0].Echo || reqs[0].Prompt.IsTokens() != tc.tokens {
				t.Fatalf("requests: %+v", reqs)
			}
		})
	}
}

func TestCompletionsMultiplePromptsAndN(t *testing.T) {
	e := newEnv(t, envOptions{})
	_, body := e.post("/v1/completions", `{"model":"m","prompt":["a","b"],"n":2}`)
	want(t, body, "choices.3.index", 3)
	want(t, body, "usage.prompt_tokens", 10)
	want(t, body, "usage.completion_tokens", 8)
	seqs := map[string]bool{}
	for _, r := range e.fake.Last("m").Requests() {
		seqs[r.ID] = true
	}
	if len(seqs) != 4 {
		t.Fatalf("expected 4 distinct sequences, got %v", seqs)
	}
}

func TestCompletionsStreaming(t *testing.T) {
	e := newEnv(t, envOptions{})
	_, body := e.post("/v1/completions", `{"model":"m","prompt":"x","stream":true,"stream_options":{"include_usage":true}}`)
	events := sseEvents(t, body)
	if len(events) != 5 || events[4] != "[DONE]" {
		t.Fatalf("events %q", events)
	}
	want(t, []byte(events[0]), "choices.0.text", "Hello")
	want(t, []byte(events[2]), "choices.0.finish_reason", "stop")
	want(t, []byte(events[3]), "usage.total_tokens", 7)
	want(t, []byte(events[3]), "choices", "[]")
}

func TestFinishReasons(t *testing.T) {
	for _, fin := range []string{wire.FinStop, wire.FinLength} {
		t.Run(fin, func(t *testing.T) {
			sc := enginetest.TextScript("a")
			sc.Fin = fin
			e := newEnv(t, envOptions{behavior: script(sc)})
			_, body := e.post("/v1/chat/completions", chatBody(""))
			want(t, body, "choices.0.finish_reason", fin)
		})
	}
}

func toolScript() enginetest.Script {
	sc := enginetest.TextScript()
	sc.Fin = wire.FinToolCalls
	sc.ToolCalls = []wire.ToolCall{{Name: "get_weather", Arguments: `{"city":"Riga"}`}, {Name: "get_time", Arguments: `{}`}}
	return sc
}

func TestToolCalls(t *testing.T) {
	e := newEnv(t, envOptions{behavior: script(toolScript())})
	tools := `"tools":[{"type":"function","function":{"name":"get_weather","parameters":{}}}],"tool_choice":"auto"`
	_, body := e.post("/v1/chat/completions", chatBody(tools))
	want(t, body, "choices.0.finish_reason", "tool_calls")
	want(t, body, "choices.0.message.content", "<nil>")
	want(t, body, "choices.0.message.tool_calls.0.type", "function")
	want(t, body, "choices.0.message.tool_calls.0.function.name", "get_weather")
	want(t, body, "choices.0.message.tool_calls.0.function.arguments", `{"city":"Riga"}`)
	want(t, body, "choices.0.message.tool_calls.1.function.name", "get_time")
	if id, _ := jget(t, body, "choices.0.message.tool_calls.0.id").(string); !strings.HasPrefix(id, "call_") {
		t.Fatalf("tool call id %q", id)
	}
	if string(e.fake.Last("m").Requests()[0].Tools) == "" {
		t.Fatal("tools must be forwarded to the engine")
	}

	_, stream := e.post("/v1/chat/completions", chatBody(tools+`,"stream":true`))
	events := sseEvents(t, stream)
	// role, tool call 0, tool call 1, finish, DONE
	if len(events) != 5 {
		t.Fatalf("events: %q", events)
	}
	want(t, []byte(events[1]), "choices.0.delta.tool_calls.0.function.name", "get_weather")
	want(t, []byte(events[1]), "choices.0.delta.tool_calls.0.index", 0)
	want(t, []byte(events[2]), "choices.0.delta.tool_calls.0.index", 1)
	want(t, []byte(events[2]), "choices.0.delta.tool_calls.0.function.arguments", `{}`)
	want(t, []byte(events[3]), "choices.0.finish_reason", "tool_calls")
}

func TestToolChoiceNoneDropsTools(t *testing.T) {
	e := newEnv(t, envOptions{})
	_, _ = e.post("/v1/chat/completions", chatBody(`"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"none"`))
	if len(e.fake.Last("m").Requests()[0].Tools) != 0 {
		t.Fatal("tool_choice none must not forward tools")
	}
}

func reasoningScript() enginetest.Script {
	return enginetest.Script{Steps: []enginetest.Step{
		{Channel: wire.ChannelReasoning, Text: "think", Tokens: 1},
		{Channel: wire.ChannelReasoning, Text: "ing", Tokens: 1},
		{Channel: wire.ChannelContent, Text: "answer", Tokens: 1},
	}, Fin: wire.FinStop}
}

func TestReasoningContent(t *testing.T) {
	e := newEnv(t, envOptions{behavior: script(reasoningScript())})
	_, body := e.post("/v1/chat/completions", chatBody(""))
	want(t, body, "choices.0.message.content", "answer")
	want(t, body, "choices.0.message.reasoning_content", "thinking")
	want(t, body, "choices.0.message.reasoning", "thinking")
	_, stream := e.post("/v1/chat/completions", chatBody(`"stream":true`))
	events := sseEvents(t, stream)
	want(t, []byte(events[1]), "choices.0.delta.reasoning_content", "think")
	want(t, []byte(events[1]), "choices.0.delta.reasoning", "think")
	want(t, []byte(events[1]), "choices.0.delta.content", "<nil>")
	want(t, []byte(events[3]), "choices.0.delta.content", "answer")
}

func logprobScript() enginetest.Script {
	return enginetest.Script{Steps: []enginetest.Step{
		{Channel: wire.ChannelContent, Text: "Hi", Tokens: 1, Logprobs: []wire.TokenLogprob{
			{Token: "Hi", ID: 1, Logp: -0.12, Top: []wire.TopLogprob{{Token: "Hi", ID: 1, Logp: -0.12}, {Token: "Yo", ID: 2, Logp: -1.3}}},
		}},
		{Channel: wire.ChannelContent, Text: " é", Tokens: 1, Logprobs: []wire.TokenLogprob{
			{Token: " é", ID: 3, Logp: -0.5, Top: []wire.TopLogprob{{Token: " é", ID: 3, Logp: -0.5}}},
		}},
	}, Fin: wire.FinStop}
}

func TestChatLogprobs(t *testing.T) {
	e := newEnv(t, envOptions{behavior: script(logprobScript())})
	_, body := e.post("/v1/chat/completions", chatBody(`"logprobs":true,"top_logprobs":2`))
	want(t, body, "choices.0.logprobs.content.0.token", "Hi")
	want(t, body, "choices.0.logprobs.content.0.logprob", -0.12)
	want(t, body, "choices.0.logprobs.content.0.bytes", "[72 105]")
	want(t, body, "choices.0.logprobs.content.0.top_logprobs.1.token", "Yo")
	want(t, body, "choices.0.logprobs.content.0.top_logprobs.1.logprob", -1.3)
	want(t, body, "choices.0.logprobs.content.1.bytes", "[32 195 169]")
	g := e.fake.Last("m").Requests()[0]
	if !g.Logprobs || g.TopLogprobs != 2 {
		t.Fatalf("logprobs not forwarded: %+v", g)
	}
	_, stream := e.post("/v1/chat/completions", chatBody(`"logprobs":true,"stream":true`))
	events := sseEvents(t, stream)
	want(t, []byte(events[1]), "choices.0.logprobs.content.0.token", "Hi")
	want(t, []byte(events[2]), "choices.0.logprobs.content.0.token", " é")
	_, plain := e.post("/v1/chat/completions", chatBody(""))
	want(t, plain, "choices.0.logprobs", "<nil>")
}

func TestCompletionLogprobs(t *testing.T) {
	e := newEnv(t, envOptions{behavior: script(logprobScript())})
	_, body := e.post("/v1/completions", `{"model":"m","prompt":"abc","logprobs":2,"echo":true}`)
	want(t, body, "choices.0.logprobs.tokens", "[Hi  é]")
	want(t, body, "choices.0.logprobs.token_logprobs", "[-0.12 -0.5]")
	want(t, body, "choices.0.logprobs.text_offset", "[3 5]")
	want(t, body, "choices.0.logprobs.top_logprobs.0.Yo", -1.3)
	want(t, body, "choices.0.logprobs.top_logprobs.0.Hi", -0.12)
	g := e.fake.Last("m").Requests()[0]
	if !g.Logprobs || g.TopLogprobs != 2 {
		t.Fatalf("logprobs not forwarded: %+v", g)
	}
}

func TestAuth(t *testing.T) {
	e := newEnv(t, envOptions{cfg: func(c *config.Config) { c.Server.APIKeys = []string{"sk-1", "sk-2"} }})
	tests := []struct {
		name string
		path string
		opts []reqOpt
		code int
	}{
		{"no key", "/v1/models", nil, 401},
		{"wrong key", "/v1/models", []reqOpt{bearer("nope")}, 401},
		{"first key", "/v1/models", []reqOpt{bearer("sk-1")}, 200},
		{"second key", "/v1/models", []reqOpt{bearer("sk-2")}, 200},
		{"health open", "/health", nil, 200},
		{"metrics are not on TCP", "/metrics", []reqOpt{onTCP()}, 404},
		{"metrics are not on TCP for API keys", "/metrics", []reqOpt{onTCP(), bearer("sk-1")}, 404},
		{"metrics on the admin socket need no key", "/metrics", nil, 200},
		{"version without key", "/version", nil, 401},
		{"version with key", "/version", []reqOpt{bearer("sk-2")}, 200},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			resp, body := e.get(tc.path, tc.opts...)
			if resp.StatusCode != tc.code {
				t.Fatalf("%d %s", resp.StatusCode, body)
			}
		})
	}
	resp, body := e.post("/v1/chat/completions", chatBody(""))
	if resp.StatusCode != 401 || resp.Header.Get("WWW-Authenticate") != "Bearer" {
		t.Fatalf("%d %v", resp.StatusCode, resp.Header)
	}
	want(t, body, "error.type", "authentication_error")
	want(t, body, "error.code", "invalid_api_key")
	if resp, _ := e.post("/tokenize", `{"model":"m","prompt":"x"}`); resp.StatusCode != 401 {
		t.Fatalf("tokenize must require auth: %d", resp.StatusCode)
	}
	if e.fake.Starts("m") != 0 {
		t.Fatal("unauthenticated request started an engine")
	}
}

func TestUnknownModelAndFallback(t *testing.T) {
	e := newEnv(t, envOptions{})
	resp, body := e.post("/v1/chat/completions", `{"model":"ghost","messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 404 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "error.code", "model_not_found")
	want(t, body, "error.type", "not_found_error")

	fb := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: func(c *config.Config) {
		c.Swap.FallbackToDefault, c.DefaultModel = true, "b"
	}})
	resp, body = fb.post("/v1/chat/completions", `{"model":"ghost","messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "model", "b")
	if fb.fake.Starts("b") != 1 || fb.fake.Starts("a") != 0 {
		t.Fatal("default model must serve the request")
	}
}

func TestAliasesAndModelList(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"qwen"}, aliases: map[string][]string{"qwen": {"gpt-4o-mini"}}})
	_, body := e.get("/v1/models")
	want(t, body, "object", "list")
	want(t, body, "data.0.id", "gpt-4o-mini")
	want(t, body, "data.1.id", "qwen")
	want(t, body, "data.1.object", "model")
	want(t, body, "data.1.silica.state", "unloaded")
	want(t, body, "data.1.silica.loaded", false)
	_, chat := e.post("/v1/chat/completions", `{"model":"gpt-4o-mini","messages":[{"role":"user","content":"hi"}]}`)
	want(t, chat, "model", "gpt-4o-mini")
	_, body = e.get("/v1/models")
	want(t, body, "data.1.silica.state", "ready")
	want(t, body, "data.1.silica.loaded", true)
}

func TestValidationErrors(t *testing.T) {
	e := newEnv(t, envOptions{})
	msgs := `"messages":[{"role":"user","content":"hi"}]`
	tests := []struct {
		name, path, body, param string
	}{
		{"json_schema", "/v1/chat/completions", `{"model":"m",` + msgs + `,"response_format":{"type":"json_schema","json_schema":{}}}`, "response_format.json_schema.schema"},
		{"tool_choice required", "/v1/chat/completions", `{"model":"m",` + msgs + `,"tool_choice":"required"}`, "tool_choice"},
		{"tool_choice named", "/v1/chat/completions", `{"model":"m",` + msgs + `,"tool_choice":{"type":"function","function":{"name":"f"}}}`, "tool_choice"},
		{"n too large", "/v1/chat/completions", `{"model":"m",` + msgs + `,"n":17}`, "n"},
		{"n zero", "/v1/chat/completions", `{"model":"m",` + msgs + `,"n":0}`, "n"},
		{"image part with a bad url", "/v1/chat/completions", `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}`, "messages[0].content"},
		{"audio part", "/v1/chat/completions", `{"model":"m","messages":[{"role":"user","content":[{"type":"input_audio"}]}]}`, "messages[0].content[0].type"},
		{"empty messages", "/v1/chat/completions", `{"model":"m","messages":[]}`, "messages"},
		{"missing messages", "/v1/chat/completions", `{"model":"m"}`, "messages"},
		{"bad role", "/v1/chat/completions", `{"model":"m","messages":[{"role":"robot","content":"x"}]}`, "messages[0].role"},
		{"stream_options without stream", "/v1/chat/completions", `{"model":"m",` + msgs + `,"stream_options":{"include_usage":true}}`, "stream_options"},
		{"top_logprobs range", "/v1/chat/completions", `{"model":"m",` + msgs + `,"logprobs":true,"top_logprobs":21}`, "top_logprobs"},
		{"top_logprobs without logprobs", "/v1/chat/completions", `{"model":"m",` + msgs + `,"top_logprobs":3}`, "top_logprobs"},
		{"too many stops", "/v1/chat/completions", `{"model":"m",` + msgs + `,"stop":["1","2","3","4","5","6","7","8","9"]}`, "stop"},
		{"temperature", "/v1/chat/completions", `{"model":"m",` + msgs + `,"temperature":-1}`, "temperature"},
		{"logit_bias key", "/v1/chat/completions", `{"model":"m",` + msgs + `,"logit_bias":{"abc":1}}`, "logit_bias"},
		{"max_tokens zero", "/v1/chat/completions", `{"model":"m",` + msgs + `,"max_tokens":0}`, "max_tokens"},
		{"wrong type", "/v1/chat/completions", `{"model":"m",` + msgs + `,"temperature":"hot"}`, ""},
		{"not json", "/v1/chat/completions", `{`, ""},
		{"best_of", "/v1/completions", `{"model":"m","prompt":"x","best_of":3}`, "best_of"},
		{"missing prompt", "/v1/completions", `{"model":"m"}`, "prompt"},
		{"bad prompt", "/v1/completions", `{"model":"m","prompt":{"a":1}}`, ""},
		{"completions logprobs", "/v1/completions", `{"model":"m","prompt":"x","logprobs":99}`, "logprobs"},
		{"tokenize both", "/tokenize", `{"model":"m","prompt":"x",` + msgs + `}`, ""},
		{"tokenize none", "/tokenize", `{"model":"m"}`, ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			resp, body := e.post(tc.path, tc.body)
			if resp.StatusCode != 400 {
				t.Fatalf("%d %s", resp.StatusCode, body)
			}
			want(t, body, "error.type", "invalid_request_error")
			if tc.param != "" {
				want(t, body, "error.param", tc.param)
			}
			if msg, _ := jget(t, body, "error.message").(string); msg == "" {
				t.Fatal("empty error message")
			}
		})
	}
	if e.fake.Starts("m") != 0 {
		t.Fatal("invalid requests must not load a model")
	}
}

func TestBodyTooLarge(t *testing.T) {
	e := newEnv(t, envOptions{})
	big := `{"model":"m","messages":[{"role":"user","content":"` + strings.Repeat("x", 70<<20) + `"}]}`
	resp, body := e.post("/v1/chat/completions", big)
	if resp.StatusCode != http.StatusRequestEntityTooLarge {
		t.Fatalf("%d %.200s", resp.StatusCode, body)
	}
}

func TestEngineRequestErrorMapsStatus(t *testing.T) {
	e := newEnv(t, envOptions{behavior: script(enginetest.Script{Reject: &wire.ErrorEvent{Code: wire.CodeContextLengthExceeded, Status: 400, Message: "prompt too long"}})})
	resp, body := e.post("/v1/chat/completions", chatBody(""))
	if resp.StatusCode != 400 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "error.code", "context_length_exceeded")
	want(t, body, "error.message", "prompt too long")
	want(t, body, "error.type", "invalid_request_error")

	e2 := newEnv(t, envOptions{behavior: script(enginetest.Script{Reject: &wire.ErrorEvent{Code: wire.CodeOverloaded, Status: 503, Message: "busy"}})})
	resp, _ = e2.post("/v1/chat/completions", chatBody(""))
	if resp.StatusCode != 503 || resp.Header.Get("Retry-After") == "" {
		t.Fatalf("%d %v", resp.StatusCode, resp.Header)
	}
}

func TestQueueFull(t *testing.T) {
	e := newEnv(t, envOptions{
		cfg: func(c *config.Config) { c.Server.MaxQueue = 1 },
		behavior: func(engine.Spec) enginetest.Behavior {
			return enginetest.Behavior{LoadDelay: 500 * time.Millisecond}
		},
	})
	first := make(chan int, 1)
	go func() {
		resp, _ := e.post("/v1/chat/completions", chatBody(""))
		first <- resp.StatusCode
	}()
	waitFor(t, "first request queued", func() bool { return e.srv.Manager.QueueDepth() == 1 })
	resp, body := e.post("/v1/chat/completions", chatBody(""))
	if resp.StatusCode != 503 || resp.Header.Get("Retry-After") == "" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, body)
	}
	want(t, body, "error.code", "queue_full")
	if code := <-first; code != 200 {
		t.Fatalf("queued request: %d", code)
	}
	_, metricsBody := e.get("/metrics")
	if v := metricValue(t, metricsBody, `silica:queue_rejected_total`); v != 1 {
		t.Fatalf("queue_rejected_total = %v", v)
	}
}

func TestQueueDeadlineIs503WithRetryAfter(t *testing.T) {
	e := newEnv(t, envOptions{
		cfg: func(c *config.Config) { c.Server.RequestTimeout = 100 * time.Millisecond },
		behavior: func(engine.Spec) enginetest.Behavior {
			return enginetest.Behavior{LoadDelay: 2 * time.Second}
		},
	})
	resp, body := e.post("/v1/chat/completions", chatBody(""))
	if resp.StatusCode != 503 || resp.Header.Get("Retry-After") == "" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, body)
	}
	want(t, body, "error.code", "queue_timeout")
}

func hangScript() enginetest.Script {
	sc := enginetest.TextScript("partial")
	sc.Hang = true
	return sc
}

func TestClientDisconnectCancelsEngineSequence(t *testing.T) {
	e := newEnv(t, envOptions{behavior: script(hangScript())})
	ctx, cancel := context.WithCancel(context.Background())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.ts.URL+"/v1/chat/completions", strings.NewReader(chatBody(`"stream":true`)))
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 64)
	if _, err := io.ReadAtLeast(resp.Body, buf, 10); err != nil {
		t.Fatal(err)
	}
	cancel()
	resp.Body.Close()
	waitFor(t, "cancel to reach the engine", func() bool {
		return len(e.fake.Last("m").Cancels()) == 1
	})
	waitFor(t, "lease release", func() bool {
		info, _ := e.srv.Manager.Get("m")
		return info.Inflight == 0
	})
	waitFor(t, "journal", func() bool {
		_, body := e.get("/admin/api/requests")
		return jget(t, body, "requests.0.state") == "cancelled"
	})
}

func TestDeadlineCancelsEngineSequence(t *testing.T) {
	e := newEnv(t, envOptions{
		behavior: script(hangScript()),
		cfg:      func(c *config.Config) { c.Server.RequestTimeout = 200 * time.Millisecond },
	})
	resp, body := e.post("/v1/chat/completions", chatBody(""))
	if resp.StatusCode != http.StatusGatewayTimeout {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "error.code", "request_timeout")
	waitFor(t, "cancel to reach the engine", func() bool { return len(e.fake.Last("m").Cancels()) == 1 })

	_, stream := e.post("/v1/chat/completions", chatBody(`"stream":true`))
	events := sseEvents(t, stream)
	last := events[len(events)-1]
	if last != "[DONE]" || !strings.Contains(events[len(events)-2], `"request_timeout"`) {
		t.Fatalf("stream must end with an error event and [DONE]: %q", events)
	}
	waitFor(t, "second cancel", func() bool { return len(e.fake.Last("m").Cancels()) == 2 })
}

func crashScript() enginetest.Script {
	sc := enginetest.TextScript("one", "two", "three")
	sc.Crash, sc.CrashAfter = true, 1
	return sc
}

func TestEngineCrashMidStream(t *testing.T) {
	e := newEnv(t, envOptions{behavior: script(crashScript())})
	_, stream := e.post("/v1/chat/completions", chatBody(`"stream":true`))
	events := sseEvents(t, stream)
	n := len(events)
	if n < 4 || events[n-1] != "[DONE]" {
		t.Fatalf("events: %q", events)
	}
	want(t, []byte(events[1]), "choices.0.delta.content", "one")
	want(t, []byte(events[n-2]), "error.code", "engine_crashed")
	want(t, []byte(events[n-2]), "error.type", "server_error")
	waitFor(t, "failed state", func() bool {
		info, _ := e.srv.Manager.Get("m")
		return info.State == "failed"
	})
	if resp, body := e.post("/v1/chat/completions", chatBody("")); resp.StatusCode != 503 {
		t.Fatalf("non-stream crash: %d %s", resp.StatusCode, body)
	}
}

func TestAutomaticModelSwitch(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, limit: testFootprint + 1})
	ask := func(model string) []byte {
		resp, body := e.post("/v1/chat/completions", `{"model":"`+model+`","messages":[{"role":"user","content":"hi"}]}`)
		if resp.StatusCode != 200 {
			t.Fatalf("%s: %d %s", model, resp.StatusCode, body)
		}
		return body
	}
	ask("a")
	ask("b")
	waitFor(t, "a to unload", func() bool { i, _ := e.srv.Manager.Get("a"); return i.State == "unloaded" })
	ask("a")
	waitFor(t, "b to unload", func() bool { i, _ := e.srv.Manager.Get("b"); return i.State == "unloaded" })
	if e.fake.Starts("a") != 2 || e.fake.Starts("b") != 1 {
		t.Fatalf("starts a=%d b=%d", e.fake.Starts("a"), e.fake.Starts("b"))
	}
	_, m := e.get("/metrics")
	if v := metricValue(t, m, `silica:model_swaps_total{model_name="b"}`); v != 1 {
		t.Fatalf("swaps b = %v", v)
	}
	if v := metricValue(t, m, `silica:model_loads_total{model_name="a",result="ok"}`); v != 2 {
		t.Fatalf("loads a = %v", v)
	}
	if e.srv.Manager.PeakReserved() > testFootprint+1 {
		t.Fatal("memory limit exceeded during the switch")
	}
}

func TestSwitchWithConcurrentTraffic(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, limit: testFootprint + 1, behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			sc := enginetest.TextScript("x", "y")
			sc.Steps[0].Delay = 20 * time.Millisecond
			return sc
		}}
	}})
	done := make(chan int, 12)
	for i := range 12 {
		model := []string{"a", "b"}[i%2]
		go func() {
			resp, _ := e.post("/v1/chat/completions", `{"model":"`+model+`","messages":[{"role":"user","content":"hi"}]}`)
			done <- resp.StatusCode
		}()
	}
	for range 12 {
		if code := <-done; code != 200 {
			t.Fatalf("status %d", code)
		}
	}
	if e.srv.Manager.PeakReserved() > testFootprint+1 {
		t.Fatal("memory limit exceeded")
	}
}

func TestTokenizeDetokenize(t *testing.T) {
	e := newEnv(t, envOptions{})
	resp, body := e.post("/tokenize", `{"model":"m","prompt":"héy"}`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "count", 3)
	want(t, body, "tokens", "[104 233 121]")
	if mml, _ := jget(t, body, "max_model_len").(float64); mml <= 0 {
		t.Fatalf("max_model_len = %v", mml)
	}
	_, body = e.post("/detokenize", `{"model":"m","tokens":[104,233,121]}`)
	want(t, body, "prompt", "héy")
	_, body = e.post("/tokenize", `{"model":"m","messages":[{"role":"user","content":"hi"}],"add_generation_prompt":true}`)
	if c, _ := jget(t, body, "count").(float64); c <= 0 {
		t.Fatalf("messages tokenize: %s", body)
	}
	if resp, _ := e.post("/tokenize", `{"model":"ghost","prompt":"x"}`); resp.StatusCode != 404 {
		t.Fatalf("unknown model: %d", resp.StatusCode)
	}
}

func TestTokenizeRequestsAreInTheJournal(t *testing.T) {
	e := newEnv(t, envOptions{})
	e.post("/tokenize", `{"model":"m","prompt":"héy"}`)
	e.post("/detokenize", `{"model":"m","tokens":[104,233,121]}`)
	e.post("/tokenize", `{"model":"ghost","prompt":"x"}`)
	_, body := e.get("/admin/api/requests")
	var list struct {
		Requests []struct {
			Model, Route, Modality, State string
			PromptTokens                  int `json:"prompt_tokens"`
			Items                         int
			Client                        string
		}
	}
	if err := json.Unmarshal(body, &list); err != nil {
		t.Fatal(err)
	}
	got := map[string]int{}
	for _, r := range list.Requests {
		got[r.Route+"/"+r.State]++
		if r.Route == "tokenize" && r.State == "done" && (r.Model != "m" || r.Modality != "chat" || r.PromptTokens != 3 || r.Items != 1) {
			t.Errorf("tokenize record: %+v", r)
		}
	}
	want := map[string]int{"tokenize/done": 1, "detokenize/done": 1, "tokenize/error": 1}
	for k, n := range want {
		if got[k] != n {
			t.Errorf("journal %s = %d, want %d (all: %v)", k, got[k], n, got)
		}
	}
}

func TestUnknownRouteKeepsServing(t *testing.T) {
	e := newEnv(t, envOptions{})
	if resp, _ := e.get("/nope"); resp.StatusCode != 404 {
		t.Fatalf("%d", resp.StatusCode)
	}
	if resp, _ := e.get("/health"); resp.StatusCode != 200 {
		t.Fatal("server stopped serving")
	}
}
