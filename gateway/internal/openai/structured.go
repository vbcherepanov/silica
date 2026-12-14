package openai

import (
	"bytes"
	"encoding/json"
	"io"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Limits on what a client may ask the engine to compile into a decoding constraint.
const (
	// MaxSchemaBytes bounds a JSON schema or a grammar text.
	MaxSchemaBytes = 64 << 10
	// MaxSchemaDepth bounds the nesting of a JSON schema.
	MaxSchemaDepth = 64
)

// Structured is the validated output constraint of a request, in the form the engine takes.
type Structured struct {
	// ResponseFormat is the response_format object to forward, nil for plain text.
	ResponseFormat json.RawMessage
	Grammar        *wire.Grammar
	// ToolChoice is forwarded only when it forces a call (required or a named function).
	ToolChoice json.RawMessage
}

// Features lists the engine capabilities (wire.Structured*) the constraint needs.
func (s Structured) Features() []string {
	var out []string
	if len(s.ResponseFormat) > 0 {
		var rf ResponseFormat
		if json.Unmarshal(s.ResponseFormat, &rf) == nil && rf.Type == "json_schema" {
			out = append(out, wire.StructuredJSONSchema)
		} else {
			out = append(out, wire.StructuredJSONObject)
		}
	}
	if s.Grammar != nil {
		out = append(out, wire.StructuredGrammar)
	}
	return out
}

// ParamOf names the request field that asks for a feature, for error messages.
func ParamOf(feature string) string {
	if feature == wire.StructuredGrammar {
		return "grammar"
	}
	return "response_format"
}

var grammarSyntaxes = map[string]bool{"gbnf": true, "lark": true, "regex": true}

func (r *ChatRequest) structured() (Structured, *Error) {
	return buildStructured(r.ResponseFormat, r.Grammar, r.ToolChoice, r.Tools)
}

func buildStructured(rf *ResponseFormat, g *Grammar, tc *ToolChoice, tools json.RawMessage) (Structured, *Error) {
	var s Structured
	if err := s.setFormat(rf); err != nil {
		return s, err
	}
	if err := s.setGrammar(g); err != nil {
		return s, err
	}
	if err := s.setToolChoice(tc, tools); err != nil {
		return s, err
	}
	forced := len(s.ToolChoice) > 0
	switch {
	case s.Grammar != nil && s.ResponseFormat != nil:
		return s, BadRequest("grammar", "grammar cannot be combined with response_format")
	case forced && s.Grammar != nil:
		return s, BadRequest("tool_choice", "a forced tool_choice cannot be combined with grammar")
	case forced && s.ResponseFormat != nil:
		return s, BadRequest("tool_choice", "a forced tool_choice cannot be combined with response_format")
	}
	return s, nil
}

func (s *Structured) setFormat(rf *ResponseFormat) *Error {
	if rf == nil || rf.Type == "" || rf.Type == FormatText {
		return nil
	}
	switch rf.Type {
	case "json_object":
		s.ResponseFormat = json.RawMessage(`{"type":"json_object"}`)
		return nil
	case "json_schema":
	default:
		return BadRequest("response_format", "response_format type %q is not supported; use text, json_object or json_schema", rf.Type)
	}
	js := rf.JSONSchema
	if js == nil || len(bytes.TrimSpace(js.Schema)) == 0 || string(bytes.TrimSpace(js.Schema)) == "null" {
		return BadRequest("response_format.json_schema.schema", "response_format of type json_schema needs json_schema.schema")
	}
	if err := checkJSONObject("response_format.json_schema.schema", js.Schema); err != nil {
		return err
	}
	raw, err := json.Marshal(ResponseFormat{Type: rf.Type, JSONSchema: js})
	if err != nil {
		return BadRequest("response_format", "response_format cannot be encoded: %v", err)
	}
	s.ResponseFormat = raw
	return nil
}

func (s *Structured) setGrammar(g *Grammar) *Error {
	if g == nil {
		return nil
	}
	if !grammarSyntaxes[g.Syntax] {
		return BadRequest("grammar.syntax", "grammar syntax %q is not supported; use gbnf, lark or regex", g.Syntax)
	}
	if g.Source == "" {
		return BadRequest("grammar.source", "grammar.source must not be empty")
	}
	if len(g.Source) > MaxSchemaBytes {
		return BadRequest("grammar.source", "grammar.source is %d bytes; the limit is %d", len(g.Source), MaxSchemaBytes)
	}
	s.Grammar = &wire.Grammar{Syntax: g.Syntax, Source: g.Source}
	return nil
}

func (s *Structured) setToolChoice(tc *ToolChoice, tools json.RawMessage) *Error {
	switch {
	case tc == nil:
		return nil
	case tc.Named:
		if tc.Mode != "function" || tc.Function == "" {
			return BadRequest("tool_choice", "tool_choice naming a function must be {\"type\":\"function\",\"function\":{\"name\":...}}")
		}
		if !hasTool(tools, tc.Function) {
			return BadRequest("tool_choice", "tool_choice names function %q, which is not in tools", tc.Function)
		}
		raw, err := json.Marshal(map[string]any{"type": "function", "function": map[string]string{"name": tc.Function}})
		if err != nil {
			return BadRequest("tool_choice", "tool_choice cannot be encoded: %v", err)
		}
		s.ToolChoice = raw
	case tc.Mode == ToolChoiceRequired:
		if !hasTool(tools, "") {
			return BadRequest("tool_choice", "tool_choice \"required\" needs tools")
		}
		s.ToolChoice = json.RawMessage(`"required"`)
	case tc.Mode != ToolChoiceAuto && tc.Mode != ToolChoiceNone:
		return BadRequest("tool_choice", "invalid tool_choice %q", tc.Mode)
	}
	return nil
}

// hasTool reports whether tools contains a function called name (any function when name is empty).
func hasTool(tools json.RawMessage, name string) bool {
	var list []struct {
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if json.Unmarshal(tools, &list) != nil {
		return false
	}
	for _, t := range list {
		if name == "" || t.Function.Name == name {
			return true
		}
	}
	return false
}

// checkJSONObject requires raw to be a JSON object within MaxSchemaBytes and MaxSchemaDepth.
func checkJSONObject(param string, raw json.RawMessage) *Error {
	if len(raw) > MaxSchemaBytes {
		return BadRequest(param, "%s is %d bytes; the limit is %d", param, len(raw), MaxSchemaBytes)
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '{' {
		return BadRequest(param, "%s must be a JSON object", param)
	}
	dec := json.NewDecoder(bytes.NewReader(trimmed))
	depth := 0
	for {
		tok, err := dec.Token()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return BadRequest(param, "%s is not valid JSON: %v", param, err)
		}
		d, ok := tok.(json.Delim)
		if !ok {
			continue
		}
		if d == '{' || d == '[' {
			depth++
			if depth > MaxSchemaDepth {
				return BadRequest(param, "%s is nested deeper than %d levels", param, MaxSchemaDepth)
			}
		} else {
			depth--
		}
	}
}
