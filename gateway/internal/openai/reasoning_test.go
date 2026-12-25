package openai

import (
	"strings"
	"testing"
)

func TestNormalizeReasoningEffort(t *testing.T) {
	tests := []struct {
		name    string
		body    string
		want    string
		badWith string
	}{
		{name: "unset", body: `{}`, want: ""},
		{name: "null", body: `{"reasoning_effort":null,"reasoning":null}`, want: ""},
		{name: "top level", body: `{"reasoning_effort":"high"}`, want: "high"},
		{name: "case and space", body: `{"reasoning_effort":" XHigh "}`, want: "xhigh"},
		{name: "off alias", body: `{"reasoning_effort":"OFF"}`, want: "none"},
		{name: "object", body: `{"reasoning":{"effort":"Low","summary":"auto"}}`, want: "low"},
		{name: "object without effort", body: `{"reasoning":{"summary":"auto"}}`, want: ""},
		{name: "both equal", body: `{"reasoning_effort":"off","reasoning":{"effort":"none"}}`, want: "none"},
		{name: "both differ", body: `{"reasoning_effort":"low","reasoning":{"effort":"high"}}`, badWith: "disagree"},
		{name: "unknown top", body: `{"reasoning_effort":"extreme"}`, badWith: "none, minimal, low, medium, high, xhigh"},
		{name: "unknown object", body: `{"reasoning":{"effort":""}}`, badWith: "reasoning.effort"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			extra := strings.TrimSuffix(strings.TrimPrefix(tc.body, "{"), "}")
			if extra != "" {
				extra = "," + extra
			}
			req, derr := Decode[ChatRequest]([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]` + extra + `}`))
			if derr != nil {
				t.Fatal(derr)
			}
			p, err := req.Normalize()
			if tc.badWith != "" {
				if err == nil || err.Status != 400 || !strings.Contains(err.Message, tc.badWith) {
					t.Fatalf("want 400 containing %q, got %v", tc.badWith, err)
				}
				return
			}
			if err != nil || p.ReasoningEffort != tc.want {
				t.Fatalf("got %q, %v; want %q", p.ReasoningEffort, err, tc.want)
			}
		})
	}
}

func TestReasoningEffortMustBeString(t *testing.T) {
	if _, err := Decode[ChatRequest]([]byte(`{"model":"m","messages":[],"reasoning_effort":3}`)); err == nil {
		t.Fatal("a numeric reasoning_effort must be rejected")
	}
}
