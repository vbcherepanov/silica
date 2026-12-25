package openai

import (
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestNormalizeThinkingBudget(t *testing.T) {
	tests := []struct {
		name    string
		extra   string
		want    *wire.ThinkingBudget
		badWith string
		param   string
	}{
		{name: "unset", extra: ``},
		{name: "null", extra: `,"thinking_budget":null,"reasoning":{"max_tokens":null}`},
		{name: "top level", extra: `,"thinking_budget":512`, want: budgetPtr(512)},
		{name: "zero is a value", extra: `,"thinking_budget":0`, want: budgetPtr(0)},
		{name: "object", extra: `,"reasoning":{"max_tokens":256,"effort":"low"}`, want: budgetPtr(256)},
		{name: "object zero", extra: `,"reasoning":{"max_tokens":0}`, want: budgetPtr(0)},
		{name: "both equal", extra: `,"thinking_budget":64,"reasoning":{"max_tokens":64}`, want: budgetPtr(64)},
		{name: "auto", extra: `,"thinking_budget":"auto"`, want: budgetPtr(wire.ThinkingBudgetAuto)},
		{name: "off", extra: `,"thinking_budget":"off"`, want: budgetPtr(wire.ThinkingBudgetOff)},
		{name: "object off", extra: `,"reasoning":{"max_tokens":"off"}`, want: budgetPtr(wire.ThinkingBudgetOff)},
		{name: "word and number differ", extra: `,"thinking_budget":"off","reasoning":{"max_tokens":65}`, badWith: "disagree", param: "thinking_budget"},
		{name: "unknown word", extra: `,"thinking_budget":"unlimited"`, badWith: "integer", param: "thinking_budget"},
		{name: "both differ", extra: `,"thinking_budget":64,"reasoning":{"max_tokens":65}`, badWith: "disagree", param: "thinking_budget"},
		{name: "negative top", extra: `,"thinking_budget":-1`, badWith: "negative", param: "thinking_budget"},
		{name: "negative object", extra: `,"reasoning":{"max_tokens":-5}`, badWith: "negative", param: "reasoning.max_tokens"},
		{name: "fraction", extra: `,"thinking_budget":1.5`, badWith: "integer", param: "thinking_budget"},
		{name: "integral fraction", extra: `,"thinking_budget":2.0`, badWith: "integer", param: "thinking_budget"},
		{name: "exponent", extra: `,"thinking_budget":1e3`, badWith: "integer", param: "thinking_budget"},
		{name: "string", extra: `,"thinking_budget":"10"`, badWith: "integer", param: "thinking_budget"},
		{name: "bool", extra: `,"thinking_budget":true`, badWith: "integer", param: "thinking_budget"},
		{name: "object string", extra: `,"reasoning":{"max_tokens":"10"}`, badWith: "integer", param: "reasoning.max_tokens"},
		{name: "overflow", extra: `,"thinking_budget":99999999999999999999`, badWith: "integer", param: "thinking_budget"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req, derr := Decode[ChatRequest]([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]` + tc.extra + `}`))
			if derr != nil {
				t.Fatal(derr)
			}
			p, err := req.Normalize()
			if tc.badWith != "" {
				if err == nil || err.Status != 400 || !strings.Contains(err.Message, tc.badWith) || err.Param == nil || *err.Param != tc.param {
					t.Fatalf("want 400 %q param %q, got %+v", tc.badWith, tc.param, err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if (p.ThinkingBudget == nil) != (tc.want == nil) || (tc.want != nil && *p.ThinkingBudget != *tc.want) {
				t.Fatalf("got %v, want %v", p.ThinkingBudget, tc.want)
			}
		})
	}
}

func budgetPtr(v wire.ThinkingBudget) *wire.ThinkingBudget { return &v }
