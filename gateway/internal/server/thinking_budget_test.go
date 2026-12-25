package server_test

import (
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestChatThinkingBudgetIsForwarded(t *testing.T) {
	e := newEnv(t, envOptions{})
	for _, extra := range []string{`"thinking_budget":128`, `"reasoning":{"max_tokens":128}`, `"thinking_budget":0`, ``, `"thinking_budget":"off"`, `"thinking_budget":"auto"`} {
		if resp, body := e.post("/v1/chat/completions", chatBody(extra)); resp.StatusCode != 200 {
			t.Fatalf("%s: %d %s", extra, resp.StatusCode, body)
		}
	}
	reqs := e.fake.Last("m").Requests()
	if len(reqs) != 6 {
		t.Fatalf("engine requests: %d", len(reqs))
	}
	unset := wire.ThinkingBudget(-1)
	for i, want := range []wire.ThinkingBudget{128, 128, 0, unset, wire.ThinkingBudgetOff, wire.ThinkingBudgetAuto} {
		got := reqs[i].ThinkingBudget
		switch {
		case want == unset && got != nil:
			t.Errorf("request %d: thinking_budget %s sent, want it omitted", i, *got)
		case want != unset && (got == nil || *got != want):
			t.Errorf("request %d: thinking_budget %v, want %s", i, got, want)
		}
	}
}

func TestThinkingBudgetRejected(t *testing.T) {
	e := newEnv(t, envOptions{})
	for _, extra := range []string{`"thinking_budget":-1`, `"thinking_budget":1.5`, `"thinking_budget":"8"`, `"reasoning":{"max_tokens":-2}`, `"thinking_budget":5,"reasoning":{"max_tokens":6}`} {
		resp, body := e.post("/v1/chat/completions", chatBody(extra))
		if resp.StatusCode != 400 {
			t.Fatalf("%s: %d %s", extra, resp.StatusCode, body)
		}
		want(t, body, "error.type", "invalid_request_error")
	}
}
