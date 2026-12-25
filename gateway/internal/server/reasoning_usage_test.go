package server_test

import (
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
)

func reasoningUsageScript(r enginetest.Reasoning) enginetest.Script {
	return enginetest.Script{
		PromptTokens: 5, Fin: "stop",
		Steps:     []enginetest.Step{{Text: "plan", Channel: "reasoning", Tokens: 3}, {Text: "answer", Tokens: 2}},
		Reasoning: r,
	}
}

func TestUsageReportsReasoningTokens(t *testing.T) {
	budget := 8
	e := newEnv(t, envOptions{behavior: script(reasoningUsageScript(enginetest.Reasoning{Tokens: 3, Budget: &budget, Auto: true, Cut: true}))})

	_, body := e.post("/v1/chat/completions", chatBody(`"max_tokens":16`))
	want(t, body, "usage.completion_tokens", 5)
	want(t, body, "usage.completion_tokens_details.reasoning_tokens", 3)
	want(t, body, "usage.completion_tokens_details.thinking_budget", 8)
	want(t, body, "usage.completion_tokens_details.thinking_budget_auto", true)
	want(t, body, "usage.completion_tokens_details.thinking_truncated", true)

	_, stream := e.post("/v1/chat/completions", chatBody(`"max_tokens":16,"stream":true,"stream_options":{"include_usage":true}`))
	events := sseEvents(t, stream)
	if len(events) < 2 || events[len(events)-1] != "[DONE]" {
		t.Fatalf("events: %q", events)
	}
	usage := []byte(events[len(events)-2])
	want(t, usage, "choices", "[]")
	want(t, usage, "usage.completion_tokens_details.reasoning_tokens", 3)
	want(t, usage, "usage.completion_tokens_details.thinking_budget", 8)
	want(t, usage, "usage.completion_tokens_details.thinking_budget_auto", true)
	want(t, usage, "usage.completion_tokens_details.thinking_truncated", true)
}

func TestUsageWithoutBudgetOmitsTheBudgetFields(t *testing.T) {
	e := newEnv(t, envOptions{behavior: script(reasoningUsageScript(enginetest.Reasoning{Tokens: 3}))})
	_, body := e.post("/v1/chat/completions", chatBody(`"thinking_budget":"off"`))
	want(t, body, "usage.completion_tokens_details.reasoning_tokens", 3)
	for _, absent := range []string{"thinking_budget", "thinking_budget_auto", "thinking_truncated"} {
		want(t, body, "usage.completion_tokens_details."+absent, "<nil>")
	}
}

func TestUsageSumsReasoningOverChoices(t *testing.T) {
	budget := 8
	e := newEnv(t, envOptions{behavior: script(reasoningUsageScript(enginetest.Reasoning{Tokens: 3, Budget: &budget, Auto: true}))})
	_, body := e.post("/v1/chat/completions", chatBody(`"n":2`))
	want(t, body, "usage.completion_tokens", 10)
	want(t, body, "usage.completion_tokens_details.reasoning_tokens", 6)
	want(t, body, "usage.completion_tokens_details.thinking_budget", 8)
	want(t, body, "usage.completion_tokens_details.thinking_truncated", "<nil>")
}
