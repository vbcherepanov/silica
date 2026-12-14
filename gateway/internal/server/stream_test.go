package server_test

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// TestChatStreamTextSurvivesEncoding sends text that needs every kind of JSON escaping through the engine
// socket and the SSE encoder, in a burst that the gateway may coalesce, and checks it arrives unchanged and
// in order with one chunk per delta.
func TestChatStreamTextSurvivesEncoding(t *testing.T) {
	chunks := []string{"plain", ` "quoted" `, `back\slash`, "line\nbreak\r\t", "café 世界 \U0001F600", "<b>&</b>", "sep  ", "\u0000\u001f"}
	for range 200 {
		chunks = append(chunks, " tok")
	}
	e := newEnv(t, envOptions{behavior: script(enginetest.TextScript(chunks...))})
	resp, body := e.post("/v1/chat/completions", chatBody(`"stream":true`))
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	events := sseEvents(t, body)
	if len(events) != len(chunks)+3 || events[len(events)-1] != "[DONE]" {
		t.Fatalf("%d events for %d deltas", len(events), len(chunks))
	}
	var got strings.Builder
	for i, ev := range events[1 : len(events)-2] {
		var chunk struct {
			ID      string `json:"id"`
			Model   string `json:"model"`
			Choices []struct {
				Index int `json:"index"`
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(ev), &chunk); err != nil {
			t.Fatalf("event %d is not JSON: %v: %s", i, err, ev)
		}
		if len(chunk.Choices) != 1 || chunk.Choices[0].Delta.Content != chunks[i] || chunk.Choices[0].FinishReason != nil {
			t.Fatalf("event %d = %s, want content %q", i, ev, chunks[i])
		}
		got.WriteString(chunk.Choices[0].Delta.Content)
	}
	if got.String() != strings.Join(chunks, "") {
		t.Fatal("streamed text differs from the engine text")
	}
	fin := []byte(events[len(events)-2])
	want(t, fin, "choices.0.finish_reason", "stop")
}

func TestChatStreamReasoningChannelFraming(t *testing.T) {
	sc := enginetest.Script{Steps: []enginetest.Step{
		{Channel: wire.ChannelReasoning, Text: "think \"hard\"", Tokens: 1},
		{Channel: wire.ChannelContent, Text: "answer", Tokens: 1},
	}, Fin: wire.FinStop}
	e := newEnv(t, envOptions{behavior: script(sc)})
	_, body := e.post("/v1/chat/completions", chatBody(`"stream":true`))
	events := sseEvents(t, body)
	if len(events) != 5 {
		t.Fatalf("events: %q", events)
	}
	reasoning, content := []byte(events[1]), []byte(events[2])
	want(t, reasoning, "choices.0.delta.reasoning_content", `think "hard"`)
	want(t, reasoning, "choices.0.delta.reasoning", `think "hard"`)
	want(t, reasoning, "choices.0.delta.content", "<nil>")
	want(t, content, "choices.0.delta.content", "answer")
	want(t, content, "choices.0.delta.reasoning", "<nil>")
}
