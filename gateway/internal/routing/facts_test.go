package routing

import (
	"encoding/json"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/openai"
)

func chat(t *testing.T, body string) *openai.ChatRequest {
	t.Helper()
	var req openai.ChatRequest
	if err := json.Unmarshal([]byte(body), &req); err != nil {
		t.Fatal(err)
	}
	return &req
}

func TestChatFacts(t *testing.T) {
	f := ChatFacts(chat(t, `{"model":"auto","stream":true,"max_tokens":50,"max_completion_tokens":70,
		"messages":[{"role":"system","content":"abc"},{"role":"user","content":[{"type":"text","text":"héllo"},{"type":"image_url","image_url":{"url":"x"}}]},{"role":"assistant","content":"zz"}],
		"tools":[{"type":"function"}],"response_format":{"type":"json_object"}}`), "ide")
	if f.Route != RouteChat || f.RequestedModel != "auto" || f.Client != "ide" || !f.Stream {
		t.Fatalf("%+v", f)
	}
	if f.PromptChars != 3+5+2 || f.PromptTokens != 3 || !f.PromptTokensEstimate {
		t.Fatalf("chars/tokens: %+v", f)
	}
	if f.MaxTokens == nil || *f.MaxTokens != 70 {
		t.Fatalf("max_completion_tokens must win: %v", f.MaxTokens)
	}
	if !f.HasTools || !f.HasImages || !f.JSONOutput || f.LastText != "héllo" {
		t.Fatalf("%+v", f)
	}
}

func TestChatFactsToolChoiceNoneAndTextFormat(t *testing.T) {
	f := ChatFacts(chat(t, `{"model":"m","messages":[{"role":"user","content":"x"}],"tools":[{"type":"function"}],"tool_choice":"none","response_format":{"type":"text"},"max_tokens":9}`), "")
	if f.HasTools || f.JSONOutput || f.MaxTokens == nil || *f.MaxTokens != 9 || f.HasImages {
		t.Fatalf("%+v", f)
	}
	f = ChatFacts(chat(t, `{"model":"m","messages":"not an array","tools":[]}`), "")
	if f.PromptChars != 0 || f.HasTools {
		t.Fatalf("garbage must give empty facts: %+v", f)
	}
}

func TestCompletionFacts(t *testing.T) {
	var req openai.CompletionRequest
	if err := json.Unmarshal([]byte(`{"model":"m","prompt":["ab","cde"],"max_tokens":5}`), &req); err != nil {
		t.Fatal(err)
	}
	f := CompletionFacts(&req, "")
	if f.Route != RouteCompletion || f.PromptChars != 5 || f.LastText != "cde" || !f.PromptTokensEstimate || f.PromptTokens != 2 {
		t.Fatalf("%+v", f)
	}
	if err := json.Unmarshal([]byte(`{"model":"m","prompt":[1,2,3,4,5,6,7]}`), &req); err != nil {
		t.Fatal(err)
	}
	f = CompletionFacts(&req, "")
	if f.PromptTokens != 7 || f.PromptTokensEstimate || f.PromptChars != 7*CharsPerToken {
		t.Fatalf("token ids are an exact count: %+v", f)
	}
}
