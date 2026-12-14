package routing

import (
	"encoding/json"
	"unicode/utf8"

	"github.com/vbcherepanov/silica/gateway/internal/openai"
)

// Facts describe one request for the rules; they never contain the prompt itself except LastText.
type Facts struct {
	Route                string `json:"route"`
	RequestedModel       string `json:"requested_model"`
	Client               string `json:"client"`
	PromptChars          int    `json:"prompt_chars"`
	PromptTokens         int    `json:"prompt_tokens"`
	PromptTokensEstimate bool   `json:"prompt_tokens_estimated"`
	MaxTokens            *int   `json:"max_tokens"`
	HasTools             bool   `json:"has_tools"`
	HasImages            bool   `json:"has_images"`
	JSONOutput           bool   `json:"json_output"`
	Stream               bool   `json:"stream"`
	// LastText is the text text_matches looks at: the last user message or the last prompt.
	LastText string `json:"-"`
}

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type contentPart struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

// messageText returns the text of a message content and whether it has non-text parts.
func messageText(raw json.RawMessage) (text string, image bool) {
	if len(raw) == 0 {
		return "", false
	}
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s, false
	}
	var parts []contentPart
	if json.Unmarshal(raw, &parts) != nil {
		return "", false
	}
	for _, p := range parts {
		switch p.Type {
		case "text", "":
			text += p.Text
		case "image_url", "image", "input_image":
			image = true
		}
	}
	return text, image
}

// ChatFacts reads the facts of a chat request. The request does not have to be valid.
func ChatFacts(req *openai.ChatRequest, client string) Facts {
	f := Facts{Route: RouteChat, RequestedModel: req.Model, Client: client, Stream: req.Stream}
	var msgs []chatMessage
	if len(req.Messages) > 0 {
		if err := json.Unmarshal(req.Messages, &msgs); err != nil {
			msgs = nil
		}
	}
	for _, m := range msgs {
		text, image := messageText(m.Content)
		f.PromptChars += utf8.RuneCountInString(text)
		f.HasImages = f.HasImages || image
		if m.Role == "user" {
			f.LastText = text
		}
	}
	f.PromptTokens, f.PromptTokensEstimate = estimateTokens(f.PromptChars), true
	f.MaxTokens = req.MaxCompletionTokens
	if f.MaxTokens == nil {
		f.MaxTokens = req.MaxTokens
	}
	var tools []json.RawMessage
	if len(req.Tools) > 0 && json.Unmarshal(req.Tools, &tools) == nil {
		f.HasTools = len(tools) > 0 && (req.ToolChoice == nil || req.ToolChoice.Mode != openai.ToolChoiceNone)
	}
	f.JSONOutput = req.ResponseFormat != nil && req.ResponseFormat.Type != "" && req.ResponseFormat.Type != openai.FormatText
	return f
}

// CompletionFacts reads the facts of a completions request.
func CompletionFacts(req *openai.CompletionRequest, client string) Facts {
	f := Facts{Route: RouteCompletion, RequestedModel: req.Model, Client: client, Stream: req.Stream, MaxTokens: req.MaxTokens}
	var tokens int
	allTokens := len(req.Prompt) > 0
	for _, p := range req.Prompt {
		if p.IsTokens() {
			tokens += len(p.Tokens)
			f.PromptChars += len(p.Tokens) * CharsPerToken
			continue
		}
		allTokens = false
		f.PromptChars += utf8.RuneCountInString(p.Text)
		f.LastText = p.Text
	}
	if allTokens {
		f.PromptTokens = tokens
	} else {
		f.PromptTokens, f.PromptTokensEstimate = estimateTokens(f.PromptChars), true
	}
	return f
}

func estimateTokens(chars int) int {
	return (chars + CharsPerToken - 1) / CharsPerToken
}
