package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// StreamOptions of a streaming request.
type StreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

// StopList accepts a string or an array of strings.
type StopList []string

func (s *StopList) UnmarshalJSON(b []byte) error {
	if bytes.Equal(bytes.TrimSpace(b), []byte("null")) {
		*s = nil
		return nil
	}
	var one string
	if err := json.Unmarshal(b, &one); err == nil {
		*s = StopList{one}
		return nil
	}
	var many []string
	if err := json.Unmarshal(b, &many); err != nil {
		return errors.New("stop must be a string or an array of strings")
	}
	*s = many
	return nil
}

// ToolChoice accepts a mode string or a named-function object.
type ToolChoice struct {
	Mode  string
	Named bool
	// Function is the name of the forced function when Named.
	Function string
}

func (t *ToolChoice) UnmarshalJSON(b []byte) error {
	var mode string
	if err := json.Unmarshal(b, &mode); err == nil {
		*t = ToolChoice{Mode: mode}
		return nil
	}
	var obj struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if err := json.Unmarshal(b, &obj); err != nil {
		return errors.New("tool_choice must be a string or an object")
	}
	*t = ToolChoice{Mode: obj.Type, Named: true, Function: obj.Function.Name}
	return nil
}

// ResponseFormat is the requested output format.
type ResponseFormat struct {
	Type       string            `json:"type"`
	JSONSchema *JSONSchemaFormat `json:"json_schema,omitempty"`
}

// JSONSchemaFormat is the json_schema member of a response_format (OpenAI form).
type JSONSchemaFormat struct {
	Name        string          `json:"name,omitempty"`
	Description string          `json:"description,omitempty"`
	Schema      json.RawMessage `json:"schema"`
	Strict      *bool           `json:"strict,omitempty"`
}

// Grammar is a decoding grammar, a gateway extension: syntax gbnf, lark or regex, and its text.
type Grammar struct {
	Syntax string `json:"syntax"`
	Source string `json:"source"`
}

// PromptInput is a completions prompt: string, [string], [int] or [[int]].
type PromptInput []wire.Prompt

func (p *PromptInput) UnmarshalJSON(b []byte) error {
	var text string
	if err := json.Unmarshal(b, &text); err == nil {
		*p = PromptInput{{Text: text}}
		return nil
	}
	var texts []string
	if err := json.Unmarshal(b, &texts); err == nil {
		out := make(PromptInput, len(texts))
		for i, t := range texts {
			out[i] = wire.Prompt{Text: t}
		}
		*p = out
		return nil
	}
	var tokens []int
	if err := json.Unmarshal(b, &tokens); err == nil {
		*p = PromptInput{{Tokens: tokens}}
		return nil
	}
	var lists [][]int
	if err := json.Unmarshal(b, &lists); err == nil {
		out := make(PromptInput, len(lists))
		for i, l := range lists {
			out[i] = wire.Prompt{Tokens: l}
		}
		*p = out
		return nil
	}
	return errors.New("prompt must be a string, an array of strings, an array of token ids or an array of token id arrays")
}

// Sampling extras shared by both endpoints.
type samplingFields struct {
	Temperature       *float64           `json:"temperature"`
	TopP              *float64           `json:"top_p"`
	TopK              *int               `json:"top_k"`
	MinP              *float64           `json:"min_p"`
	RepetitionPenalty *float64           `json:"repetition_penalty"`
	PresencePenalty   *float64           `json:"presence_penalty"`
	FrequencyPenalty  *float64           `json:"frequency_penalty"`
	LogitBias         map[string]float64 `json:"logit_bias"`
	Seed              *int64             `json:"seed"`
}

// ChatRequest is POST /v1/chat/completions.
type ChatRequest struct {
	samplingFields
	Model               string          `json:"model"`
	Messages            json.RawMessage `json:"messages"`
	Stream              bool            `json:"stream"`
	StreamOptions       *StreamOptions  `json:"stream_options"`
	MaxTokens           *int            `json:"max_tokens"`
	MaxCompletionTokens *int            `json:"max_completion_tokens"`
	N                   *int            `json:"n"`
	Stop                StopList        `json:"stop"`
	Logprobs            *bool           `json:"logprobs"`
	TopLogprobs         *int            `json:"top_logprobs"`
	Tools               json.RawMessage `json:"tools"`
	ToolChoice          *ToolChoice     `json:"tool_choice"`
	User                string          `json:"user"`
	ResponseFormat      *ResponseFormat `json:"response_format"`
	Grammar             *Grammar        `json:"grammar"`
	ChatTemplateKwargs  json.RawMessage `json:"chat_template_kwargs"`
	ReasoningEffort     *string         `json:"reasoning_effort"`
	Reasoning           *Reasoning      `json:"reasoning"`
	// ThinkingBudget is the raw top-level thinking_budget; NormalizeThinkingBudget validates it.
	ThinkingBudget       json.RawMessage `json:"thinking_budget"`
	AddGenerationPrompt  *bool           `json:"add_generation_prompt"`
	ContinueFinalMessage bool            `json:"continue_final_message"`
	Priority             int             `json:"priority"`
}

// CompletionRequest is POST /v1/completions.
type CompletionRequest struct {
	samplingFields
	Model         string         `json:"model"`
	Prompt        PromptInput    `json:"prompt"`
	Stream        bool           `json:"stream"`
	StreamOptions *StreamOptions `json:"stream_options"`
	MaxTokens     *int           `json:"max_tokens"`
	N             *int           `json:"n"`
	Stop          StopList       `json:"stop"`
	Logprobs      *int           `json:"logprobs"`
	User          string         `json:"user"`
	Echo          bool           `json:"echo"`
	BestOf        *int           `json:"best_of"`
	Suffix        *string        `json:"suffix"`
	// ResponseFormat and Grammar constrain the output like they do for chat.
	ResponseFormat *ResponseFormat `json:"response_format"`
	Grammar        *Grammar        `json:"grammar"`
	Priority       int             `json:"priority"`
}

// TokenizeRequest is POST /tokenize.
type TokenizeRequest struct {
	Model               string          `json:"model"`
	Prompt              *string         `json:"prompt"`
	Messages            json.RawMessage `json:"messages"`
	Tools               json.RawMessage `json:"tools"`
	AddSpecialTokens    *bool           `json:"add_special_tokens"`
	AddGenerationPrompt *bool           `json:"add_generation_prompt"`
	ChatTemplateKwargs  json.RawMessage `json:"chat_template_kwargs"`
	ReasoningEffort     *string         `json:"reasoning_effort"`
	Reasoning           *Reasoning      `json:"reasoning"`
}

// TokenizeResponse is the /tokenize reply.
type TokenizeResponse struct {
	Count       int   `json:"count"`
	MaxModelLen int   `json:"max_model_len"`
	Tokens      []int `json:"tokens"`
}

// DetokenizeRequest is POST /detokenize.
type DetokenizeRequest struct {
	Model  string `json:"model"`
	Tokens []int  `json:"tokens"`
}

// DetokenizeResponse is the /detokenize reply.
type DetokenizeResponse struct {
	Prompt string `json:"prompt"`
}

// Usage is the OpenAI usage object.
type Usage struct {
	PromptTokens        int                  `json:"prompt_tokens"`
	CompletionTokens    int                  `json:"completion_tokens"`
	TotalTokens         int                  `json:"total_tokens"`
	PromptTokensDetails *PromptTokensDetails `json:"prompt_tokens_details,omitempty"`
	// CompletionTokensDetails is set for generation requests.
	CompletionTokensDetails *CompletionTokensDetails `json:"completion_tokens_details,omitempty"`
}

// CompletionTokensDetails splits the completion tokens. ReasoningTokens is the OpenAI field: the tokens produced
// inside the reasoning block. The other fields are silica's and say what bounded the reasoning: ThinkingBudget is
// the budget in force (absent: none), ThinkingBudgetAuto is true when the engine derived it from the request's
// length, and ThinkingTruncated is true when the budget ended the reasoning for the model.
type CompletionTokensDetails struct {
	ReasoningTokens    int  `json:"reasoning_tokens"`
	ThinkingBudget     *int `json:"thinking_budget,omitempty"`
	ThinkingBudgetAuto bool `json:"thinking_budget_auto,omitempty"`
	ThinkingTruncated  bool `json:"thinking_truncated,omitempty"`
}

type PromptTokensDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

// NewUsage builds a usage object with cached token details.
func NewUsage(prompt, completion, cached int) Usage {
	return Usage{
		PromptTokens: prompt, CompletionTokens: completion, TotalTokens: prompt + completion,
		PromptTokensDetails: &PromptTokensDetails{CachedTokens: cached},
	}
}

type ToolFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type ToolCall struct {
	Index    *int         `json:"index,omitempty"`
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

type TopLogprob struct {
	Token   string  `json:"token"`
	Logprob float64 `json:"logprob"`
	Bytes   []int   `json:"bytes"`
}

type TokenLogprob struct {
	Token       string       `json:"token"`
	Logprob     float64      `json:"logprob"`
	Bytes       []int        `json:"bytes"`
	TopLogprobs []TopLogprob `json:"top_logprobs"`
}

type ChatLogprobs struct {
	Content []TokenLogprob `json:"content"`
}

type ChatMessage struct {
	Role             string     `json:"role"`
	Content          *string    `json:"content"`
	ReasoningContent *string    `json:"reasoning_content,omitempty"`
	Reasoning        *string    `json:"reasoning,omitempty"`
	ToolCalls        []ToolCall `json:"tool_calls,omitempty"`
}

type ChatChoice struct {
	Index        int           `json:"index"`
	Message      ChatMessage   `json:"message"`
	Logprobs     *ChatLogprobs `json:"logprobs"`
	FinishReason string        `json:"finish_reason"`
}

type ChatResponse struct {
	ID      string       `json:"id"`
	Object  string       `json:"object"`
	Created int64        `json:"created"`
	Model   string       `json:"model"`
	Choices []ChatChoice `json:"choices"`
	Usage   Usage        `json:"usage"`
}

type ChatDelta struct {
	Role             string     `json:"role,omitempty"`
	Content          *string    `json:"content,omitempty"`
	ReasoningContent *string    `json:"reasoning_content,omitempty"`
	Reasoning        *string    `json:"reasoning,omitempty"`
	ToolCalls        []ToolCall `json:"tool_calls,omitempty"`
}

type ChatChunkChoice struct {
	Index        int           `json:"index"`
	Delta        ChatDelta     `json:"delta"`
	Logprobs     *ChatLogprobs `json:"logprobs"`
	FinishReason *string       `json:"finish_reason"`
}

type ChatChunk struct {
	ID      string            `json:"id"`
	Object  string            `json:"object"`
	Created int64             `json:"created"`
	Model   string            `json:"model"`
	Choices []ChatChunkChoice `json:"choices"`
	Usage   *Usage            `json:"usage,omitempty"`
}

type CompletionLogprobs struct {
	Tokens        []string             `json:"tokens"`
	TokenLogprobs []float64            `json:"token_logprobs"`
	TopLogprobs   []map[string]float64 `json:"top_logprobs"`
	TextOffset    []int                `json:"text_offset"`
}

type CompletionChoice struct {
	Index        int                 `json:"index"`
	Text         string              `json:"text"`
	Logprobs     *CompletionLogprobs `json:"logprobs"`
	FinishReason *string             `json:"finish_reason"`
}

type CompletionResponse struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []CompletionChoice `json:"choices"`
	Usage   *Usage             `json:"usage,omitempty"`
}

// SilicaInfo is the extra per-model field of /v1/models.
type SilicaInfo struct {
	State  string `json:"state"`
	Loaded bool   `json:"loaded"`
	// Kind is chat, vision, embedding, rerank, asr, tts, image or separation; unknown until the model is configured with a
	// kind or loaded once. Capabilities are the engine's last report (nil until the model was loaded).
	Kind         string             `json:"kind"`
	Capabilities *wire.Capabilities `json:"capabilities"`
}

// KindUnknown is the kind of a model that was never loaded and has no configured kind.
const KindUnknown = "unknown"

type ModelCard struct {
	ID          string     `json:"id"`
	Object      string     `json:"object"`
	Created     int64      `json:"created"`
	OwnedBy     string     `json:"owned_by"`
	Root        string     `json:"root"`
	MaxModelLen int        `json:"max_model_len,omitempty"`
	Silica      SilicaInfo `json:"silica"`
}

type ModelList struct {
	Object string      `json:"object"`
	Data   []ModelCard `json:"data"`
}

// Version is the /version reply.
type Version struct {
	Version string `json:"version"`
}

// Object names.
const (
	ObjectChatCompletion = "chat.completion"
	ObjectChatChunk      = "chat.completion.chunk"
	ObjectCompletion     = "text_completion"
	ObjectModel          = "model"
	ObjectList           = "list"
	OwnedBy              = "silica"
	RoleAssistant        = "assistant"
	ToolTypeFunction     = "function"
)

// ErrInvalidJSON wraps decoding failures.
var ErrInvalidJSON = errors.New("invalid JSON body")

// Decode reads a JSON request body into T; unknown fields are ignored.
func Decode[T any](body []byte) (T, *Error) {
	var v T
	if err := json.Unmarshal(body, &v); err != nil {
		return v, BadRequest("", "%s: %v", ErrInvalidJSON.Error(), friendly(err))
	}
	return v, nil
}

func friendly(err error) string {
	var ute *json.UnmarshalTypeError
	if errors.As(err, &ute) {
		return fmt.Sprintf("field %q expects %s", ute.Field, ute.Type)
	}
	return err.Error()
}
