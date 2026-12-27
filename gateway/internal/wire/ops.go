package wire

import (
	"encoding/json"
	"fmt"
)

// Gateway -> engine operations.
const (
	OpGenerate      = "generate"
	OpCancel        = "cancel"
	OpTokenize      = "tokenize"
	OpDetokenize    = "detokenize"
	OpShutdown      = "shutdown"
	OpLoad          = "load"
	OpEmbed         = "embed"
	OpRerank        = "rerank"
	OpTranscribe    = "transcribe"
	OpSpeak         = "speak"
	OpGenerateImage = "generate_image"
	OpSeparate      = "separate"
	KindChat        = "chat"
	KindCompletion  = "completion"
)

// Prompt is a completion prompt: either text or a list of token ids.
type Prompt struct {
	Text   string
	Tokens []int
}

// IsTokens reports whether the prompt is a token id list.
func (p Prompt) IsTokens() bool { return p.Tokens != nil }

func (p Prompt) MarshalJSON() ([]byte, error) {
	if p.Tokens != nil {
		return json.Marshal(p.Tokens)
	}
	return json.Marshal(p.Text)
}

func (p *Prompt) UnmarshalJSON(b []byte) error {
	var tokens []int
	if err := json.Unmarshal(b, &tokens); err == nil {
		p.Text, p.Tokens = "", tokens
		return nil
	}
	var text string
	if err := json.Unmarshal(b, &text); err != nil {
		return fmt.Errorf("wire: prompt must be a string or token ids: %w", err)
	}
	p.Text, p.Tokens = text, nil
	return nil
}

// Sampling carries optional sampling parameters; nil means "engine default".
type Sampling struct {
	Temperature       *float64           `json:"temperature,omitempty"`
	TopP              *float64           `json:"top_p,omitempty"`
	TopK              *int               `json:"top_k,omitempty"`
	MinP              *float64           `json:"min_p,omitempty"`
	RepetitionPenalty *float64           `json:"repetition_penalty,omitempty"`
	PresencePenalty   *float64           `json:"presence_penalty,omitempty"`
	FrequencyPenalty  *float64           `json:"frequency_penalty,omitempty"`
	LogitBias         map[string]float64 `json:"logit_bias,omitempty"`
	Seed              *int64             `json:"seed,omitempty"`
}

// Generate starts one sequence.
type Generate struct {
	Op                 string          `json:"op"`
	ID                 string          `json:"id"`
	Kind               string          `json:"kind"`
	Messages           json.RawMessage `json:"messages,omitempty"`
	Tools              json.RawMessage `json:"tools,omitempty"`
	Prompt             *Prompt         `json:"prompt,omitempty"`
	MaxTokens          *int            `json:"max_tokens,omitempty"`
	Sampling           *Sampling       `json:"sampling,omitempty"`
	Stop               []string        `json:"stop,omitempty"`
	Logprobs           bool            `json:"logprobs"`
	TopLogprobs        int             `json:"top_logprobs"`
	ChatTemplateKwargs json.RawMessage `json:"chat_template_kwargs,omitempty"`
	// ReasoningEffort is the normalized reasoning_effort (none, minimal, low, medium, high, xhigh); the engine
	// translates it per chat template, and explicit chat_template_kwargs win over it.
	ReasoningEffort string `json:"reasoning_effort,omitempty"`
	// ThinkingBudget caps the reasoning tokens; when reached the engine closes the thinking block. nil is
	// omitted (the engine's own setting applies), 0 is sent, auto and off are sent as words.
	ThinkingBudget       *ThinkingBudget `json:"thinking_budget,omitempty"`
	AddGenerationPrompt  *bool           `json:"add_generation_prompt,omitempty"`
	ContinueFinalMessage bool            `json:"continue_final_message,omitempty"`
	Echo                 bool            `json:"echo,omitempty"`
	Priority             int             `json:"priority"`
	// ResponseFormat, Grammar and ToolChoice constrain decoding; the gateway sends them only for features
	// the engine announced in capabilities.structured_output.
	ResponseFormat json.RawMessage `json:"response_format,omitempty"`
	Grammar        *Grammar        `json:"grammar,omitempty"`
	ToolChoice     json.RawMessage `json:"tool_choice,omitempty"`
}

// Grammar is a decoding grammar: syntax gbnf, lark or regex, and its text.
type Grammar struct {
	Syntax string `json:"syntax"`
	Source string `json:"source"`
}

// Cancel aborts a sequence; idempotent.
type Cancel struct {
	Op string `json:"op"`
	ID string `json:"id"`
}

// Tokenize converts text or chat messages to token ids.
type Tokenize struct {
	Op                  string          `json:"op"`
	ID                  string          `json:"id"`
	Text                *string         `json:"text,omitempty"`
	AddSpecialTokens    *bool           `json:"add_special_tokens,omitempty"`
	Messages            json.RawMessage `json:"messages,omitempty"`
	Tools               json.RawMessage `json:"tools,omitempty"`
	AddGenerationPrompt *bool           `json:"add_generation_prompt,omitempty"`
	ChatTemplateKwargs  json.RawMessage `json:"chat_template_kwargs,omitempty"`
	ReasoningEffort     string          `json:"reasoning_effort,omitempty"`
}

// Detokenize converts token ids to text.
type Detokenize struct {
	Op     string `json:"op"`
	ID     string `json:"id"`
	Tokens []int  `json:"tokens"`
}

// Shutdown asks the engine to stop cleanly.
type Shutdown struct {
	Op string `json:"op"`
}

// Embed asks an embedding engine for vectors. Exactly one of Input (texts) and Items (multimodal inputs) is set.
type Embed struct {
	Op          string      `json:"op"`
	ID          string      `json:"id"`
	Input       []string    `json:"input,omitempty"`
	Items       []EmbedItem `json:"items,omitempty"`
	Dimensions  int         `json:"dimensions,omitempty"`
	Instruction string      `json:"instruction,omitempty"`
	Truncate    bool        `json:"truncate"`
}

// Part types of an embedding item.
const (
	EmbedPartText  = "text"
	EmbedPartImage = "image"
	EmbedPartAudio = "audio"
	EmbedPartVideo = "video"
)

// EmbedItem is one multimodal embedding input: ordered parts and an optional system text.
type EmbedItem struct {
	Parts  []EmbedPart `json:"parts"`
	System string      `json:"system,omitempty"`
}

// EmbedPart is a text, or an image, audio or video file inside the media directory.
type EmbedPart struct {
	Type string `json:"type"`
	Text string `json:"text,omitempty"`
	Path string `json:"path,omitempty"`
}

// Rerank asks a reranker to score documents against a query.
type Rerank struct {
	Op          string   `json:"op"`
	ID          string   `json:"id"`
	Query       string   `json:"query"`
	Documents   []string `json:"documents"`
	Instruction string   `json:"instruction,omitempty"`
	Truncate    bool     `json:"truncate"`
}

// Transcribe asks an ASR engine to transcribe a file inside the media directory.
type Transcribe struct {
	Op         string `json:"op"`
	ID         string `json:"id"`
	Path       string `json:"path"`
	Language   string `json:"language,omitempty"`
	Task       string `json:"task,omitempty"`
	Prompt     string `json:"prompt,omitempty"`
	Timestamps bool   `json:"timestamps"`
	// WordTimestamps implies Timestamps.
	WordTimestamps bool `json:"word_timestamps"`
}

// Transcription tasks.
const (
	TaskTranscribe = "transcribe"
	TaskTranslate  = "translate"
)

// Separate asks a separation engine to split a file inside the media directory into one stream per speaker.
type Separate struct {
	Op   string `json:"op"`
	ID   string `json:"id"`
	Path string `json:"path"`
	// Speakers is the number of speakers the caller expects; 0 leaves it to the model.
	Speakers int `json:"speakers,omitempty"`
}

// Speak asks a TTS engine to synthesise speech.
type Speak struct {
	Op       string   `json:"op"`
	ID       string   `json:"id"`
	Text     string   `json:"text"`
	Voice    string   `json:"voice,omitempty"`
	Speed    *float64 `json:"speed,omitempty"`
	Language string   `json:"language,omitempty"`
	Stream   bool     `json:"stream"`
	Format   string   `json:"format"`
	// Instruct is a style description; ReferenceAudio is a voice-cloning sample inside the media
	// directory and ReferenceText its transcript. A request carries a voice or a reference, not both.
	Instruct       string `json:"instruct,omitempty"`
	ReferenceAudio string `json:"reference_audio,omitempty"`
	ReferenceText  string `json:"reference_text,omitempty"`
}

// GenerateImage asks an image engine for pictures; each is written as a PNG into the media directory.
type GenerateImage struct {
	Op             string   `json:"op"`
	ID             string   `json:"id"`
	Prompt         string   `json:"prompt"`
	NegativePrompt string   `json:"negative_prompt,omitempty"`
	Width          int      `json:"width,omitempty"`
	Height         int      `json:"height,omitempty"`
	Steps          int      `json:"steps,omitempty"`
	Guidance       *float64 `json:"guidance,omitempty"`
	Seed           *int64   `json:"seed,omitempty"`
	N              int      `json:"n,omitempty"`
	Format         string   `json:"format"`
}

// FormatPNG is the image format of the engine.
const FormatPNG = "png"

// Speech output formats of the engine.
const (
	FormatWAV   = "wav"
	FormatPCM16 = "pcm16"
)
