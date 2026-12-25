package openai

import (
	"encoding/json"
	"fmt"
	"strconv"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Limits and defaults of the request fields.
const (
	MaxN               = 16
	MaxStop            = 8
	MaxTopLogprobs     = 20
	MinLogitBias       = -100.0
	MaxLogitBias       = 100.0
	MaxPenalty         = 2.0
	MaxTemperature     = 2.0
	ToolChoiceAuto     = "auto"
	ToolChoiceNone     = "none"
	ToolChoiceRequired = "required"
	FormatText         = "text"
	contentTypeText    = "text"
	// ContentTypeImageURL is the OpenAI image content part.
	ContentTypeImageURL = "image_url"
	roleUser            = "user"
)

var validRoles = map[string]bool{"system": true, "developer": true, "user": true, "assistant": true, "tool": true, "function": true}

// Params is the validated, normalized form of the shared request fields.
type Params struct {
	N            int
	MaxTokens    *int
	Sampling     *wire.Sampling
	Stop         []string
	Logprobs     bool
	TopLogprobs  int
	Stream       bool
	IncludeUsage bool
	// Structured is the output constraint of the request; the zero value constrains nothing.
	Structured Structured
	// ReasoningEffort is the normalized reasoning_effort, empty when the request did not set one.
	ReasoningEffort string
	// ThinkingBudget is the thinking_budget in tokens, nil when the request did not set one (0 is a value).
	ThinkingBudget *wire.ThinkingBudget
}

// Normalize validates a chat request.
func (r *ChatRequest) Normalize() (Params, *Error) {
	var p Params
	if err := r.validateMessages(); err != nil {
		return p, err
	}
	if err := r.validateTools(); err != nil {
		return p, err
	}
	st, err := r.structured()
	if err != nil {
		return p, err
	}
	maxTokens := r.MaxCompletionTokens
	if maxTokens == nil {
		maxTokens = r.MaxTokens
	}
	p, err = baseParams(&r.samplingFields, commonFields{N: r.N, MaxTokens: maxTokens, Stop: r.Stop, Stream: r.Stream, Options: r.StreamOptions})
	if err != nil {
		return p, err
	}
	p.Structured = st
	if p.ReasoningEffort, err = NormalizeReasoningEffort(r.ReasoningEffort, r.Reasoning); err != nil {
		return p, err
	}
	if p.ThinkingBudget, err = NormalizeThinkingBudget(r.ThinkingBudget, r.Reasoning); err != nil {
		return p, err
	}
	if r.Logprobs != nil && *r.Logprobs {
		p.Logprobs = true
	}
	if r.TopLogprobs != nil {
		if *r.TopLogprobs < 0 || *r.TopLogprobs > MaxTopLogprobs {
			return p, BadRequest("top_logprobs", "top_logprobs must be between 0 and %d", MaxTopLogprobs)
		}
		if !p.Logprobs && *r.TopLogprobs > 0 {
			return p, BadRequest("top_logprobs", "top_logprobs requires logprobs to be true")
		}
		p.TopLogprobs = *r.TopLogprobs
	}
	return p, nil
}

// EffectiveTools returns the tools to forward (none when tool_choice is "none").
func (r *ChatRequest) EffectiveTools() json.RawMessage {
	if r.ToolChoice != nil && r.ToolChoice.Mode == ToolChoiceNone {
		return nil
	}
	return r.Tools
}

type message struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type contentPart struct {
	Type     string          `json:"type"`
	ImageURL json.RawMessage `json:"image_url"`
}

// ImageURL extracts the url of an image_url part: {"image_url": {"url": "..."}} or {"image_url": "..."}.
func ImageURL(raw json.RawMessage) (string, bool) {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s, s != ""
	}
	var obj struct {
		URL string `json:"url"`
	}
	if json.Unmarshal(raw, &obj) != nil {
		return "", false
	}
	return obj.URL, obj.URL != ""
}

func (r *ChatRequest) validateMessages() *Error { return validateMessages(r.Messages, true) }

// ValidateMessages checks that raw is a non-empty array of text-only chat messages.
func ValidateMessages(raw json.RawMessage) *Error { return validateMessages(raw, false) }

// validateMessages checks the message array; image_url parts are accepted in user messages when allowImages is set.
func validateMessages(raw json.RawMessage, allowImages bool) *Error {
	var msgs []message
	if len(raw) == 0 || json.Unmarshal(raw, &msgs) != nil {
		return BadRequest("messages", "messages must be a non-empty array of message objects")
	}
	if len(msgs) == 0 {
		return BadRequest("messages", "messages must be a non-empty array of message objects")
	}
	for i, m := range msgs {
		param := fmt.Sprintf("messages[%d]", i)
		if !validRoles[m.Role] {
			return BadRequest(param+".role", "invalid role %q", m.Role)
		}
		if err := validateContent(param+".content", m.Content, m.Role == roleUser && allowImages); err != nil {
			return err
		}
	}
	return nil
}

func validateContent(param string, raw json.RawMessage, images bool) *Error {
	if len(raw) == 0 || raw[0] != '[' {
		return nil
	}
	var parts []contentPart
	if err := json.Unmarshal(raw, &parts); err != nil {
		return BadRequest(param, "content must be a string or an array of content parts")
	}
	for i, part := range parts {
		pp := fmt.Sprintf("%s[%d]", param, i)
		switch {
		case part.Type == contentTypeText:
		case part.Type == ContentTypeImageURL && images:
			if _, ok := ImageURL(part.ImageURL); !ok {
				return BadRequest(pp+".image_url", "image_url must be a url string or an object with a url")
			}
		case part.Type == ContentTypeImageURL:
			return Unsupported(pp+".type", "image parts are accepted in user messages of chat completions only")
		default:
			return Unsupported(pp+".type", "content part type %q is not supported; only text and image_url parts are accepted", part.Type)
		}
	}
	return nil
}

func (r *ChatRequest) validateTools() *Error {
	if len(r.Tools) > 0 {
		var tools []json.RawMessage
		if json.Unmarshal(r.Tools, &tools) != nil {
			if string(r.Tools) == "null" {
				r.Tools = nil
			} else {
				return BadRequest("tools", "tools must be an array")
			}
		}
	}
	return nil
}

// Normalize validates a completions request. Echo and the prompts are read from the request.
func (r *CompletionRequest) Normalize() (Params, *Error) {
	var p Params
	if len(r.Prompt) == 0 {
		return p, BadRequest("prompt", "prompt is required")
	}
	for i, pr := range r.Prompt {
		if pr.IsTokens() && len(pr.Tokens) == 0 || !pr.IsTokens() && pr.Text == "" {
			return p, BadRequest(fmt.Sprintf("prompt[%d]", i), "prompt must not be empty")
		}
	}
	if r.BestOf != nil && *r.BestOf > 1 {
		return p, Unsupported("best_of", "best_of is not supported")
	}
	st, err := buildStructured(r.ResponseFormat, r.Grammar, nil, nil)
	if err != nil {
		return p, err
	}
	p, err = baseParams(&r.samplingFields, commonFields{N: r.N, MaxTokens: r.MaxTokens, Stop: r.Stop, Stream: r.Stream, Options: r.StreamOptions})
	if err != nil {
		return p, err
	}
	p.Structured = st
	if r.Logprobs != nil {
		if *r.Logprobs < 0 || *r.Logprobs > MaxTopLogprobs {
			return p, BadRequest("logprobs", "logprobs must be between 0 and %d", MaxTopLogprobs)
		}
		p.Logprobs, p.TopLogprobs = true, *r.Logprobs
	}
	return p, nil
}

type commonFields struct {
	N         *int
	MaxTokens *int
	Stop      StopList
	Stream    bool
	Options   *StreamOptions
}

func baseParams(s *samplingFields, c commonFields) (Params, *Error) {
	p := Params{N: 1, MaxTokens: c.MaxTokens, Stop: c.Stop, Stream: c.Stream}
	if c.N != nil {
		if *c.N < 1 || *c.N > MaxN {
			return p, BadRequest("n", "n must be between 1 and %d", MaxN)
		}
		p.N = *c.N
	}
	if c.MaxTokens != nil && *c.MaxTokens < 1 {
		return p, BadRequest("max_tokens", "max_tokens must be at least 1")
	}
	if c.Options != nil {
		if !c.Stream {
			return p, BadRequest("stream_options", "stream_options can only be used when stream is true")
		}
		p.IncludeUsage = c.Options.IncludeUsage
	}
	if len(c.Stop) > MaxStop {
		return p, BadRequest("stop", "stop accepts at most %d sequences", MaxStop)
	}
	for _, st := range c.Stop {
		if st == "" {
			return p, BadRequest("stop", "stop sequences must not be empty")
		}
	}
	if err := checkSampling(s); err != nil {
		return p, err
	}
	p.Sampling = samplingOf(s)
	return p, nil
}

func checkSampling(s *samplingFields) *Error {
	checks := []struct {
		param string
		ok    bool
		rule  string
	}{
		{"temperature", s.Temperature == nil || (*s.Temperature >= 0 && *s.Temperature <= MaxTemperature), "must be between 0 and 2"},
		{"top_p", s.TopP == nil || (*s.TopP > 0 && *s.TopP <= 1), "must be in (0, 1]"},
		{"top_k", s.TopK == nil || *s.TopK >= -1, "must be -1 or greater"},
		{"min_p", s.MinP == nil || (*s.MinP >= 0 && *s.MinP <= 1), "must be between 0 and 1"},
		{"repetition_penalty", s.RepetitionPenalty == nil || *s.RepetitionPenalty > 0, "must be greater than 0"},
		{"presence_penalty", s.PresencePenalty == nil || (*s.PresencePenalty >= -MaxPenalty && *s.PresencePenalty <= MaxPenalty), "must be between -2 and 2"},
		{"frequency_penalty", s.FrequencyPenalty == nil || (*s.FrequencyPenalty >= -MaxPenalty && *s.FrequencyPenalty <= MaxPenalty), "must be between -2 and 2"},
	}
	for _, c := range checks {
		if !c.ok {
			return BadRequest(c.param, "%s %s", c.param, c.rule)
		}
	}
	for k, v := range s.LogitBias {
		if _, err := strconv.Atoi(k); err != nil {
			return BadRequest("logit_bias", "logit_bias key %q is not a token id", k)
		}
		if v < MinLogitBias || v > MaxLogitBias {
			return BadRequest("logit_bias", "logit_bias values must be between -100 and 100")
		}
	}
	return nil
}

func samplingOf(s *samplingFields) *wire.Sampling {
	return &wire.Sampling{
		Temperature: s.Temperature, TopP: s.TopP, TopK: s.TopK, MinP: s.MinP, RepetitionPenalty: s.RepetitionPenalty,
		PresencePenalty: s.PresencePenalty, FrequencyPenalty: s.FrequencyPenalty, LogitBias: s.LogitBias, Seed: s.Seed,
	}
}

// SamplingFor returns the sampling of sequence i; a set seed is offset by i as the protocol requires.
func SamplingFor(base *wire.Sampling, i int) *wire.Sampling {
	if base == nil || base.Seed == nil || i == 0 {
		return base
	}
	cp := *base
	seed := *base.Seed + int64(i)
	cp.Seed = &seed
	return &cp
}
