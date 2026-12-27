package openai

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Wire names of the modality routes.
const (
	ObjectEmbedding = "embedding"
	ObjectRerank    = "rerank"

	EncodingFloat  = "float"
	EncodingBase64 = "base64"

	TranscriptJSON    = "json"
	TranscriptText    = "text"
	TranscriptVerbose = "verbose_json"

	SpeechWAV = "wav"
	SpeechPCM = "pcm"

	usageDuration = "duration"
)

// CodeUnsupportedFormat is the code of an output or input format the gateway cannot serve.
const CodeUnsupportedFormat = "unsupported_format"

// EmbeddingRequest is POST /v1/embeddings. Instruction and Truncate are silica extensions. Input is a string
// or an array whose items are strings or {text, image} objects; Messages is the vLLM chat-embedding form, one
// conversation for one vector. Exactly one of them is sent; both are decoded by Normalize.
type EmbeddingRequest struct {
	Model          string          `json:"model"`
	Input          json.RawMessage `json:"input"`
	Messages       json.RawMessage `json:"messages"`
	EncodingFormat string          `json:"encoding_format"`
	Dimensions     *int            `json:"dimensions"`
	User           string          `json:"user"`
	Instruction    string          `json:"instruction"`
	Truncate       *bool           `json:"truncate"`
}

// Media kinds of an embedding part besides text and image.
const (
	MediaAudio = "audio"
	MediaVideo = "video"
)

// EmbedPart is one piece of an embedding input: a text, or an image, audio or video named by its URL (a data:
// URL or http(s); not loaded yet). Media is MediaAudio or MediaVideo for those two and empty otherwise.
type EmbedPart struct {
	Image bool
	Media string
	Text  string
	URL   string
}

// IsMedia reports whether the part is an image, audio or video.
func (p EmbedPart) IsMedia() bool { return p.Image || p.Media != "" }

// EmbedInput is one thing to embed, which gives one vector. A plain string is one text part.
type EmbedInput struct {
	System string
	Parts  []EmbedPart
}

// Images counts the image parts.
func (in EmbedInput) Images() int {
	n := 0
	for _, p := range in.Parts {
		if p.Image {
			n++
		}
	}
	return n
}

// Count is the number of parts of the media kind: "image", MediaAudio or MediaVideo.
func (in EmbedInput) Count(kind string) int {
	n := 0
	for _, p := range in.Parts {
		if (kind == wire.EmbedPartImage && p.Image) || (kind != wire.EmbedPartImage && p.Media == kind) {
			n++
		}
	}
	return n
}

// EmbeddingParams is the validated form of the request.
type EmbeddingParams struct {
	Base64     bool
	Dimensions int
	Truncate   bool
	// Inputs is what to embed, one entry per vector, in order.
	Inputs []EmbedInput
}

// HasImages reports whether any input carries an image.
func (p EmbeddingParams) HasImages() bool {
	for _, in := range p.Inputs {
		if in.Images() > 0 {
			return true
		}
	}
	return false
}

// HasMedia reports whether any input carries audio or video.
func (p EmbeddingParams) HasMedia(kind string) bool {
	for _, in := range p.Inputs {
		if in.Count(kind) > 0 {
			return true
		}
	}
	return false
}

// Texts returns the inputs as plain strings when every one is a single text part (the form every embedding
// model takes), and false otherwise.
func (p EmbeddingParams) Texts() ([]string, bool) {
	out := make([]string, len(p.Inputs))
	for i, in := range p.Inputs {
		if in.System != "" || len(in.Parts) != 1 || in.Parts[0].IsMedia() {
			return nil, false
		}
		out[i] = in.Parts[0].Text
	}
	return out, true
}

const (
	partTypeText     = "text"
	partTypeImageURL = ContentTypeImageURL
	roleSystem       = "system"
	emptyInputText   = "input must be a non-empty string or array of strings or {text, image} objects (token arrays are not supported), or messages"
)

// Content part types of the chat-embedding form that carry audio and video, besides text and image_url.
const (
	partTypeInputAudio = "input_audio"
	partTypeAudioURL   = "audio_url"
	partTypeVideoURL   = "video_url"
	partTypeFile       = "file"
)

// unsupportedFeature is a 400 with the engine-style code for a modality the model family cannot take.
func unsupportedFeature(param, format string, args ...any) *Error {
	e := BadRequest(param, format, args...)
	e.Code = strPtr(wire.CodeUnsupportedFeature)
	return e
}

func isJSONNull(raw json.RawMessage) bool {
	t := bytes.TrimSpace(raw)
	return len(t) == 0 || bytes.Equal(t, []byte("null"))
}

// Normalize validates the request.
func (r *EmbeddingRequest) Normalize() (EmbeddingParams, *Error) {
	var p EmbeddingParams
	hasInput, hasMessages := !isJSONNull(r.Input), !isJSONNull(r.Messages)
	var oerr *Error
	switch {
	case hasInput && hasMessages:
		return p, BadRequest("messages", "send input or messages, not both")
	case hasMessages:
		var in EmbedInput
		if in, oerr = parseEmbedMessages(r.Messages); oerr == nil {
			p.Inputs = []EmbedInput{in}
		}
	case hasInput:
		p.Inputs, oerr = parseEmbedInput(r.Input)
	default:
		oerr = BadRequest("input", "%s", emptyInputText)
	}
	if oerr == nil {
		oerr = checkMediaMix(p.Inputs)
	}
	if oerr != nil {
		return p, oerr
	}
	switch r.EncodingFormat {
	case "", EncodingFloat:
	case EncodingBase64:
		p.Base64 = true
	default:
		return p, BadRequest("encoding_format", "encoding_format must be %q or %q", EncodingFloat, EncodingBase64)
	}
	if r.Dimensions != nil {
		if *r.Dimensions < 1 {
			return p, BadRequest("dimensions", "dimensions must be at least 1")
		}
		p.Dimensions = *r.Dimensions
	}
	p.Truncate = r.Truncate != nil && *r.Truncate
	return p, nil
}

// checkMediaMix refuses an input that mixes media: images, or one video, or one audio.
func checkMediaMix(inputs []EmbedInput) *Error {
	for i, in := range inputs {
		images, audio, video := in.Count(wire.EmbedPartImage), in.Count(MediaAudio), in.Count(MediaVideo)
		kinds := 0
		for _, n := range []int{images, audio, video} {
			if n > 0 {
				kinds++
			}
		}
		if kinds > 1 || audio > 1 || video > 1 {
			return unsupportedFeature(fmt.Sprintf("input[%d]", i), "an input holds images, or one video, or one audio, not a mix")
		}
	}
	return nil
}

// parseEmbedInput reads `input`: a string, or an array of strings and {text, image, audio, video} objects.
func parseEmbedInput(raw json.RawMessage) ([]EmbedInput, *Error) {
	var text string
	if json.Unmarshal(raw, &text) == nil {
		if text == "" {
			return nil, BadRequest("input", "input items must not be empty")
		}
		return []EmbedInput{{Parts: []EmbedPart{{Text: text}}}}, nil
	}
	var items []json.RawMessage
	if err := json.Unmarshal(raw, &items); err != nil || len(items) == 0 {
		return nil, BadRequest("input", "%s", emptyInputText)
	}
	out := make([]EmbedInput, len(items))
	for i, item := range items {
		param := fmt.Sprintf("input[%d]", i)
		in, oerr := parseEmbedItem(param, item)
		if oerr != nil {
			return nil, oerr
		}
		out[i] = in
	}
	return out, nil
}

func parseEmbedItem(param string, raw json.RawMessage) (EmbedInput, *Error) {
	var text string
	if json.Unmarshal(raw, &text) == nil {
		if text == "" {
			return EmbedInput{}, BadRequest(param, "input items must not be empty")
		}
		return EmbedInput{Parts: []EmbedPart{{Text: text}}}, nil
	}
	var fields map[string]json.RawMessage
	if json.Unmarshal(raw, &fields) != nil || fields == nil {
		return EmbedInput{}, BadRequest(param, "an input item must be a string or an object with text and/or one of image, audio, video (token arrays are not supported)")
	}
	var parts []EmbedPart
	for _, key := range slices.Sorted(maps.Keys(fields)) {
		value := fields[key]
		var s string
		switch {
		case key == partTypeFile:
			return EmbedInput{}, unsupportedFeature(param+"."+key, "file inputs are not supported; use image, audio or video")
		case key != "text" && !isMediaKey(key):
			return EmbedInput{}, BadRequest(param+"."+key, "an input object takes text, image, audio and video, not %q", key)
		case json.Unmarshal(value, &s) != nil || s == "":
			return EmbedInput{}, BadRequest(param+"."+key, "%s must be a non-empty string", key)
		}
	}
	// The medium goes first, as the reference model card lays out an image with its caption.
	for _, key := range []string{"image", MediaAudio, MediaVideo} {
		if v, ok := fields[key]; ok {
			var url string
			_ = json.Unmarshal(v, &url)
			parts = append(parts, mediaPart(key, url))
		}
	}
	if v, ok := fields["text"]; ok {
		var t string
		_ = json.Unmarshal(v, &t)
		parts = append(parts, EmbedPart{Text: t})
	}
	if len(parts) == 0 {
		return EmbedInput{}, BadRequest(param, "an input object needs text, image, audio or video")
	}
	return EmbedInput{Parts: parts}, nil
}

func isMediaKey(key string) bool {
	return key == "image" || key == MediaAudio || key == MediaVideo
}

// mediaPart is the part for an item key of "image", "audio" or "video".
func mediaPart(kind, url string) EmbedPart {
	if kind == "image" {
		return EmbedPart{Image: true, URL: url}
	}
	return EmbedPart{Media: kind, URL: url}
}

type embedMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type embedContentPart struct {
	Type       string          `json:"type"`
	Text       *string         `json:"text"`
	ImageURL   json.RawMessage `json:"image_url"`
	AudioURL   json.RawMessage `json:"audio_url"`
	VideoURL   json.RawMessage `json:"video_url"`
	InputAudio json.RawMessage `json:"input_audio"`
}

// parseEmbedMessages reads the chat-embedding form: one system message first (text only) and user messages,
// joined in order into one input.
func parseEmbedMessages(raw json.RawMessage) (EmbedInput, *Error) {
	var msgs []embedMessage
	if err := json.Unmarshal(raw, &msgs); err != nil || len(msgs) == 0 {
		return EmbedInput{}, BadRequest("messages", "messages must be a non-empty array of message objects")
	}
	var in EmbedInput
	for i, m := range msgs {
		param := fmt.Sprintf("messages[%d]", i)
		parts, oerr := parseEmbedContent(param+".content", m.Content)
		if oerr != nil {
			return EmbedInput{}, oerr
		}
		switch m.Role {
		case roleSystem:
			text, oerr := systemText(param+".content", i, in.System, parts)
			if oerr != nil {
				return EmbedInput{}, oerr
			}
			in.System = text
		case roleUser:
			in.Parts = append(in.Parts, parts...)
		default:
			return EmbedInput{}, BadRequest(param+".role", "embedding messages take system and user roles, not %q", m.Role)
		}
	}
	if len(in.Parts) == 0 {
		return EmbedInput{}, BadRequest("messages", "messages need a user message with text or an image")
	}
	return in, nil
}

func systemText(param string, index int, have string, parts []EmbedPart) (string, *Error) {
	if index != 0 || have != "" {
		return "", BadRequest(param, "a system message may only be the first message, once")
	}
	var text string
	for _, p := range parts {
		if p.IsMedia() {
			return "", BadRequest(param, "a system message holds text only")
		}
		text += p.Text
	}
	if text == "" {
		return "", BadRequest(param, "a system message must not be empty")
	}
	return text, nil
}

// inputAudioURL turns an OpenAI input_audio object ({data: base64, format}) into the data: URL it stands for. The
// format is informational: the container is found by sniffing the bytes.
func inputAudioURL(raw json.RawMessage) (string, bool) {
	var obj struct {
		Data   string `json:"data"`
		Format string `json:"format"`
	}
	if json.Unmarshal(raw, &obj) != nil || obj.Data == "" {
		return "", false
	}
	return "data:audio/" + strings.TrimSpace(obj.Format) + ";base64," + obj.Data, true
}

// parseEmbedContent reads a message content: a string, or an array of text, image_url, input_audio, audio_url
// and video_url parts.
func parseEmbedContent(param string, raw json.RawMessage) ([]EmbedPart, *Error) {
	var text string
	if json.Unmarshal(raw, &text) == nil {
		if text == "" {
			return nil, BadRequest(param, "content must not be empty")
		}
		return []EmbedPart{{Text: text}}, nil
	}
	var parts []embedContentPart
	if json.Unmarshal(raw, &parts) != nil || len(parts) == 0 {
		return nil, BadRequest(param, "content must be a string or a non-empty array of parts")
	}
	out := make([]EmbedPart, 0, len(parts))
	for j, part := range parts {
		pp := fmt.Sprintf("%s[%d]", param, j)
		switch {
		case part.Type == partTypeText && part.Text != nil:
			if *part.Text != "" {
				out = append(out, EmbedPart{Text: *part.Text})
			}
		case part.Type == partTypeImageURL:
			url, ok := ImageURL(part.ImageURL)
			if !ok {
				return nil, BadRequest(pp+".image_url", "image_url must be a url string or an object with a url")
			}
			out = append(out, EmbedPart{Image: true, URL: url})
		case part.Type == partTypeAudioURL:
			url, ok := ImageURL(part.AudioURL)
			if !ok {
				return nil, BadRequest(pp+".audio_url", "audio_url must be a url string or an object with a url")
			}
			out = append(out, EmbedPart{Media: MediaAudio, URL: url})
		case part.Type == partTypeVideoURL:
			url, ok := ImageURL(part.VideoURL)
			if !ok {
				return nil, BadRequest(pp+".video_url", "video_url must be a url string or an object with a url")
			}
			out = append(out, EmbedPart{Media: MediaVideo, URL: url})
		case part.Type == partTypeInputAudio:
			url, ok := inputAudioURL(part.InputAudio)
			if !ok {
				return nil, BadRequest(pp+".input_audio", "input_audio must be an object with base64 data and a format")
			}
			out = append(out, EmbedPart{Media: MediaAudio, URL: url})
		case part.Type == partTypeFile:
			return nil, unsupportedFeature(pp+".type", "file parts are not supported; use image_url, input_audio or video_url")
		default:
			return nil, BadRequest(pp+".type", "content part type %q is not supported; use text, image_url, input_audio, audio_url or video_url", part.Type)
		}
	}
	return out, nil
}

// EmbeddingData is one vector of the response; Embedding is a JSON array of floats or a base64 string.
type EmbeddingData struct {
	Object    string          `json:"object"`
	Index     int             `json:"index"`
	Embedding json.RawMessage `json:"embedding"`
}

// TokenUsage is the usage object of the embedding and rerank responses.
type TokenUsage struct {
	PromptTokens int `json:"prompt_tokens"`
	TotalTokens  int `json:"total_tokens"`
}

// EmbeddingResponse is the answer of POST /v1/embeddings.
type EmbeddingResponse struct {
	Object string          `json:"object"`
	Data   []EmbeddingData `json:"data"`
	Model  string          `json:"model"`
	Usage  TokenUsage      `json:"usage"`
}

// RerankDocuments accepts strings and {"text": "..."} objects (Jina and Cohere style).
type RerankDocuments []string

func (d *RerankDocuments) UnmarshalJSON(b []byte) error {
	var raw []json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		return errors.New("must be an array of strings or objects with a text field")
	}
	out := make(RerankDocuments, len(raw))
	for i, item := range raw {
		var text string
		if err := json.Unmarshal(item, &text); err == nil {
			out[i] = text
			continue
		}
		var obj struct {
			Text *string `json:"text"`
		}
		if err := json.Unmarshal(item, &obj); err != nil || obj.Text == nil {
			return fmt.Errorf("item %d must be a string or an object with a text field", i)
		}
		out[i] = *obj.Text
	}
	*d = out
	return nil
}

// RerankRequest is POST /v1/rerank. Instruction and Truncate are silica extensions.
type RerankRequest struct {
	Model           string          `json:"model"`
	Query           string          `json:"query"`
	Documents       RerankDocuments `json:"documents"`
	TopN            *int            `json:"top_n"`
	ReturnDocuments *bool           `json:"return_documents"`
	Instruction     string          `json:"instruction"`
	Truncate        *bool           `json:"truncate"`
}

// RerankParams is the validated form of the optional rerank fields.
type RerankParams struct {
	TopN            int
	ReturnDocuments bool
	Truncate        bool
}

// Normalize validates the request.
func (r *RerankRequest) Normalize() (RerankParams, *Error) {
	var p RerankParams
	switch {
	case r.Query == "":
		return p, BadRequest("query", "query must not be empty")
	case len(r.Documents) == 0:
		return p, BadRequest("documents", "documents must be a non-empty array")
	}
	for i, d := range r.Documents {
		if d == "" {
			return p, BadRequest(fmt.Sprintf("documents[%d]", i), "documents must not be empty")
		}
	}
	p.TopN = len(r.Documents)
	if r.TopN != nil {
		if *r.TopN < 1 {
			return p, BadRequest("top_n", "top_n must be at least 1")
		}
		p.TopN = min(*r.TopN, len(r.Documents))
	}
	p.ReturnDocuments = r.ReturnDocuments != nil && *r.ReturnDocuments
	p.Truncate = r.Truncate != nil && *r.Truncate
	return p, nil
}

// RerankDocument is the document echoed by return_documents.
type RerankDocument struct {
	Text string `json:"text"`
}

// RerankResult is one ranked document.
type RerankResult struct {
	Index          int             `json:"index"`
	RelevanceScore float64         `json:"relevance_score"`
	Document       *RerankDocument `json:"document,omitempty"`
}

// RerankResponse is the answer of POST /v1/rerank.
type RerankResponse struct {
	ID      string         `json:"id"`
	Object  string         `json:"object"`
	Model   string         `json:"model"`
	Results []RerankResult `json:"results"`
	Usage   TokenUsage     `json:"usage"`
}

// TranscriptionRequest holds the fields of the multipart body of POST /v1/audio/transcriptions and
// /v1/audio/translations.
type TranscriptionRequest struct {
	Model          string
	Language       string
	ResponseFormat string
	Prompt         string
	Task           string
	Granularities  []string
	Audio          []byte
}

// TranscriptionParams is the validated form of the optional transcription fields.
type TranscriptionParams struct {
	Format   string
	Language string
	Task     string
	Prompt   string
	// Segments and Words are the timestamps wanted, asked for or implied by the response format (srt, vtt,
	// verbose_json).
	Segments bool
	Words    bool
	// Implicit marks timestamps that no field asked for: a model without them still answers.
	Implicit bool
}

// Subtitle and transcript formats beyond the OpenAI trio.
const (
	TranscriptSRT = "srt"
	TranscriptVTT = "vtt"
	// MaxASRPromptChars is the longest initial prompt the engine accepts.
	MaxASRPromptChars = 1000
)

// Normalize validates the request; fixedTask, when not empty, is the task of the route and the task
// field may only repeat it.
func (r *TranscriptionRequest) Normalize(fixedTask string) (TranscriptionParams, *Error) {
	p := TranscriptionParams{Format: r.ResponseFormat, Language: strings.ToLower(r.Language), Task: r.Task, Prompt: r.Prompt}
	if p.Format == "" {
		p.Format = TranscriptJSON
	}
	switch p.Format {
	case TranscriptJSON, TranscriptText, TranscriptVerbose, TranscriptSRT, TranscriptVTT:
	default:
		e := BadRequest("response_format", "response_format %q is not supported; use json, text, verbose_json, srt or vtt", p.Format)
		e.Code = strPtr(CodeUnsupportedFormat)
		return p, e
	}
	if e := normalizeTask(&p, fixedTask); e != nil {
		return p, e
	}
	if len([]rune(p.Prompt)) > MaxASRPromptChars {
		return p, BadRequest("prompt", "prompt is longer than %d characters", MaxASRPromptChars)
	}
	for _, g := range r.Granularities {
		switch g {
		case "segment":
			p.Segments = true
		case "word":
			p.Words = true
		default:
			return p, BadRequest("timestamp_granularities[]", "granularity %q is not supported; use segment or word", g)
		}
	}
	if len(r.Audio) == 0 {
		return p, BadRequest("file", "file is required and must not be empty")
	}
	if p.Language != "" && !validLanguage(p.Language) {
		return p, BadRequest("language", "language must be an ISO 639-1 code such as \"en\"")
	}
	if !p.Segments && !p.Words && (p.Format == TranscriptVerbose || p.Format == TranscriptSRT || p.Format == TranscriptVTT) {
		p.Segments, p.Implicit = true, true
	}
	return p, nil
}

func normalizeTask(p *TranscriptionParams, fixed string) *Error {
	switch {
	case fixed != "" && (p.Task == "" || p.Task == fixed):
		p.Task = fixed
	case fixed != "":
		return BadRequest("task", "this endpoint always runs the %s task", fixed)
	case p.Task == "":
		p.Task = TaskTranscribe
	case p.Task != TaskTranscribe && p.Task != TaskTranslate:
		return BadRequest("task", "task must be %s or %s", TaskTranscribe, TaskTranslate)
	}
	return nil
}

const (
	minLanguageLen = 2
	maxLanguageLen = 3
)

func validLanguage(s string) bool {
	if len(s) < minLanguageLen || len(s) > maxLanguageLen {
		return false
	}
	for _, c := range s {
		if c < 'a' || c > 'z' {
			return false
		}
	}
	return true
}

// TranscriptionUsage reports the audio duration.
type TranscriptionUsage struct {
	Type    string  `json:"type"`
	Seconds float64 `json:"seconds"`
}

// TranscriptionResponse is the json response format.
type TranscriptionResponse struct {
	Text  string             `json:"text"`
	Usage TranscriptionUsage `json:"usage"`
}

// TranscriptionSegment is one segment of the verbose_json format.
type TranscriptionSegment struct {
	ID    int     `json:"id"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
}

// TranscriptionWord is one word of the verbose_json format.
type TranscriptionWord struct {
	Word  string  `json:"word"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

// VerboseTranscription is the verbose_json response format.
type VerboseTranscription struct {
	Task     string                 `json:"task"`
	Language *string                `json:"language"`
	Duration float64                `json:"duration"`
	Text     string                 `json:"text"`
	Segments []TranscriptionSegment `json:"segments"`
	Words    []TranscriptionWord    `json:"words,omitempty"`
	Usage    TranscriptionUsage     `json:"usage"`
}

// NewTranscriptionUsage builds the usage object.
func NewTranscriptionUsage(seconds float64) TranscriptionUsage {
	return TranscriptionUsage{Type: usageDuration, Seconds: seconds}
}

// TaskTranscribe is the task name of verbose transcriptions.
const (
	TaskTranscribe = "transcribe"
	TaskTranslate  = "translate"
)

// SpeechRequest is POST /v1/audio/speech. Language is a silica extension.
type SpeechRequest struct {
	Model          string   `json:"model"`
	Input          string   `json:"input"`
	Voice          string   `json:"voice"`
	ResponseFormat string   `json:"response_format"`
	Speed          *float64 `json:"speed"`
	Language       string   `json:"language"`
	Instructions   string   `json:"instructions"`
	StreamFormat   string   `json:"stream_format"`
	// ReferenceAudio is a voice-cloning sample sent inline; ReferenceText is its transcript. Both are
	// silica extensions (a multipart body carries the sample as the reference_audio file part).
	ReferenceAudio *SpeechReference `json:"reference_audio"`
	ReferenceText  string           `json:"reference_text"`
}

// SpeechReference is a base64 voice sample and the container the client says it is.
type SpeechReference struct {
	Data   string `json:"data"`
	Format string `json:"format"`
}

// Limits of the speech extensions.
const (
	MaxInstructChars      = 500
	MaxReferenceTextChars = 2000
)

// Speech streaming: stream_format sse sends these events.
const (
	SpeechStreamSSE    = "sse"
	SpeechDeltaEvent   = "speech.audio.delta"
	SpeechDoneEvent    = "speech.audio.done"
	SpeechSampleFormat = "pcm_s16le"
)

// SpeechDelta is one chunk of audio (base64 of mono 16-bit little-endian PCM) of an SSE speech stream.
type SpeechDelta struct {
	Type  string `json:"type"`
	Audio string `json:"audio"`
}

// SpeechUsage is what a finished speech request cost.
type SpeechUsage struct {
	InputCharacters int     `json:"input_characters"`
	AudioSeconds    float64 `json:"audio_seconds"`
	AudioBytes      int64   `json:"audio_bytes"`
}

// SpeechDone ends an SSE speech stream; it repeats the audio format of the deltas.
type SpeechDone struct {
	Type         string      `json:"type"`
	SampleRate   int         `json:"sample_rate"`
	Channels     int         `json:"channels"`
	SampleFormat string      `json:"sample_format"`
	Usage        SpeechUsage `json:"usage"`
}

// SpeechParams is the validated form of the optional speech fields.
type SpeechParams struct {
	// PCM is true for response_format pcm (raw samples), false for wav.
	PCM bool
	// SSE is true for stream_format sse: base64 PCM16 deltas in server-sent events.
	SSE bool
}

// Normalize validates the request.
func (r *SpeechRequest) Normalize() (SpeechParams, *Error) {
	var p SpeechParams
	if strings.TrimSpace(r.Input) == "" {
		return p, BadRequest("input", "input must not be empty")
	}
	switch r.ResponseFormat {
	case "", SpeechWAV:
	case SpeechPCM:
		p.PCM = true
	default:
		e := BadRequest("response_format", "response_format %q is not supported; use %s or %s", r.ResponseFormat, SpeechWAV, SpeechPCM)
		e.Code = strPtr(CodeUnsupportedFormat)
		return p, e
	}
	switch r.StreamFormat {
	case "", "audio":
	case SpeechStreamSSE:
		p.SSE = true
	default:
		return p, Unsupported("stream_format", "stream_format must be audio or sse")
	}
	if len([]rune(r.Instructions)) > MaxInstructChars {
		return p, BadRequest("instructions", "instructions are longer than %d characters", MaxInstructChars)
	}
	if len([]rune(r.ReferenceText)) > MaxReferenceTextChars {
		return p, BadRequest("reference_text", "reference_text is longer than %d characters", MaxReferenceTextChars)
	}
	if r.Speed != nil && *r.Speed <= 0 {
		return p, BadRequest("speed", "speed must be positive")
	}
	return p, nil
}

// WrongKind is the 400 for a request that names a model of another kind than the route needs.
func WrongKind(param, message string) *Error {
	e := BadRequest(param, "%s", message)
	e.Code = strPtr("unsupported_modality")
	e.Status = http.StatusBadRequest
	return e
}

// Image generation.
const (
	ImageB64JSON   = "b64_json"
	ImageFormatURL = "url"
	// MaxImagePromptChars is the longest prompt of an image request.
	MaxImagePromptChars = 4000
	// MaxImageRequestN bounds n before the model's own limit is known.
	MaxImageRequestN = 16
	// ImageProgressEvent and ImageCompletedEvent are the SSE event types of a streamed generation.
	ImageProgressEvent  = "image_generation.progress"
	ImageCompletedEvent = "image_generation.completed"
)

// ImageRequest is POST /v1/images/generations. Stream, Steps, Seed, Guidance and NegativePrompt are silica
// extensions; quality, style and user are accepted for compatibility and ignored.
type ImageRequest struct {
	Model          string   `json:"model"`
	Prompt         string   `json:"prompt"`
	N              *int     `json:"n"`
	Size           string   `json:"size"`
	ResponseFormat string   `json:"response_format"`
	Stream         bool     `json:"stream"`
	Steps          *int     `json:"steps"`
	Seed           *int64   `json:"seed"`
	Guidance       *float64 `json:"guidance"`
	NegativePrompt string   `json:"negative_prompt"`
	Quality        string   `json:"quality"`
	Style          string   `json:"style"`
	User           string   `json:"user"`
}

// ImageParams is the validated form of ImageRequest.
type ImageParams struct {
	N             int
	Width, Height int
}

// Normalize validates the request; the limits of the model are checked later, against its capabilities.
func (r *ImageRequest) Normalize() (ImageParams, *Error) {
	p := ImageParams{N: 1}
	switch {
	case strings.TrimSpace(r.Prompt) == "":
		return p, BadRequest("prompt", "prompt must not be empty")
	case len([]rune(r.Prompt)) > MaxImagePromptChars:
		return p, BadRequest("prompt", "prompt is longer than %d characters", MaxImagePromptChars)
	case len([]rune(r.NegativePrompt)) > MaxImagePromptChars:
		return p, BadRequest("negative_prompt", "negative_prompt is longer than %d characters", MaxImagePromptChars)
	}
	if r.N != nil {
		if *r.N < 1 || *r.N > MaxImageRequestN {
			return p, BadRequest("n", "n must be between 1 and %d", MaxImageRequestN)
		}
		p.N = *r.N
	}
	switch r.ResponseFormat {
	case "", ImageB64JSON:
	case ImageFormatURL:
		e := BadRequest("response_format", "the gateway does not host images, so url is not supported; use b64_json")
		e.Code = strPtr(CodeUnsupportedFormat)
		return p, e
	default:
		e := BadRequest("response_format", "response_format %q is not supported; use b64_json", r.ResponseFormat)
		e.Code = strPtr(CodeUnsupportedFormat)
		return p, e
	}
	if r.Steps != nil && *r.Steps < 1 {
		return p, BadRequest("steps", "steps must be positive")
	}
	if r.Guidance != nil && *r.Guidance < 0 {
		return p, BadRequest("guidance", "guidance must not be negative")
	}
	var oerr *Error
	p.Width, p.Height, oerr = parseSize(r.Size)
	return p, oerr
}

// parseSize reads "WxH"; "" and "auto" leave both zero, which means the model's default size.
func parseSize(s string) (width, height int, oerr *Error) {
	if s == "" || s == "auto" {
		return 0, 0, nil
	}
	w, h, ok := strings.Cut(s, "x")
	var err1, err2 error
	width, err1 = parsePositive(w)
	height, err2 = parsePositive(h)
	if !ok || err1 != nil || err2 != nil {
		return 0, 0, BadRequest("size", "size must look like 1024x1024")
	}
	return width, height, nil
}

func parsePositive(s string) (int, error) {
	n, err := strconv.Atoi(s)
	if err != nil || n < 1 {
		return 0, errors.New("not a positive number")
	}
	return n, nil
}

// ImageData is one generated picture of the response.
type ImageData struct {
	B64JSON string `json:"b64_json"`
	Seed    int64  `json:"seed"`
}

// ImageResponse is the answer of POST /v1/images/generations.
type ImageResponse struct {
	Created int64       `json:"created"`
	Data    []ImageData `json:"data"`
}

// ImageProgress is the SSE event of one denoising step.
type ImageProgress struct {
	Type  string `json:"type"`
	Image int    `json:"image"`
	Step  int    `json:"step"`
	Steps int    `json:"steps"`
}

// ImageCompleted is the last SSE event of a streamed generation.
type ImageCompleted struct {
	Type string `json:"type"`
	ImageResponse
}

// Names of the speech separation response.
const (
	// ObjectSeparation is the object of a separation response.
	ObjectSeparation = "audio.separation"
	// SeparationJSON is the only response format of POST /v1/audio/separations.
	SeparationJSON = "json"
	// SeparationAudioFormat is the container of every separated stream.
	SeparationAudioFormat = "wav"
)

// SeparationRequest holds the fields of the multipart body of POST /v1/audio/separations. Speakers is the
// text of the field, empty when it was not sent.
type SeparationRequest struct {
	Model          string
	ResponseFormat string
	Speakers       string
	Audio          []byte
}

// SeparationParams is the validated form of the optional separation fields.
type SeparationParams struct {
	// Speakers is the number of speakers the caller expects; 0 when the field was not sent.
	Speakers int
}

// maxSeparationSpeakers bounds the speakers field before it is compared with what the model separates.
const maxSeparationSpeakers = 64

// Normalize validates the request.
func (r *SeparationRequest) Normalize() (SeparationParams, *Error) {
	var p SeparationParams
	switch r.ResponseFormat {
	case "", SeparationJSON:
	default:
		e := BadRequest("response_format", "response_format %q is not supported; the only format is json", r.ResponseFormat)
		e.Code = strPtr(CodeUnsupportedFormat)
		return p, e
	}
	if r.Speakers != "" {
		n, err := strconv.Atoi(strings.TrimSpace(r.Speakers))
		if err != nil || n < 1 || n > maxSeparationSpeakers {
			return p, BadRequest("speakers", "speakers must be a whole number from 1 to %d", maxSeparationSpeakers)
		}
		p.Speakers = n
	}
	return p, nil
}

// SeparationHead is the part of the separation response before the streams.
type SeparationHead struct {
	ID         string            `json:"id"`
	Object     string            `json:"object"`
	Model      string            `json:"model"`
	SampleRate int               `json:"sample_rate"`
	Duration   float64           `json:"duration"`
	Gain       float64           `json:"gain"`
	Overlap    SeparationOverlap `json:"overlap"`
}

// SeparationOverlap is the overlap verdict. Detected and MedianCorrelation are null when there was nothing to judge.
type SeparationOverlap struct {
	Detected          *bool                      `json:"detected"`
	Basis             string                     `json:"basis"`
	Segments          []SeparationOverlapSegment `json:"segments"`
	OverlapSeconds    float64                    `json:"overlap_seconds"`
	BothActiveSeconds float64                    `json:"both_active_seconds"`
	MedianCorrelation *float64                   `json:"median_correlation"`
}

// SeparationOverlapSegment is a stretch of audio in which two voices spoke at once.
type SeparationOverlapSegment struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

// SeparationSourceInfo describes one speaker's stream without its audio.
type SeparationSourceInfo struct {
	Speaker       int     `json:"speaker"`
	Format        string  `json:"format"`
	Samples       int64   `json:"samples"`
	RMS           float64 `json:"rms"`
	ActiveSeconds float64 `json:"active_seconds"`
}

// SeparationSource is one speaker's stream; Audio is the base64 of a WAV file.
type SeparationSource struct {
	SeparationSourceInfo
	Audio string `json:"audio"`
}

// SeparationUsage reports the audio processed.
type SeparationUsage struct {
	AudioSeconds float64 `json:"audio_seconds"`
}

// SeparationResponse is the whole response of POST /v1/audio/separations. The gateway writes it in pieces so the
// base64 audio is never held in memory; clients and tests decode it with this type.
type SeparationResponse struct {
	SeparationHead
	Sources []SeparationSource `json:"sources"`
	Usage   SeparationUsage    `json:"usage"`
}
