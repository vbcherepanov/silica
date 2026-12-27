package wire

import (
	"bytes"
	"encoding/json"
	"slices"
)

// Model kinds reported in ready.model.kind.
const (
	KindChatModel       = "chat"
	KindVisionModel     = "vision"
	KindEmbeddingModel  = "embedding"
	KindRerankModel     = "rerank"
	KindASRModel        = "asr"
	KindTTSModel        = "tts"
	KindImageModel      = "image"
	KindSeparationModel = "separation"
)

// ModelKinds lists every kind the gateway knows, in documentation order.
var ModelKinds = []string{KindChatModel, KindVisionModel, KindEmbeddingModel, KindRerankModel, KindASRModel, KindTTSModel, KindImageModel, KindSeparationModel}

// ValidKind reports whether k names a model kind.
func ValidKind(k string) bool { return slices.Contains(ModelKinds, k) }

// Capabilities is ready.model.capabilities: the accepted ops and exactly one kind-specific object.
type Capabilities struct {
	Operations     []string `json:"operations"`
	MaxConcurrency int      `json:"max_concurrency,omitempty"`
	// Backend ("mlx", "whisper.cpp", ...) and Device ("gpu", "cpu") say how the model runs.
	Backend string `json:"backend,omitempty"`
	Device  string `json:"device,omitempty"`

	Vision     *VisionCaps     `json:"vision,omitempty"`
	Embedding  *EmbeddingCaps  `json:"embedding,omitempty"`
	Rerank     *RerankCaps     `json:"rerank,omitempty"`
	ASR        *ASRCaps        `json:"asr,omitempty"`
	TTS        *TTSCaps        `json:"tts,omitempty"`
	Image      *ImageCaps      `json:"image,omitempty"`
	Separation *SeparationCaps `json:"separation,omitempty"`
	// StructuredOutput lists the constrained-decoding features of a chat engine: json_object, json_schema, grammar.
	StructuredOutput []string `json:"structured_output,omitempty"`

	raw json.RawMessage
}

type capsAlias Capabilities

// UnmarshalJSON decodes the known fields and keeps the original object, so fields this gateway does not
// know yet reach API clients untouched.
func (c *Capabilities) UnmarshalJSON(data []byte) error {
	var a capsAlias
	if err := json.Unmarshal(data, &a); err != nil {
		return err
	}
	*c = Capabilities(a)
	c.raw = bytes.Clone(data)
	return nil
}

// MarshalJSON writes the object as the engine sent it when it came from an engine.
func (c Capabilities) MarshalJSON() ([]byte, error) {
	if len(c.raw) > 0 {
		return c.raw, nil
	}
	return json.Marshal(capsAlias(c))
}

// Serves reports whether the model accepts the op.
func (c *Capabilities) Serves(op string) bool {
	return c != nil && slices.Contains(c.Operations, op)
}

type VisionCaps struct {
	MaxImages          int      `json:"max_images"`
	MaxImagePixels     int64    `json:"max_image_pixels"`
	MaxImageBytes      int64    `json:"max_image_bytes"`
	Formats            []string `json:"formats"`
	ProcessorMaxPixels int64    `json:"processor_max_pixels"`
}

type EmbeddingCaps struct {
	Dimensions     int  `json:"dimensions"`
	MinDimensions  int  `json:"min_dimensions"`
	MaxBatch       int  `json:"max_batch"`
	MaxInputTokens int  `json:"max_input_tokens"`
	Normalized     bool `json:"normalized"`
	Instruction    bool `json:"instruction"`
	// MatryoshkaDimensions, when present, lists the only accepted values of `dimensions`.
	MatryoshkaDimensions []int `json:"matryoshka_dimensions,omitempty"`
	// Inputs lists the kinds of input the model takes ("text", "image", "audio", "video"); absent means text only.
	Inputs []string `json:"inputs,omitempty"`
	// Image holds the limits of image inputs; set when Inputs has "image". MaxImages counts per item.
	Image *VisionCaps `json:"image,omitempty"`
	// Audio and Video hold the limits of those inputs; set when Inputs has the kind. An item holds one of each.
	Audio *EmbedAudioCaps `json:"audio,omitempty"`
	Video *EmbedVideoCaps `json:"video,omitempty"`
}

// EmbedAudioCaps are the limits of audio inputs of an embedding model.
type EmbedAudioCaps struct {
	MaxAudioSeconds float64  `json:"max_audio_seconds"`
	MaxAudioBytes   int64    `json:"max_audio_bytes"`
	Formats         []string `json:"formats"`
}

// EmbedVideoCaps are the limits of video inputs of an embedding model.
type EmbedVideoCaps struct {
	MaxVideoBytes int64    `json:"max_video_bytes"`
	MaxFrames     int      `json:"max_frames"`
	Formats       []string `json:"formats"`
}

// Accepts reports whether the model takes the kind of input; every embedding model takes text.
func (e *EmbeddingCaps) Accepts(input string) bool {
	if input == EmbedPartText {
		return true
	}
	return slices.Contains(e.Inputs, input)
}

// Multimodal reports whether the model takes anything but text: the form with parts and a system text.
func (e *EmbeddingCaps) Multimodal() bool {
	for _, in := range e.Inputs {
		if in != EmbedPartText {
			return true
		}
	}
	return false
}

// AllowsDimensions reports whether `dimensions` is a value the model accepts.
func (e *EmbeddingCaps) AllowsDimensions(n int) bool {
	if len(e.MatryoshkaDimensions) > 0 {
		return slices.Contains(e.MatryoshkaDimensions, n)
	}
	return n >= e.MinDimensions && n <= e.Dimensions
}

type RerankCaps struct {
	MaxDocuments   int `json:"max_documents"`
	MaxInputTokens int `json:"max_input_tokens"`
}

type ASRCaps struct {
	SampleRate        int      `json:"sample_rate"`
	MaxAudioSeconds   float64  `json:"max_audio_seconds"`
	MaxAudioBytes     int64    `json:"max_audio_bytes"`
	Formats           []string `json:"formats"`
	Languages         []string `json:"languages"`
	LanguageDetection bool     `json:"language_detection"`
	Timestamps        bool     `json:"timestamps"`
	WordTimestamps    bool     `json:"word_timestamps"`
	// Tasks lists "transcribe" and, for models that can, "translate"; empty reads as transcribe only.
	Tasks  []string `json:"tasks"`
	Prompt bool     `json:"prompt"`
	// Live is present when the engine serves live transcription.
	Live *LiveCaps `json:"live,omitempty"`
}

// Can reports whether the model offers the task.
func (a *ASRCaps) Can(task string) bool {
	if len(a.Tasks) == 0 {
		return task == "transcribe"
	}
	return slices.Contains(a.Tasks, task)
}

type TTSCaps struct {
	SampleRate    int       `json:"sample_rate"`
	Voices        []string  `json:"voices"`
	DefaultVoice  string    `json:"default_voice"`
	Languages     []string  `json:"languages"`
	MaxInputChars int       `json:"max_input_chars"`
	Streaming     bool      `json:"streaming"`
	Formats       []string  `json:"formats"`
	SpeedRange    []float64 `json:"speed_range"`
	// VoicesByLanguage maps a language code to its voices; may be empty.
	VoicesByLanguage map[string][]string `json:"voices_by_language"`
	// Instructions is true when the model accepts a style instruction.
	Instructions bool `json:"instructions"`
	// VoiceCloning is nil when the model cannot clone a voice from a sample.
	VoiceCloning *VoiceCloning `json:"voice_cloning"`
}

// Reference text policies of VoiceCloning.
const (
	RefTextOptional = "optional"
	RefTextRequired = "required"
	RefTextIgnored  = "ignored"
)

// VoiceCloning describes the reference samples a TTS model takes.
type VoiceCloning struct {
	MinSeconds    float64  `json:"min_seconds"`
	MaxSeconds    float64  `json:"max_seconds"`
	MaxBytes      int64    `json:"max_bytes"`
	Formats       []string `json:"formats"`
	ReferenceText string   `json:"reference_text"`
	// ReferenceRequired is true when every request must carry a reference sample (cloning-only models).
	ReferenceRequired bool `json:"reference_required"`
}

// SeparationCaps are the limits and the output of a speech separation model.
type SeparationCaps struct {
	SampleRate      int      `json:"sample_rate"`
	Speakers        int      `json:"speakers"`
	MaxAudioSeconds float64  `json:"max_audio_seconds"`
	MaxAudioBytes   int64    `json:"max_audio_bytes"`
	Formats         []string `json:"formats"`
	OutputFormat    string   `json:"output_format"`
	WindowSeconds   float64  `json:"window_seconds"`
}

// ImageCaps are the limits of a text-to-image model.
type ImageCaps struct {
	MaxImages      int      `json:"max_images"`
	MinSide        int      `json:"min_side"`
	MaxSide        int      `json:"max_side"`
	SideMultiple   int      `json:"side_multiple"`
	MaxPixels      int64    `json:"max_pixels"`
	DefaultWidth   int      `json:"default_width"`
	DefaultHeight  int      `json:"default_height"`
	DefaultSteps   int      `json:"default_steps"`
	MaxSteps       int      `json:"max_steps"`
	Guidance       bool     `json:"guidance"`
	NegativePrompt bool     `json:"negative_prompt"`
	Formats        []string `json:"formats"`
}

// Structured output features an engine can announce in Capabilities.StructuredOutput.
const (
	StructuredJSONObject = "json_object"
	StructuredJSONSchema = "json_schema"
	StructuredGrammar    = "grammar"
)

// SupportsStructured reports whether the engine announced the structured output feature; nil capabilities support none.
func (c *Capabilities) SupportsStructured(feature string) bool {
	return c != nil && slices.Contains(c.StructuredOutput, feature)
}
