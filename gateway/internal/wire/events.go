package wire

import (
	"bytes"
	"encoding/json"
	"fmt"
)

// Engine -> gateway events.
const (
	EvReady    = "ready"
	EvStandby  = "standby"
	EvRefused  = "refused"
	EvAccepted = "accepted"
	EvError    = "error"
	EvStep     = "step"
	EvStats    = "stats"
	EvResult   = "result"
	EvBye      = "bye"
	EvFatal    = "fatal"

	EvEmbeddings    = "embeddings"
	EvScores        = "scores"
	EvTranscript    = "transcript"
	EvAudioStart    = "audio_start"
	EvAudioChunk    = "audio_chunk"
	EvAudioEnd      = "audio_end"
	EvCancelled     = "cancelled"
	EvImageProgress = "image_progress"
	EvImages        = "images"
	EvSeparated     = "separated"
)

// Channels of a delta.
const (
	ChannelContent   = "content"
	ChannelReasoning = "reasoning"
)

// Finish reasons of a delta.
const (
	FinStop      = "stop"
	FinLength    = "length"
	FinToolCalls = "tool_calls"
	FinCancelled = "cancelled"
	FinError     = "error"
)

// Request-level error codes.
const (
	CodeInvalidRequest        = "invalid_request"
	CodeTemplateError         = "template_error"
	CodeContextLengthExceeded = "context_length_exceeded"
	CodeInsufficientMemory    = "insufficient_memory"
	CodeOverloaded            = "overloaded"
	CodeInternal              = "internal"

	CodeUnsupportedModality = "unsupported_modality"
	CodeUnsupportedFeature  = "unsupported_feature"
	CodeTooManyItems        = "too_many_items"
	CodeInputTooLong        = "input_too_long"
	CodeTooManyImages       = "too_many_images"
	CodeImageTooLarge       = "image_too_large"
	CodeAudioTooLarge       = "audio_too_large"
	CodeAudioTooLong        = "audio_too_long"
	CodeVideoTooLarge       = "video_too_large"
	CodeUnsupportedMedia    = "unsupported_media"
	CodeInvalidMedia        = "invalid_media"
	CodeUnsupportedLanguage = "unsupported_language"
	CodeUnknownVoice        = "unknown_voice"
)

// Event is any engine -> gateway message.
type Event interface{ eventName() string }

type ModelInfo struct {
	Path        string `json:"path"`
	MaxModelLen int    `json:"max_model_len"`
	ModelBytes  int64  `json:"model_bytes"`
	// KVBytesPerToken counts only the key/value layers; StateBytesPerSeq is the length-independent cost of
	// one sequence (recurrent state, sliding windows). It is absent (0) in older engines and for non-chat kinds.
	KVBytesPerToken  int64 `json:"kv_bytes_per_token"`
	StateBytesPerSeq int64 `json:"state_bytes_per_seq"`
	VocabSize        int   `json:"vocab_size"`
	HasChatTemplate  bool  `json:"has_chat_template"`
	HasThinking      bool  `json:"has_thinking"`
	HasToolCalling   bool  `json:"has_tool_calling"`
	// Kind is the model kind; engines that predate it omit it, which reads as chat (see EffectiveKind).
	Kind         string        `json:"kind,omitempty"`
	Capabilities *Capabilities `json:"capabilities,omitempty"`
}

// EffectiveKind returns the model kind, chat when the engine did not report one.
func (m ModelInfo) EffectiveKind() string {
	if m.Kind == "" {
		return KindChatModel
	}
	return m.Kind
}

type Limits struct {
	MemoryLimitBytes int64 `json:"memory_limit_bytes"`
	// HardLimitBytes is the footprint cap the engine polices for this model; 0 when none is set.
	HardLimitBytes int64 `json:"hard_limit_bytes"`
	// KernelCeilingBytes is the kernel limit in force on the process: the ceiling of the standby it started as, else
	// HardLimitBytes. Engines that predate the field leave it 0.
	KernelCeilingBytes int64 `json:"kernel_ceiling_bytes"`
	// SwapLimitBytes is the engine-side swap policing limit; 0 means not checked.
	SwapLimitBytes int64 `json:"swap_limit_bytes"`
	KVBudgetBytes  int64 `json:"kv_budget_bytes"`
	MaxNumSeqs     int   `json:"max_num_seqs"`
	MaxLanes       int   `json:"max_lanes"`
}

type Ready struct {
	Protocol      int       `json:"protocol"`
	EngineVersion string    `json:"engine_version"`
	MLXVersion    string    `json:"mlx_version"`
	MLXLMVersion  string    `json:"mlx_lm_version"`
	Model         ModelInfo `json:"model"`
	Limits        Limits    `json:"limits"`
	LoadMS        float64   `json:"load_ms"`
	// Memory is what the engine measured and planned at load; nil from engines that predate automatic sizing.
	Memory *MemoryReport `json:"memory,omitempty"`
}

// MemoryReport is the memory object of ready. RuntimeBytes is the footprint after the imports and before the
// weights were read, BaselineBytes the footprint of the loaded idle engine. KVRequestedBytes is the budget asked
// for (0: derived) and KVPlannedBytes what the MLX limit leaves of it; the budget granted under the hard limit is
// Limits.KVBudgetBytes. ReserveBytes stays free of weights and KV under the hard limit and PassReserveBytes is
// the part of it one prompt pass may always use. LoadPeakBytes is the highest footprint the process had up to
// ready, which BaselineBytes (idle, after the load) leaves out; PassBytes is what the largest forward pass of an
// embedding or rerank model raises memory by, measured on a smaller pass and scaled (0: not measured).
type MemoryReport struct {
	Sizing                  string `json:"sizing"`
	RuntimeBytes            int64  `json:"runtime_bytes"`
	BaselineBytes           int64  `json:"baseline_bytes"`
	KVLayers                int    `json:"kv_layers"`
	ActivationBytesPerToken int64  `json:"activation_bytes_per_token"`
	KVRequestedBytes        int64  `json:"kv_requested_bytes"`
	KVPlannedBytes          int64  `json:"kv_planned_bytes"`
	ReserveBytes            int64  `json:"reserve_bytes"`
	PassReserveBytes        int64  `json:"pass_reserve_bytes"`
	LoadPeakBytes           int64  `json:"load_peak_bytes,omitempty"`
	PassBytes               int64  `json:"pass_bytes,omitempty"`
	// Offload is how the engine holds the experts of a mixture-of-experts model; nil for any other model and
	// from engines without FeatureOffload.
	Offload *OffloadReport `json:"offload,omitempty"`
}

// OffloadReport is the offload object of ready.memory. Mode is OffloadOn or OffloadOff as the engine resolved
// it and Auto tells that nobody asked for it. With the mode on: CacheBytes is the expert cache, allocated whole
// at load and so part of BaselineBytes; SlotsPerLayer the experts a paged layer holds; ResidentBytes the weights
// in memory besides the cache; ReadBytesPerS the read rate of the weight files measured at load; SelfCheck
// whether cached experts matched the files. FullLayers hold all their experts and PagedLayers read on a miss;
// both are nil from an engine that does not tell them apart.
type OffloadReport struct {
	Mode          string  `json:"mode"`
	Auto          bool    `json:"auto"`
	CacheBytes    int64   `json:"cache_bytes"`
	SlotsPerLayer int     `json:"slots_per_layer"`
	ResidentBytes int64   `json:"resident_bytes"`
	ReadBytesPerS float64 `json:"read_bytes_per_s"`
	SelfCheck     bool    `json:"self_check"`
	FullLayers    *int    `json:"full_layers,omitempty"`
	PagedLayers   *int    `json:"paged_layers,omitempty"`
}

// On reports whether the engine keeps experts on disk.
func (r *OffloadReport) On() bool { return r != nil && r.Mode == OffloadOn }

// OffloadStats is the offload object of stats: totals of the expert cache since the engine started. Hits and
// Misses count expert lookups, Evictions experts dropped for another, BytesRead and ReadS what the misses read
// and how long that took, SyncS the time spent bringing routing choices to the CPU, Tokens the token rows routed
// and StepS the wall time of the steps that routed them (reads and syncs included). PrefetchReads are experts
// read ahead of need and PrefetchUsed those later asked for.
type OffloadStats struct {
	Hits          int64   `json:"hits"`
	Misses        int64   `json:"misses"`
	Evictions     int64   `json:"evictions"`
	BytesRead     int64   `json:"bytes_read"`
	ReadS         float64 `json:"read_s"`
	SyncS         float64 `json:"sync_s"`
	Tokens        int64   `json:"tokens"`
	StepS         float64 `json:"step_s"`
	PrefetchReads int64   `json:"prefetch_reads"`
	PrefetchUsed  int64   `json:"prefetch_used"`
	CacheBytes    int64   `json:"cache_bytes"`
	SlotsPerLayer int     `json:"slots_per_layer"`
}

// Standby is the first frame of an engine started with --standby: imports are done and the engine waits for a
// load op on its socket.
type Standby struct {
	Protocol      int     `json:"protocol"`
	EngineVersion string  `json:"engine_version"`
	ImportsMS     float64 `json:"imports_ms"`
	// FootprintBytes is the footprint once the imports are done: a lower bound, since stacks imported in the
	// background add to it. 0 from engines that predate the field.
	FootprintBytes int64 `json:"footprint_bytes"`
}

// Refused is the answer of a standby engine that declines a load (its kernel ceiling does not suit the model); it
// stays available for another.
type Refused struct {
	Reason string `json:"reason"`
}

type Accepted struct {
	ID           string `json:"id"`
	PromptTokens int    `json:"prompt_tokens"`
}

// ErrorEvent is a request-level terminal error.
type ErrorEvent struct {
	ID      string `json:"id"`
	Code    string `json:"code"`
	Status  int    `json:"status"`
	Message string `json:"message"`
}

type TopLogprob struct {
	Token string  `json:"t"`
	ID    int     `json:"id"`
	Logp  float64 `json:"l"`
}

// TokenLogprob is the logprob record of one generated token.
type TokenLogprob struct {
	Token string       `json:"t"`
	ID    int          `json:"id"`
	Logp  float64      `json:"l"`
	Top   []TopLogprob `json:"top,omitempty"`
}

type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	CachedTokens     int `json:"cached_tokens"`
	// ReasoningTokens counts the completion tokens produced inside the reasoning block. ThinkingBudget is the
	// reasoning budget in force (nil: none), ThinkingBudgetAuto whether the engine derived it from the request's
	// length, ThinkingCut whether the budget ended the block for the model.
	ReasoningTokens    int  `json:"reasoning_tokens"`
	ThinkingBudget     *int `json:"thinking_budget"`
	ThinkingBudgetAuto bool `json:"thinking_budget_auto"`
	ThinkingCut        bool `json:"thinking_cut"`
}

type Timing struct {
	QueueMS   float64 `json:"queue_ms"`
	PrefillMS float64 `json:"prefill_ms"`
	DecodeMS  float64 `json:"decode_ms"`
}

type ToolCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type DeltaError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

// Delta is what one sequence produced in one engine step.
type Delta struct {
	ID        string         `json:"id"`
	Channel   string         `json:"c"`
	Text      string         `json:"t"`
	Tokens    int            `json:"n"`
	Logprobs  []TokenLogprob `json:"lp,omitempty"`
	Fin       string         `json:"fin,omitempty"`
	Usage     *Usage         `json:"usage,omitempty"`
	Timing    *Timing        `json:"timing,omitempty"`
	ToolCalls []ToolCall     `json:"tool_calls,omitempty"`
	Err       *DeltaError    `json:"err,omitempty"`
}

type Step struct {
	Deltas []Delta `json:"d"`
}

// Stats is the periodic engine statistics event; *_total fields are monotonic.
type Stats struct {
	Running           int   `json:"running"`
	Waiting           int   `json:"waiting"`
	Lanes             int   `json:"lanes"`
	KVUsedBytes       int64 `json:"kv_used_bytes"`
	KVBudgetBytes     int64 `json:"kv_budget_bytes"`
	ActiveMemoryBytes int64 `json:"active_memory_bytes"`
	PeakMemoryBytes   int64 `json:"peak_memory_bytes"`
	FootprintBytes    int64 `json:"footprint_bytes"`
	// FootprintPeakBytes, WorkingPeakBytes and KVPeakBytes are maxima over the life of the engine: of the
	// footprint, of the memory in use beyond the idle baseline and the KV cache, and of the KV cache. 0 from
	// engines that predate them.
	FootprintPeakBytes int64 `json:"footprint_peak_bytes"`
	WorkingPeakBytes   int64 `json:"working_peak_bytes"`
	KVPeakBytes        int64 `json:"kv_peak_bytes"`
	// ActivationBytesPerToken is the working memory per prompt token the engine plans with: what it measured,
	// or what it was given when that is higher. 0 from engines that do not measure it.
	ActivationBytesPerToken int64 `json:"activation_bytes_per_token"`
	SwappedBytes            int64 `json:"swapped_bytes"`
	MLXCacheBytes           int64 `json:"mlx_cache_bytes"`
	PrefixRAMBytes          int64 `json:"prefix_ram_bytes"`
	PrefixRAMEntries        int64 `json:"prefix_ram_entries"`
	PrefixDiskBytes         int64 `json:"prefix_disk_bytes"`
	PrefixDiskEntries       int64 `json:"prefix_disk_entries"`
	PrefixQueriesTotal      int64 `json:"prefix_queries_total"`
	PrefixHitsTotal         int64 `json:"prefix_hits_total"`
	PrefixCachedTokensTotal int64 `json:"prefix_cached_tokens_total"`
	SpillsTotal             int64 `json:"spills_total"`
	DiskLoadsTotal          int64 `json:"disk_loads_total"`
	// PrefixDiskFullTotal counts prefix-cache writes the engine skipped because the cache volume was below its
	// free-space reserve.
	PrefixDiskFullTotal   int64   `json:"prefix_disk_full_total"`
	PreemptionsTotal      int64   `json:"preemptions_total"`
	PromptTokensTotal     int64   `json:"prompt_tokens_total"`
	GenerationTokensTotal int64   `json:"generation_tokens_total"`
	StepsTotal            int64   `json:"steps_total"`
	LastStepMS            float64 `json:"last_step_ms"`
	// Draft decoding totals: tokens proposed, tokens the model accepted, verify passes; 0 while drafting is off.
	DraftTokensTotal   int64 `json:"draft_tokens_total"`
	DraftAcceptedTotal int64 `json:"draft_accepted_total"`
	DraftPassesTotal   int64 `json:"draft_passes_total"`
	// Modality is nil for the chat kind.
	Modality *ModalityStats `json:"modality,omitempty"`
	// Offload is nil while the experts of the model are all in memory.
	Offload *OffloadStats `json:"offload,omitempty"`
}

// ModalityStats are the counters of a non-chat engine; every *_total is monotonic since engine start.
type ModalityStats struct {
	Kind                 string  `json:"kind"`
	Busy                 bool    `json:"busy"`
	Queued               int     `json:"queued"`
	RequestsTotal        int64   `json:"requests_total"`
	ErrorsTotal          int64   `json:"errors_total"`
	CancelledTotal       int64   `json:"cancelled_total"`
	ItemsTotal           int64   `json:"items_total"`
	InputTokensTotal     int64   `json:"input_tokens_total"`
	ComputeMSTotal       float64 `json:"compute_ms_total"`
	ImagesTotal          int64   `json:"images_total"`
	AudioInSecondsTotal  float64 `json:"audio_in_seconds_total"`
	AudioOutSecondsTotal float64 `json:"audio_out_seconds_total"`
	CharsTotal           int64   `json:"chars_total"`
}

// Result answers tokenize and detokenize.
type Result struct {
	ID          string `json:"id"`
	Tokens      []int  `json:"tokens,omitempty"`
	Count       int    `json:"count"`
	MaxModelLen int    `json:"max_model_len"`
	Text        string `json:"text"`
}

// Embeddings answers embed: count x dimensions little-endian float32, row-major, base64.
type Embeddings struct {
	ID         string  `json:"id"`
	Count      int     `json:"count"`
	Dimensions int     `json:"dimensions"`
	Encoding   string  `json:"encoding"`
	Data       string  `json:"data"`
	Usage      Usage   `json:"usage"`
	Timing     OpTimes `json:"timing"`
}

// EmbeddingEncoding is the only vector encoding of Embeddings.
const EmbeddingEncoding = "float32le_base64"

// OpTimes is the timing of a non-generate op, in milliseconds.
type OpTimes struct {
	QueueMS   float64 `json:"queue_ms"`
	ComputeMS float64 `json:"compute_ms"`
}

// Scores answers rerank; Scores[i] belongs to documents[i].
type Scores struct {
	ID     string    `json:"id"`
	Scores []float64 `json:"scores"`
	Usage  Usage     `json:"usage"`
	Timing OpTimes   `json:"timing"`
}

// Segment is one timestamped piece of a transcript.
type Segment struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
	// Words is null unless word timestamps were asked for.
	Words []Word `json:"words"`
}

// Word is one timestamped word of a segment.
type Word struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
}

// ImageProgress reports one denoising step.
type ImageProgress struct {
	ID    string `json:"id"`
	Image int    `json:"image"`
	Step  int    `json:"step"`
	Steps int    `json:"steps"`
}

// ImageFile is one generated picture inside the media directory.
type ImageFile struct {
	Path   string `json:"path"`
	Width  int    `json:"width"`
	Height int    `json:"height"`
	Seed   int64  `json:"seed"`
	Bytes  int64  `json:"bytes"`
}

// Images is the terminal frame of generate_image.
type Images struct {
	ID     string      `json:"id"`
	Images []ImageFile `json:"images"`
	Timing OpTimes     `json:"timing"`
}

// Transcript answers transcribe.
type Transcript struct {
	ID        string    `json:"id"`
	Text      string    `json:"text"`
	Language  *string   `json:"language"`
	DurationS float64   `json:"duration_s"`
	Segments  []Segment `json:"segments"`
	Timing    OpTimes   `json:"timing"`
}

// SeparatedSource is one speaker's WAV file inside the media directory.
type SeparatedSource struct {
	Speaker       int     `json:"speaker"`
	Path          string  `json:"path"`
	Samples       int64   `json:"samples"`
	Bytes         int64   `json:"bytes"`
	RMS           float64 `json:"rms"`
	ActiveSeconds float64 `json:"active_seconds"`
}

// OverlapSegment is a stretch of audio in which two voices spoke at once.
type OverlapSegment struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

// Overlap is the overlap verdict of a separation. Detected and MedianCorrelation are nil when there was nothing to judge.
type Overlap struct {
	Detected          *bool            `json:"detected"`
	Basis             string           `json:"basis"`
	Segments          []OverlapSegment `json:"segments"`
	OverlapSeconds    float64          `json:"overlap_seconds"`
	BothActiveSeconds float64          `json:"both_active_seconds"`
	MedianCorrelation *float64         `json:"median_correlation"`
}

// Separated is the terminal frame of separate.
type Separated struct {
	ID         string            `json:"id"`
	Sources    []SeparatedSource `json:"sources"`
	SampleRate int               `json:"sample_rate"`
	Format     string            `json:"format"`
	DurationS  float64           `json:"duration_s"`
	Gain       float64           `json:"gain"`
	Overlap    Overlap           `json:"overlap"`
	Usage      AudioUsage        `json:"usage"`
	Timing     OpTimes           `json:"timing"`
}

// AudioUsage is the audio processed by a separate op, for billing.
type AudioUsage struct {
	AudioSeconds float64 `json:"audio_seconds"`
}

// AudioStart opens a streamed speak reply; the file only ever grows.
type AudioStart struct {
	ID           string `json:"id"`
	Path         string `json:"path"`
	SampleRate   int    `json:"sample_rate"`
	Channels     int    `json:"channels"`
	SampleFormat string `json:"sample_format"`
}

// AudioChunk says bytes [Offset, Offset+Length) of the AudioStart file are final.
type AudioChunk struct {
	ID      string `json:"id"`
	Seq     int    `json:"seq"`
	Offset  int64  `json:"offset"`
	Length  int64  `json:"length"`
	Samples int    `json:"samples"`
}

// AudioEnd is the terminal frame of speak.
type AudioEnd struct {
	ID         string  `json:"id"`
	Path       string  `json:"path"`
	Format     string  `json:"format"`
	SampleRate int     `json:"sample_rate"`
	Samples    int64   `json:"samples"`
	Bytes      int64   `json:"bytes"`
	DurationS  float64 `json:"duration_s"`
	Chars      int     `json:"chars"`
	Timing     OpTimes `json:"timing"`
	RTF        float64 `json:"rtf"`
}

// Cancelled is the terminal frame of a cancelled non-generate op.
type Cancelled struct {
	ID string `json:"id"`
}

type Bye struct{}

type Fatal struct {
	Message string `json:"message"`
}

func (Ready) eventName() string         { return EvReady }
func (Standby) eventName() string       { return EvStandby }
func (Refused) eventName() string       { return EvRefused }
func (Accepted) eventName() string      { return EvAccepted }
func (ErrorEvent) eventName() string    { return EvError }
func (Step) eventName() string          { return EvStep }
func (Stats) eventName() string         { return EvStats }
func (Result) eventName() string        { return EvResult }
func (Bye) eventName() string           { return EvBye }
func (Embeddings) eventName() string    { return EvEmbeddings }
func (Scores) eventName() string        { return EvScores }
func (Transcript) eventName() string    { return EvTranscript }
func (ImageProgress) eventName() string { return EvImageProgress }
func (Images) eventName() string        { return EvImages }
func (Separated) eventName() string     { return EvSeparated }
func (AudioStart) eventName() string    { return EvAudioStart }
func (AudioChunk) eventName() string    { return EvAudioChunk }
func (AudioEnd) eventName() string      { return EvAudioEnd }
func (Cancelled) eventName() string     { return EvCancelled }
func (Fatal) eventName() string         { return EvFatal }

// DecodeEvent parses one frame payload. Unknown event names yield (nil, nil) so callers can
// ignore them as the protocol requires.
func DecodeEvent(payload []byte) (Event, error) {
	var head struct {
		Ev string `json:"ev"`
	}
	if name, ok := peekEventName(payload); ok {
		head.Ev = name
	} else if err := json.Unmarshal(payload, &head); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrMalformed, err)
	}
	var (
		ev  Event
		err error
	)
	switch head.Ev {
	case EvReady:
		ev, err = decodeAs[Ready](payload)
	case EvStandby:
		ev, err = decodeAs[Standby](payload)
	case EvRefused:
		ev, err = decodeAs[Refused](payload)
	case EvAccepted:
		ev, err = decodeAs[Accepted](payload)
	case EvError:
		ev, err = decodeAs[ErrorEvent](payload)
	case EvStep:
		if step, ok := decodeStepFast(payload); ok {
			ev = step
		} else {
			ev, err = decodeAs[Step](payload)
		}
	case EvStats:
		ev, err = decodeAs[Stats](payload)
	case EvResult:
		ev, err = decodeAs[Result](payload)
	case EvEmbeddings:
		ev, err = decodeAs[Embeddings](payload)
	case EvScores:
		ev, err = decodeAs[Scores](payload)
	case EvTranscript:
		ev, err = decodeAs[Transcript](payload)
	case EvAudioStart:
		ev, err = decodeAs[AudioStart](payload)
	case EvAudioChunk:
		ev, err = decodeAs[AudioChunk](payload)
	case EvAudioEnd:
		ev, err = decodeAs[AudioEnd](payload)
	case EvImageProgress:
		ev, err = decodeAs[ImageProgress](payload)
	case EvImages:
		ev, err = decodeAs[Images](payload)
	case EvSeparated:
		ev, err = decodeAs[Separated](payload)
	case EvCancelled:
		ev, err = decodeAs[Cancelled](payload)
	case EvTranscriptReady:
		ev, err = decodeAs[TranscriptReady](payload)
	case EvTranscriptDelta:
		ev, err = decodeAs[TranscriptDelta](payload)
	case EvTranscriptTurn:
		ev, err = decodeAs[TranscriptTurn](payload)
	case EvTranscriptEnd:
		ev, err = decodeAs[TranscriptEnd](payload)
	case EvBye:
		ev = Bye{}
	case EvFatal:
		ev, err = decodeAs[Fatal](payload)
	default:
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("%w: %s event: %w", ErrMalformed, head.Ev, err)
	}
	return ev, nil
}

func decodeAs[T Event](payload []byte) (Event, error) {
	var v T
	if err := json.Unmarshal(payload, &v); err != nil {
		return nil, err
	}
	return v, nil
}

// peekEventName reads the event name when "ev" is the first key of the frame and its value is a plain
// string, which is how the engine writes every frame. Anything else returns false and takes the full parse.
func peekEventName(payload []byte) (string, bool) {
	rest, ok := skipLiteral(payload, `{`)
	if !ok {
		return "", false
	}
	if rest, ok = skipLiteral(rest, `"ev"`); !ok {
		return "", false
	}
	if rest, ok = skipLiteral(rest, `:`); !ok {
		return "", false
	}
	rest = bytes.TrimLeft(rest, " ")
	if len(rest) == 0 || rest[0] != '"' {
		return "", false
	}
	rest = rest[1:]
	end := bytes.IndexByte(rest, '"')
	if end < 0 || bytes.IndexByte(rest[:end], '\\') >= 0 {
		return "", false
	}
	return string(rest[:end]), true
}

// skipLiteral drops the spaces before lit and lit itself.
func skipLiteral(b []byte, lit string) ([]byte, bool) {
	b = bytes.TrimLeft(b, " ")
	if !bytes.HasPrefix(b, []byte(lit)) {
		return nil, false
	}
	return b[len(lit):], true
}
