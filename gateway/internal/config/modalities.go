package config

import (
	"path/filepath"
	"slices"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Defaults of the modality routes.
const (
	DefaultBodyLimit Size = 64 * mib
	// DefaultChatBodyLimit is the body limit of /v1/chat/completions, which also carries data: URL images.
	DefaultChatBodyLimit       Size = 64 * mib
	DefaultEmbeddingsBodyLimit Size = 16 * mib
	DefaultRerankBodyLimit     Size = 16 * mib
	// DefaultTranscriptionsBodyLimit leaves room for the engine's default audio limit (100 MiB) plus multipart framing.
	DefaultTranscriptionsBodyLimit Size = 128 * mib
	// DefaultSpeechBodyLimit leaves room for an inline voice-cloning sample.
	DefaultSpeechBodyLimit Size = 16 * mib
	// DefaultVoicesBodyLimit is the body limit of a voice upload.
	DefaultVoicesBodyLimit Size = 32 * mib
	// DefaultImagesBodyLimit is the body limit of an image generation request (a prompt and a few numbers).
	DefaultImagesBodyLimit Size = 1 * mib
	// DefaultSeparationsBodyLimit leaves room for the engine's default audio limit (100 MiB) plus multipart framing.
	DefaultSeparationsBodyLimit Size = 128 * mib
	// Voice store defaults.
	DefaultVoicesPerToken     = 20
	DefaultVoiceBytesPerToken = 64 * mib
	DefaultVoiceSampleBytes   = 20 * mib
	DefaultVoiceSampleSeconds = 120.0
	// DefaultMaxItems is the default modalities.max_items (what OpenAI clients send at most).
	DefaultMaxItems = 2048
	// VoicesDirName is the voice store inside the state directory.
	VoicesDirName = "voices"
	// DefaultMediaMaxBytes is the total size of gateway-written media files per engine instance.
	DefaultMediaMaxBytes Size = 512 * mib
	// MediaDirName is the media root inside the state directory.
	MediaDirName = "media"
)

// BodyLimits are the request body limits per route family.
type BodyLimits struct {
	Default        Size `yaml:"default"`
	Chat           Size `yaml:"chat"`
	Embeddings     Size `yaml:"embeddings"`
	Rerank         Size `yaml:"rerank"`
	Transcriptions Size `yaml:"transcriptions"`
	Speech         Size `yaml:"speech"`
	Voices         Size `yaml:"voices"`
	Images         Size `yaml:"images"`
	Separations    Size `yaml:"separations"`
}

// RemoteImages configures fetching http(s) image URLs of chat requests; off by default.
type RemoteImages struct {
	Enabled      bool          `yaml:"enabled"`
	MaxBytes     Size          `yaml:"max_bytes"`
	Timeout      time.Duration `yaml:"timeout"`
	MaxRedirects int           `yaml:"max_redirects"`
}

// VisionTuning are the engine options of vision models: image prefill, prefix-cache checkpoints, the n-gram table
// and the MTP head. Unset (empty, nil, 0) is not passed, so the engine default applies. VisionCheckpointTokens is
// a pointer because 0 is a value. The field set and types match engine.VisionTuning.
type VisionTuning struct {
	// MtpSampling (speculative or match) and MtpDraftVocab (full or short) are the MTP head's modes.
	MtpSampling   string `yaml:"mtp_sampling"`
	MtpDraftVocab string `yaml:"mtp_draft_vocab"`
	// MtpDepthCost (per_width or legacy) is how the draft policy prices a pass.
	MtpDepthCost  string `yaml:"mtp_depth_cost"`
	MtpWideVerify *bool  `yaml:"mtp_wide_verify"`
	// QsaPreallocIndex, MtpHeadPrefill, MtpCostRecovery, MtpSeeded, VisionPrefillPlain, NgramReadahead and NgramResidentScales are booleans.
	QsaPreallocIndex *bool `yaml:"qsa_prealloc_index"`
	MtpHeadPrefill   *bool `yaml:"mtp_head_prefill"`
	MtpCostRecovery  *bool `yaml:"mtp_cost_recovery"`
	// MtpWarmup (compile every verify width at load) and NgramHostIds (n-gram rows of a decode step on the host) are booleans.
	MtpWarmup           *bool `yaml:"mtp_warmup"`
	NgramHostIds        *bool `yaml:"ngram_host_ids"`
	MtpSeeded           *bool `yaml:"mtp_seeded"`
	VisionPrefillPlain  *bool `yaml:"vision_prefill_plain"`
	NgramReadahead      *bool `yaml:"ngram_readahead"`
	NgramResidentScales *bool `yaml:"ngram_resident_scales"`
	// VisionPrefillTokens is auto or 64..32768; VisionCheckpointTokens is auto, 0 or 8..1048576;
	// VisionPrefillRows is at least 1. Unset and auto leave the value to the engine; auto also overrides a number
	// set in modalities.engine for one model.
	VisionPrefillTokens    wire.TokenStep  `yaml:"vision_prefill_tokens"`
	VisionCheckpointTokens *wire.TokenStep `yaml:"vision_checkpoint_tokens"`
	VisionPrefillRows      int             `yaml:"vision_prefill_rows"`
	// FastPathDecode is a boolean (Qwen4 decode and verify on the merged weights of the fast path); DecodeEvalStride
	// is auto or at least 1 (layers between hand-offs of queued work to the GPU; auto is 1 until a measurement picks
	// one). Unset and auto leave the value to the engine.
	FastPathDecode *bool `yaml:"fast_path_decode"`
	// FastPathHyper is a boolean (the hyper-connections of that pass as Metal kernels, checked at load); it is
	// independent of FastPathDecode.
	FastPathHyper    *bool          `yaml:"fast_path_hyper"`
	DecodeEvalStride wire.TokenStep `yaml:"decode_eval_stride"`
}

// ModalEngine are the engine options of the non-chat kinds; 0 keeps the engine default.
type ModalEngine struct {
	MaxBatch        int   `yaml:"max_batch"`
	MaxInputTokens  int   `yaml:"max_input_tokens"`
	MaxImages       int   `yaml:"max_images"`
	MaxImagePixels  int64 `yaml:"max_image_pixels"`
	MaxImageBytes   Size  `yaml:"max_image_bytes"`
	VisionMaxPixels int64 `yaml:"vision_max_pixels"`
	MaxAudioSeconds int   `yaml:"max_audio_seconds"`
	MaxAudioBytes   Size  `yaml:"max_audio_bytes"`
	MaxVideoBytes   Size  `yaml:"max_video_bytes"`
	MaxTTSChars     int   `yaml:"max_tts_chars"`
	// SeparationWindowBytes is the working memory of one pass of a separation model; 0 keeps the engine default.
	SeparationWindowBytes Size `yaml:"separation_window_bytes"`
	// VisionDtype (auto, float16 or native) is the default of vision models; empty keeps the engine default.
	VisionDtype string `yaml:"vision_dtype"`
	// VisionTuning is the default of vision models' prefill, checkpoint, n-gram and MTP options.
	VisionTuning `yaml:",inline"`
}

// Modalities configures the embedding, rerank, vision, speech-to-text and text-to-speech routes.
type Modalities struct {
	// MediaMaxBytes caps the gateway-written files in one engine's media directory.
	MediaMaxBytes Size         `yaml:"media_max_bytes"`
	RemoteImages  RemoteImages `yaml:"remote_images"`
	Engine        ModalEngine  `yaml:"engine"`
	Voices        Voices       `yaml:"voices"`
	// MaxItems is the most inputs of one embeddings request and documents of one rerank request; the gateway
	// splits what the model takes per engine request, so this is a gateway limit, not the model's.
	MaxItems int `yaml:"max_items"`
}

// Voices are the quotas of the stored voice samples used for voice cloning.
type Voices struct {
	// MaxPerToken is how many voices one token may keep; MaxBytesPerToken caps their total size.
	MaxPerToken      int  `yaml:"max_per_token"`
	MaxBytesPerToken Size `yaml:"max_bytes_per_token"`
	// MaxSampleBytes and MaxSampleSeconds cap one sample (the seconds only when its header states them).
	MaxSampleBytes   Size    `yaml:"max_sample_bytes"`
	MaxSampleSeconds float64 `yaml:"max_sample_seconds"`
}

func defaultBodyLimits() BodyLimits {
	return BodyLimits{
		Default: DefaultBodyLimit, Chat: DefaultChatBodyLimit, Embeddings: DefaultEmbeddingsBodyLimit,
		Rerank: DefaultRerankBodyLimit, Transcriptions: DefaultTranscriptionsBodyLimit, Speech: DefaultSpeechBodyLimit,
		Voices: DefaultVoicesBodyLimit, Images: DefaultImagesBodyLimit, Separations: DefaultSeparationsBodyLimit,
	}
}

func defaultModalities() Modalities {
	return Modalities{
		MediaMaxBytes: DefaultMediaMaxBytes, MaxItems: DefaultMaxItems,
		Voices: Voices{
			MaxPerToken: DefaultVoicesPerToken, MaxBytesPerToken: DefaultVoiceBytesPerToken,
			MaxSampleBytes: DefaultVoiceSampleBytes, MaxSampleSeconds: DefaultVoiceSampleSeconds,
		},
		RemoteImages: RemoteImages{MaxBytes: Size(media.DefaultFetchMaxBytes), Timeout: media.DefaultFetchTimeout, MaxRedirects: media.DefaultMaxRedirects},
	}
}

// VoicesDir is the voice store of the gateway.
func (c *Config) VoicesDir() string {
	if dir := c.StateDir(); dir != "" {
		return filepath.Join(dir, VoicesDirName)
	}
	return ""
}

// MediaDir is the media root of the gateway.
func (c *Config) MediaDir() string {
	if dir := c.StateDir(); dir != "" {
		return filepath.Join(dir, MediaDirName)
	}
	return ""
}

func (c *Config) validateModalities() error {
	limits := []struct {
		name string
		v    Size
	}{
		{"server.body_limits.default", c.Server.BodyLimits.Default}, {"server.body_limits.chat", c.Server.BodyLimits.Chat},
		{"server.body_limits.embeddings", c.Server.BodyLimits.Embeddings}, {"server.body_limits.rerank", c.Server.BodyLimits.Rerank},
		{"server.body_limits.transcriptions", c.Server.BodyLimits.Transcriptions}, {"server.body_limits.speech", c.Server.BodyLimits.Speech},
		{"server.body_limits.voices", c.Server.BodyLimits.Voices}, {"server.body_limits.images", c.Server.BodyLimits.Images},
		{"server.body_limits.separations", c.Server.BodyLimits.Separations},
	}
	for _, l := range limits {
		if l.v <= 0 {
			return fieldErr(l.name, "must be positive")
		}
	}
	r, e, v := c.Modalities.RemoteImages, c.Modalities.Engine, c.Modalities.Voices
	switch {
	case r.Enabled && r.MaxBytes <= 0:
		return fieldErr("modalities.remote_images.max_bytes", "must be positive")
	case r.Enabled && r.Timeout <= 0:
		return fieldErr("modalities.remote_images.timeout", "must be positive")
	case c.Modalities.MaxItems < 1:
		return fieldErr("modalities.max_items", "must be at least 1")
	case v.MaxPerToken < 0:
		return fieldErr("modalities.voices.max_per_token", "must not be negative (0 means no limit)")
	case v.MaxSampleSeconds < 0:
		return fieldErr("modalities.voices.max_sample_seconds", "must not be negative (0 means no limit)")
	case r.MaxRedirects < 0:
		return fieldErr("modalities.remote_images.max_redirects", "must not be negative")
	}
	for name, v := range map[string]int64{
		"max_batch": int64(e.MaxBatch), "max_input_tokens": int64(e.MaxInputTokens), "max_images": int64(e.MaxImages),
		"max_image_pixels": e.MaxImagePixels, "max_image_bytes": int64(e.MaxImageBytes), "vision_max_pixels": e.VisionMaxPixels,
		"max_audio_seconds": int64(e.MaxAudioSeconds), "max_audio_bytes": int64(e.MaxAudioBytes), "max_video_bytes": int64(e.MaxVideoBytes),
		"max_tts_chars": int64(e.MaxTTSChars), "separation_window_bytes": int64(e.SeparationWindowBytes),
	} {
		if v < 0 {
			return fieldErr("modalities.engine."+name, "must not be negative (0 keeps the engine default)")
		}
	}
	if err := validateVisionTuning("modalities.engine", e.VisionTuning); err != nil {
		return err
	}
	return validateVisionDtype("modalities.engine.vision_dtype", e.VisionDtype)
}

func validateKind(field, kind string) error {
	if kind == "" || kind == "auto" || wire.ValidKind(kind) {
		return nil
	}
	return fieldErr(field, "%q is not a model kind; use auto or one of %v", kind, slices.Clone(wire.ModelKinds))
}
