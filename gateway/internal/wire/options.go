package wire

import "slices"

// Values of --compute-dtype and --vision-dtype.
const (
	DtypeNative  = "native"
	DtypeFloat16 = "float16"
	DtypeAuto    = "auto"
)

// Values of --moe-rescale.
const (
	MoeRescaleNone       = "none"
	MoeRescaleTokenAlpha = "token-alpha"
)

// Values of --draft.
const (
	DraftOff    = "off"
	DraftLookup = "lookup"
)

// Values of --mtp-sampling.
const (
	MtpSamplingSpeculative = "speculative"
	MtpSamplingMatch       = "match"
)

// Values of --mtp-draft-vocab.
const (
	MtpDraftVocabFull  = "full"
	MtpDraftVocabShort = "short"
)

// Values of --mtp-depth-cost.
const (
	MtpDepthCostPerWidth = "per_width"
	MtpDepthCostLegacy   = "legacy"
)

// Ranges of the integer vision options (options.py MIN_/MAX_ constants). vision_checkpoint_tokens also takes 0.
const (
	MinVisionPrefillTokens    = 64
	MaxVisionPrefillTokens    = 32768
	MinVisionCheckpointTokens = 8
	MaxVisionCheckpointTokens = 1 << 20
	MinVisionPrefillRows      = 1
	// MinDecodeEvalStride is the smallest decode_eval_stride (layers between hand-offs of queued GPU work).
	MinDecodeEvalStride = 1
	// AutoDecodeEvalStride is what `auto` is (decode_options.py AUTO_EVAL_STRIDE): the stride of mlx-vlm itself.
	AutoDecodeEvalStride = 1
)

// Defaults of the engine for the options above; an unset option behaves as these.
const (
	DefaultComputeDtype = DtypeAuto
	DefaultVisionDtype  = DtypeAuto
	DefaultMoeRescale   = MoeRescaleNone
	// DefaultDraft is the engine's --draft default; the engine is the source (config.py DEFAULT_DRAFT).
	DefaultDraft = DraftLookup
	// DefaultDraftSeeded is the engine's --draft-seeded default.
	DefaultDraftSeeded = false

	// Defaults of the MTP, vision-prefill and fast-path options (options.py, mtp_options.py, config.py).
	DefaultMtpSampling         = MtpSamplingSpeculative
	DefaultMtpDraftVocab       = MtpDraftVocabFull
	DefaultMtpWideVerify       = true
	DefaultQsaPreallocIndex    = true
	DefaultMtpHeadPrefill      = true
	DefaultMtpCostRecovery     = true
	DefaultMtpDepthCost        = MtpDepthCostPerWidth
	DefaultMtpWarmup           = true
	DefaultNgramHostIds        = true
	DefaultMtpSeeded           = true
	DefaultVisionPrefillPlain  = true
	DefaultNgramReadahead      = true
	DefaultNgramResidentScales = true
	DefaultFastPath            = true
	DefaultFastPathDecode      = true
	DefaultFastPathHyper       = true
	DefaultVisionPrefillRows   = 2

	// DefaultVisionPrefillTokens and DefaultVisionCheckpointTokens are what `auto` (the default of both options)
	// gives an engine with room: the prefill step is lowered from it to what the working memory holds, the
	// checkpoint spacing is used as is. An engine without FeatureActivation always uses these numbers.
	DefaultVisionPrefillTokens    = 2048
	DefaultVisionCheckpointTokens = 2048
)

// Values of the offload option: experts of a mixture-of-experts model on disk behind a cache in memory.
const (
	// OffloadAuto turns it on only for a model that does not fit under its limit with the smallest KV budget.
	OffloadAuto = "auto"
	OffloadOn   = "on"
	OffloadOff  = "off"
	// DefaultOffload is the engine's --offload default and what an unset option means.
	DefaultOffload = OffloadAuto
)

// OffloadModes lists the values --offload takes.
var OffloadModes = []string{OffloadAuto, OffloadOn, OffloadOff}

// ValidOffload reports whether v is an offload mode.
func ValidOffload(v string) bool { return slices.Contains(OffloadModes, v) }

// Dtypes lists the values --compute-dtype and --vision-dtype take.
var Dtypes = []string{DtypeNative, DtypeFloat16, DtypeAuto}

// MoeRescaleModes lists the values --moe-rescale takes.
var MoeRescaleModes = []string{MoeRescaleNone, MoeRescaleTokenAlpha}

// DraftModes lists the values --draft takes.
var DraftModes = []string{DraftOff, DraftLookup}

// MtpSamplingModes lists the values --mtp-sampling takes.
var MtpSamplingModes = []string{MtpSamplingSpeculative, MtpSamplingMatch}

// MtpDraftVocabModes lists the values --mtp-draft-vocab takes.
var MtpDraftVocabModes = []string{MtpDraftVocabFull, MtpDraftVocabShort}

// MtpDepthCostModes lists the values --mtp-depth-cost takes.
var MtpDepthCostModes = []string{MtpDepthCostPerWidth, MtpDepthCostLegacy}

// ValidMtpDepthCost reports whether v is an MTP depth cost mode.
func ValidMtpDepthCost(v string) bool { return slices.Contains(MtpDepthCostModes, v) }

// ValidMtpSampling reports whether v is an MTP sampling mode.
func ValidMtpSampling(v string) bool { return slices.Contains(MtpSamplingModes, v) }

// ValidMtpDraftVocab reports whether v is an MTP draft vocabulary mode.
func ValidMtpDraftVocab(v string) bool { return slices.Contains(MtpDraftVocabModes, v) }

// ValidDraft reports whether v is a draft mode.
func ValidDraft(v string) bool { return slices.Contains(DraftModes, v) }

// ValidDtype reports whether v is a dtype mode.
func ValidDtype(v string) bool { return slices.Contains(Dtypes, v) }

// ValidMoeRescale reports whether v is a rescale mode.
func ValidMoeRescale(v string) bool { return slices.Contains(MoeRescaleModes, v) }
