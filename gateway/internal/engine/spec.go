package engine

import (
	"cmp"
	"encoding/json"
	"strconv"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Spec describes one engine process. Zero values mean "do not pass the flag", except SwapLimitBytes:
// --swap-limit-bytes is always passed because the engine has its own non-zero default and 0 means "not checked".
type Spec struct {
	ModelID          string
	ModelPath        string
	Socket           string
	ParentPID        int
	MemoryLimitBytes int64
	HardLimitBytes   int64
	SwapLimitBytes   int64
	KVBudgetBytes    int64
	// Sizing is --sizing (auto or fixed) and WorkingReserveBytes --working-reserve-bytes, the calibrated floor of
	// the engine's working reserve. Empty and 0 are not passed: an engine without the sizing feature refuses both.
	Sizing              string
	WorkingReserveBytes int64
	// ActivationBytesPerToken is --activation-bytes-per-token, the working memory per prompt token measured on
	// earlier runs. 0 is not passed: only an engine with the activation feature knows the option.
	ActivationBytesPerToken int64
	// Offload is --offload (on or off, as the gateway resolved it; empty is not passed) and OffloadCacheBytes
	// --offload-cache-bytes, the expert cache of a model that runs with its experts on disk. Only engines that
	// list the offload feature take them.
	Offload            string
	OffloadCacheBytes  int64
	MaxNumSeqs         int
	MaxModelLen        int
	MaxLanes           int
	PrefillBatchSize   int
	MaxDecodeStallMS   int
	CacheDir           string
	CacheDiskBytes     int64
	CacheRAMBytes      int64
	ChatTemplateKwargs json.RawMessage
	LogLevel           string
	// ComputeDtype, MoeActiveExperts and MoeRescale are the text-model options of the same names; VisionDtype is
	// the vision one. Empty and 0 are not passed, which leaves the engine default.
	ComputeDtype     string
	VisionDtype      string
	MoeActiveExperts int
	MoeRescale       string
	// Draft is --draft (off or lookup); DraftSeeded is --draft-seeded. Empty and nil are not passed.
	Draft       string
	DraftSeeded *bool
	// ThinkingBudget is --thinking-budget (auto, off or a number of tokens); nil is not passed, 0 is.
	ThinkingBudget *wire.ThinkingBudget
	// FastPath is --fast-path / --no-fast-path; nil is not passed.
	FastPath *bool
	// Vision holds the vision-kind and MTP options; unset fields are not passed.
	Vision VisionTuning
	// Kind is the explicit model kind passed as --kind; empty lets the engine detect it.
	Kind string
	// Python overrides the starter's interpreter for this engine; empty keeps the default. It is not a flag.
	Python string
	// Standby starts the process in standby mode (imports done, no model); only Socket, ParentPID, LogLevel,
	// HardLimitBytes (the ceiling for every model it will load), Sizing and Python matter then.
	Standby bool
	// Preimport lists the stacks a standby imports while it waits (see PreimportStack); standby only.
	Preimport []string
	// MediaDir is the media directory the supervisor created; set by Launch.
	MediaDir string
	Modal    ModalLimits
}

// VisionTuning are the engine options of vision models (prefill, prefix-cache checkpoints, n-gram table, MTP head).
// Empty strings, nil booleans and 0 are not passed, so the engine default applies; VisionCheckpointTokens is a
// pointer because 0 is a value (only the checkpoint at the end of a prompt). wire.TokenStepAuto in either token
// option is not passed either: it only keeps a number of the defaults from applying.
type VisionTuning struct {
	MtpSampling            string
	MtpDraftVocab          string
	MtpDepthCost           string
	MtpWideVerify          *bool
	QsaPreallocIndex       *bool
	MtpHeadPrefill         *bool
	MtpCostRecovery        *bool
	MtpWarmup              *bool
	NgramHostIds           *bool
	MtpSeeded              *bool
	VisionPrefillPlain     *bool
	NgramReadahead         *bool
	NgramResidentScales    *bool
	VisionPrefillTokens    wire.TokenStep
	VisionCheckpointTokens *wire.TokenStep
	VisionPrefillRows      int
	FastPathDecode         *bool
	FastPathHyper          *bool
	DecodeEvalStride       wire.TokenStep
}

// Over returns t with every unset field taken from d.
func (t VisionTuning) Over(d VisionTuning) VisionTuning {
	return VisionTuning{
		MtpSampling: cmp.Or(t.MtpSampling, d.MtpSampling), MtpDraftVocab: cmp.Or(t.MtpDraftVocab, d.MtpDraftVocab),
		MtpWideVerify: cmp.Or(t.MtpWideVerify, d.MtpWideVerify), QsaPreallocIndex: cmp.Or(t.QsaPreallocIndex, d.QsaPreallocIndex),
		MtpHeadPrefill: cmp.Or(t.MtpHeadPrefill, d.MtpHeadPrefill), MtpCostRecovery: cmp.Or(t.MtpCostRecovery, d.MtpCostRecovery), MtpWarmup: cmp.Or(t.MtpWarmup, d.MtpWarmup), NgramHostIds: cmp.Or(t.NgramHostIds, d.NgramHostIds), MtpDepthCost: cmp.Or(t.MtpDepthCost, d.MtpDepthCost), MtpSeeded: cmp.Or(t.MtpSeeded, d.MtpSeeded), VisionPrefillPlain: cmp.Or(t.VisionPrefillPlain, d.VisionPrefillPlain),
		NgramReadahead: cmp.Or(t.NgramReadahead, d.NgramReadahead), NgramResidentScales: cmp.Or(t.NgramResidentScales, d.NgramResidentScales),
		VisionPrefillTokens:    cmp.Or(t.VisionPrefillTokens, d.VisionPrefillTokens),
		VisionCheckpointTokens: cmp.Or(t.VisionCheckpointTokens, d.VisionCheckpointTokens),
		VisionPrefillRows:      cmp.Or(t.VisionPrefillRows, d.VisionPrefillRows),
		FastPathDecode:         cmp.Or(t.FastPathDecode, d.FastPathDecode),
		FastPathHyper:          cmp.Or(t.FastPathHyper, d.FastPathHyper),
		DecodeEvalStride:       cmp.Or(t.DecodeEvalStride, d.DecodeEvalStride),
	}
}

// ModalLimits are the per-request limits of the non-chat kinds; 0 keeps the engine default.
type ModalLimits struct {
	MaxBatch        int
	MaxInputTokens  int
	MaxImages       int
	MaxImagePixels  int64
	MaxImageBytes   int64
	VisionMaxPixels int64
	MaxAudioSeconds int
	MaxAudioBytes   int64
	MaxVideoBytes   int64
	MaxTTSChars     int
	// SeparationWindowBytes is the working memory of one pass of a separation model; 0 lets the engine derive it.
	SeparationWindowBytes int64
}

// optLogLevel belongs to the process command line; a standby engine already has it and refuses it in a load.
const optLogLevel = "log_level"

// option is one engine setting in the form both the command line and the load frame take.
type option struct {
	// name is the long flag without the dashes, with underscores (the load frame key).
	name string
	num  int64
	text string
	raw  json.RawMessage
	// flag is set for a boolean option: --name when true, --no-name when false, a JSON boolean in the load frame.
	boolean *bool
}

func (o option) flag() string {
	name := "--" + strings.ReplaceAll(o.name, "_", "-")
	if o.boolean != nil && !*o.boolean {
		return "--no-" + name[2:]
	}
	return name
}

// options lists the settings that are set; swap_limit_bytes is always there. Cache settings only count with a cache dir.
func (s Spec) options() []option {
	var out []option
	num := func(name string, v int64) {
		if v > 0 {
			out = append(out, option{name: name, num: v})
		}
	}
	text := func(name, v string) {
		if v != "" {
			out = append(out, option{name: name, text: v})
		}
	}
	num("memory_limit_bytes", s.MemoryLimitBytes)
	num("hard_limit_bytes", s.HardLimitBytes)
	out = append(out, option{name: "swap_limit_bytes", num: max(s.SwapLimitBytes, 0)})
	num("kv_budget_bytes", s.KVBudgetBytes)
	text("sizing", s.Sizing)
	text("offload", s.Offload)
	num("offload_cache_bytes", s.OffloadCacheBytes)
	num("working_reserve_bytes", s.WorkingReserveBytes)
	num("activation_bytes_per_token", s.ActivationBytesPerToken)
	num("max_num_seqs", int64(s.MaxNumSeqs))
	num("max_model_len", int64(s.MaxModelLen))
	num("max_lanes", int64(s.MaxLanes))
	num("prefill_batch_size", int64(s.PrefillBatchSize))
	num("max_decode_stall_ms", int64(s.MaxDecodeStallMS))
	if s.CacheDir != "" {
		text("cache_dir", s.CacheDir)
		// The disk tier is on when cache_dir is set and the size is above 0, so 0 is sent explicitly.
		out = append(out, option{name: "cache_disk_bytes", num: max(s.CacheDiskBytes, 0)})
		num("cache_ram_bytes", s.CacheRAMBytes)
	}
	if len(s.ChatTemplateKwargs) > 0 {
		out = append(out, option{name: "chat_template_kwargs", raw: s.ChatTemplateKwargs})
	}
	text("compute_dtype", s.ComputeDtype)
	text("vision_dtype", s.VisionDtype)
	num("moe_active_experts", int64(s.MoeActiveExperts))
	text("moe_rescale", s.MoeRescale)
	text("draft", s.Draft)
	if s.DraftSeeded != nil {
		out = append(out, option{name: "draft_seeded", boolean: s.DraftSeeded})
	}
	if b := s.ThinkingBudget; b != nil {
		// A word goes as text (a JSON string in the load frame), a number of tokens as a number.
		out = append(out, option{name: "thinking_budget", num: max(int64(*b), 0), text: b.Word()})
	}
	flag := func(name string, v *bool) {
		if v != nil {
			out = append(out, option{name: name, boolean: v})
		}
	}
	flag("fast_path", s.FastPath)
	v := s.Vision
	text("mtp_sampling", v.MtpSampling)
	text("mtp_draft_vocab", v.MtpDraftVocab)
	flag("mtp_wide_verify", v.MtpWideVerify)
	flag("qsa_prealloc_index", v.QsaPreallocIndex)
	flag("mtp_head_prefill", v.MtpHeadPrefill)
	flag("mtp_cost_recovery", v.MtpCostRecovery)
	text("mtp_depth_cost", v.MtpDepthCost)
	flag("mtp_warmup", v.MtpWarmup)
	flag("ngram_host_ids", v.NgramHostIds)
	flag("mtp_seeded", v.MtpSeeded)
	flag("vision_prefill_plain", v.VisionPrefillPlain)
	flag("ngram_readahead", v.NgramReadahead)
	flag("ngram_resident_scales", v.NgramResidentScales)
	flag("fast_path_decode", v.FastPathDecode)
	flag("fast_path_hyper", v.FastPathHyper)
	if v.DecodeEvalStride.Explicit() {
		num("decode_eval_stride", int64(v.DecodeEvalStride))
	}
	if v.VisionPrefillTokens.Explicit() {
		num("vision_prefill_tokens", int64(v.VisionPrefillTokens))
	}
	num("vision_prefill_rows", int64(v.VisionPrefillRows))
	if c := v.VisionCheckpointTokens; c != nil && *c != wire.TokenStepAuto {
		out = append(out, option{name: "vision_checkpoint_tokens", num: int64(*c)})
	}
	text(optLogLevel, s.LogLevel)
	text("kind", s.Kind)
	text("media_dir", s.MediaDir)
	m := s.Modal
	num("max_batch", int64(m.MaxBatch))
	num("max_input_tokens", int64(m.MaxInputTokens))
	num("max_images", int64(m.MaxImages))
	num("max_image_pixels", m.MaxImagePixels)
	num("max_image_bytes", m.MaxImageBytes)
	num("vision_max_pixels", m.VisionMaxPixels)
	num("max_audio_seconds", int64(m.MaxAudioSeconds))
	num("max_audio_bytes", m.MaxAudioBytes)
	num("max_video_bytes", m.MaxVideoBytes)
	num("max_tts_chars", int64(m.MaxTTSChars))
	num("separation_window_bytes", m.SeparationWindowBytes)
	return out
}

// Args renders the engine command line (without the interpreter and "-m silica_engine"). A standby spec
// renders the standby form: only the socket, the parent, the log level and the hard limit ceiling.
func (s Spec) Args() []string {
	args := []string{"--socket", s.Socket, "--parent-pid", strconv.Itoa(s.ParentPID)}
	if s.Standby {
		args = append(args, "--standby")
		if s.LogLevel != "" {
			args = append(args, "--log-level", s.LogLevel)
		}
		if s.HardLimitBytes > 0 {
			args = append(args, "--hard-limit-bytes", strconv.FormatInt(s.HardLimitBytes, 10))
		}
		if s.Sizing != "" {
			args = append(args, "--sizing", s.Sizing)
		}
		if len(s.Preimport) > 0 {
			args = append(args, "--preimport", strings.Join(s.Preimport, ","))
		}
		return args
	}
	args = append(args, "--model", s.ModelPath)
	for _, o := range s.options() {
		switch {
		case o.boolean != nil:
			args = append(args, o.flag())
		case o.raw != nil:
			args = append(args, o.flag(), string(o.raw))
		case o.text != "":
			args = append(args, o.flag(), o.text)
		default:
			args = append(args, o.flag(), strconv.FormatInt(o.num, 10))
		}
	}
	return args
}

// LoadFrame renders the load op that gives a standby engine this spec: the settings of the command line as
// JSON keys (without the log level), numbers as numbers and chat_template_kwargs as an object. The socket and parent pid were fixed
// when the standby started and are not part of it.
func (s Spec) LoadFrame() ([]byte, error) {
	frame := map[string]any{"op": wire.OpLoad, "model": s.ModelPath}
	for _, o := range s.options() {
		if o.name == optLogLevel {
			continue
		}
		switch {
		case o.boolean != nil:
			frame[o.name] = *o.boolean
		case o.raw != nil:
			frame[o.name] = o.raw
		case o.text != "":
			frame[o.name] = o.text
		default:
			frame[o.name] = o.num
		}
	}
	return json.Marshal(frame)
}
