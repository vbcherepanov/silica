package engine

import (
	"encoding/json"
	"strconv"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Spec describes one engine process. Zero values mean "do not pass the flag", except SwapLimitBytes:
// --swap-limit-bytes is always passed because the engine has its own non-zero default and 0 means "not checked".
type Spec struct {
	ModelID            string
	ModelPath          string
	Socket             string
	ParentPID          int
	MemoryLimitBytes   int64
	HardLimitBytes     int64
	SwapLimitBytes     int64
	KVBudgetBytes      int64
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
	// Kind is the explicit model kind passed as --kind; empty lets the engine detect it.
	Kind string
	// Python overrides the starter's interpreter for this engine; empty keeps the default. It is not a flag.
	Python string
	// Standby starts the process in standby mode (imports done, no model); only Socket, ParentPID, LogLevel,
	// HardLimitBytes (the ceiling for every model it will load) and Python matter then.
	Standby bool
	// Preimport lists the stacks a standby imports while it waits (see PreimportStack); standby only.
	Preimport []string
	// MediaDir is the media directory the supervisor created; set by Launch.
	MediaDir string
	Modal    ModalLimits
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
