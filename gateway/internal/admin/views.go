package admin

import (
	"cmp"
	"encoding/json"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// ModelView is the admin representation of a model.
type ModelView struct {
	ID        string   `json:"id"`
	Path      string   `json:"path"`
	Aliases   []string `json:"aliases"`
	Source    string   `json:"source"`
	State     string   `json:"state"`
	Pinned    bool     `json:"pinned"`
	IsDefault bool     `json:"is_default"`
	// DefaultFor lists the kinds this model is the default for: chat, vision, embedding, rerank, asr, tts, image, separation.
	DefaultFor []string `json:"default_for"`
	// InterpreterSetting is the setting that picks the engine interpreter: models[].python, engine.python_by_kind.<kind> or engine.python.
	InterpreterSetting string  `json:"interpreter_setting"`
	Error              *string `json:"error"`
	// UnavailableReason is why a model in state "unavailable" cannot be loaded (same text as Error); null otherwise.
	UnavailableReason *string `json:"unavailable_reason"`
	WeightsBytes      int64   `json:"weights_bytes"`
	FootprintBytes    int64   `json:"footprint_bytes"`
	ReservedBytes     int64   `json:"reserved_bytes"`
	// FootprintActualBytes, SwappedBytes and HardLimitBytes describe the running engine; 0 when none runs.
	FootprintActualBytes int64 `json:"footprint_actual_bytes"`
	SwappedBytes         int64 `json:"swapped_bytes"`
	// HardLimitBytes is the kernel limit in force on the process: its standby tier's ceiling when it started as a
	// standby, else OwnHardLimitBytes. SoftLimitBytes is the memory limit the engine enforces itself.
	HardLimitBytes int64 `json:"hard_limit_bytes"`
	SoftLimitBytes int64 `json:"soft_limit_bytes"`
	// KernelLimitBytes is HardLimitBytes under a name that cannot be mistaken for the model's own limit.
	KernelLimitBytes int64 `json:"kernel_limit_bytes"`
	// OwnHardLimitBytes is the hard limit the model's own size calls for (the same figure as footprint_bytes).
	OwnHardLimitBytes int64 `json:"own_hard_limit_bytes"`
	KVBudgetBytes     int64 `json:"kv_budget_bytes"`
	// OverheadBytes is footprint_bytes less weights_bytes and kv_budget_bytes; KVSequences is the number of
	// parallel sequences the KV budget is sized for.
	OverheadBytes int64 `json:"overhead_bytes"`
	KVSequences   int   `json:"kv_sequences"`
	MaxModelLen   int   `json:"max_model_len"`
	MaxNumSeqs    int   `json:"max_num_seqs"`
	// Options are the dtype and mixture-of-experts options of the engine, with the engine defaults filled in
	// where nothing is set; Set lists the ones that are passed to the engine.
	Options    EngineOptionsView `json:"engine_options"`
	IdleTTLMS  int64             `json:"idle_ttl_ms"`
	LoadedAt   *time.Time        `json:"loaded_at"`
	LastUsedAt *time.Time        `json:"last_used_at"`
	LoadMS     float64           `json:"load_ms"`
	Inflight   int               `json:"inflight"`
	// LiveSessions is the number of live transcription sockets open on the model; they hold no lease while idle,
	// so they are not part of inflight.
	LiveSessions    int                 `json:"live_sessions"`
	Waiting         int                 `json:"waiting"`
	TokensPerSecond float64             `json:"tokens_per_second"`
	Capabilities    models.Capabilities `json:"capabilities"`
	// Kind is chat, vision, embedding, rerank, asr, tts, image, separation, or unknown until the model is configured with a
	// kind or loaded once; Modality is the capability object the engine reported (null before the first load).
	Kind     string             `json:"kind"`
	Modality *wire.Capabilities `json:"modality"`
	Engine   json.RawMessage    `json:"engine"`
}

// EngineOptionsView shows the effective dtype and mixture-of-experts options of a model.
type EngineOptionsView struct {
	ComputeDtype string `json:"compute_dtype"`
	VisionDtype  string `json:"vision_dtype"`
	// MoeActiveExperts is null while the model runs with the number of experts it was trained with.
	MoeActiveExperts *int   `json:"moe_active_experts"`
	MoeRescale       string `json:"moe_rescale"`
	Draft            string `json:"draft"`
	DraftSeeded      bool   `json:"draft_seeded"`
	// ThinkingBudget is the model's reasoning budget: a number of tokens, "auto" or "off"; null while none is
	// set, and the engine then uses auto.
	ThinkingBudget *wire.ThinkingBudget `json:"thinking_budget"`
	// FastPath and the fields below are the effective values of the fast-path, MTP and vision options; the engine
	// default stands in for what is not set. Set tells which are passed.
	FastPath            bool   `json:"fast_path"`
	MtpSampling         string `json:"mtp_sampling"`
	MtpDraftVocab       string `json:"mtp_draft_vocab"`
	MtpDepthCost        string `json:"mtp_depth_cost"`
	MtpWideVerify       bool   `json:"mtp_wide_verify"`
	QsaPreallocIndex    bool   `json:"qsa_prealloc_index"`
	MtpHeadPrefill      bool   `json:"mtp_head_prefill"`
	MtpCostRecovery     bool   `json:"mtp_cost_recovery"`
	MtpWarmup           bool   `json:"mtp_warmup"`
	NgramHostIds        bool   `json:"ngram_host_ids"`
	MtpSeeded           bool   `json:"mtp_seeded"`
	VisionPrefillPlain  bool   `json:"vision_prefill_plain"`
	NgramReadahead      bool   `json:"ngram_readahead"`
	NgramResidentScales bool   `json:"ngram_resident_scales"`
	// NgramScalesBytes is the size of the n-gram scales (0 while unknown: the option is then not resolved);
	// NgramResidentScalesAuto is true when the gateway chose the value above.
	NgramScalesBytes        int64 `json:"ngram_scales_bytes"`
	NgramResidentScalesAuto bool  `json:"ngram_resident_scales_auto"`
	// Offload is how the experts of a mixture-of-experts model are held on its next load: "on" (on disk behind a
	// cache of OffloadCacheBytes) or "off"; for a model without experts that can stay on disk it is "off" with
	// OffloadAvailable false. OffloadAuto is true when the gateway chose the value.
	Offload           string `json:"offload"`
	OffloadAuto       bool   `json:"offload_auto"`
	OffloadAvailable  bool   `json:"offload_available"`
	OffloadCacheBytes int64  `json:"offload_cache_bytes"`
	// VisionPrefillTokens and VisionCheckpointTokens are the number set, or with the matching Auto field true
	// the number `auto` starts from (the engine may lower the prefill step to what its working memory holds).
	VisionPrefillTokens        int  `json:"vision_prefill_tokens"`
	VisionPrefillTokensAuto    bool `json:"vision_prefill_tokens_auto"`
	VisionCheckpointTokens     int  `json:"vision_checkpoint_tokens"`
	VisionCheckpointTokensAuto bool `json:"vision_checkpoint_tokens_auto"`
	VisionPrefillRows          int  `json:"vision_prefill_rows"`
	// FastPathDecode is the Qwen4 decode and verify pass on merged weights; DecodeEvalStride is the layers between
	// hand-offs of queued GPU work (1 while auto).
	FastPathDecode       bool `json:"fast_path_decode"`
	FastPathHyper        bool `json:"fast_path_hyper"`
	DecodeEvalStride     int  `json:"decode_eval_stride"`
	DecodeEvalStrideAuto bool `json:"decode_eval_stride_auto"`
	// Set names the options that are passed to the engine, in the engine's flag spelling.
	Set []string `json:"set"`
}

// newEngineOptionsView fills the engine defaults in for what is not set.
func newEngineOptionsView(o models.EngineOptions) EngineOptionsView {
	v := EngineOptionsView{
		ComputeDtype: cmp.Or(o.ComputeDtype, wire.DefaultComputeDtype), VisionDtype: cmp.Or(o.VisionDtype, wire.DefaultVisionDtype),
		MoeRescale: cmp.Or(o.MoeRescale, wire.DefaultMoeRescale), Set: []string{},
		Draft: cmp.Or(o.Draft, wire.DefaultDraft), DraftSeeded: wire.DefaultDraftSeeded,
	}
	if o.DraftSeeded != nil {
		v.DraftSeeded = *o.DraftSeeded
	}
	fillTuning(&v, o)
	v.NgramScalesBytes, v.NgramResidentScalesAuto = o.NgramScales.Bytes, o.NgramScales.Auto
	v.Offload, v.OffloadAuto = cmp.Or(o.Offload.Mode, wire.OffloadOff), o.Offload.Auto
	v.OffloadAvailable, v.OffloadCacheBytes = o.Offload.Mode != "", o.Offload.CacheBytes
	if o.ThinkingBudget != nil {
		budget := *o.ThinkingBudget
		v.ThinkingBudget = &budget
	}
	if o.MoeActiveExperts > 0 {
		n := o.MoeActiveExperts
		v.MoeActiveExperts = &n
	}
	t := o.Vision
	for _, opt := range []struct {
		flag string
		set  bool
	}{
		{"compute-dtype", o.ComputeDtype != ""}, {"vision-dtype", o.VisionDtype != ""},
		{"moe-active-experts", o.MoeActiveExperts > 0}, {"moe-rescale", o.MoeRescale != ""},
		{"offload", o.Offload.Mode != ""}, {"offload-cache-bytes", o.Offload.CacheBytes > 0},
		{"draft", o.Draft != ""}, {"draft-seeded", o.DraftSeeded != nil}, {"thinking-budget", o.ThinkingBudget != nil},
		{"fast-path", o.FastPath != nil}, {"mtp-sampling", t.MtpSampling != ""}, {"mtp-draft-vocab", t.MtpDraftVocab != ""}, {"mtp-depth-cost", t.MtpDepthCost != ""},
		{"mtp-wide-verify", t.MtpWideVerify != nil}, {"qsa-prealloc-index", t.QsaPreallocIndex != nil},
		{"mtp-head-prefill", t.MtpHeadPrefill != nil}, {"mtp-cost-recovery", t.MtpCostRecovery != nil}, {"mtp-warmup", t.MtpWarmup != nil}, {"ngram-host-ids", t.NgramHostIds != nil}, {"mtp-seeded", t.MtpSeeded != nil}, {"vision-prefill-plain", t.VisionPrefillPlain != nil},
		{"ngram-readahead", t.NgramReadahead != nil}, {"ngram-resident-scales", t.NgramResidentScales != nil},
		{"vision-prefill-tokens", t.VisionPrefillTokens.Explicit()},
		{"vision-checkpoint-tokens", t.VisionCheckpointTokens != nil && *t.VisionCheckpointTokens != wire.TokenStepAuto},
		{"vision-prefill-rows", t.VisionPrefillRows > 0},
		{"fast-path-decode", t.FastPathDecode != nil},
		{"fast-path-hyper", t.FastPathHyper != nil},
		{"decode-eval-stride", t.DecodeEvalStride.Explicit()},
	} {
		if opt.set {
			v.Set = append(v.Set, opt.flag)
		}
	}
	return v
}

// fillTuning sets the fast-path, MTP and vision fields of v: the option when set, else the engine default.
func fillTuning(v *EngineOptionsView, o models.EngineOptions) {
	on := func(set *bool, def bool) bool {
		if set != nil {
			return *set
		}
		return def
	}
	t := o.Vision
	v.FastPath = on(o.FastPath, wire.DefaultFastPath)
	v.MtpSampling, v.MtpDraftVocab = cmp.Or(t.MtpSampling, wire.DefaultMtpSampling), cmp.Or(t.MtpDraftVocab, wire.DefaultMtpDraftVocab)
	v.MtpWideVerify, v.QsaPreallocIndex = on(t.MtpWideVerify, wire.DefaultMtpWideVerify), on(t.QsaPreallocIndex, wire.DefaultQsaPreallocIndex)
	v.MtpHeadPrefill, v.VisionPrefillPlain = on(t.MtpHeadPrefill, wire.DefaultMtpHeadPrefill), on(t.VisionPrefillPlain, wire.DefaultVisionPrefillPlain)
	v.MtpCostRecovery, v.MtpSeeded = on(t.MtpCostRecovery, wire.DefaultMtpCostRecovery), on(t.MtpSeeded, wire.DefaultMtpSeeded)
	v.MtpDepthCost = cmp.Or(t.MtpDepthCost, wire.DefaultMtpDepthCost)
	v.MtpWarmup, v.NgramHostIds = on(t.MtpWarmup, wire.DefaultMtpWarmup), on(t.NgramHostIds, wire.DefaultNgramHostIds)
	v.NgramReadahead, v.NgramResidentScales = on(t.NgramReadahead, wire.DefaultNgramReadahead), on(t.NgramResidentScales, wire.DefaultNgramResidentScales)
	v.VisionPrefillTokens, v.VisionPrefillTokensAuto = wire.DefaultVisionPrefillTokens, true
	if t.VisionPrefillTokens.Explicit() {
		v.VisionPrefillTokens, v.VisionPrefillTokensAuto = int(t.VisionPrefillTokens), false
	}
	v.VisionPrefillRows = cmp.Or(t.VisionPrefillRows, wire.DefaultVisionPrefillRows)
	v.FastPathDecode = on(t.FastPathDecode, wire.DefaultFastPathDecode)
	v.FastPathHyper = on(t.FastPathHyper, wire.DefaultFastPathHyper)
	v.DecodeEvalStride, v.DecodeEvalStrideAuto = wire.AutoDecodeEvalStride, true
	if t.DecodeEvalStride.Explicit() {
		v.DecodeEvalStride, v.DecodeEvalStrideAuto = int(t.DecodeEvalStride), false
	}
	v.VisionCheckpointTokens, v.VisionCheckpointTokensAuto = wire.DefaultVisionCheckpointTokens, true
	if c := t.VisionCheckpointTokens; c != nil && *c != wire.TokenStepAuto {
		v.VisionCheckpointTokens, v.VisionCheckpointTokensAuto = int(*c), false
	}
}

func kindName(kind string) string {
	if kind == "" {
		return openai.KindUnknown
	}
	return kind
}

func timePtr(t time.Time) *time.Time {
	if t.IsZero() {
		return nil
	}
	return &t
}

// NewModelView converts a manager snapshot.
func NewModelView(i models.Info) ModelView {
	v := ModelView{
		ID: i.ID, Path: i.Path, Aliases: i.Aliases, Source: i.Source, State: string(i.State), Pinned: i.Pinned,
		IsDefault: i.IsDefault, InterpreterSetting: i.InterpreterSetting, DefaultFor: append([]string{}, i.DefaultFor...), WeightsBytes: i.WeightsBytes, FootprintBytes: i.FootprintBytes, ReservedBytes: i.ReservedBytes, KVBudgetBytes: i.KVBudgetBytes, OverheadBytes: i.OverheadBytes, KVSequences: i.KVSequences,
		FootprintActualBytes: i.FootprintActualBytes, SwappedBytes: i.SwappedBytes, HardLimitBytes: i.HardLimitBytes, SoftLimitBytes: i.SoftLimitBytes, KernelLimitBytes: i.HardLimitBytes, OwnHardLimitBytes: i.FootprintBytes,
		MaxModelLen: i.MaxModelLen, MaxNumSeqs: i.MaxNumSeqs, Options: newEngineOptionsView(i.Options), IdleTTLMS: i.IdleTTL.Milliseconds(),
		LoadedAt: timePtr(i.LoadedAt), LastUsedAt: timePtr(i.LastUsedAt), LoadMS: i.LoadMS, Inflight: i.Inflight,
		Waiting: i.Waiting, TokensPerSecond: i.TokensPerSecond, Capabilities: i.Capabilities, Engine: i.EngineRaw,
		Kind: kindName(i.Kind), Modality: i.Modal,
	}
	if v.Aliases == nil {
		v.Aliases = []string{}
	}
	if i.Error != "" {
		msg := i.Error
		v.Error = &msg
		if i.State == models.StateUnavailable {
			v.UnavailableReason = &msg
		}
	}
	return v
}

type MemoryView struct {
	LimitBytes           int64 `json:"limit_bytes"`
	ReservedBytes        int64 `json:"reserved_bytes"`
	EngineActiveBytes    int64 `json:"engine_active_bytes"`
	SwapLimitBytes       int64 `json:"swap_limit_bytes"`
	EngineFootprintBytes int64 `json:"engine_footprint_bytes"`
	EngineSwappedBytes   int64 `json:"engine_swapped_bytes"`
}

type TotalsView struct {
	Running               int     `json:"running"`
	Waiting               int     `json:"waiting"`
	RequestsTotal         int64   `json:"requests_total"`
	ErrorsTotal           int64   `json:"errors_total"`
	PromptTokensTotal     int64   `json:"prompt_tokens_total"`
	GenerationTokensTotal int64   `json:"generation_tokens_total"`
	TokensPerSecond       float64 `json:"tokens_per_second"`
	RequestsPerSecond     float64 `json:"requests_per_second"`
}

// Overview is GET /admin/api/overview.
type Overview struct {
	Version      string       `json:"version"`
	StartedAt    time.Time    `json:"started_at"`
	UptimeMS     int64        `json:"uptime_ms"`
	Host         sysinfo.Host `json:"host"`
	Memory       MemoryView   `json:"memory"`
	Totals       TotalsView   `json:"totals"`
	DefaultModel string       `json:"default_model"`
	AuthRequired bool         `json:"auth_required"`
}

// ModelsResponse is GET /admin/api/models.
type ModelsResponse struct {
	Models []ModelView `json:"models"`
}

// RequestsResponse is GET /admin/api/requests.
type RequestsResponse struct {
	Requests []RequestView `json:"requests"`
}

// Snapshot is the periodic SSE payload.
type Snapshot struct {
	Overview Overview    `json:"overview"`
	Models   []ModelView `json:"models"`
}

// StateResponse is the body of the 202 answers.
type StateResponse struct {
	State string `json:"state"`
}

// RescanResponse is POST /admin/api/rescan.
type RescanResponse struct {
	Added   []string `json:"added"`
	Removed []string `json:"removed"`
}

// UnloadRequest is the body of POST .../unload.
type UnloadRequest struct {
	Force bool `json:"force"`
}

// PinRequest is the body of POST .../pin.
type PinRequest struct {
	// Pinned is required: a missing or misspelled field must not silently unpin the model.
	Pinned *bool `json:"pinned"`
}

// Error codes of the admin API.
const (
	CodeNotFound     = "not_found"
	CodeBadRequest   = "bad_request"
	CodeConflict     = "conflict"
	CodeUnauthorized = "unauthorized"
	CodeInsufficient = "insufficient_memory"
	CodeInternal     = "internal"
	CodeInvalidRule  = "invalid_rule"
	// Token API codes.
	CodeInvalidTokenSpec = "invalid_token_spec"
	CodeTokenNotFound    = "token_not_found"
	CodeTokenReadOnly    = "token_read_only"
	CodeTokenRevoked     = "token_revoked"
	// CodeInvalidLimits is returned for a rejected limits change.
	CodeInvalidLimits = "invalid_limits"
)

type ErrorBody struct {
	Error ErrorDetail `json:"error"`
}

type ErrorDetail struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	// Fields names the invalid fields of a routing rule (invalid_rule only).
	Fields []routing.FieldError `json:"fields,omitempty"`
	// Details carries the numbers behind some model hub errors.
	Details *ErrorDetails `json:"details,omitempty"`
}

// ErrorDetails are the machine-readable parts of a model hub error; only the fields that apply are set.
type ErrorDetails struct {
	// NeedBytes and FreeBytes accompany insufficient_disk.
	NeedBytes *int64 `json:"need_bytes,omitempty"`
	FreeBytes *int64 `json:"free_bytes,omitempty"`
	// RetryAfterMS accompanies hub_rate_limited when the hub said how long to wait.
	RetryAfterMS *int64 `json:"retry_after_ms,omitempty"`
	// Variants accompanies variant_required and unknown_variant.
	Variants []string `json:"variants,omitempty"`
	// JobID accompanies download_in_progress.
	JobID string `json:"job_id,omitempty"`
}
