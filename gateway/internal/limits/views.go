package limits

// SwapLimitNote is the text apps show next to the swap limit.
const SwapLimitNote = "the swap limit applies only while requests are running; it does not trigger when idle"

// Applies values of the PUT/DELETE answers.
const (
	AppliesImmediate = "immediate"
	AppliesNextLoad  = "next_load"
)

// GlobalView is the "global" object of GET /admin/api/limits.
type GlobalView struct {
	MemoryLimitBytes        int64   `json:"memory_limit_bytes"`
	Source                  string  `json:"source"`
	Utilization             float64 `json:"utilization"`
	PhysicalMemoryBytes     int64   `json:"physical_memory_bytes"`
	MinimumMemoryLimitBytes int64   `json:"minimum_memory_limit_bytes"`
	SwapLimitBytes          int64   `json:"swap_limit_bytes"`
	SwapLimitSource         string  `json:"swap_limit_source"`
	// SwapGrowthBytes is the swap growth counted against the engines, the figure the limit is checked on: the
	// smaller of SwapSystemGrowthBytes, the growth of system swap since the baseline, and the growth of the
	// memory the engines hold.
	SwapGrowthBytes       int64 `json:"swap_growth_bytes"`
	SwapSystemGrowthBytes int64 `json:"swap_system_growth_bytes"`
	// SwapEnforcing is true while requests or loads are running; SwapLimitNote is the wording to show.
	SwapEnforcing          bool   `json:"swap_enforcing"`
	SwapLimitNote          string `json:"swap_limit_note"`
	RequireAvailable       bool   `json:"require_available"`
	RequireAvailableSource string `json:"require_available_source"`
	AvailableMemoryBytes   *int64 `json:"available_memory_bytes"`
	// StandbyTiers are the size classes of the standby engines: the kernel limit each is started under, how many
	// are ready, whether it is kept warm and which models it serves. Empty without standby engines.
	StandbyTiers []StandbyTierView `json:"standby_tiers"`
}

// StandbyTierView is one standby size class.
type StandbyTierView struct {
	Interpreter  string   `json:"interpreter_setting"`
	CeilingBytes int64    `json:"ceiling_bytes"`
	Ready        int      `json:"ready"`
	Held         int      `json:"held"`
	Warm         bool     `json:"warm"`
	LastUsedAt   *string  `json:"last_used_at"`
	Models       []string `json:"models"`
}

// ModelView is one element of "models" of GET /admin/api/limits.
type ModelView struct {
	ID           string `json:"id"`
	State        string `json:"state"`
	Loaded       bool   `json:"loaded"`
	WeightsBytes int64  `json:"weights_bytes"`
	Kind         string `json:"kind"`
	// KVBudgetIsScratch says kv_budget_bytes is the working-memory budget of a model without a KV cache.
	KVBudgetIsScratch bool   `json:"kv_budget_is_scratch"`
	KVBudgetBytes     int64  `json:"kv_budget_bytes"`
	KVBudgetSource    string `json:"kv_budget_source"`
	// KVBudgetBasis (only for a default budget): "ready", "config_estimate" or "constant".
	KVBudgetBasis  string `json:"kv_budget_basis"`
	KVLimitedByCap bool   `json:"kv_limited_by_cap"`
	// KVShrunkToFit is true when the derived KV budget was lowered so the model fits the global memory limit.
	KVShrunkToFit        bool   `json:"kv_shrunk_to_fit"`
	MaxNumSeqs           int    `json:"max_num_seqs"`
	MaxNumSeqsSource     string `json:"max_num_seqs_source"`
	MaxModelLen          int    `json:"max_model_len"`
	MaxModelLenSource    string `json:"max_model_len_source"`
	MemoryCapBytes       *int64 `json:"memory_cap_bytes"`
	MemoryCapSource      string `json:"memory_cap_source"`
	HardLimitBytes       int64  `json:"hard_limit_bytes"`
	MinimumBytes         int64  `json:"minimum_bytes"`
	FootprintActualBytes int64  `json:"footprint_actual_bytes"`
	ReloadRequired       bool   `json:"reload_required"`
	ActiveKVBudgetBytes  int64  `json:"active_kv_budget_bytes"`
	ActiveHardLimitBytes int64  `json:"active_hard_limit_bytes"`
	// KernelLimitBytes is the kernel limit in force on the running process: its standby tier's ceiling when it started
	// as a standby, else active_hard_limit_bytes; 0 when nothing runs.
	KernelLimitBytes int64 `json:"kernel_limit_bytes"`
	// MinimumKVBudgetBytes is the smallest KV budget an override may set (0: any budget above 0).
	MinimumKVBudgetBytes int64 `json:"minimum_kv_budget_bytes"`
	// Sizing is how the figures of the next load are derived, "auto" or "fixed", and SizingBasis from what:
	// "fixed" allowances, a "prior" from the weights and the measured runtime, or "calibrated" by an earlier load.
	// LimitKills counts the kernel kills at the limit the plan was widened for and PressureKills those put down
	// to memory pressure on the Mac.
	Sizing        string `json:"sizing"`
	SizingBasis   string `json:"sizing_basis"`
	LimitKills    int    `json:"limit_kills"`
	PressureKills int    `json:"pressure_kills"`
	// Offload is how the experts of a mixture-of-experts model are held; null for a model without experts that
	// can stay on disk, and for one whose engine cannot page them.
	Offload *OffloadView `json:"offload"`
}

// OffloadView is the "offload" object of a model: its experts on disk behind a cache in memory.
type OffloadView struct {
	// Setting is the configured mode, "auto", "on" or "off". Mode is what the next load runs with, "on" or "off",
	// and Auto true when the gateway chose it: on only for a model that does not fit its memory limit. Reason
	// says why the experts stay in memory although the setting is "on"; empty otherwise.
	Setting string `json:"setting"`
	Mode    string `json:"mode"`
	Auto    bool   `json:"auto"`
	Reason  string `json:"reason"`
	// CacheBytes is the expert cache of the next load and MinimumCacheBytes the smallest one the model runs with;
	// ResidentBytes is the weights that stay in memory besides the cache and ExpertsBytes all experts.
	// MinimumBytes is the smallest hard limit the model runs under with its experts on disk. All 0 while the
	// mode is "off", but ExpertsBytes.
	CacheBytes        int64 `json:"cache_bytes"`
	MinimumCacheBytes int64 `json:"minimum_cache_bytes"`
	ResidentBytes     int64 `json:"resident_bytes"`
	ExpertsBytes      int64 `json:"experts_bytes"`
	MinimumBytes      int64 `json:"minimum_bytes"`
	// MaxNumSeqs is the sequences one step holds with that cache: the model's max_num_seqs is lowered to it.
	// 0 while the mode is "off".
	MaxNumSeqs int `json:"max_num_seqs"`
	// SlotsPerLayer of ExpertsPerLayer experts are held per layer; FullLayers hold all their experts and
	// PagedLayers read on a miss. They are the running engine's when Active is true, else those of the plan.
	SlotsPerLayer   int `json:"slots_per_layer"`
	ExpertsPerLayer int `json:"experts_per_layer"`
	FullLayers      int `json:"full_layers"`
	PagedLayers     int `json:"paged_layers"`
	// Active is true when the running engine has its experts on disk; ActiveCacheBytes is its cache.
	Active           bool  `json:"active"`
	ActiveCacheBytes int64 `json:"active_cache_bytes"`
	// ForAvailable is true when the experts are on disk because the Mac could give this load only
	// AvailableCeilingBytes, whatever the setting and the memory limit say; WholeBytes is the smallest hard limit
	// with all experts in memory. It lasts for that load: the next one is planned afresh. Absent otherwise.
	ForAvailable          bool  `json:"for_available_memory,omitempty"`
	AvailableCeilingBytes int64 `json:"available_ceiling_bytes,omitempty"`
	WholeBytes            int64 `json:"whole_bytes,omitempty"`
	// ForSwapStop is true when the experts are on disk because the swap limit stopped this model: its load is
	// planned under SwapCeilingBytes, the memory it held less the swap growth counted against it. It lasts for
	// that load. Absent otherwise.
	ForSwapStop      bool  `json:"for_swap_stop,omitempty"`
	SwapCeilingBytes int64 `json:"swap_ceiling_bytes,omitempty"`
	// HitRate (0..1) and BytesReadPerToken are those of the running engine; null until it has served a request.
	HitRate           *float64 `json:"hit_rate"`
	BytesReadPerToken *float64 `json:"bytes_read_per_token"`
	// ReadBytesPerS is the measured read rate of the weight files; null while not measured.
	ReadBytesPerS *float64 `json:"read_bytes_per_s"`
	// TokensPerSecondCold is the generation speed with an empty cache, every expert read for every token, and
	// TokensPerSecond the estimate from the measured hit rate; each null while its inputs are not measured.
	// SpeedBasis tells where they come from: "none", "cold" (the read rate alone), "calibrated" (an earlier
	// engine) or "live" (the running one).
	TokensPerSecondCold *float64 `json:"tokens_per_second_cold"`
	TokensPerSecond     *float64 `json:"tokens_per_second"`
	SpeedBasis          string   `json:"speed_basis"`
}

// View is the answer of GET /admin/api/limits.
type View struct {
	Global GlobalView  `json:"global"`
	Models []ModelView `json:"models"`
}

// GlobalResult is the answer of PUT and DELETE /admin/api/limits/global.
type GlobalResult struct {
	Limits           GlobalView `json:"limits"`
	Applies          string     `json:"applies"`
	PendingUntilIdle bool       `json:"pending_until_idle"`
	Evicting         []string   `json:"evicting"`
}

// ModelResult is the answer of PUT and DELETE /admin/api/limits/models/{id}.
type ModelResult struct {
	Limits         ModelView `json:"limits"`
	Applies        string    `json:"applies"`
	ReloadRequired bool      `json:"reload_required"`
}
