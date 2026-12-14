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
	SwapGrowthBytes         int64   `json:"swap_growth_bytes"`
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
	KVBudgetBasis        string `json:"kv_budget_basis"`
	KVLimitedByCap       bool   `json:"kv_limited_by_cap"`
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
