package models

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// State is the lifecycle state of a model.
type State string

const (
	StateUnloaded State = "unloaded"
	StateLoading  State = "loading"
	StateReady    State = "ready"
	StateDraining State = "draining"
	StateStopping State = "stopping"
	StateFailed   State = "failed"
	// StateUnavailable is shown for a model that cannot be loaded at all (not supported, probe failed,
	// no weights); the entry itself stays unloaded.
	StateUnavailable State = "unavailable"
)

// AllStates lists every state, for metrics.
var AllStates = []State{StateUnloaded, StateLoading, StateReady, StateDraining, StateStopping, StateFailed}

// AutoModel is the request model name that asks the routing rules to choose; it is never a real model.
const AutoModel = "auto"

// EvictionReasonSwap labels memory evictions caused by the swap limit.
const EvictionReasonSwap = "swap"

const (
	defaultIdleCheckInterval = time.Second
	// DefaultSwapPollInterval is how often the system swap usage is sampled.
	DefaultSwapPollInterval = time.Second
	defaultAdminLoadTimeout = 15 * time.Minute
	// DefaultLoadFailThreshold is the number of consecutive failed loads after which a model's loads are held off.
	DefaultLoadFailThreshold = 2
	// DefaultLoadBackoffBase is the hold-off after the threshold is reached; every further failure doubles it.
	DefaultLoadBackoffBase = 10 * time.Second
	// DefaultLoadBackoffMax caps the hold-off.
	DefaultLoadBackoffMax = 5 * time.Minute
	// DefaultReclaimGrace is how long after an engine process has exited its memory may still be on its way back to
	// the system: a load that finds the Mac short in that time waits for the memory instead of failing.
	DefaultReclaimGrace = 30 * time.Second
	// DefaultReclaimPoll is how often a load waiting for reclaimed memory looks at the Mac's free memory again.
	DefaultReclaimPoll = 250 * time.Millisecond
	// DefaultCrashExitGrace is how long a crashed engine gets to finish exiting on its own before it is killed: only
	// then can a kernel kill at the memory limit be told from our own SIGKILL.
	DefaultCrashExitGrace = 5 * time.Second
	subscriberBuffer      = 32
)

// Launcher starts engine instances; *engine.Supervisor implements it.
type Launcher interface {
	Launch(ctx context.Context, spec engine.Spec, onStats engine.StatsHandler) (*engine.Instance, error)
}

// Warmer is implemented by launchers that keep standby engines. An interpreter is named by its path ("" = the
// default one). SetStandbyTiers gives the kernel limits the standbys of an interpreter are started under; Warm
// starts the one a model with the given hard limit would use.
type Warmer interface {
	SetStandbyTiers(python string, ceilings []int64)
	Warm(python string, hardLimit int64)
	// StandbyHeld is the number of standby processes that exist or are starting; each holds memory.
	StandbyHeld() int
	StandbyStatus() []engine.TierStatus
}

// Observer receives lifecycle measurements (implemented by the metrics package).
type Observer interface {
	LoadFinished(model string, d time.Duration, err error)
	Swap(model string)
	QueueRejected()
	// QueueWakeup counts a waiting request being woken.
	QueueWakeup()
	Stats(model string, s wire.Stats)
	MemoryEviction(reason string)
}

// NopObserver ignores every observation.
type NopObserver struct{}

func (NopObserver) LoadFinished(string, time.Duration, error) {}
func (NopObserver) Swap(string)                               {}
func (NopObserver) QueueRejected()                            {}
func (NopObserver) QueueWakeup()                              {}
func (NopObserver) Stats(string, wire.Stats)                  {}
func (NopObserver) MemoryEviction(string)                     {}

// EngineDefaults are engine settings applied when a model does not override them.
type EngineDefaults struct {
	MaxNumSeqs       int
	KVBudget         int64
	MaxLanes         int
	MaxModelLen      int
	PrefillBatchSize int
	MaxDecodeStallMS int
	CacheRAM         int64
	// ComputeDtype, VisionDtype, MoeActiveExperts and MoeRescale are not passed to the engine while empty or 0.
	ComputeDtype     string
	VisionDtype      string
	MoeActiveExperts int
	MoeRescale       string
	Draft            string
	// Offload and OffloadCache are the default expert offload: empty is auto and 0 derives the cache.
	Offload        string
	OffloadCache   int64
	DraftSeeded    *bool
	ThinkingBudget *wire.ThinkingBudget
	// FastPath and Vision are not passed to the engine while nil, empty or 0.
	FastPath *bool
	Vision   engine.VisionTuning
}

// Config configures the Manager.
type Config struct {
	MemoryLimit       int64
	SwapLimit         int64
	RequireAvailable  bool
	SwapPollInterval  time.Duration
	MinResident       time.Duration
	IdleTTL           time.Duration
	MaxQueue          int
	FallbackToDefault bool
	DefaultModel      string
	// KindDefaults are the configured default models of the kinds other than chat (kind -> model id or alias).
	KindDefaults map[string]string
	// PythonByKind are the interpreters of the kinds that do not run from the default one.
	PythonByKind      map[string]string
	ModelsDirs        []string
	Defaults          EngineDefaults
	Modal             engine.ModalLimits
	CacheDir          string
	CacheDisk         int64
	LogLevel          string
	IdleCheckInterval time.Duration
	AdminLoadTimeout  time.Duration
	// LoadFailThreshold consecutive failed loads of a model open its circuit: further requests are refused
	// with a LoadBackoffError instead of loading it again. LoadBackoffBase is the first hold-off, doubled by
	// every further failure up to LoadBackoffMax. Zero values take the Default* constants.
	LoadFailThreshold int
	LoadBackoffBase   time.Duration
	LoadBackoffMax    time.Duration
	// ReclaimGrace and ReclaimPoll bound and pace the wait of a load for the memory of an engine that has just
	// exited; CrashExitGrace is how long a crashed engine may take to exit before it is killed. Zero values take
	// the Default* constants.
	ReclaimGrace   time.Duration
	ReclaimPoll    time.Duration
	CrashExitGrace time.Duration
	// StandbyTiers caps the standby size classes per interpreter.
	StandbyTiers int
	// Sizing is how the memory figures of the engines are derived; empty is SizingFixed. SizingAuto needs
	// PhysicalMemory, the physical memory of the machine in bytes, and falls back to SizingFixed without it.
	Sizing         SizingMode
	PhysicalMemory int64
}

// Prober describes a model folder without loading it; *engine.Prober implements it.
type Prober interface {
	// Probe describes the folder; kind, when not empty, is the operator's override.
	Probe(ctx context.Context, path, kind string) (wire.ProbeResult, error)
}

// Deps are the Manager collaborators.
type Deps struct {
	// Prober, when set, is asked once per model folder what it is and what it needs; nil keeps the
	// configured kind and the *.safetensors size.
	Prober   Prober
	Launcher Launcher
	Observer Observer
	Log      *slog.Logger
	// System reads swap usage and available memory; nil disables both checks.
	System sysinfo.System
	// Disk reads the size and free space of the volume holding a directory; nil reads the real disk.
	Disk func(dir string) (sysinfo.DiskSpace, error)
	// Calibration keeps what the engines measured between runs; nil keeps it in memory only.
	Calibration *Calibration
}

// Capabilities reported by the engine for a loaded model.
type Capabilities struct {
	ChatTemplate bool `json:"chat_template"`
	Thinking     bool `json:"thinking"`
	ToolCalling  bool `json:"tool_calling"`
}

type run struct {
	inst *engine.Instance
	// drain is closed when the model is set to drain: it will stop as soon as its leases are returned.
	drain     chan struct{}
	drainOnce sync.Once
	since     time.Time
	inflight  int
	// served counts requests admitted to this run.
	served   int64
	stopping bool
	// evicted marks an engine being stopped because the swap limit was exceeded.
	evicted bool
	// hardLimit is the kernel footprint cap the engine reported in ready (0 = not installed); for an engine that
	// started as a standby it is the ceiling of its tier, above the model's own limit. softLimit is the MLX memory
	// limit the engine enforces itself.
	hardLimit int64
	softLimit int64
	// numSeqs and modelLen are the values this engine was started with.
	numSeqs  int
	modelLen int
	// kvLeased is the KV memory the requests running on this engine were admitted with.
	kvLeased int64
	// kvPlanned is the KV budget the engine was asked for and kvGranted the one it reported in ready.
	kvPlanned, kvGranted int64
	// plan is the plan of the model as it stood when this engine became ready; sizing is what it was loaded
	// with, variant the calibration key of its measurements and reserve the reserve the engine reported.
	plan    loadedPlan
	sizing  Sizing
	variant VariantKey
	reserve int64
	// activationSent is the working memory per prompt token the engine was loaded with (0: none) and
	// activationReady the value it reported in ready.
	activationSent, activationReady int64
	// offload is what the engine reported about its experts in ready; nil when it reported nothing.
	offload *wire.OffloadReport
}

type entry struct {
	spec Spec
	// ov is the runtime override layer; spec holds the configuration layer.
	ov      ModelOverride
	weights int64
	// ngramScales is the part of weights the n-gram table keeps resident as scales (from the probe; 0 when none).
	ngramScales int64
	// footWeights is the weight bytes e.footprint was planned with (weights less non-resident n-gram scales).
	footWeights int64
	// offload is the experts of the model as its probe described them (nil when it has none) and offloadFeature
	// true when the engine can keep them on disk. flags and offloadPlan are those of the plan kv and footprint
	// were made with.
	offload        *wire.ExpertLayout
	offloadFeature bool
	flags          variantFlags
	offloadPlan    offloadPlan
	// availCeiling is the memory the Mac could really give the model when its load was planned with its experts
	// on disk for that reason (0: not planned that way) and availWhole the footprint the plan would have had with
	// every expert resident. Both last for one load: setStateLocked drops them when the model holds no memory.
	availCeiling, availWhole int64
	// swapCeiling is the memory the engine of the model could keep without pushing the Mac into swap, set when
	// the swap limit stopped it (0: none). The next load plans the model under it (see noteSwapStopLocked);
	// swapLoaded is true once a load started under it, and the ceiling ends with that load: setStateLocked drops
	// both when the model holds no memory again. It is never persisted and never a user's cap.
	swapCeiling int64
	swapLoaded  bool
	kv          int64
	footprint   int64
	// loadKV is the KV memory the request that triggered the load reserves until the engine is ready.
	loadKV int64
	// sizing is what kv and footprint were planned with. idle is what the loaded model takes with no KV in use
	// and headroom the allowance on top of its need; both follow the plan until ready reports the engine's own.
	sizing         Sizing
	idle, headroom int64
	// sizingFeature is true when the probe says the engine takes the sizing options. modelKey identifies the
	// files of the folder in the calibration ("" when they could not be read) and kvLayers is the layers of its
	// config.json that hold KV (the prior until an engine reports its own count). limitKills counts the kernel kills at the limit the plan was widened for.
	sizingFeature bool
	// activationFeature is true when the probe says the engine takes activation_bytes_per_token.
	activationFeature bool
	modelKey          string
	kvLayers          int
	limitKills        int

	state   State
	err     error
	attempt uint64
	// failStreak counts consecutive failed loads; retryAt is when a request may load the model again
	// (zero: no hold-off). Both are cleared by a successful load, an admin load and a limits change.
	failStreak int
	retryAt    time.Time
	// killStreak counts consecutive kernel kills of the model's engine; it holds loads off like failStreak and is
	// cleared by a clean unload, an admin load and a limits change.
	killStreak int
	run        *run
	demand     int
	waiters    int
	loadedAt   time.Time
	lastUsed   time.Time
	loadMS     float64
	caps       Capabilities
	maxLen     int
	// kvCost is the per-token and per-sequence KV cost: from the last ready (kept across unloads), else
	// estimated from config.json when the entry was added; estLen is max_position_embeddings from that file.
	kvCost KVCost
	estLen int
	// kind and modal come from the last ready event and survive unloads, so scheduling and views
	// keep knowing them while the model is not loaded.
	kind  string
	modal *wire.Capabilities
	// probed is true when kind comes from a probe; the engine must then report the same kind.
	probed bool
	// scratch is the working memory the probe asked for beyond the weights; 0 means the default.
	scratch int64
	// unavailable is why the model cannot be loaded at all (not supported, probe failed, no weights).
	unavailable string

	cancelLoad    context.CancelFunc
	userCancelled bool

	statsRaw  json.RawMessage
	stats     *wire.Stats
	tps       float64
	prevTotal int64
	prevAt    time.Time
}

// Manager is the model registry and lifecycle engine. One mutex guards every field below;
// memory is only reserved by the Unloaded/Failed -> Loading transition under that mutex, which is
// what keeps the footprint invariant under concurrency.
type Manager struct {
	cfg  Config
	deps Deps
	log  *slog.Logger

	rootCtx    context.Context
	cancelRoot context.CancelFunc
	// measureCtx bounds the runtime measurements: Shutdown ends them before it waits for the goroutines.
	measureCtx    context.Context
	cancelMeasure context.CancelFunc
	wg            sync.WaitGroup

	mu      sync.Mutex
	entries []*entry
	byName  map[string]*entry
	// generation changes whenever the model table does: a model is registered or removed, or a rescan changed one.
	generation uint64
	// defaultSet is the explicitly chosen default of chat/vision; empty means the first usable chat or vision
	// model. kindDefaults are the explicit defaults of the other kinds.
	defaultSet   string
	kindDefaults map[string]string
	pending      []*entry
	loading      *entry
	queued       int
	// waitq lists the requests waiting for the manager, in arrival order; see wake.go.
	waitq      []*parked
	seq        uint64
	wakeups    int64
	readyEpoch uint64
	events     uint64
	peak       int64
	closing    bool
	// lastExit is when an engine process last exited: the memory of a process is returned to the system after
	// the process is gone, not with it.
	lastExit time.Time
	// warmer is the launcher's standby pool, nil when it has none; its processes are held against the limit.
	warmer Warmer
	subs   map[chan Info]struct{}

	// auto is true under automatic sizing; cal keeps the measurements, runtimes what is known about each
	// interpreter (by path) and pendingRuntimes counts the measurements still running.
	auto            bool
	cal             *Calibration
	runtimes        map[string]*runtimeState
	pendingRuntimes int
	standbyRule     engine.StandbyRule

	// Swap accounting: the system growth is max(0, swap used now - swapBaseline) and the engines' own growth is
	// max(0, ownMemoryLocked() - ownBaseline). swapGrowth is what counts against the engines: the smaller of
	// the two, since an engine cannot push out more memory than it took.
	swapBaseline, ownBaseline                   int64
	baselineSet                                 bool
	swapGrowth, swapSystemGrowth, swapOwnGrowth int64
	swapReadFailed                              bool
}

// NewManager builds a Manager over the given specs. Unknown default models are rejected.
func NewManager(cfg Config, specs []Spec, deps Deps) (*Manager, error) {
	if deps.Observer == nil {
		deps.Observer = NopObserver{}
	}
	if deps.Log == nil {
		deps.Log = slog.New(slog.DiscardHandler)
	}
	if cfg.IdleCheckInterval <= 0 {
		cfg.IdleCheckInterval = defaultIdleCheckInterval
	}
	if cfg.SwapPollInterval <= 0 {
		cfg.SwapPollInterval = DefaultSwapPollInterval
	}
	if cfg.AdminLoadTimeout <= 0 {
		cfg.AdminLoadTimeout = defaultAdminLoadTimeout
	}
	if cfg.LoadFailThreshold <= 0 {
		cfg.LoadFailThreshold = DefaultLoadFailThreshold
	}
	if cfg.LoadBackoffBase <= 0 {
		cfg.LoadBackoffBase = DefaultLoadBackoffBase
	}
	if cfg.ReclaimGrace <= 0 {
		cfg.ReclaimGrace = DefaultReclaimGrace
	}
	if cfg.ReclaimPoll <= 0 {
		cfg.ReclaimPoll = DefaultReclaimPoll
	}
	if cfg.CrashExitGrace <= 0 {
		cfg.CrashExitGrace = DefaultCrashExitGrace
	}
	if cfg.LoadBackoffMax < cfg.LoadBackoffBase {
		cfg.LoadBackoffMax = max(DefaultLoadBackoffMax, cfg.LoadBackoffBase)
	}
	root, cancel := context.WithCancel(context.Background())
	m := &Manager{
		cfg: cfg, deps: deps, log: deps.Log, rootCtx: root, cancelRoot: cancel,
		byName: make(map[string]*entry), subs: make(map[chan Info]struct{}),
		auto: cfg.Sizing == SizingAuto && cfg.PhysicalMemory > 0, cal: deps.Calibration, runtimes: make(map[string]*runtimeState),
	}
	m.measureCtx, m.cancelMeasure = context.WithCancel(root)
	if m.cal == nil {
		m.cal = OpenCalibration("", cfg.PhysicalMemory, deps.Log)
	}
	if m.auto {
		m.standbyRule = engine.StandbyRule{Physical: cfg.PhysicalMemory}
	}
	for i, pr := range m.probeAll(specs) {
		if _, err := m.add(specs[i], pr); err != nil {
			cancel()
			return nil, err
		}
	}
	m.PollSwap()
	m.defaultSet = cfg.DefaultModel
	if m.defaultSet != "" && m.byName[m.defaultSet] == nil {
		cancel()
		return nil, fmt.Errorf("default_model: %w: %q", ErrUnknownModel, m.defaultSet)
	}
	m.kindDefaults = map[string]string{}
	for kind, id := range cfg.KindDefaults {
		e := m.byName[id]
		if !wire.ValidKind(kind) || e == nil {
			cancel()
			return nil, fmt.Errorf("default_models: %w: %s: %q", ErrUnknownModel, kind, id)
		}
		m.kindDefaults[kind] = e.spec.ID
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if w, ok := m.deps.Launcher.(Warmer); ok {
		m.warmer = w
	}
	m.measureRuntimesLocked()
	if m.pendingRuntimes == 0 {
		m.warmStandbysLocked()
	}
	return m, nil
}

// StandbyOverheadBytes is what one standby engine (an interpreter with its imports, no model) holds under fixed
// sizing, and under automatic sizing while the runtime of its interpreter is not measured.
const StandbyOverheadBytes int64 = 512 << 20

// warmStandbysLocked asks a launcher with standby engines to have one ready for each default model; every load
// then keeps the pool of its own size class filled. It runs once the runtime of every interpreter is known, so
// that the size classes are not set twice.
func (m *Manager) warmStandbysLocked() {
	w := m.warmer
	if w == nil {
		return
	}
	m.updateStandbyTiersLocked()
	ids := []string{m.defaultIDLocked()}
	for _, kind := range wire.ModelKinds {
		ids = append(ids, m.defaultForKindLocked(kind))
	}
	for _, id := range ids {
		if e := m.byName[id]; e != nil && e.unavailable == "" {
			w.Warm(m.pythonFor(e.spec, kindLocked(e)), e.footprint)
		}
	}
}

// updateStandbyTiersLocked clusters the hard limits of the models of each interpreter into standby size classes.
func (m *Manager) updateStandbyTiersLocked() {
	if m.warmer == nil {
		return
	}
	limits := make(map[string][]int64)
	sizing := make(map[string]string)
	for _, e := range m.entries {
		if e.unavailable == "" {
			py := m.pythonFor(e.spec, kindLocked(e))
			limits[py] = append(limits[py], e.footprint)
			if e.sizingFeature && sizing[py] != string(SizingAuto) {
				sizing[py] = string(e.sizing.Mode())
			}
		}
	}
	sizer, _ := m.warmer.(StandbySizer)
	for py, l := range limits {
		if sizer != nil {
			// An interpreter whose engine does not list the sizing feature gets no --sizing at all.
			sizer.SetStandbySizing(py, sizing[py])
		}
		m.warmer.SetStandbyTiers(py, m.standbyRule.Tiers(l, max(m.cfg.StandbyTiers, 1)))
	}
}

// StandbyTier is one standby size class: the kernel hard limit its engines are started under, how many are ready,
// and which models it serves.
type StandbyTier struct {
	// Interpreter names the setting that picks the interpreter (never a path).
	Interpreter  string
	CeilingBytes int64
	Ready, Held  int
	LastUsed     time.Time
	// Warm is true while the class is kept filled (a model of it was loaded within engine.standby_idle).
	Warm   bool
	Models []string
}

// StandbyTiers lists the standby size classes and the models each serves; nil without standby engines.
func (m *Manager) StandbyTiers() []StandbyTier {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.warmer == nil {
		return nil
	}
	var out []StandbyTier
	for _, st := range m.warmer.StandbyStatus() {
		t := StandbyTier{CeilingBytes: st.CeilingBytes, Ready: st.Ready, Held: st.Held, LastUsed: st.LastUsed, Warm: st.Warm, Models: []string{}}
		for _, e := range m.entries {
			if e.unavailable != "" || m.pythonFor(e.spec, kindLocked(e)) != st.Python {
				continue
			}
			if t.Interpreter == "" {
				t.Interpreter = m.interpreterSetting(e.spec, kindLocked(e))
			}
			if e.footprint <= st.CeilingBytes && st.CeilingBytes <= m.standbyRule.Bound(e.footprint) {
				t.Models = append(t.Models, e.spec.ID)
			}
		}
		out = append(out, t)
	}
	return out
}

// SpecsFromConfig converts the configuration into model specs: configured/CLI models first,
// then models discovered in models_dir (skipping names that are already taken).
func SpecsFromConfig(c config.Config, probing bool) ([]Spec, error) {
	var specs []Spec
	taken := make(map[string]bool)
	for _, mc := range c.Models {
		specs = append(specs, Spec{
			ID: mc.ID, Path: mc.Path, Aliases: mc.Aliases, Source: mc.Source, Pinned: mc.Pinned, IdleTTL: mc.IdleTTL,
			MaxNumSeqs: mc.MaxNumSeqs, MaxModelLen: mc.MaxModelLen, KVBudget: int64(mc.KVBudget),
			ChatTemplateKwargs: mc.ChatTemplateKwargs.Raw(), Kind: mc.Kind, Python: mc.Python,
			ComputeDtype: mc.ComputeDtype, VisionDtype: mc.VisionDtype, MoeActiveExperts: mc.MoeActiveExperts, MoeRescale: mc.MoeRescale,
			Offload: mc.Offload, OffloadCache: int64(mc.OffloadCache),
			Draft: mc.Draft, DraftSeeded: mc.DraftSeeded, ThinkingBudget: mc.ThinkingBudget,
			FastPath: mc.FastPath, Vision: engine.VisionTuning(mc.VisionTuning),
		})
		taken[mc.ID] = true
		for _, a := range mc.Aliases {
			taken[a] = true
		}
	}
	found, err := Discover(c.ModelsDir, probing)
	if err != nil {
		return nil, err
	}
	for _, s := range found {
		if !taken[s.ID] {
			specs = append(specs, s)
			taken[s.ID] = true
		}
	}
	return specs, nil
}

// ConfigFrom derives the Manager configuration from the gateway configuration.
// physical is the physical memory of the machine in bytes (0: unknown); automatic sizing and the derived swap
// limit need it.
func ConfigFrom(c config.Config, memoryLimit, physical int64) Config {
	d := c.Engine.Defaults
	sizing := SizingFixed
	if c.AutoSizing(physical) {
		sizing = SizingAuto
	}
	return Config{
		Modal:  modalLimits(c.Modalities.Engine),
		Sizing: sizing, PhysicalMemory: physical,
		MemoryLimit: memoryLimit, SwapLimit: c.SwapLimitBytes(physical), RequireAvailable: c.Memory.RequireAvailable, MinResident: c.Swap.MinResident, IdleTTL: c.Swap.IdleTTL,
		MaxQueue: c.Server.MaxQueue, FallbackToDefault: c.Swap.FallbackToDefault, DefaultModel: c.DefaultModel, KindDefaults: c.DefaultModels, PythonByKind: c.Engine.PythonByKind, StandbyTiers: c.Engine.StandbyTiers,
		ModelsDirs: c.ModelsDir, CacheDir: c.Engine.CacheDir, CacheDisk: int64(c.Engine.CacheDisk), LogLevel: c.LogLevel,
		Defaults: EngineDefaults{
			MaxNumSeqs: d.MaxNumSeqs, KVBudget: int64(d.KVBudget), MaxLanes: d.MaxLanes, MaxModelLen: d.MaxModelLen,
			PrefillBatchSize: d.PrefillBatchSize, MaxDecodeStallMS: d.MaxDecodeStallMS, CacheRAM: int64(d.CacheRAM),
			ComputeDtype: d.ComputeDtype, VisionDtype: c.Modalities.Engine.VisionDtype,
			MoeActiveExperts: d.MoeActiveExperts, MoeRescale: d.MoeRescale, Offload: d.Offload, OffloadCache: int64(d.OffloadCache), Draft: d.Draft, DraftSeeded: d.DraftSeeded, ThinkingBudget: d.ThinkingBudget,
			FastPath: d.FastPath, Vision: engine.VisionTuning(c.Modalities.Engine.VisionTuning),
		},
	}
}

func modalLimits(e config.ModalEngine) engine.ModalLimits {
	return engine.ModalLimits{
		MaxBatch: e.MaxBatch, MaxInputTokens: e.MaxInputTokens, MaxImages: e.MaxImages,
		MaxImagePixels: e.MaxImagePixels, MaxImageBytes: int64(e.MaxImageBytes), VisionMaxPixels: e.VisionMaxPixels,
		MaxAudioSeconds: e.MaxAudioSeconds, MaxAudioBytes: int64(e.MaxAudioBytes), MaxVideoBytes: int64(e.MaxVideoBytes), MaxTTSChars: e.MaxTTSChars,
		SeparationWindowBytes: int64(e.SeparationWindowBytes),
	}
}

// probeResult is the outcome of probing one folder; res is nil when no prober is configured.
type probeResult struct {
	res *wire.ProbeResult
	err error
}

// probeAll probes every spec concurrently (the prober bounds the parallelism) without holding the mutex.
func (m *Manager) probeAll(specs []Spec) []probeResult {
	out := make([]probeResult, len(specs))
	if m.deps.Prober == nil {
		return out
	}
	var wg sync.WaitGroup
	for i, s := range specs {
		wg.Go(func() {
			kind := s.Kind
			if kind == KindAuto {
				kind = ""
			}
			// Step 1 runs under the default interpreter: kind detection needs no optional packages.
			res, err := m.deps.Prober.Probe(m.rootCtx, s.Path, kind)
			if err != nil {
				out[i].err = err
				return
			}
			// Step 2: a kind or model with an interpreter of its own is probed again there, and that verdict
			// (supported, reason, capabilities, scratch) wins because the extras are checked in that environment.
			if py := m.pythonFor(s, res.Kind); py != "" && interpreterUsable(py) {
				res, err = m.deps.Prober.Probe(engine.WithPython(m.rootCtx, py), s.Path, kind)
				if err != nil {
					out[i].err = err
					return
				}
			}
			out[i].res = &res
		})
	}
	wg.Wait()
	return out
}

// apply records what the probe learned about a folder; an unusable folder becomes unavailable, never fatal.
func (e *entry) apply(pr probeResult) {
	e.unavailable, e.ngramScales, e.sizingFeature, e.activationFeature = "", 0, false, false
	e.offload, e.offloadFeature = nil, false
	switch {
	case pr.err != nil:
		e.unavailable = redact(fmt.Sprintf("probe failed: %v", pr.err), e.spec.Path)
	case pr.res == nil:
	case !pr.res.Supported:
		e.unavailable = redact(cmp.Or(pr.res.Reason, "the engine does not support this model"), e.spec.Path)
		// What the probe saw stays visible even though the model cannot be loaded.
		if wire.ValidKind(pr.res.Kind) {
			e.kind, e.modal = pr.res.Kind, pr.res.Capabilities
		}
	default:
		e.kind, e.modal, e.probed, e.scratch = pr.res.Kind, pr.res.Capabilities, true, pr.res.ScratchBytes
		e.ngramScales = min(pr.res.NgramScalesBytes, pr.res.WeightsBytes)
		e.sizingFeature = pr.res.HasFeature(wire.FeatureSizing)
		e.activationFeature = pr.res.HasFeature(wire.FeatureActivation)
		e.offload, e.offloadFeature = pr.res.Offload, pr.res.HasFeature(wire.FeatureOffload)
	}
}

// add registers a spec; the mutex need not be held during construction.
func (m *Manager) add(s Spec, pr probeResult) (*entry, error) {
	for _, name := range append([]string{s.ID}, s.Aliases...) {
		if name == AutoModel {
			return nil, fmt.Errorf("model %q: the name %q is reserved for routing rules", s.ID, AutoModel)
		}
		if name == "" {
			return nil, fmt.Errorf("model %q: empty id or alias", s.ID)
		}
		if _, dup := m.byName[name]; dup {
			return nil, fmt.Errorf("model name %q is already registered", name)
		}
	}
	e := &entry{spec: s, state: StateUnloaded}
	e.kvCost, e.estLen = EstimateKV(s.Path)
	e.kvLayers = kvLayersOf(s.Path)
	e.apply(pr)
	m.checkInterpreter(e)
	e.weights = m.weightsOf(e, pr)
	m.identifyLocked(e)
	m.replanLocked(e)
	m.entries = append(m.entries, e)
	m.byName[s.ID] = e
	for _, a := range s.Aliases {
		m.byName[a] = e
	}
	m.generation++
	return e, nil
}

// identifyLocked computes the calibration key of the model's files; a folder that cannot be read keeps none and
// its measurements are not recorded.
func (m *Manager) identifyLocked(e *entry) {
	e.modelKey = ""
	if !m.auto || !e.sizingFeature {
		return
	}
	key, err := ModelKey(e.spec.Path)
	if err != nil {
		m.log.Warn("model files could not be identified, its measurements are not kept", slog.String("model", e.spec.ID), slog.String("error", redact(err.Error(), e.spec.Path)))
		return
	}
	e.modelKey = key
}

// weightsOf is the size of the weights: what the probe measured, else the *.safetensors files. A folder
// with neither is marked unavailable instead of being refused, since other formats are the engine's call.
func (m *Manager) weightsOf(e *entry, pr probeResult) int64 {
	if pr.res != nil && pr.res.Supported && pr.res.WeightsBytes > 0 {
		return pr.res.WeightsBytes
	}
	weights, err := WeightsBytes(e.spec.Path)
	switch {
	case err != nil && e.unavailable == "":
		e.unavailable = redact(err.Error(), e.spec.Path)
	case weights == 0 && e.unavailable == "":
		e.unavailable = "no known weights in the model folder: the memory a model needs is derived from them"
	}
	return weights
}

// Rescan re-reads models_dir: new directories are added, vanished unloaded ones are removed, and
// folders that were unavailable are probed again (the prober caches by folder mtime).
func (m *Manager) Rescan() (added, removed []string, err error) {
	found, err := Discover(m.cfg.ModelsDirs, m.deps.Prober != nil)
	if err != nil {
		return nil, nil, err
	}
	m.mu.Lock()
	fresh := make([]Spec, 0, len(found))
	for _, s := range found {
		if e, exists := m.byName[s.ID]; !exists || e.unavailable != "" && e.state == StateUnloaded {
			fresh = append(fresh, s)
		}
	}
	m.mu.Unlock()
	probes := m.probeAll(fresh)
	present := make(map[string]bool, len(found))
	for _, s := range found {
		present[s.ID] = true
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	for i, s := range fresh {
		if e, exists := m.byName[s.ID]; exists {
			if e.unavailable != "" && e.state == StateUnloaded {
				e.apply(probes[i])
				e.weights = m.weightsOf(e, probes[i])
				m.generation++
				m.identifyLocked(e)
				m.replanLocked(e)
				m.wakeAllLocked()
			}
			continue
		}
		if _, addErr := m.add(s, probes[i]); addErr != nil {
			m.log.Warn("rescan: skip model", slog.String("model", s.ID), slog.String("error", addErr.Error()))
			continue
		}
		added = append(added, s.ID)
	}
	kept := m.entries[:0]
	for _, e := range m.entries {
		gone := e.spec.Source == config.SourceDiscovered && !present[e.spec.ID] &&
			(e.state == StateUnloaded || e.state == StateFailed) && e.demand == 0 && !m.isDefaultLocked(e)
		if !gone {
			kept = append(kept, e)
			continue
		}
		delete(m.byName, e.spec.ID)
		removed = append(removed, e.spec.ID)
		m.generation++
	}
	m.entries = kept
	m.measureRuntimesLocked()
	return added, removed, nil
}

// Resolve maps a request model name to the canonical id, applying fallback_to_default.
func (m *Manager) Resolve(name string) (id string, fellBack bool, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, fellBack, err := m.resolveLocked(name)
	if err != nil {
		return "", false, err
	}
	return e.spec.ID, fellBack, nil
}

func (m *Manager) resolveLocked(name string) (*entry, bool, error) {
	if name == AutoModel {
		if e, ok := m.byName[m.defaultIDLocked()]; ok {
			return e, false, nil
		}
		return nil, false, fmt.Errorf("%w: %q has no default model to resolve to", ErrUnknownModel, name)
	}
	if e, ok := m.byName[name]; ok {
		return e, false, nil
	}
	if m.cfg.FallbackToDefault {
		if e, ok := m.byName[m.defaultIDLocked()]; ok {
			return e, true, nil
		}
	}
	return nil, false, fmt.Errorf("%w: %q", ErrUnknownModel, name)
}

func (m *Manager) lookupLocked(id string) (*entry, error) {
	if e, ok := m.byName[id]; ok && e.spec.ID == id {
		return e, nil
	}
	return nil, fmt.Errorf("%w: %q", ErrUnknownModel, id)
}

// reservedLocked is the sum of what every model holding memory reserves: its measured need, not its hard limit.
func (m *Manager) reservedLocked() int64 {
	sum := m.standbyReservedLocked()
	for _, e := range m.entries {
		sum += reserveOf(e)
	}
	return sum
}

func holdsMemory(s State) bool {
	return s != StateUnloaded && s != StateFailed
}

func (m *Manager) setStateLocked(e *entry, s State) {
	e.state = s
	if s == StateDraining && e.run != nil {
		e.run.drainOnce.Do(func() { close(e.run.drain) })
	}
	if s == StateReady {
		m.readyEpoch++
	}
	if !holdsMemory(s) {
		e.availCeiling, e.availWhole = 0, 0
		if e.swapLoaded {
			e.swapCeiling, e.swapLoaded = 0, false
		}
		m.replanLocked(e)
	}
	if r := m.reservedLocked(); r > m.peak {
		m.peak = r
	}
	m.wakeLocked()
	if len(m.subs) > 0 {
		info := m.infoLocked(e)
		for ch := range m.subs {
			select {
			case ch <- info:
			default:
			}
		}
	}
}

// Subscribe returns a channel of model state changes; the cancel function must be called.
func (m *Manager) Subscribe() (changes <-chan Info, cancel func()) {
	ch := make(chan Info, subscriberBuffer)
	m.mu.Lock()
	m.subs[ch] = struct{}{}
	m.mu.Unlock()
	return ch, func() {
		m.mu.Lock()
		delete(m.subs, ch)
		m.mu.Unlock()
	}
}

// PeakReserved is the highest reserved memory ever observed.
func (m *Manager) PeakReserved() int64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.peak
}

// CheckInvariant verifies sum(reservations of non-unloaded models) <= limit. With the available-memory
// check on, a load may start while a victim is still stopping, so stopping engines are left out.
func (m *Manager) CheckInvariant() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	r := m.reservedLocked()
	if m.cfg.RequireAvailable && m.deps.System != nil {
		for _, e := range m.entries {
			if e.state == StateStopping {
				r -= reserveOf(e)
			}
		}
	}
	if r > m.cfg.MemoryLimit {
		return fmt.Errorf("memory invariant violated: reserved %d > limit %d", r, m.cfg.MemoryLimit)
	}
	return nil
}

func (m *Manager) engineSpec(e *entry) engine.Spec {
	d := m.cfg.Defaults
	p := m.planLocked(e)
	s := engine.Spec{
		Python:  m.pythonFor(e.spec, kindLocked(e)),
		ModelID: e.spec.ID, ModelPath: e.spec.Path, KVBudgetBytes: e.kv,
		HardLimitBytes: e.footprint, MemoryLimitBytes: e.sizing.MLXLimit(e.footprint), SwapLimitBytes: m.cfg.SwapLimit,
		LogLevel: m.cfg.LogLevel, Modal: m.cfg.Modal,
	}
	if e.sizingFeature {
		// Only an engine that lists the feature knows these options; any other refuses them.
		s.Sizing = string(e.sizing.Mode())
		s.WorkingReserveBytes = e.sizing.WorkingFloor
	}
	if e.activationFeature && e.sizing.Auto {
		s.ActivationBytesPerToken = m.activationForLoadLocked(e)
	}
	if e.offloadFeature && e.offloadPlan.known {
		// Always the resolved mode: an engine left on auto would decide by its own figures, not by this plan.
		s.Offload = wire.OffloadOff
		if e.offloadPlan.on {
			s.Offload, s.OffloadCacheBytes = wire.OffloadOn, e.offloadPlan.cache
		}
	}
	if e.spec.Kind != "" && e.spec.Kind != KindAuto {
		s.Kind = e.spec.Kind
	}
	if !IsChatKind(kindLocked(e)) {
		return s
	}
	s.MaxNumSeqs, s.MaxModelLen = p.numSeqs, p.modelLen
	s.MaxLanes, s.PrefillBatchSize, s.MaxDecodeStallMS = d.MaxLanes, d.PrefillBatchSize, d.MaxDecodeStallMS
	s.CacheRAMBytes, s.ChatTemplateKwargs = d.CacheRAM, e.spec.ChatTemplateKwargs
	o := m.engineOptionsLocked(e)
	s.ComputeDtype, s.VisionDtype, s.MoeActiveExperts, s.MoeRescale = o.ComputeDtype, o.VisionDtype, o.MoeActiveExperts, o.MoeRescale
	s.Draft, s.DraftSeeded, s.ThinkingBudget = o.Draft, o.DraftSeeded, o.ThinkingBudget
	s.FastPath, s.Vision = o.FastPath, o.Vision
	if m.cfg.CacheDir != "" {
		// Always passed: besides the prefix cache's disk tier (on only with a size above 0) the engine keeps
		// tokenizers and its startup probe there, which makes a repeat load much faster.
		s.CacheDir = filepath.Join(m.cfg.CacheDir, strings.ReplaceAll(e.spec.ID, "/", "_"))
		// A negative setting is "auto": startLoadLocked sizes it from the disk outside the mutex.
		s.CacheDiskBytes = max(m.cfg.CacheDisk, 0)
	}
	return s
}

// EngineOptions are the dtype, mixture-of-experts and draft options a model's engine is started with. An empty
// string and 0 mean "not passed": the engine default applies.
type EngineOptions struct {
	ComputeDtype     string
	VisionDtype      string
	MoeActiveExperts int
	MoeRescale       string
	Draft            string
	DraftSeeded      *bool
	ThinkingBudget   *wire.ThinkingBudget
	FastPath         *bool
	// Vision is only set for vision models and models of unknown kind.
	Vision engine.VisionTuning
	// NgramScales describes the n-gram scales of the model when its probe reported any; Vision then always
	// carries the resolved ngram_resident_scales value.
	NgramScales NgramScales
	// Offload is how the experts of a mixture-of-experts model are held on its next load; the zero value for a
	// model without experts that can stay on disk.
	Offload OffloadOption
}

// OffloadOption is the resolved offload of a model: Mode is on or off (empty: the option does not apply), Auto
// true when the gateway chose it and CacheBytes the expert cache when the mode is on.
type OffloadOption struct {
	Mode       string
	Auto       bool
	CacheBytes int64
}

// NgramScales is the n-gram scales of a model and how the gateway handles them.
type NgramScales struct {
	// Bytes is the size of the scales (0: the model has none and the option does not apply).
	Bytes int64
	// Auto is true when the gateway decided whether they stay resident.
	Auto bool
}

// engineOptionsLocked merges the model's own options over the defaults and drops what the model's kind cannot
// take: text models get the compute dtype, the moe options and the fast path; vision models the vision dtype, the
// vision and MTP options, draft (off switches the MTP head off) and the fast path; and a model whose kind is not known yet gets what is set (the engine rejects what does not fit the kind it finds).
func (m *Manager) engineOptionsLocked(e *entry) EngineOptions {
	d, s := m.cfg.Defaults, e.spec
	o := EngineOptions{
		ComputeDtype: cmp.Or(s.ComputeDtype, d.ComputeDtype), VisionDtype: cmp.Or(s.VisionDtype, d.VisionDtype),
		MoeActiveExperts: firstPositive(s.MoeActiveExperts, d.MoeActiveExperts), MoeRescale: cmp.Or(s.MoeRescale, d.MoeRescale),
		Draft: cmp.Or(s.Draft, d.Draft), DraftSeeded: cmp.Or(s.DraftSeeded, d.DraftSeeded),
		ThinkingBudget: cmp.Or(s.ThinkingBudget, d.ThinkingBudget), FastPath: cmp.Or(s.FastPath, d.FastPath),
		Vision: s.Vision.Over(d.Vision),
	}
	p := m.planLocked(e)
	if ng := p.ngram; ng.bytes > 0 {
		resident := ng.resident
		o.Vision.NgramResidentScales = &resident
		o.NgramScales = NgramScales{Bytes: ng.bytes, Auto: ng.auto}
	}
	if p.offload.known {
		o.Offload = OffloadOption{Mode: wire.OffloadOff, Auto: p.offload.auto}
		if p.offload.on {
			o.Offload.Mode, o.Offload.CacheBytes = wire.OffloadOn, p.offload.cache
		}
	}
	switch kindLocked(e) {
	case "":
	case wire.KindChatModel:
		o.VisionDtype, o.Vision, o.NgramScales = "", engine.VisionTuning{}, NgramScales{}
	case wire.KindVisionModel:
		// Draft reaches a vision model too: off keeps the engine from loading the model's MTP head.
		return EngineOptions{Offload: o.Offload, VisionDtype: o.VisionDtype, Draft: o.Draft, ThinkingBudget: o.ThinkingBudget, FastPath: o.FastPath, Vision: o.Vision, NgramScales: o.NgramScales}
	default:
		return EngineOptions{}
	}
	return o
}

func firstPositive(vals ...int) int {
	for _, v := range vals {
		if v > 0 {
			return v
		}
	}
	return 0
}

// firstUsable is the first registered model that can be loaded, else the first one, else "".
// defaultIDLocked is the default model of chat and vision routes: the configured one, else the first usable
// chat or vision model, else the first usable model of unknown kind (a probe or a load will tell), else the
// first usable model of any kind. An unavailable model is never chosen.
func (m *Manager) defaultIDLocked() string {
	if m.defaultSet != "" {
		return m.defaultSet
	}
	for _, accept := range []func(string) bool{
		func(k string) bool { return k == wire.KindChatModel || k == wire.KindVisionModel || k == "" },
		func(string) bool { return true },
	} {
		for _, e := range m.entries {
			if e.unavailable == "" && accept(kindLocked(e)) {
				return e.spec.ID
			}
		}
	}
	if len(m.entries) > 0 {
		return m.entries[0].spec.ID
	}
	return ""
}

// defaultForKindLocked is the default model of one kind: the configured one, else the first usable model of
// that kind. For chat and vision it is the chat default when that has the kind. Empty when none exists.
func (m *Manager) defaultForKindLocked(kind string) string {
	if id := m.kindDefaults[kind]; id != "" {
		return id
	}
	if kind == wire.KindChatModel || kind == wire.KindVisionModel {
		if e := m.byName[m.defaultIDLocked()]; e != nil && e.unavailable == "" && kindLocked(e) == kind {
			return e.spec.ID
		}
	}
	for _, e := range m.entries {
		if e.unavailable == "" && kindLocked(e) == kind {
			return e.spec.ID
		}
	}
	return ""
}

// defaultKindsLocked lists the kinds a model is the default for.
func (m *Manager) defaultKindsLocked(e *entry) []string {
	var out []string
	for _, kind := range wire.ModelKinds {
		if e.unavailable == "" && m.defaultForKindLocked(kind) == e.spec.ID {
			out = append(out, kind)
		}
	}
	if len(out) == 0 && e.spec.ID == m.defaultIDLocked() && e.unavailable == "" {
		out = append(out, kindOrUnknown(e))
	}
	return out
}

func kindOrUnknown(e *entry) string {
	if k := kindLocked(e); k != "" {
		return k
	}
	return KindUnknown
}

func (m *Manager) isDefaultLocked(e *entry) bool {
	return e.spec.ID == m.defaultIDLocked() || len(m.defaultKindsLocked(e)) > 0
}

// pythonFor is the interpreter of a model: its own, else the one of its kind, else "" (the default one).
func (m *Manager) pythonFor(s Spec, kind string) string {
	if s.Python != "" {
		return s.Python
	}
	if kind == "" || kind == KindAuto {
		kind = s.Kind
	}
	return m.cfg.PythonByKind[kind]
}

// checkInterpreter marks a model unavailable when the interpreter it needs is not an executable file, so the
// server still starts and only that kind's models are lost.
func (m *Manager) checkInterpreter(e *entry) {
	py := m.pythonFor(e.spec, kindLocked(e))
	if py != "" && !interpreterUsable(py) {
		// More precise than a step-1 verdict about missing extras: the environment that would have them is absent.
		e.unavailable = fmt.Sprintf("the engine interpreter %q for this model is missing or not executable", filepath.Base(py))
	}
}

func interpreterUsable(path string) bool {
	st, err := os.Stat(path)
	return err == nil && st.Mode().IsRegular() && st.Mode().Perm()&0o111 != 0
}

// interpreterSetting names the setting that decides a model's interpreter (never its path).
func (m *Manager) interpreterSetting(s Spec, kind string) string {
	if s.Python != "" {
		return "models[].python"
	}
	if kind == "" || kind == KindAuto {
		kind = s.Kind
	}
	if m.cfg.PythonByKind[kind] != "" {
		return "engine.python_by_kind." + kind
	}
	return "engine.python"
}
