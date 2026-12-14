package models

import (
	"cmp"
	"log/slog"
	"sort"
)

// MinKVBudget is the smallest KV budget a model can run with.
const MinKVBudget int64 = 256 << 20

// Origins of an effective limit value.
const (
	SourceDefault  = "default"
	SourceConfig   = "config"
	SourceOverride = "override"
)

// ModelOverride is the runtime layer above the configuration for one model; nil means "not overridden".
type ModelOverride struct {
	KVBudget    *int64 `json:"kv_budget_bytes,omitempty"`
	MaxNumSeqs  *int   `json:"max_num_seqs,omitempty"`
	MaxModelLen *int   `json:"max_model_len,omitempty"`
	// MemoryCap is a ceiling on the model's footprint (its kernel hard limit).
	MemoryCap *int64 `json:"memory_cap_bytes,omitempty"`
}

// Empty reports whether nothing is overridden.
func (o ModelOverride) Empty() bool {
	return o.KVBudget == nil && o.MaxNumSeqs == nil && o.MaxModelLen == nil && o.MemoryCap == nil
}

// GlobalLimits are the runtime-adjustable global memory settings.
type GlobalLimits struct {
	MemoryLimit      int64
	SwapLimit        int64
	RequireAvailable bool
	// SwapGrowth is the current growth of system swap usage (read only).
	SwapGrowth int64
	// SwapEnforcing is true while requests or loads are running; the swap limit is not applied when idle.
	SwapEnforcing bool
}

// GlobalChange describes what applying new global limits did.
type GlobalChange struct {
	// Evicting lists idle models that were stopped to get under a lowered memory limit.
	Evicting []string
	// PendingUntilIdle is true while memory is still over the limit because of busy or pinned models.
	PendingUntilIdle bool
}

// ModelLimits is the limit view of one model. Main fields describe the next load; the Active fields
// describe the running engine.
type ModelLimits struct {
	ID           string
	State        State
	WeightsBytes int64
	KVBudget     int64
	KVSource     string
	// Kind is the model kind, empty while unknown; Scratch is true when KVBudget is the working-memory
	// budget of a model without a KV cache (embedding, rerank, asr, tts).
	Kind    string
	Scratch bool
	// KVLimitedByCap is true when the memory cap forced the KV budget below its configured value.
	KVLimitedByCap bool
	// KVBasis is where a default KV budget comes from: ready, config_estimate or constant; empty otherwise.
	KVBasis           string
	MaxNumSeqs        int
	MaxNumSeqsSource  string
	MaxModelLen       int
	MaxModelLenSource string
	MemoryCap         *int64
	HardLimit         int64
	MinimumBytes      int64
	FootprintActual   int64
	Loaded            bool
	ReloadRequired    bool
	ActiveKVBudget    int64
	ActiveHardLimit   int64
	// KernelLimit is the kernel limit in force on the running process (a standby tier's ceiling, else the hard limit).
	KernelLimit int64
	Override    ModelOverride
}

// MinimumBytes is the smallest memory cap a model can run with: weights x1.05, scratch, process
// overhead and the minimal KV budget.
func MinimumBytes(weights int64) int64 { return Footprint(weights, MinKVBudget) }

type plan struct {
	kv       int64
	kvSource string
	// basis is where a derived (default) KV budget got its per-token figure from; empty for other sources.
	basis     string
	limited   bool
	footprint int64
	numSeqs   int
	modelLen  int
}

func (m *Manager) planLocked(e *entry) plan {
	p := plan{}
	switch {
	case e.ov.KVBudget != nil:
		p.kv, p.kvSource = *e.ov.KVBudget, SourceOverride
	case !IsChatKind(kindLocked(e)):
		p.kv, p.kvSource = cmp.Or(e.scratch, NonChatScratchBytes), SourceDefault
	case e.spec.KVBudget > 0:
		p.kv, p.kvSource = e.spec.KVBudget, SourceConfig
	case m.cfg.Defaults.KVBudget > 0:
		p.kv, p.kvSource = m.cfg.Defaults.KVBudget, SourceConfig
	default:
		p.kv, p.kvSource, p.basis = m.derivedKVLocked(e)
	}
	if e.ov.MemoryCap != nil {
		if room := *e.ov.MemoryCap - Footprint(e.weights, 0); room < p.kv {
			p.kv, p.limited = max(room, MinKVBudget), true
		}
	}
	p.footprint = Footprint(e.weights, p.kv)
	if !IsChatKind(kindLocked(e)) {
		p.numSeqs = 1
		return p
	}
	p.numSeqs = firstPositive(ptrInt(e.ov.MaxNumSeqs), e.spec.MaxNumSeqs, m.cfg.Defaults.MaxNumSeqs)
	p.modelLen = firstPositive(ptrInt(e.ov.MaxModelLen), e.spec.MaxModelLen, m.cfg.Defaults.MaxModelLen)
	return p
}

// derivedKVLocked is the default KV budget of a chat model by the engine's formula, with the basis of the
// per-token figure: the last ready, a config.json estimate, or the old constant when nothing is known.
func (m *Manager) derivedKVLocked(e *entry) (kv int64, source, basis string) {
	seqs := firstPositive(ptrInt(e.ov.MaxNumSeqs), e.spec.MaxNumSeqs, m.cfg.Defaults.MaxNumSeqs)
	length := firstPositive(ptrInt(e.ov.MaxModelLen), e.spec.MaxModelLen, m.cfg.Defaults.MaxModelLen, e.maxLen, e.estLen)
	if e.kvCost.PerToken <= 0 {
		return DefaultKVBudget(m.cfg.MemoryLimit), SourceDefault, BasisConstant
	}
	return KVBudgetFor(e.kvCost, seqs, length, m.cfg.MemoryLimit), SourceDefault, e.kvCost.Basis
}

func ptrInt(p *int) int {
	if p == nil {
		return 0
	}
	return *p
}

// replanLocked recomputes the footprint of a model that holds no memory.
func (m *Manager) replanLocked(e *entry) {
	p := m.planLocked(e)
	e.kv, e.footprint = p.kv, p.footprint
}

// OriginOf names where a value comes from: override, config or default.
func OriginOf(override, configured bool) string {
	switch {
	case override:
		return SourceOverride
	case configured:
		return SourceConfig
	}
	return SourceDefault
}

func (m *Manager) modelLimitsLocked(e *entry) ModelLimits {
	p := m.planLocked(e)
	d := m.cfg.Defaults
	l := ModelLimits{
		ID: e.spec.ID, State: e.state, WeightsBytes: e.weights, Kind: kindLocked(e), Scratch: !IsChatKind(kindLocked(e)),
		KVBudget: p.kv, KVSource: p.kvSource, KVBasis: p.basis, KVLimitedByCap: p.limited,
		MaxNumSeqs: p.numSeqs, MaxNumSeqsSource: OriginOf(e.ov.MaxNumSeqs != nil, e.spec.MaxNumSeqs > 0 || d.MaxNumSeqs > 0),
		MaxModelLen: p.modelLen, MaxModelLenSource: OriginOf(e.ov.MaxModelLen != nil, e.spec.MaxModelLen > 0 || d.MaxModelLen > 0),
		HardLimit: p.footprint, MinimumBytes: MinimumBytes(e.weights), Override: e.ov, Loaded: holdsMemory(e.state),
	}
	if e.ov.MemoryCap != nil {
		c := *e.ov.MemoryCap
		l.MemoryCap = &c
	}
	if e.stats != nil {
		l.FootprintActual = e.stats.FootprintBytes
	}
	if l.Loaded {
		l.ActiveKVBudget, l.ActiveHardLimit = e.kv, e.footprint
		if e.run != nil {
			l.KernelLimit = e.run.hardLimit
		}
		l.ReloadRequired = e.kv != p.kv || e.footprint != p.footprint
		if e.run != nil {
			l.ReloadRequired = l.ReloadRequired || e.run.numSeqs != p.numSeqs || e.run.modelLen != p.modelLen
		}
	}
	return l
}

// ModelLimits returns the limit view of every model in registration order.
func (m *Manager) ModelLimits() []ModelLimits {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]ModelLimits, 0, len(m.entries))
	for _, e := range m.entries {
		out = append(out, m.modelLimitsLocked(e))
	}
	return out
}

// ModelLimit returns the limit view of one model.
func (m *Manager) ModelLimit(id string) (ModelLimits, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, err := m.lookupLocked(id)
	if err != nil {
		return ModelLimits{}, err
	}
	return m.modelLimitsLocked(e), nil
}

// SetModelOverride replaces the override layer of a model. A model that holds no memory takes the new
// values at once; a loaded one keeps its running engine and takes them at its next load.
func (m *Manager) SetModelOverride(id string, ov ModelOverride) (ModelLimits, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, err := m.lookupLocked(id)
	if err != nil {
		return ModelLimits{}, err
	}
	e.ov = cloneOverride(ov)
	m.clearLoadBackoffLocked(e)
	if !holdsMemory(e.state) {
		m.replanLocked(e)
	}
	m.wakeAllLocked()
	return m.modelLimitsLocked(e), nil
}

func cloneOverride(o ModelOverride) ModelOverride {
	var out ModelOverride
	if o.KVBudget != nil {
		v := *o.KVBudget
		out.KVBudget = &v
	}
	if o.MaxNumSeqs != nil {
		v := *o.MaxNumSeqs
		out.MaxNumSeqs = &v
	}
	if o.MaxModelLen != nil {
		v := *o.MaxModelLen
		out.MaxModelLen = &v
	}
	if o.MemoryCap != nil {
		v := *o.MemoryCap
		out.MemoryCap = &v
	}
	return out
}

// GlobalLimits returns the current global limits.
func (m *Manager) GlobalLimits() GlobalLimits {
	m.mu.Lock()
	defer m.mu.Unlock()
	return GlobalLimits{MemoryLimit: m.cfg.MemoryLimit, SwapLimit: m.cfg.SwapLimit, RequireAvailable: m.cfg.RequireAvailable, SwapGrowth: m.swapGrowth, SwapEnforcing: m.cfg.SwapLimit > 0 && m.workLocked()}
}

// SetGlobalLimits applies new global limits at once. Lowering the memory limit stops idle unpinned
// models (least recently used first) until the reservation fits; busy and pinned models are never
// killed, the rest of the excess is reported as pending.
func (m *Manager) SetGlobalLimits(g GlobalLimits) GlobalChange {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.cfg.MemoryLimit, m.cfg.SwapLimit, m.cfg.RequireAvailable = g.MemoryLimit, g.SwapLimit, g.RequireAvailable
	for _, e := range m.entries {
		m.clearLoadBackoffLocked(e)
		if !holdsMemory(e.state) {
			m.replanLocked(e)
		}
	}
	m.enforceSwapLimitLocked()
	change := m.enforceMemoryLimitLocked()
	m.wakeAllLocked()
	return change
}

// EnforceMemoryLimit retries the eviction needed after the memory limit was lowered; Run calls it on a ticker.
func (m *Manager) EnforceMemoryLimit() GlobalChange {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.enforceMemoryLimitLocked()
}

func (m *Manager) enforceMemoryLimitLocked() GlobalChange {
	over := m.reservedLocked() - m.cfg.MemoryLimit
	if over <= 0 {
		return GlobalChange{}
	}
	var cands []*entry
	for _, x := range m.entries {
		switch {
		case x.state == StateDraining || x.state == StateStopping:
			over -= reserveOf(x)
		case x.state == StateReady && !x.spec.Pinned && x.run.inflight == 0:
			cands = append(cands, x)
		}
	}
	sort.SliceStable(cands, func(i, j int) bool { return cands[i].lastUsed.Before(cands[j].lastUsed) })
	var change GlobalChange
	for _, v := range cands {
		if over <= 0 {
			break
		}
		m.log.Warn("memory limit lowered, stopping idle model",
			slog.String("model", v.spec.ID), slog.Int64("reserved_bytes", reserveOf(v)), slog.Int64("memory_limit_bytes", m.cfg.MemoryLimit))
		m.beginStopLocked(v)
		over -= reserveOf(v)
		change.Evicting = append(change.Evicting, v.spec.ID)
	}
	change.PendingUntilIdle = over > 0
	return change
}

// RequiredLimit is the smallest memory limit that keeps every pinned or loaded model valid, and the
// model that sets it.
func (m *Manager) RequiredLimit() (bytes int64, model string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	var pinnedLoaded int64
	for _, e := range m.entries {
		if !e.spec.Pinned && !holdsMemory(e.state) {
			continue
		}
		if e.footprint > bytes {
			bytes, model = e.footprint, e.spec.ID
		}
		if e.spec.Pinned && holdsMemory(e.state) {
			pinnedLoaded += e.footprint
		}
	}
	if pinnedLoaded > bytes {
		bytes, model = pinnedLoaded, ""
	}
	return bytes, model
}
