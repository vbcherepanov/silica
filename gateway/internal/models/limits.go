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
	// SwapGrowth is the swap growth counted against the engines (read only): the smaller of SwapSystemGrowth, the
	// growth of system swap usage since the baseline, and the growth of the memory the engines hold.
	SwapGrowth, SwapSystemGrowth int64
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
	// budget of a model without a KV cache (embedding, rerank, asr, tts, separation).
	Kind    string
	Scratch bool
	// KVLimitedByCap is true when the memory cap forced the KV budget below its configured value.
	KVLimitedByCap bool
	// KVShrunkToFit is true when a derived KV budget was lowered so the model fits the global memory limit.
	KVShrunkToFit bool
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
	// MinimumKV is the smallest KV budget the model can run with (0: no floor is known).
	MinimumKV int64
	// Sizing is how the figures of the next load are derived (auto or fixed) and SizingBasis from what: fixed
	// allowances, a prior from the weights, or the calibration of an earlier load. LimitKills counts the kernel
	// kills at the limit that widened the plan and PressureKills those put down to memory pressure on the Mac.
	Sizing        SizingMode
	SizingBasis   string
	LimitKills    int
	PressureKills int
	// KernelLimit is the kernel limit in force on the running process (a standby tier's ceiling, else the hard limit).
	KernelLimit int64
	Override    ModelOverride
	// Offload is how the experts of a mixture-of-experts model are held; nil for a model without experts that
	// can stay on disk.
	Offload *OffloadLimits
}

// MinimumBytes is the smallest memory cap a model can run with: weights x1.05, scratch, process
// overhead and the minimal KV budget.
func MinimumBytes(weights int64) int64 { return Footprint(weights, MinKVBudget) }

type plan struct {
	kv       int64
	kvSource string
	// basis is where a derived (default) KV budget got its per-token figure from; empty for other sources.
	basis string
	// limited: the memory cap lowered the KV budget. shrunk: a derived KV budget was lowered to fit the memory limit.
	limited, shrunk bool
	footprint       int64
	// weights are the weight bytes the footprint counts: the model's weights without the n-gram scales when
	// those are not resident.
	// With the experts on disk they are the resident weights plus the expert cache.
	weights int64
	ngram   ngramPlan
	offload offloadPlan
	// flags are the resolved options the calibration variant of the plan is keyed by.
	flags    variantFlags
	numSeqs  int
	modelLen int
	// sizing is what the figures were derived with and measured what the calibration holds for the model.
	sizing   Sizing
	measured Variant
	// scratchUnknown is true for a model without a KV cache whose working memory is neither probed nor measured.
	scratchUnknown bool
}

// ngramPlan is how the n-gram scales of a model are handled; bytes is 0 when the model has none.
type ngramPlan struct {
	bytes    int64
	resident bool
	// auto is true when the gateway chose resident, not the user.
	auto bool
}

// resolveNgramLocked decides whether the n-gram scales stay in memory. An explicit value (model, then defaults)
// wins; otherwise they stay resident when the model fits with them at its full KV budget under the memory limit
// and, when set, the model's memory cap.
func (m *Manager) resolveNgramLocked(e *entry, fullKV int64, withScales Sizing) ngramPlan {
	ceiling := m.ceilingLocked(e)
	if e.ngramScales <= 0 || !IsChatKind(kindLocked(e)) {
		return ngramPlan{}
	}
	if explicit := cmp.Or(e.spec.Vision.NgramResidentScales, m.cfg.Defaults.Vision.NgramResidentScales); explicit != nil {
		return ngramPlan{bytes: e.ngramScales, resident: *explicit}
	}
	return ngramPlan{bytes: e.ngramScales, resident: withScales.Hard(e.weights, fullKV) <= ceiling, auto: true}
}

func (m *Manager) planLocked(e *entry) plan {
	p := plan{}
	// The plan starts from the model with everything resident; the n-gram scales are decided from that.
	p.flags = variantFlags{ngram: m.ngramFlagLocked(e, true)}
	p.sizing, p.measured = m.sizingLocked(e, p.flags)
	switch {
	case e.ov.KVBudget != nil:
		p.kv, p.kvSource = *e.ov.KVBudget, SourceOverride
	case !IsChatKind(kindLocked(e)):
		p.kv, p.kvSource = cmp.Or(e.scratch, NonChatScratchBytes), SourceDefault
		if p.sizing.Auto {
			scratch, known := AutoScratch(e.scratch, p.measured)
			p.kv, p.scratchUnknown = cmp.Or(scratch, p.kv), !known
		}
	case e.spec.KVBudget > 0:
		p.kv, p.kvSource = e.spec.KVBudget, SourceConfig
	case m.cfg.Defaults.KVBudget > 0:
		p.kv, p.kvSource = m.cfg.Defaults.KVBudget, SourceConfig
	default:
		p.kv, p.kvSource, p.basis = m.derivedKVLocked(e, p.sizing)
	}
	p.weights = e.weights
	p.ngram = m.resolveNgramLocked(e, p.kv, p.sizing)
	if p.ngram.bytes > 0 && !p.ngram.resident {
		p.weights -= p.ngram.bytes
		p.flags.ngram = m.ngramFlagLocked(e, false)
		p.sizing, p.measured = m.sizingLocked(e, p.flags)
	}
	// With the experts on disk the KV budget is fitted next to their cache, under the same ceilings.
	if p.offload = m.resolveOffloadLocked(e, &p); !p.offload.on {
		m.fitKVLocked(e, &p)
	}
	p.footprint = p.sizing.Hard(p.weights, p.kv)
	if !IsChatKind(kindLocked(e)) {
		p.numSeqs = 1
		return p
	}
	p.numSeqs = p.offload.seqs(firstPositive(ptrInt(e.ov.MaxNumSeqs), e.spec.MaxNumSeqs, m.cfg.Defaults.MaxNumSeqs))
	p.modelLen = firstPositive(ptrInt(e.ov.MaxModelLen), e.spec.MaxModelLen, m.cfg.Defaults.MaxModelLen)
	return p
}

// fitKVLocked lowers the KV budget of a plan with all its weights in memory to the model's memory cap, and a
// derived budget to the memory limit.
func (m *Manager) fitKVLocked(e *entry, p *plan) {
	if e.ov.MemoryCap != nil {
		p.kv, p.limited = p.sizing.FitKV(p.kv, p.weights, *e.ov.MemoryCap, e.kvCost)
	}
	if p.kvSource == SourceDefault && IsChatKind(kindLocked(e)) {
		var shrunk bool
		if p.kv, shrunk = p.sizing.FitKV(p.kv, p.weights, m.cfg.MemoryLimit, e.kvCost); shrunk {
			p.shrunk = true
		}
	}
}

// derivedKVLocked is the default KV budget of a chat model by the engine's formula, with the basis of the
// per-token figure: the last ready, a config.json estimate, or the old constant when nothing is known.
func (m *Manager) derivedKVLocked(e *entry, s Sizing) (kv int64, source, basis string) {
	seqs := firstPositive(ptrInt(e.ov.MaxNumSeqs), e.spec.MaxNumSeqs, m.cfg.Defaults.MaxNumSeqs)
	length := firstPositive(ptrInt(e.ov.MaxModelLen), e.spec.MaxModelLen, m.cfg.Defaults.MaxModelLen, e.maxLen, e.estLen)
	if e.kvCost.PerToken <= 0 {
		return DefaultKVBudget(m.cfg.MemoryLimit), SourceDefault, BasisConstant
	}
	return s.DerivedKV(e.kvCost, seqs, length, m.cfg.MemoryLimit), SourceDefault, e.kvCost.Basis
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
	e.kv, e.footprint, e.footWeights = p.kv, p.footprint, p.weights
	e.flags, e.offloadPlan = p.flags, p.offload
	e.sizing, e.limitKills = p.sizing, p.measured.LimitKills
	e.idle, e.headroom = p.sizing.Idle(p.weights), p.sizing.Headroom(p.footprint)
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
		KVBudget: p.kv, KVSource: p.kvSource, KVBasis: p.basis, KVLimitedByCap: p.limited, KVShrunkToFit: p.shrunk,
		MaxNumSeqs: p.numSeqs, MaxNumSeqsSource: OriginOf(e.ov.MaxNumSeqs != nil, e.spec.MaxNumSeqs > 0 || d.MaxNumSeqs > 0),
		MaxModelLen: p.modelLen, MaxModelLenSource: OriginOf(e.ov.MaxModelLen != nil, e.spec.MaxModelLen > 0 || d.MaxModelLen > 0),
		HardLimit: p.footprint, MinimumBytes: p.minimumHard(e.kvCost), MinimumKV: p.sizing.MinKV(e.kvCost),
		Override: e.ov, Loaded: holdsMemory(e.state),
		Sizing: p.sizing.Mode(), SizingBasis: sizingBasis(p.sizing), LimitKills: p.measured.LimitKills, PressureKills: p.measured.PressureKills,
		Offload: m.offloadLimitsLocked(e, p),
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
		// A running engine is compared with the plan as it stood when it became ready: what the engine granted
		// and what was measured since do not by themselves ask for a reload.
		asLoaded := loadedPlan{kv: e.kv, footprint: e.footprint}
		if e.run != nil {
			asLoaded = e.run.plan
		}
		l.ReloadRequired = asLoaded.kv != p.kv || asLoaded.footprint != p.footprint
		if e.run != nil {
			// The sequences of a model with its experts on disk follow its cache, and so the measurements.
			l.ReloadRequired = l.ReloadRequired || firstPositive(asLoaded.numSeqs, e.run.numSeqs) != p.numSeqs || e.run.modelLen != p.modelLen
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

// CapBounds is what a memory cap means for a model by the sizing of its next load: with all its weights resident,
// or with its experts on disk when that is allowed and needs less.
type CapBounds struct {
	// MinKV is the smallest KV budget the model can run with and MinimumBytes the smallest cap.
	MinKV, MinimumBytes int64
	// KVRoom is the KV budget that fits under the cap asked about.
	KVRoom int64
}

// CapBounds returns the bounds an override of the model is validated against; capBytes is the memory cap the
// override asks for, 0 when it sets none.
func (m *Manager) CapBounds(id string, capBytes int64) (CapBounds, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, err := m.lookupLocked(id)
	if err != nil {
		return CapBounds{}, err
	}
	s, _ := m.sizingLocked(e, variantFlags{ngram: m.ngramFlagLocked(e, true)})
	minKV := s.MinKV(e.kvCost)
	b := CapBounds{MinKV: minKV, MinimumBytes: s.Hard(e.weights, minKV), KVRoom: s.Room(e.weights, capBytes)}
	if o, ok := m.offloadBoundsLocked(e, capBytes); ok && o.MinimumBytes < b.MinimumBytes {
		// A model that may keep its experts on disk runs under a cap its whole weights do not fit.
		b.MinimumBytes, b.KVRoom = o.MinimumBytes, max(b.KVRoom, o.KVRoom)
	}
	return b, nil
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
	return GlobalLimits{MemoryLimit: m.cfg.MemoryLimit, SwapLimit: m.cfg.SwapLimit, RequireAvailable: m.cfg.RequireAvailable, SwapGrowth: m.swapGrowth, SwapSystemGrowth: m.swapSystemGrowth, SwapEnforcing: m.cfg.SwapLimit > 0 && m.workLocked()}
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
