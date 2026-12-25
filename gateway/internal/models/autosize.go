package models

import (
	"cmp"
	"context"
	"errors"
	"log/slog"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// RuntimeMeter is implemented by launchers that can measure what an interpreter with the engine imported holds
// before any model; *engine.Supervisor implements it.
type RuntimeMeter interface {
	MeasureRuntime(ctx context.Context, python string) (engine.Runtime, error)
}

// StandbySizer is implemented by launchers whose standby engines take the sizing mode on their command line.
type StandbySizer interface {
	SetStandbySizing(python, sizing string)
}

// Bases of a memory plan.
const (
	// SizingBasisFixed: the fixed allowances. SizingBasisPrior: the idle footprint is expected from the weights
	// and the measured runtime. SizingBasisCalibrated: it was measured by an earlier load.
	SizingBasisFixed      = "fixed"
	SizingBasisPrior      = "prior"
	SizingBasisCalibrated = "calibrated"
)

// Reasons a model is planned with the fixed allowances although automatic sizing is on.
const (
	fallbackNoFeature = "the engine does not list the sizing feature"
	fallbackNoMeter   = "the launcher cannot measure the engine runtime"
	fallbackPending   = "the engine runtime is still being measured"
)

func sizingBasis(s Sizing) string {
	switch {
	case !s.Auto:
		return SizingBasisFixed
	case s.Calibrated():
		return SizingBasisCalibrated
	}
	return SizingBasisPrior
}

// runtimeState is what is known about one interpreter with the engine imported.
type runtimeState struct {
	// pending is true while the measurement runs; loads of the interpreter's models wait for it.
	pending                   bool
	engineVersion, mlxVersion string
	// bytes is the measured footprint, 0 when the measurement failed; failure says why.
	bytes   int64
	failure string
}

// loadedPlan is the plan of a model as it stood when its engine became ready; numSeqs is 0 for a plan taken
// before the engine measured anything (the run then holds the number it was started with).
type loadedPlan struct {
	kv, footprint int64
	numSeqs       int
}

// ngramFlagLocked is the ngram_resident_scales value a variant of e is keyed by: nil for a model without scales.
func (m *Manager) ngramFlagLocked(e *entry, resident bool) *bool {
	if e.ngramScales <= 0 || !IsChatKind(kindLocked(e)) {
		return nil
	}
	return &resident
}

// variantKeyLocked names the way e runs under the given versions.
func (m *Manager) variantKeyLocked(e *entry, f variantFlags, engineVersion, mlxVersion string) VariantKey {
	d, s := m.cfg.Defaults, e.spec
	return VariantKey{
		Model: e.modelKey, ID: s.ID, EngineVersion: engineVersion, MLXVersion: mlxVersion,
		Options: OptionsHash(kindLocked(e), cmp.Or(s.ComputeDtype, d.ComputeDtype), cmp.Or(s.VisionDtype, d.VisionDtype),
			cmp.Or(s.FastPath, d.FastPath), f.ngram, firstPositive(s.MoeActiveExperts, d.MoeActiveExperts), cmp.Or(s.Draft, d.Draft), f.offload),
	}
}

// fallbackLocked says why e is planned with the fixed allowances under automatic sizing; "" when it is not.
func (m *Manager) fallbackLocked(e *entry) string {
	if !m.auto {
		return ""
	}
	if !e.sizingFeature {
		return fallbackNoFeature
	}
	rt := m.runtimes[m.pythonFor(e.spec, kindLocked(e))]
	switch {
	case rt == nil:
		return fallbackNoMeter
	case rt.pending:
		return fallbackPending
	case rt.bytes <= 0:
		return rt.failure
	}
	return ""
}

// sizingLocked is how the memory figures of e are derived, with what the calibration holds for the variant; the
// expert cache of a variant with its experts on disk is not part of it (see Sizing.withCache).
// Automatic sizing needs an engine that lists the feature and a measured runtime; anything else is the fixed mode.
func (m *Manager) sizingLocked(e *entry, f variantFlags) (Sizing, Variant) {
	if !m.auto || m.fallbackLocked(e) != "" {
		return Sizing{}, Variant{}
	}
	kind := kindLocked(e)
	py := m.pythonFor(e.spec, kind)
	rt := m.runtimes[py]
	v, _ := m.cal.Lookup(m.variantKeyLocked(e, f, rt.engineVersion, rt.mlxVersion))
	s := Sizing{
		Auto: true, Runtime: rt.bytes, Baseline: v.BaselineBytes, BaselineFloor: v.BaselineFloorBytes,
		KVLayers: firstPositive(v.KVLayers, e.kvLayers), WorkingFloor: v.WorkingFloorBytes,
		LoadPeak: v.LoadPeakBytes, LoadFloor: v.LoadFloorBytes,
	}
	// An engine of this kind may have reported a larger runtime at load than the bare interpreter measured.
	if b, ok := m.cal.Runtime(RuntimeKey{Python: py, EngineVersion: rt.engineVersion, MLXVersion: rt.mlxVersion, Stacks: engine.PreimportStack(kind)}); ok {
		s.Runtime = max(s.Runtime, b)
	}
	if IsChatKind(kind) {
		// What a chat model was seen to use beyond its idle footprint and its KV is the least it must keep free.
		// A model without a KV cache has that memory planned as its scratch budget instead.
		s.WorkingFloor = max(s.WorkingFloor, v.WorkingPeakBytes)
	}
	return s, v
}

// activationForLoadLocked is the measured working memory per prompt token the next engine of e is given; 0 when
// nothing was measured for the variant or the load is one that measures anew.
func (m *Manager) activationForLoadLocked(e *entry) int64 {
	rt := m.runtimes[m.pythonFor(e.spec, kindLocked(e))]
	if rt == nil {
		return 0
	}
	v, _ := m.cal.Lookup(m.variantKeyLocked(e, e.flags, rt.engineVersion, rt.mlxVersion))
	return v.ActivationForLoad()
}

// estimateSizingLocked is the sizing of a model of this kind that is not on disk yet: automatic when the runtime
// of the interpreter the kind runs from is measured, with nothing calibrated.
func (m *Manager) estimateSizingLocked(kind string) Sizing {
	rt := m.runtimes[m.cfg.PythonByKind[kind]]
	if !m.auto || rt == nil || rt.pending || rt.bytes <= 0 {
		return Sizing{}
	}
	return Sizing{Auto: true, Runtime: rt.bytes}
}

// runtimePendingLocked reports whether the runtime of e's interpreter is still being measured: its loads wait.
func (m *Manager) runtimePendingLocked(e *entry) bool {
	if !m.auto || !e.sizingFeature {
		return false
	}
	rt := m.runtimes[m.pythonFor(e.spec, kindLocked(e))]
	return rt != nil && rt.pending
}

// measureRuntimesLocked starts measuring the runtime of every interpreter that runs a model with the sizing
// feature and has none yet. Until a measurement ends, the models of that interpreter are not loaded; when it
// fails they are planned with the fixed allowances.
func (m *Manager) measureRuntimesLocked() {
	if !m.auto {
		return
	}
	meter, canMeasure := m.deps.Launcher.(RuntimeMeter)
	for _, e := range m.entries {
		py := m.pythonFor(e.spec, kindLocked(e))
		if !e.sizingFeature || e.unavailable != "" || m.runtimes[py] != nil {
			continue
		}
		if !canMeasure {
			m.log.Warn("sizing_fallback", slog.String("interpreter", m.interpreterSetting(e.spec, kindLocked(e))),
				slog.String("sizing", string(SizingFixed)), slog.String("reason", fallbackNoMeter))
			continue
		}
		m.runtimes[py] = &runtimeState{pending: true}
		m.pendingRuntimes++
		setting := m.interpreterSetting(e.spec, kindLocked(e))
		m.wg.Go(func() { m.measureRuntime(meter, py, setting) })
	}
}

func (m *Manager) measureRuntime(meter RuntimeMeter, python, setting string) {
	measured, err := meter.MeasureRuntime(m.measureCtx, python)
	m.mu.Lock()
	defer m.mu.Unlock()
	rt := m.runtimes[python]
	rt.pending = false
	m.pendingRuntimes--
	if err != nil {
		rt.failure = "the engine runtime could not be measured: " + err.Error()
		if !errors.Is(err, context.Canceled) {
			m.log.Warn("sizing_fallback", slog.String("interpreter", setting), slog.String("sizing", string(SizingFixed)), slog.String("reason", rt.failure))
		}
	} else {
		rt.engineVersion = measured.EngineVersion
		rt.bytes = m.cal.ObserveRuntime(RuntimeKey{Python: python, EngineVersion: measured.EngineVersion}, measured.FootprintBytes)
		if known, ok := m.cal.Runtime(RuntimeKey{Python: python, EngineVersion: measured.EngineVersion}); ok {
			rt.bytes = max(rt.bytes, known)
		}
		m.log.Info("engine runtime measured", slog.String("interpreter", setting), slog.String("engine_version", measured.EngineVersion),
			slog.Int64("runtime_bytes", rt.bytes))
	}
	if m.closing {
		return
	}
	m.replanIdleLocked()
	if m.pendingRuntimes == 0 {
		m.warmStandbysLocked()
	}
	m.wakeAllLocked()
}

// replanIdleLocked recomputes the plan of every model that holds no memory and the standby size classes.
func (m *Manager) replanIdleLocked() {
	for _, e := range m.entries {
		if !holdsMemory(e.state) {
			m.replanLocked(e)
		}
	}
	m.updateStandbyTiersLocked()
}

// standbyReservedLocked is what the standby engines hold against the memory limit. Under fixed sizing each
// counts as StandbyOverheadBytes; under automatic sizing each counts as what its standby frame reported, at
// least the runtime measured for its interpreter.
func (m *Manager) standbyReservedLocked() int64 {
	if m.warmer == nil {
		return 0
	}
	if !m.auto {
		return int64(m.warmer.StandbyHeld()) * StandbyOverheadBytes
	}
	var sum int64
	for _, st := range m.warmer.StandbyStatus() {
		floor := StandbyOverheadBytes
		if rt := m.runtimes[st.Python]; rt != nil && rt.bytes > 0 {
			floor = rt.bytes
		}
		for _, measured := range st.Footprints {
			sum += max(measured, floor)
		}
		sum += int64(max(st.Held-len(st.Footprints), 0)) * floor
	}
	return sum
}

// observeReadyLocked records what a freshly loaded engine measured and returns the key its variant is kept
// under. The run then carries the plan as the calibration now gives it, so that only a changed setting asks for
// a reload.
func (m *Manager) observeReadyLocked(e *entry, r *run, ready wire.Ready) {
	r.plan = loadedPlan{kv: e.kv, footprint: e.footprint}
	r.sizing = e.sizing
	if !m.auto || !e.sizingFeature {
		return
	}
	kind := kindLocked(e)
	py := m.pythonFor(e.spec, kind)
	if rt := m.runtimes[py]; rt != nil && rt.bytes > 0 {
		rt.engineVersion, rt.mlxVersion = cmp.Or(ready.EngineVersion, rt.engineVersion), cmp.Or(ready.MLXVersion, rt.mlxVersion)
	}
	r.variant = m.variantKeyLocked(e, e.flags, ready.EngineVersion, ready.MLXVersion)
	if ready.Memory == nil {
		return
	}
	mem := *ready.Memory
	r.reserve, r.activationReady, r.offload = mem.ReserveBytes, mem.ActivationBytesPerToken, mem.Offload
	if !r.sizing.Auto {
		return
	}
	if ready.MLXVersion == "" && mem.BaselineBytes > 0 {
		// An engine that is not on MLX (llama.cpp, chat or embedding) allocates its whole context at load: the
		// baseline it measured already holds the budget it reports as planned. The plan adds the budget to the
		// idle footprint, so it is taken out here and not counted twice. The working peak of such an engine is
		// what it rose above that same baseline, with no KV in it, and is used as reported.
		mem.BaselineBytes = max(mem.BaselineBytes-mem.KVPlannedBytes, 0)
	}
	idle := mem.BaselineBytes
	if mem.Offload.On() && idle > 0 {
		// The expert cache is allocated whole at load and its size follows the memory limit: the variant keeps
		// the idle footprint without it, never below the resident weights and the runtime.
		mem.BaselineBytes = max(idle-mem.Offload.CacheBytes, mem.Offload.ResidentBytes+mem.RuntimeBytes)
		m.cal.ObserveOffloadRead(r.variant, mem.Offload.ReadBytesPerS)
	}
	m.cal.ObserveRuntime(RuntimeKey{Python: py, EngineVersion: ready.EngineVersion, MLXVersion: ready.MLXVersion, Stacks: engine.PreimportStack(kind)}, mem.RuntimeBytes)
	v := m.cal.ObserveReady(r.variant, mem)
	if idle > 0 {
		e.idle = idle
	}
	if mem.PassReserveBytes > 0 {
		e.headroom = mem.PassReserveBytes
	}
	p := m.planLocked(e)
	r.plan = loadedPlan{kv: p.kv, footprint: p.footprint, numSeqs: p.numSeqs}
	m.log.Info("sizing measured", slog.String("model", e.spec.ID), slog.String("at", "ready"), slog.String("basis", sizingBasis(r.sizing)),
		slog.Int64("hard_limit_bytes", e.footprint), slog.Int64("kv_planned_bytes", r.kvPlanned), slog.Int64("kv_granted_bytes", r.kvGranted),
		slog.Int64("baseline_planned_bytes", r.sizing.baseline(e.footWeights)), slog.Int64("baseline_bytes", mem.BaselineBytes),
		slog.Int64("runtime_planned_bytes", r.sizing.Runtime), slog.Int64("runtime_bytes", mem.RuntimeBytes),
		slog.Int64("reserve_bytes", mem.ReserveBytes), slog.Int64("pass_reserve_bytes", mem.PassReserveBytes),
		slog.Int("kv_layers", mem.KVLayers), slog.Int("loads", v.Loads), slog.Int("limit_kills", v.LimitKills))
}

// observeEndLocked records the lifetime peaks of an engine that was unloaded or killed. kill is nil for an
// unload; for a kernel kill it is classified, counted and, at the limit, widens the working reserve of the next
// load by WorkingFloorWidenPercent.
func (m *Manager) observeEndLocked(e *entry, r *run, kill *engine.KernelKillError) {
	if kill == nil && (!m.auto || !e.sizingFeature) {
		return
	}
	var last wire.Stats
	if e.stats != nil {
		last = *e.stats
	}
	at, kind := "unload", KillUnderPressure
	if kill != nil {
		at = "kill"
		switch {
		case r.hardLimit > 0 && last.FootprintBytes*sizingPercent >= r.hardLimit*LimitKillPercent:
			kind = KillAtLimit
		case r.hardLimit > 0 && r.inflight > 0 && !IsChatKind(kindLocked(e)):
			// One pass of a model without a KV cache raises the footprint by hundreds of MiB within milliseconds,
			// well inside a stats interval, so the last report is from before the pass that killed it: an engine of
			// such a kind that dies with a request in flight is taken to have died at its limit.
			kind = KillAtLimit
		}
	}
	attrs := []any{
		slog.String("model", e.spec.ID), slog.String("at", at), slog.String("basis", sizingBasis(r.sizing)),
		slog.Int64("hard_limit_bytes", r.hardLimit), slog.Int64("footprint_bytes", last.FootprintBytes),
		slog.Int64("footprint_peak_bytes", last.FootprintPeakBytes), slog.Int64("working_peak_bytes", last.WorkingPeakBytes),
		slog.Int64("kv_peak_bytes", last.KVPeakBytes), slog.Int64("kv_granted_bytes", r.kvGranted), slog.Int64("reserve_bytes", r.reserve),
		slog.Int64("prefix_disk_full_total", last.PrefixDiskFullTotal),
	}
	if !m.auto || !e.sizingFeature {
		m.log.Warn("sizing measured", append(attrs, slog.Bool("limit_kill", kind == KillAtLimit))...)
		return
	}
	m.cal.ObserveStats(r.variant, last)
	if r.offload.On() && last.Offload != nil {
		_, paged := splitLayers(e.offloadPlan.shape, r.offload.SlotsPerLayer, r.offload)
		ms := MeasureOffload(*last.Offload, paged, r.offload.ReadBytesPerS)
		m.cal.ObserveOffload(r.variant, ms)
		attrs = append(attrs, slog.Int64("offload_cache_bytes", r.offload.CacheBytes), slog.Float64("offload_hit_rate", ms.Hit),
			slog.Float64("offload_read_bytes_per_s", ms.ReadRate), slog.Int64("offload_bytes_read", last.Offload.BytesRead))
	}
	v := m.cal.ObserveActivation(r.variant, max(r.activationReady, last.ActivationBytesPerToken), r.activationSent)
	attrs = append(attrs, slog.Int64("activation_bytes_per_token", v.ActivationBytesPerToken), slog.Int64("activation_sent_bytes_per_token", r.activationSent))
	if kill != nil {
		note := KillNote{Kind: kind}
		if kind == KillAtLimit && r.sizing.Auto {
			in := r.sizing.input(e.footWeights, e.footprint)
			note.WorkingFloor = max(r.sizing.WorkingFloor, r.reserve, in.Reserve()) * WorkingFloorWidenPercent / sizingPercent
			if !IsChatKind(kindLocked(e)) {
				// The footprint reached the limit, so the working memory was at least what the limit leaves above the
				// idle footprint: a figure the stale peaks of the killed engine do not show. The next plan keeps
				// ScratchGrowthPercent above it, which puts the limit strictly above this one.
				note.WorkingPeak = max(r.hardLimit-v.BaselineBytes, 0)
			}
		}
		v = m.cal.NoteKill(r.variant, note)
		attrs = append(attrs, slog.Bool("limit_kill", kind == KillAtLimit), slog.Int64("working_floor_bytes", v.WorkingFloorBytes))
	}
	attrs = append(attrs, slog.Int("limit_kills", v.LimitKills), slog.Int("pressure_kills", v.PressureKills))
	if kill != nil {
		m.log.Warn("sizing measured", attrs...)
		return
	}
	m.log.Info("sizing measured", attrs...)
}

// noteLoadKillLocked records a kernel kill before ready: it counts as a kill at the limit and raises the idle
// footprint the next load expects by BaselineWidenPercent. A model without a KV cache, whose load peak is far
// above its idle footprint and which the plan reserves the least for, also gets a load floor of the limit it died
// at, widened by WorkingFloorWidenPercent as after a kill at the limit while serving: how far above the limit the
// load went is not known, only that it did. limit is the limit the engine died at (0: the planned one).
func (m *Manager) noteLoadKillLocked(e *entry, limit int64) {
	if !m.auto || !e.sizingFeature {
		return
	}
	rt := m.runtimes[m.pythonFor(e.spec, kindLocked(e))]
	if rt == nil {
		return
	}
	note := KillNote{Kind: KillWhileLoading}
	if e.sizing.Auto {
		// The floor is of the idle footprint without an expert cache, as the variant keeps it.
		note.BaselineFloor = (e.sizing.baseline(e.footWeights) - e.sizing.Cache) * BaselineWidenPercent / sizingPercent
		if !IsChatKind(kindLocked(e)) {
			note.LoadFloor = cmp.Or(limit, e.footprint) * WorkingFloorWidenPercent / sizingPercent
		}
	}
	key := m.variantKeyLocked(e, e.flags, rt.engineVersion, rt.mlxVersion)
	v := m.cal.NoteKill(key, note)
	m.log.Warn("sizing measured", slog.String("model", e.spec.ID), slog.String("at", "load_kill"), slog.String("basis", sizingBasis(e.sizing)),
		slog.Int64("hard_limit_bytes", e.footprint), slog.Int64("baseline_planned_bytes", e.idle),
		slog.Int64("baseline_floor_bytes", v.BaselineFloorBytes), slog.Int64("load_floor_bytes", v.LoadFloorBytes),
		slog.Int("limit_kills", v.LimitKills))
}

// ResetCalibration forgets every measurement and plans the models that hold no memory anew.
func (m *Manager) ResetCalibration() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.cal.Reset()
	m.replanIdleLocked()
	m.wakeAllLocked()
}
