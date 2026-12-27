package models

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// maxBackoffShift bounds the doubling of the hold-off so the shift cannot overflow.
const maxBackoffShift = 30

// startLoadLocked reserves memory (Unloaded/Failed -> Loading) and launches the engine.
func (m *Manager) startLoadLocked(e *entry) {
	// The load deliberately hangs off the manager context: it must outlive the request that triggered it.
	ctx, cancel := context.WithCancel(m.rootCtx)
	e.cancelLoad, e.userCancelled = cancel, false
	e.attempt++
	e.err = nil
	e.swapLoaded = e.swapCeiling > 0
	m.loading = e
	m.dropPendingLocked(e)
	m.setStateLocked(e, StateLoading)
	m.updateStandbyTiersLocked()
	spec := m.engineSpec(e)
	autoDisk := spec.CacheDir != "" && m.cfg.CacheDisk < 0
	m.logPlanLocked(e)
	m.wg.Go(func() {
		if autoDisk {
			spec.CacheDiskBytes = m.resolveCacheDisk(ctx, e.spec.ID, spec.CacheDir)
		}
		m.runLoad(ctx, e, spec)
	})
}

// logPlanLocked records how a load's memory plan departs from the plain defaults.
func (m *Manager) logPlanLocked(e *entry) {
	p := m.planLocked(e)
	if p.shrunk {
		m.log.Info("kv budget shrunk to fit the memory limit", slog.String("model", e.spec.ID),
			slog.Int64("kv_budget_bytes", p.kv), slog.Int64("memory_limit_bytes", m.cfg.MemoryLimit), slog.Int64("footprint_bytes", p.footprint))
	}
	m.log.Info("sizing plan", slog.String("model", e.spec.ID), slog.String("sizing", string(p.sizing.Mode())), slog.String("basis", sizingBasis(p.sizing)),
		slog.Int64("hard_limit_bytes", p.footprint), slog.Int64("kv_budget_bytes", p.kv), slog.String("kv_source", p.kvSource),
		slog.Int64("weights_bytes", p.weights), slog.Int64("idle_bytes", p.sizing.Idle(p.weights)), slog.Int64("runtime_bytes", p.sizing.Runtime),
		slog.Int64("working_floor_bytes", p.sizing.WorkingFloor), slog.Int("kv_layers", p.sizing.KVLayers),
		slog.Int("limit_kills", p.measured.LimitKills), slog.Int("pressure_kills", p.measured.PressureKills))
	if reason := m.fallbackLocked(e); reason != "" {
		m.log.Warn("sizing_fallback", slog.String("model", e.spec.ID), slog.String("sizing", string(SizingFixed)), slog.String("reason", reason))
	}
	if p.scratchUnknown {
		m.log.Warn("working memory of the model is neither probed nor measured, using the fixed allowance",
			slog.String("model", e.spec.ID), slog.Int64("scratch_bytes", p.kv))
	}
	if o := p.offload; o.on {
		m.log.Info("expert offload resolved", slog.String("model", e.spec.ID), slog.Bool("auto", o.auto), slog.Int64("cache_bytes", o.cache),
			slog.Int64("minimum_cache_bytes", o.floor), slog.Int64("resident_bytes", o.resident), slog.Int64("experts_bytes", o.shape.ExpertsBytes),
			slog.Int("slots_per_layer", ExpertSlots(o.cache, o.shape)), slog.Int("experts_per_layer", o.shape.Experts), slog.Bool("below_minimum", o.short))
	} else if o.reason != "" {
		m.log.Warn("expert offload is on but not possible", slog.String("model", e.spec.ID), slog.String("reason", o.reason))
	}
	if p.ngram.bytes > 0 {
		m.log.Info("n-gram scales resolved", slog.String("model", e.spec.ID), slog.Int64("scales_bytes", p.ngram.bytes),
			slog.Bool("resident", p.ngram.resident), slog.Bool("auto", p.ngram.auto))
	}
}

func (m *Manager) runLoad(ctx context.Context, e *entry, spec engine.Spec) {
	started := time.Now()
	m.log.Info("loading model", slog.String("model", e.spec.ID), slog.Int64("hard_limit_bytes", e.footprint), slog.Int64("reserved_bytes", reserveOf(e)))
	inst, err := m.deps.Launcher.Launch(ctx, spec, m.statsHandler(e))
	elapsed := time.Since(started)

	m.mu.Lock()
	defer m.mu.Unlock()
	e.cancelLoad = nil
	m.loading = nil
	if err != nil {
		m.finishFailedLoadLocked(e, err, elapsed)
		return
	}
	if m.closing || e.userCancelled {
		m.wg.Go(func() { m.stopOrphan(e, inst) })
		m.setStateLocked(e, StateStopping)
		return
	}
	ready := inst.Client.Ready()
	if e.probed && ready.Model.EffectiveKind() != e.kind {
		mismatch := fmt.Errorf("%w: probe said %q, engine said %q", ErrKindMismatch, e.kind, ready.Model.EffectiveKind())
		e.err = mismatch
		m.noteLoadFailureLocked(e)
		m.deps.Observer.LoadFinished(e.spec.ID, elapsed, mismatch)
		m.log.Error("model load failed", slog.String("model", e.spec.ID), slog.String("error", mismatch.Error()))
		m.wg.Go(func() { m.stopFailed(e, inst) })
		m.setStateLocked(e, StateStopping)
		return
	}
	r := &run{inst: inst, drain: make(chan struct{}), since: time.Now(), hardLimit: cmp.Or(ready.Limits.KernelCeilingBytes, ready.Limits.HardLimitBytes), softLimit: ready.Limits.MemoryLimitBytes, numSeqs: spec.MaxNumSeqs, modelLen: spec.MaxModelLen}
	r.kvPlanned, r.kvGranted = e.kv, ready.Limits.KVBudgetBytes
	r.activationSent = spec.ActivationBytesPerToken
	e.run, e.err = r, nil
	// The load worked: its failures are forgotten. A streak of kernel kills is not, since an engine that is
	// killed while serving loads fine every time.
	e.failStreak, e.retryAt = 0, time.Time{}
	e.loadedAt, e.lastUsed = r.since, r.since
	e.loadMS = float64(elapsed.Milliseconds())
	e.maxLen = ready.Model.MaxModelLen
	if ready.Model.KVBytesPerToken > 0 {
		e.kvCost = KVCost{PerToken: ready.Model.KVBytesPerToken, PerSeq: ready.Model.StateBytesPerSeq, Basis: BasisReady}
	}
	e.caps = Capabilities{ChatTemplate: ready.Model.HasChatTemplate, Thinking: ready.Model.HasThinking, ToolCalling: ready.Model.HasToolCalling}
	e.kind, e.modal = ready.Model.EffectiveKind(), ready.Model.Capabilities
	if !IsChatKind(e.kind) {
		r.numSeqs = 1
	}
	m.observeReadyLocked(e, r, ready)
	if IsChatKind(e.kind) && r.kvGranted > 0 && (e.kv == 0 || r.kvGranted < e.kv) {
		// The engine fits the budget against what it measured; what it granted is what requests can lease.
		m.log.Info("kv budget granted by the engine", slog.String("model", e.spec.ID), slog.Int64("kv_planned_bytes", e.kv), slog.Int64("kv_granted_bytes", r.kvGranted))
		e.kv = r.kvGranted
	}
	m.deps.Observer.LoadFinished(e.spec.ID, elapsed, nil)
	m.log.Info("model ready", slog.String("model", e.spec.ID), slog.Duration("took", elapsed))
	m.setStateLocked(e, StateReady)
	m.wg.Go(func() { m.watch(e, r) })
}

func (m *Manager) finishFailedLoadLocked(e *entry, err error, elapsed time.Duration) {
	if e.userCancelled || m.closing || errors.Is(err, context.Canceled) {
		m.log.Info("model load cancelled", slog.String("model", e.spec.ID))
		m.setStateLocked(e, StateUnloaded)
		return
	}
	e.err = redactErr(err, e.spec.Path)
	m.noteLoadFailureLocked(e)
	if errors.Is(err, engine.ErrKernelKilled) {
		var kill *engine.KernelKillError
		var limit int64
		if errors.As(err, &kill) {
			limit = kill.HardLimitBytes
		}
		m.noteLoadKillLocked(e, limit)
	}
	m.deps.Observer.LoadFinished(e.spec.ID, elapsed, err)
	m.log.Error("model load failed", slog.String("model", e.spec.ID), slog.String("error", err.Error()))
	m.setStateLocked(e, StateFailed)
}

// noteLoadFailureLocked counts a failed load and, from the threshold on, holds the model's loads off for
// base * 2^(failures - threshold), capped.
func (m *Manager) noteLoadFailureLocked(e *entry) {
	e.failStreak++
	m.holdOffLocked(e, e.failStreak, "model load held off")
}

// noteKernelKillLocked counts a kernel kill of a serving engine and holds the model's loads off by the same rule
// as failed loads, so that a model the kernel keeps killing is not reloaded in a loop.
func (m *Manager) noteKernelKillLocked(e *entry) {
	e.killStreak++
	m.holdOffLocked(e, e.killStreak, "model held off after kernel kills")
}

func (m *Manager) holdOffLocked(e *entry, streak int, msg string) {
	if streak < m.cfg.LoadFailThreshold {
		return
	}
	hold := m.cfg.LoadBackoffMax
	if shift := streak - m.cfg.LoadFailThreshold; shift < maxBackoffShift {
		hold = min(m.cfg.LoadBackoffBase<<shift, hold)
	}
	e.retryAt = time.Now().Add(hold)
	m.log.Warn(msg, slog.String("model", e.spec.ID), slog.Int("failures", streak), slog.Duration("hold", hold))
}

// clearLoadBackoffLocked forgets the failures and kernel kills of a model: an operator asked for a fresh try.
func (m *Manager) clearLoadBackoffLocked(e *entry) {
	e.failStreak, e.killStreak, e.retryAt = 0, 0, time.Time{}
}

// backoffErrLocked is the refusal for a request that would reload a model whose circuit is open; nil when it may load.
func (m *Manager) backoffErrLocked(e *entry) error {
	left := time.Until(e.retryAt)
	if e.retryAt.IsZero() || left <= 0 {
		return nil
	}
	return &LoadBackoffError{Model: e.spec.ID, RetryAfter: left, Failures: max(e.failStreak, e.killStreak), Cause: e.err}
}

// stopOrphan stops an instance whose load finished after the model was cancelled; memory stays
// reserved by the Stopping state until the process is gone.
func (m *Manager) stopOrphan(e *entry, inst *engine.Instance) {
	if err := inst.Stop(); err != nil {
		m.log.Warn("stop cancelled load", slog.String("error", err.Error()))
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.setStateLocked(e, StateUnloaded)
}

// stopFailed stops an engine that must not serve and then marks the model failed.
func (m *Manager) stopFailed(e *entry, inst *engine.Instance) {
	if err := inst.Stop(); err != nil {
		m.log.Warn("stop rejected engine", slog.String("error", err.Error()))
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.setStateLocked(e, StateFailed)
}

// watch converts an unexpected engine exit into the Failed state.
func (m *Manager) watch(e *entry, r *run) {
	select {
	case <-r.inst.Done():
	case <-m.rootCtx.Done():
		return
	}
	m.mu.Lock()
	if r.stopping || e.run != r {
		m.mu.Unlock()
		return
	}
	r.stopping = true
	reason := r.inst.Client.Err()
	m.setStateLocked(e, StateStopping)
	m.mu.Unlock()

	// The connection closes while the kernel is still tearing the process down. Killing it now would make the
	// exit our own SIGKILL; letting it finish first tells a kill at the memory limit from a crash.
	select {
	case <-r.inst.Exited():
	case <-time.After(m.cfg.CrashExitGrace):
	}
	r.inst.Kill()
	if kerr := r.inst.KernelKill(); kerr != nil {
		reason = kerr
	}
	m.log.Error("engine exited unexpectedly", slog.String("model", e.spec.ID), slog.Any("reason", reason),
		slog.Any("exit", r.inst.ExitError()), slog.Bool("kernel_killed", errors.Is(reason, engine.ErrKernelKilled)))

	m.mu.Lock()
	defer m.mu.Unlock()
	m.lastExit = time.Now()
	var kill *engine.KernelKillError
	if errors.As(reason, &kill) {
		m.observeEndLocked(e, r, kill)
		m.noteKernelKillLocked(e)
	}
	e.run = nil
	e.err = redactErr(fmt.Errorf("engine exited: %w", reason), e.spec.Path)
	e.statsRaw, e.stats, e.tps = nil, nil, 0
	m.setStateLocked(e, StateFailed)
	m.updateStandbyTiersLocked()
}

// beginStopLocked moves a ready/draining model to Stopping and stops its engine asynchronously.
func (m *Manager) beginStopLocked(e *entry) {
	r := e.run
	r.stopping = true
	m.setStateLocked(e, StateStopping)
	m.wg.Go(func() {
		if err := r.inst.Stop(); err != nil {
			m.log.Warn("engine stop", slog.String("model", e.spec.ID), slog.String("error", err.Error()))
		}
		var used int64
		var usedErr error
		if r.evicted && m.deps.System != nil {
			used, usedErr = m.deps.System.SwapUsedBytes()
		}
		m.mu.Lock()
		defer m.mu.Unlock()
		m.lastExit = time.Now()
		m.observeEndLocked(e, r, nil)
		var diskFull int64
		if e.stats != nil {
			diskFull = e.stats.PrefixDiskFullTotal
		}
		e.run, e.killStreak = nil, 0
		e.statsRaw, e.stats, e.tps = nil, nil, 0
		m.log.Info("model unloaded", slog.String("model", e.spec.ID), slog.Int64("prefix_disk_full_total", diskFull))
		m.setStateLocked(e, StateUnloaded)
		m.updateStandbyTiersLocked()
		if r.evicted && m.deps.System != nil {
			// The engine is gone from the books now: its memory must not stay in the new baseline.
			m.resetSwapBaselineLocked(used, usedErr)
		}
	})
}

func (m *Manager) statsHandler(e *entry) engine.StatsHandler {
	return func(u engine.StatsUpdate) {
		now := time.Now()
		m.mu.Lock()
		s := u.Stats
		e.stats, e.statsRaw = &s, u.Raw
		if !e.prevAt.IsZero() && s.GenerationTokensTotal >= e.prevTotal {
			if dt := now.Sub(e.prevAt).Seconds(); dt > 0 {
				e.tps = float64(s.GenerationTokensTotal-e.prevTotal) / dt
			}
		}
		e.prevTotal, e.prevAt = s.GenerationTokensTotal, now
		m.mu.Unlock()
		m.deps.Observer.Stats(e.spec.ID, s)
	}
}

// ReapIdle unloads ready, unpinned, idle models whose idle TTL elapsed; it returns their ids.
func (m *Manager) ReapIdle() []string {
	now := time.Now()
	var reaped []string
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, e := range m.entries {
		ttl := e.spec.IdleTTL
		if ttl == 0 {
			ttl = m.cfg.IdleTTL
		}
		if ttl <= 0 || e.state != StateReady || e.spec.Pinned || e.run.inflight > 0 || e.waiters > 0 || now.Sub(e.lastUsed) < ttl {
			continue
		}
		m.log.Info("unloading idle model", slog.String("model", e.spec.ID), slog.Duration("ttl", ttl))
		m.beginStopLocked(e)
		reaped = append(reaped, e.spec.ID)
	}
	return reaped
}

// Run drives the idle TTL janitor until ctx ends.
func (m *Manager) Run(ctx context.Context) {
	t := time.NewTicker(m.cfg.IdleCheckInterval)
	defer t.Stop()
	swap := time.NewTicker(m.cfg.SwapPollInterval)
	defer swap.Stop()
	for {
		select {
		case <-swap.C:
			m.PollSwap()
		case <-t.C:
			m.ReapIdle()
			m.EnforceMemoryLimit()
		case <-ctx.Done():
			return
		}
	}
}

// Shutdown stops every engine and waits for the manager goroutines (bounded by ctx).
func (m *Manager) Shutdown(ctx context.Context) error {
	m.mu.Lock()
	m.closing = true
	m.cancelMeasure()
	for _, e := range m.entries {
		switch e.state {
		case StateReady, StateDraining:
			m.beginStopLocked(e)
		case StateLoading:
			e.userCancelled = true
			e.cancelLoad()
		case StateUnloaded, StateStopping, StateFailed:
		}
	}
	m.wakeAllLocked()
	m.mu.Unlock()

	done := make(chan struct{})
	go func() {
		m.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
		m.cancelRoot()
		return nil
	case <-ctx.Done():
		m.cancelRoot()
		return fmt.Errorf("waiting for engines to stop: %w", ctx.Err())
	}
}

// swapVictimRank orders swap-eviction candidates: lower is stopped first. Unpinned idle engines go
// before unpinned busy ones, those before pinned idle, and pinned busy engines go last.
func swapVictimRank(e *entry) int {
	rank := 0
	if e.spec.Pinned {
		rank += 2
	}
	if e.run.inflight > 0 {
		rank++
	}
	return rank
}

func actualFootprint(e *entry) int64 {
	if e.stats == nil {
		return 0
	}
	return e.stats.FootprintBytes
}

// PollSwap reads the system swap usage once and stops an engine when the growth since the baseline
// exceeds memory.swap_limit. macOS has no per-process swap cap, so the limit is measured on the
// system and enforced by stopping engines. Run calls it on a ticker.
func (m *Manager) PollSwap() {
	if m.deps.System == nil {
		return
	}
	used, err := m.deps.System.SwapUsedBytes()
	m.mu.Lock()
	defer m.mu.Unlock()
	if err != nil {
		if !m.swapReadFailed {
			m.swapReadFailed = true
			m.log.Warn("cannot read system swap usage, swap limit not enforced", slog.String("error", err.Error()))
		}
		return
	}
	m.swapReadFailed = false
	// Swap that other apps push up while nothing runs here is not ours to police.
	if !m.baselineSet || !m.workLocked() {
		m.moveSwapBaselineLocked(used)
	}
	m.measureSwapLocked(used)
	m.enforceSwapLimitLocked()
}

// ownMemoryLocked is the memory the engines hold: the footprint a running engine reports in its stats, and for an
// engine that has not reported yet (one still loading reports nothing before it is ready) the hard limit its
// load was planned with, the most it may take.
func (m *Manager) ownMemoryLocked() int64 {
	var sum int64
	for _, e := range m.entries {
		switch {
		case !holdsMemory(e.state):
		case e.stats != nil:
			sum += e.stats.FootprintBytes
		default:
			sum += e.footprint
		}
	}
	return sum
}

// moveSwapBaselineLocked starts counting swap growth from the swap used now and the memory the engines hold now.
func (m *Manager) moveSwapBaselineLocked(used int64) {
	m.swapBaseline, m.ownBaseline, m.baselineSet = used, m.ownMemoryLocked(), true
}

// measureSwapLocked sets the swap growth since the baseline. The part counted against the engines is at most the
// growth of the memory they hold over the same interval: an engine cannot push out more memory than it took, and
// the rest of the swap is some other program's.
func (m *Manager) measureSwapLocked(used int64) {
	m.swapSystemGrowth = max(0, used-m.swapBaseline)
	m.swapOwnGrowth = max(0, m.ownMemoryLocked()-m.ownBaseline)
	m.swapGrowth = min(m.swapSystemGrowth, m.swapOwnGrowth)
}

// workLocked reports whether any engine has work: a request in flight or waiting, or a load in progress.
func (m *Manager) workLocked() bool {
	if m.loading != nil {
		return true
	}
	for _, e := range m.entries {
		if e.state == StateLoading || e.waiters > 0 || e.run != nil && e.run.inflight > 0 {
			return true
		}
	}
	return false
}

// SwapEnforcing reports whether the swap limit is being enforced right now (work is running).
func (m *Manager) SwapEnforcing() bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.cfg.SwapLimit > 0 && m.workLocked()
}

// enforceSwapLimitLocked stops one engine when the swap growth is over the limit. It does nothing
// without running engines, with the limit disabled, or while a previous swap victim is stopping.
func (m *Manager) enforceSwapLimitLocked() {
	limit := m.cfg.SwapLimit
	if limit <= 0 || m.swapGrowth <= limit {
		return
	}
	var victim *entry
	for _, e := range m.entries {
		if e.run != nil && e.run.evicted {
			return
		}
		if e.run == nil || (e.state != StateReady && e.state != StateDraining) {
			continue
		}
		if victim == nil || swapVictimRank(e) < swapVictimRank(victim) ||
			(swapVictimRank(e) == swapVictimRank(victim) && actualFootprint(e) > actualFootprint(victim)) {
			victim = e
		}
	}
	if victim == nil {
		return
	}
	m.log.Warn("swap growth over the limit, stopping engine",
		slog.String("model", victim.spec.ID), slog.Int64("footprint_bytes", actualFootprint(victim)),
		slog.Int64("swap_growth_bytes", m.swapGrowth), slog.Int64("swap_system_growth_bytes", m.swapSystemGrowth),
		slog.Int64("own_memory_growth_bytes", m.swapOwnGrowth), slog.Int64("swap_limit_bytes", limit),
		slog.Int("inflight", victim.run.inflight))
	m.deps.Observer.MemoryEviction(EvictionReasonSwap)
	m.noteSwapStopLocked(victim)
	victim.run.evicted = true
	if victim.run.inflight > 0 {
		victim.run.inst.Client.Fail(fmt.Errorf("%w: system swap grew by %d bytes, limit %d; model %s was stopped",
			ErrSwapLimitExceeded, m.swapGrowth, limit, victim.spec.ID))
	}
	m.beginStopLocked(victim)
}

// noteSwapStopLocked remembers for the next load of e how much memory it could keep: its footprint at the stop
// less the swap growth counted against the engines. The ceiling lasts for one load (see entry.swapCeiling); a
// model that cannot keep its experts on disk gets none. A model stopped for swap under a ceiling gets a lower
// one, from the latest figures; below the offload minimum the plan is short and the load is refused.
func (m *Manager) noteSwapStopLocked(e *entry) {
	if m.offloadModeLocked(e) != wire.OffloadAuto {
		return
	}
	b, applies := m.offloadBoundsLocked(e, m.ceilingLocked(e))
	if !applies {
		return
	}
	held := cmp.Or(actualFootprint(e), e.footprint)
	ceiling := held - m.swapGrowth
	if ceiling < b.MinimumBytes {
		// The first stop leaves the model its offload minimum to try; one that was stopped there has nothing
		// lower, so its next load is planned below the minimum and refused.
		ceiling = b.MinimumBytes
		if e.swapCeiling > 0 && e.swapCeiling <= b.MinimumBytes {
			ceiling--
		}
	}
	e.swapCeiling, e.swapLoaded = ceiling, false
}

// resetSwapBaselineLocked starts counting swap growth anew after an eviction: swap already written does not come
// back at once, so without this the gateway would evict every engine and then refuse forever. used is the swap
// read after the engine stopped.
func (m *Manager) resetSwapBaselineLocked(used int64, err error) {
	if err != nil {
		m.log.Warn("cannot reset swap baseline", slog.String("error", err.Error()))
		return
	}
	m.moveSwapBaselineLocked(used)
	m.swapGrowth, m.swapSystemGrowth, m.swapOwnGrowth = 0, 0, 0
}
