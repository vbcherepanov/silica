package models

import (
	"context"
	"encoding/json"
	"log/slog"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Info is an immutable snapshot of one model for the admin API, metrics and /v1/models.
type Info struct {
	ID        string
	Path      string
	Aliases   []string
	Source    string
	State     State
	Pinned    bool
	IsDefault bool
	// DefaultFor lists the kinds the model is the default for (a request without a model on that route picks it).
	DefaultFor []string
	// InterpreterSetting names the setting that decides the engine interpreter: models[].python,
	// engine.python_by_kind.<kind> or engine.python (never a path).
	InterpreterSetting string
	Error              string
	WeightsBytes       int64
	FootprintBytes     int64
	// ReservedBytes is what the model holds against the memory limit now: 0 unloaded, its measured need when
	// loaded; FootprintBytes is the ceiling (the hard limit).
	ReservedBytes int64
	// FootprintActualBytes, SwappedBytes and HardLimitBytes come from the running engine; 0 when not running.
	FootprintActualBytes int64
	SwappedBytes         int64
	// HardLimitBytes is the kernel limit in force on the running process (the ceiling of its standby tier when it
	// started as a standby, else the model's own limit); SoftLimitBytes is the memory limit the engine enforces.
	HardLimitBytes int64
	SoftLimitBytes int64
	KVBudgetBytes  int64
	// OverheadBytes is what the footprint holds beyond the weights and the KV budget (loading overhead, scratch,
	// process overhead); KVSequences is the number of parallel sequences the KV budget is sized for.
	OverheadBytes int64
	KVSequences   int
	MaxModelLen   int
	MaxNumSeqs    int
	// Options are the dtype and mixture-of-experts options the engine is (or will be) started with; empty
	// and 0 are the engine defaults.
	Options         EngineOptions
	IdleTTL         time.Duration
	LoadedAt        time.Time
	LastUsedAt      time.Time
	LoadMS          float64
	Inflight        int
	Waiting         int
	TokensPerSecond float64
	Capabilities    Capabilities
	// Kind is the model kind; empty while it is not known (not configured, never loaded).
	Kind string
	// Modal is the capability object of the last ready event; nil when never loaded.
	Modal     *wire.Capabilities
	EngineRaw json.RawMessage
	Stats     *wire.Stats
}

// Loaded reports whether requests can be served right now.
func (i Info) Loaded() bool { return i.State == StateReady }

// MemoryStats is the global memory accounting snapshot.
type MemoryStats struct {
	LimitBytes        int64
	ReservedBytes     int64
	EngineActiveBytes int64
	// SwapLimitBytes is memory.swap_limit (0 = disabled); EngineFootprintBytes sums the running engines.
	SwapLimitBytes       int64
	EngineFootprintBytes int64
	// SwapGrowthBytes is the swap growth counted against the engines (the smaller of the system growth and the
	// growth of the memory they hold); it is also reported as the overview's engine_swapped_bytes.
	// SwapSystemGrowthBytes is the growth of system swap usage since the baseline, whoever caused it.
	SwapGrowthBytes, SwapSystemGrowthBytes int64
}

func (m *Manager) infoLocked(e *entry) Info {
	defaultFor := m.defaultKindsLocked(e)
	p := m.planLocked(e)
	if e.run != nil {
		p.numSeqs, p.modelLen = e.run.numSeqs, e.run.modelLen
	}
	i := Info{
		ID: e.spec.ID, Path: e.spec.Path, Aliases: append([]string(nil), e.spec.Aliases...), Source: e.spec.Source,
		State: e.state, Pinned: e.spec.Pinned, IsDefault: len(defaultFor) > 0, DefaultFor: defaultFor, InterpreterSetting: m.interpreterSetting(e.spec, kindLocked(e)),
		WeightsBytes: e.weights, FootprintBytes: e.footprint, ReservedBytes: reserveOf(e), KVBudgetBytes: e.kv,
		MaxModelLen:   firstPositive(e.maxLen, p.modelLen),
		MaxNumSeqs:    p.numSeqs,
		Options:       m.engineOptionsLocked(e),
		OverheadBytes: e.footprint - e.footWeights - e.kv, KVSequences: firstPositive(p.numSeqs, EngineDefaultNumSeqs),
		IdleTTL:  firstDuration(e.spec.IdleTTL, m.cfg.IdleTTL),
		LoadedAt: e.loadedAt, LastUsedAt: e.lastUsed, LoadMS: e.loadMS, Waiting: e.waiters,
		TokensPerSecond: e.tps, Capabilities: e.caps, EngineRaw: e.statsRaw, Kind: kindLocked(e), Modal: e.modal,
	}
	if e.err != nil {
		i.Error = e.err.Error()
	}
	if e.unavailable != "" {
		i.State, i.Error = StateUnavailable, e.unavailable
	}
	if e.run != nil {
		i.Inflight = e.run.inflight
		i.HardLimitBytes, i.SoftLimitBytes = e.run.hardLimit, e.run.softLimit
	}
	if e.stats != nil {
		s := *e.stats
		i.Stats = &s
		i.FootprintActualBytes, i.SwappedBytes = s.FootprintBytes, s.SwappedBytes
	}
	return i
}

func firstDuration(vals ...time.Duration) time.Duration {
	for _, v := range vals {
		if v > 0 {
			return v
		}
	}
	return 0
}

// List returns snapshots of every model in registration order.
func (m *Manager) List() []Info {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]Info, 0, len(m.entries))
	for _, e := range m.entries {
		out = append(out, m.infoLocked(e))
	}
	return out
}

// Get returns the snapshot of one model by canonical id.
func (m *Manager) Get(id string) (Info, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, err := m.lookupLocked(id)
	if err != nil {
		return Info{}, err
	}
	return m.infoLocked(e), nil
}

// DefaultID returns the default model id.
func (m *Manager) DefaultID() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.defaultIDLocked()
}

// Names returns every id and alias with the canonical info, for /v1/models.
func (m *Manager) Names() map[string]Info {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make(map[string]Info, len(m.byName))
	for name, e := range m.byName {
		out[name] = m.infoLocked(e)
	}
	return out
}

// Memory returns the global memory accounting.
func (m *Manager) Memory() MemoryStats {
	m.mu.Lock()
	defer m.mu.Unlock()
	ms := MemoryStats{LimitBytes: m.cfg.MemoryLimit, ReservedBytes: m.reservedLocked(), SwapLimitBytes: m.cfg.SwapLimit, SwapGrowthBytes: m.swapGrowth, SwapSystemGrowthBytes: m.swapSystemGrowth}
	for _, e := range m.entries {
		if e.stats != nil {
			ms.EngineActiveBytes += e.stats.ActiveMemoryBytes
			ms.EngineFootprintBytes += e.stats.FootprintBytes
		}
	}
	return ms
}

// QueueDepth is the number of requests currently waiting in Acquire.
func (m *Manager) QueueDepth() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.queued
}

// SetPinned pins or unpins a model; pinned models are never eviction victims.
func (m *Manager) SetPinned(id string, pinned bool) (Info, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, err := m.lookupLocked(id)
	if err != nil {
		return Info{}, err
	}
	e.spec.Pinned = pinned
	m.wakeAllLocked()
	return m.infoLocked(e), nil
}

// SetDefault makes a model the default.
func (m *Manager) SetDefault(id string) (Info, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, err := m.lookupLocked(id)
	if err != nil {
		return Info{}, err
	}
	m.setDefaultLocked(e)
	return m.infoLocked(e), nil
}

// Load starts an asynchronous load with the same memory rules as a request-triggered one.
// Errors that can never resolve (too large, pinned models in the way) are reported immediately.
func (m *Manager) Load(id string) error {
	m.mu.Lock()
	e, err := m.lookupLocked(id)
	if err != nil {
		m.mu.Unlock()
		return err
	}
	if m.closing {
		m.mu.Unlock()
		return ErrShuttingDown
	}
	if e.state == StateReady || e.state == StateLoading {
		m.mu.Unlock()
		return nil
	}
	if err := m.checkFitsLocked(e, needOf(e, 0)); err != nil {
		m.mu.Unlock()
		return err
	}
	m.clearLoadBackoffLocked(e)
	m.mu.Unlock()
	m.wg.Go(func() { m.backgroundLoad(e) })
	return nil
}

func (m *Manager) backgroundLoad(e *entry) {
	ctx, cancel := context.WithTimeout(m.rootCtx, m.cfg.AdminLoadTimeout)
	defer cancel()
	if _, err := m.acquire(ctx, e, acquireOpts{bypassQueue: true}); err != nil {
		m.log.Warn("background load did not complete", slog.String("model", e.spec.ID), slog.String("error", err.Error()))
	}
}

// Unload stops a model. Without force it drains first (new requests are not admitted);
// with force in-flight requests are cancelled by the engine shutdown.
func (m *Manager) Unload(id string, force bool) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, err := m.lookupLocked(id)
	if err != nil {
		return err
	}
	m.unloadLocked(e, force)
	return nil
}

func (m *Manager) unloadLocked(e *entry, force bool) {
	switch e.state {
	case StateReady:
		if force || e.run.inflight == 0 {
			m.beginStopLocked(e)
		} else {
			m.setStateLocked(e, StateDraining)
		}
	case StateDraining:
		if force {
			m.beginStopLocked(e)
		}
	case StateLoading:
		e.userCancelled = true
		e.cancelLoad()
	case StateUnloaded, StateStopping, StateFailed:
	}
}

// Activate makes a model the default, loads it and unloads every other unpinned model once idle.
func (m *Manager) Activate(id string) error {
	m.mu.Lock()
	e, err := m.lookupLocked(id)
	if err != nil {
		m.mu.Unlock()
		return err
	}
	if err := m.checkFitsLocked(e, needOf(e, 0)); err != nil {
		m.mu.Unlock()
		return err
	}
	m.setDefaultLocked(e)
	for _, other := range m.entries {
		if other != e && !other.spec.Pinned && other.state != StateLoading {
			m.unloadLocked(other, false)
		}
	}
	m.wakeAllLocked()
	m.mu.Unlock()
	return m.Load(id)
}

// setDefaultLocked makes a model the default of its own kind (chat and vision share one default).
func (m *Manager) setDefaultLocked(e *entry) {
	k := kindLocked(e)
	if k == "" || k == wire.KindChatModel || k == wire.KindVisionModel {
		m.defaultSet = e.spec.ID
		return
	}
	m.kindDefaults[k] = e.spec.ID
}
