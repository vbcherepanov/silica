package models

import (
	"context"
	"fmt"
	"log/slog"
	"slices"
	"sync"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Lease pins a ready model for the duration of one request.
type Lease struct {
	// ModelID is the canonical model id; FellBack is true when fallback_to_default applied.
	ModelID     string
	FellBack    bool
	Client      *engine.Client
	MaxModelLen int
	// Kind is the kind the engine reported (chat when it predates kinds); Caps are its capabilities, nil when none.
	Kind string
	Caps *wire.Capabilities

	m    *Manager
	e    *entry
	r    *run
	kv   int64
	once sync.Once
}

// Draining is closed when the model is asked to drain: it stops as soon as the leases are returned, so a
// holder that can give its lease back early should. A lease that pins nothing never drains.
func (l *Lease) Draining() <-chan struct{} {
	if l.r == nil {
		return nil
	}
	return l.r.drain
}

// Release returns the lease; it is idempotent, and a lease that pins nothing (not made by a Manager) has nothing to return.
func (l *Lease) Release() {
	if l.m == nil {
		return
	}
	l.once.Do(func() { l.m.release(l.e, l.r, l.kv) })
}

type waiter struct {
	queued   bool
	demanded bool
	swapped  bool
	seen     uint64
	// seq is the arrival order; p is the entry in the wait queue while the request waits.
	seq uint64
	p   *parked
}

type waitSpec struct {
	ch <-chan struct{}
	at time.Time
}

type stepResult struct {
	lease *Lease
	done  bool
	wait  waitSpec
}

type acquireOpts struct {
	// lease false means "just make it ready" (admin load): no inflight accounting.
	lease bool
	// bypassQueue skips max_queue accounting (admin-initiated loads).
	bypassQueue bool
	// need is what the request asks of the KV cache; zero for admin loads and models without one.
	need KVNeed
}

// Acquire returns a lease on a ready engine for the named model, loading it (and evicting
// others) as needed. It blocks until ready, the context ends, or a domain error occurs.
func (m *Manager) Acquire(ctx context.Context, name string) (*Lease, error) {
	m.mu.Lock()
	e, fellBack, err := m.resolveLocked(name)
	m.mu.Unlock()
	if err != nil {
		return nil, err
	}
	l, err := m.acquire(ctx, e, acquireOpts{lease: true, need: kvNeedFrom(ctx)})
	if l != nil {
		l.FellBack = fellBack
	}
	return l, err
}

func (m *Manager) acquire(ctx context.Context, e *entry, o acquireOpts) (*Lease, error) {
	var w waiter
	defer m.leave(e, &w)
	for {
		m.mu.Lock()
		m.arriveLocked(&w)
		res, err := m.step(e, &w, o) //nolint:contextcheck // loads outlive the requesting call by design
		m.mu.Unlock()
		if err != nil {
			return nil, err
		}
		if res.done {
			return res.lease, nil
		}
		if err := res.wait.block(ctx); err != nil {
			return nil, fmt.Errorf("waiting for model %q: %w", e.spec.ID, err)
		}
	}
}

func (w waitSpec) block(ctx context.Context) error {
	var timer <-chan time.Time
	if !w.at.IsZero() {
		t := time.NewTimer(time.Until(w.at))
		defer t.Stop()
		timer = t.C
	}
	select {
	case <-w.ch:
		return nil
	case <-timer:
		return nil
	case <-ctx.Done():
		return context.Cause(ctx)
	}
}

func (m *Manager) leave(e *entry, w *waiter) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if w.queued {
		m.queued--
		e.waiters--
	}
	if w.demanded {
		e.demand--
		if e.demand == 0 {
			m.dropPendingLocked(e)
			if !holdsMemory(e.state) {
				// Nobody waits for the load the ceiling was made for.
				m.dropAvailCeilingLocked(e)
			}
		}
	}
	// A request that leaves, woken or not, may be what the next one was waiting behind: pass the queue on.
	if m.unparkLocked(w) || w.demanded {
		m.wakeLocked()
	}
}

func (m *Manager) dropPendingLocked(e *entry) {
	m.pending = slices.DeleteFunc(m.pending, func(p *entry) bool { return p == e })
}

func (m *Manager) waitLocked(e *entry, w *waiter, o acquireOpts, at time.Time, r parkReq) (stepResult, error) {
	if !w.queued {
		if !o.bypassQueue && m.queued >= m.cfg.MaxQueue {
			m.deps.Observer.QueueRejected()
			return stepResult{}, fmt.Errorf("%w: %d requests waiting", ErrQueueFull, m.queued)
		}
		w.queued = true
		m.queued++
		e.waiters++
	}
	return stepResult{wait: waitSpec{ch: m.parkLocked(e, w, r), at: at}}, nil
}

// step evaluates one Acquire iteration under the mutex.
func (m *Manager) step(e *entry, w *waiter, o acquireOpts) (stepResult, error) {
	if m.closing {
		return stepResult{}, ErrShuttingDown
	}
	switch e.state {
	case StateReady:
		return m.admitLocked(e, w, o)
	case StateLoading:
		w.seen = e.attempt
		return m.waitLocked(e, w, o, time.Time{}, parkReq{kind: parkEntry})
	case StateDraining, StateStopping:
		return m.waitLocked(e, w, o, time.Time{}, parkReq{kind: parkEntry})
	case StateFailed:
		if w.seen != 0 && w.seen == e.attempt {
			return stepResult{}, fmt.Errorf("%w: %s: %w", ErrLoadFailed, e.spec.ID, e.err)
		}
		if err := m.backoffErrLocked(e); err != nil {
			return stepResult{}, err
		}
	case StateUnloaded:
		if o.bypassQueue && w.seen != 0 && w.seen == e.attempt {
			return stepResult{}, fmt.Errorf("%w: load of %s was cancelled", ErrConflict, e.spec.ID)
		}
	}
	if m.runtimePendingLocked(e) {
		// The plan of the load follows from the runtime of its interpreter, which is being measured.
		return m.waitLocked(e, w, o, time.Time{}, parkReq{kind: parkEntry})
	}
	return m.stepLoadLocked(e, w, o)
}

// admitLocked leases a ready engine. The request reserves the KV memory it can use; when the Mac cannot
// give that without the models that are not needed, those are evicted, and only then.
func (m *Manager) admitLocked(e *entry, w *waiter, o acquireOpts) (stepResult, error) {
	if !o.lease {
		return stepResult{done: true}, nil
	}
	kv := kvBytesFor(e, o.need)
	e.run.kvLeased += kv
	if short := m.reservedLocked() - m.cfg.MemoryLimit; kv > 0 && short > 0 {
		e.run.kvLeased -= kv
		return m.makeRoomLocked(e, w, o, short)
	}
	e.run.inflight++
	e.run.served++
	e.lastUsed = time.Now()
	return stepResult{done: true, lease: &Lease{
		ModelID: e.spec.ID, Client: e.run.inst.Client, MaxModelLen: e.maxLen, Kind: e.kind, Caps: e.modal, m: m, e: e, r: e.run, kv: kv,
	}}, nil
}

// makeRoomLocked frees short bytes for a request on a ready model by evicting other models, or waits for
// requests running on them; it fails when nothing can give the memory back.
func (m *Manager) makeRoomLocked(e *entry, w *waiter, o acquireOpts, short int64) (stepResult, error) {
	kv := kvBytesFor(e, o.need)
	park := parkReq{kind: parkMemory, need: kv}
	reclaiming := m.tearingDownLocked()
	if reclaiming >= short {
		return m.waitLocked(e, w, o, time.Time{}, park)
	}
	wake, left := m.evictLocked(e, w, short-reclaiming)
	if left > 0 && wake.IsZero() && !m.leasesHoldKVLocked() {
		return stepResult{}, m.shortageLocked(e, needOf(e, kv), 0)
	}
	return m.waitLocked(e, w, o, wake, park)
}

func (m *Manager) checkFitsLocked(e *entry, need int64) error {
	if e.unavailable != "" {
		return fmt.Errorf("%w: %s: %s", ErrUnavailable, e.spec.ID, e.unavailable)
	}
	if e.footprint > m.cfg.MemoryLimit {
		return m.tooLargeLocked(e)
	}
	pinned := m.pinnedLocked(e)
	if need > m.cfg.MemoryLimit-pinned {
		return &MemoryError{Model: e.spec.ID, Cause: MemoryCausePinned, NeedBytes: need,
			AvailableBytes: m.cfg.MemoryLimit - pinned, LimitBytes: m.cfg.MemoryLimit, PinnedBytes: pinned}
	}
	return nil
}

// pinnedLocked is the memory pinned loaded models other than e hold.
func (m *Manager) pinnedLocked(e *entry) int64 {
	var pinned int64
	for _, o := range m.entries {
		if o != e && o.spec.Pinned {
			pinned += reserveOf(o)
		}
	}
	return pinned
}

// shortLocked is how much memory a load of need bytes still lacks. With the available-memory check on,
// models being torn down do not count against the limit: whether their memory is really back is what the
// Mac's own figure says, so the load does not wait for a victim's shutdown when the memory is there.
func (m *Manager) shortLocked(need int64) (short int64, checked bool) {
	held := m.reservedLocked()
	avail, checked := m.availableLocked()
	if checked {
		held -= m.tearingDownLocked()
	}
	short = need - (m.cfg.MemoryLimit - held)
	if checked {
		short = max(short, need-avail)
	}
	return short, checked
}

// stepLoadLocked decides one step of a load. It owns the choice to load a model with its experts on disk because
// the Mac has too little available memory: that plan is made afresh at every step (the ceiling of an earlier step
// is dropped first) and only after eviction of what can be evicted was taken into account.
func (m *Manager) stepLoadLocked(e *entry, w *waiter, o acquireOpts) (stepResult, error) {
	m.dropAvailCeilingLocked(e)
	return m.loadStepLocked(e, w, o)
}

func (m *Manager) loadStepLocked(e *entry, w *waiter, o acquireOpts) (stepResult, error) {
	kv := kvBytesFor(e, o.need)
	need := needOf(e, kv)
	if err := m.checkFitsLocked(e, need); err != nil {
		return stepResult{}, err
	}
	if e.swapCeiling > 0 && e.offloadPlan.short {
		// The swap limit stopped the model at its offload minimum: there is no smaller plan to load. The refusal
		// ends the load the ceiling was for.
		avail, _ := m.availableLocked()
		err := m.shortageLocked(e, need, avail)
		err.OffloadMinimumBytes = e.offloadPlan.minimum
		e.swapCeiling, e.swapLoaded = 0, false
		m.replanLocked(e)
		return stepResult{}, err
	}
	if !w.demanded {
		w.demanded = true
		e.demand++
	}
	if !slices.Contains(m.pending, e) {
		m.pending = append(m.pending, e)
	}
	turn := parkReq{kind: parkTurn}
	if m.pending[0] != e || m.loading != nil || m.memoryLeaderLocked(e, w) {
		return m.waitLocked(e, w, o, time.Time{}, turn)
	}
	park := parkReq{kind: parkMemory, need: need, forLoad: true}
	short, checked := m.shortLocked(need)
	if short <= 0 {
		e.loadKV = kv
		m.startLoadLocked(e)
		w.seen = e.attempt
		return m.waitLocked(e, w, o, time.Time{}, parkReq{kind: parkEntry})
	}
	reclaiming := m.tearingDownLocked()
	if reclaiming >= short {
		return m.waitLocked(e, w, o, time.Time{}, park)
	}
	if avail, _ := m.availableLocked(); checked && avail < m.cfg.MemoryLimit-m.reservedLocked() && reclaiming+m.evictableLocked(e) < short {
		if at, ok := m.reclaimWakeLocked(); ok {
			return m.waitLocked(e, w, o, at, park)
		}
		var minimum int64
		if e.availCeiling == 0 {
			var planned bool
			if planned, minimum = m.offloadForAvailableLocked(e, avail, reclaiming+m.evictableLocked(e)); planned {
				return m.loadStepLocked(e, w, o)
			}
		}
		err := m.shortageLocked(e, need, avail)
		err.OffloadMinimumBytes = minimum
		return stepResult{}, err
	}
	wake, _ := m.evictLocked(e, w, short-reclaiming)
	return m.waitLocked(e, w, o, wake, park)
}

// reclaimWakeLocked tells whether the Mac's missing memory may still be coming back from an engine that exited a
// moment ago, and when to look again. A load that finds the Mac short in that window waits instead of failing.
func (m *Manager) reclaimWakeLocked() (time.Time, bool) {
	if m.lastExit.IsZero() {
		return time.Time{}, false
	}
	now := time.Now()
	left := m.lastExit.Add(m.cfg.ReclaimGrace).Sub(now)
	if left <= 0 {
		return time.Time{}, false
	}
	return now.Add(min(m.cfg.ReclaimPoll, left)), true
}

// availableLocked reads the memory the Mac can give a new process right now. The second result is
// false when the check is disabled or the system cannot be read.
func (m *Manager) availableLocked() (int64, bool) {
	if !m.cfg.RequireAvailable || m.deps.System == nil {
		return 0, false
	}
	avail, err := m.deps.System.AvailableMemoryBytes()
	if err != nil {
		m.log.Warn("cannot read available memory, skipping the admission check", slog.String("error", err.Error()))
		return 0, false
	}
	return avail, true
}

// evictableLocked is what the ready, unpinned models other than target reserve.
func (m *Manager) evictableLocked(target *entry) int64 {
	var sum int64
	for _, x := range m.entries {
		if x != target && x.state == StateReady && !x.spec.Pinned {
			sum += reserveOf(x)
		}
	}
	return sum
}

// evictLocked picks victims worth `need` bytes, cheapest to bring back first (see victimsLocked), and starts
// stopping or draining them. It returns the time at which a still-protected victim becomes drainable (zero
// if none) and the part of need no victim covers.
func (m *Manager) evictLocked(target *entry, w *waiter, need int64) (wake time.Time, left int64) {
	now := time.Now()
	for _, v := range m.victimsLocked(target) {
		if need <= 0 {
			break
		}
		need -= reserveOf(v)
		if !w.swapped {
			w.swapped = true
			m.deps.Observer.Swap(target.spec.ID)
		}
		switch {
		case v.run.inflight == 0:
			m.log.Info("evicting idle model", slog.String("model", v.spec.ID), slog.String("for", target.spec.ID),
				slog.Int64("reserved_bytes", reserveOf(v)))
			m.beginStopLocked(v)
		case now.Sub(v.run.since) >= m.cfg.MinResident:
			m.log.Info("draining busy model", slog.String("model", v.spec.ID), slog.String("for", target.spec.ID))
			m.setStateLocked(v, StateDraining)
		default:
			if at := v.run.since.Add(m.cfg.MinResident); wake.IsZero() || at.Before(wake) {
				wake = at
			}
		}
	}
	return wake, max(need, 0)
}

func (m *Manager) release(e *entry, r *run, kv int64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	r.inflight--
	r.kvLeased -= kv
	e.lastUsed = time.Now()
	if e.run == r && e.state == StateDraining && r.inflight == 0 {
		m.beginStopLocked(e)
		return
	}
	if kv > 0 || r.inflight == 0 {
		m.wakeLocked()
	}
}

// shortageLocked names why a model that fits the limit cannot get its memory although every model that may be
// unloaded would be: pinned models hold what it needs, or other applications on the Mac do.
func (m *Manager) shortageLocked(e *entry, need, avail int64) *MemoryError {
	pinned := m.pinnedLocked(e)
	err := &MemoryError{Model: e.spec.ID, Cause: MemoryCauseOthers, NeedBytes: need, AvailableBytes: avail, LimitBytes: m.cfg.MemoryLimit, PinnedBytes: pinned}
	if free := m.cfg.MemoryLimit - m.reservedLocked(); pinned > 0 && need-free > 0 && pinned >= need-free {
		err.Cause = MemoryCausePinned
		err.AvailableBytes = m.cfg.MemoryLimit - pinned
	}
	return err
}
