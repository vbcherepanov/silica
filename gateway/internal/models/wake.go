package models

import "slices"

// parkKind says what a parked request is waiting for, which decides when it is worth waking.
type parkKind int

const (
	// parkEntry waits for its own model to settle: loading, draining or stopping.
	parkEntry parkKind = iota
	// parkTurn waits in the load queue behind another model's load.
	parkTurn
	// parkMemory waits for memory: to load (the head of the load queue) or to lease KV on a ready model.
	parkMemory
)

// parked is one request waiting in the queue. It stays listed, in arrival order, from its first wait until the
// request ends, so a woken request keeps its place and keeps counting against the memory it was woken for.
type parked struct {
	seq     uint64
	e       *entry
	w       *waiter
	ch      chan struct{}
	kind    parkKind
	state   State
	need    int64
	forLoad bool
	// readyEpoch is the number of models that had become ready when the request parked.
	readyEpoch uint64
	// events is the number of wake-ups of the queue seen when the request parked.
	events uint64
	// woken is true from the wake-up until the request waits again or ends.
	woken bool
}

// WakeStats counts how the manager wakes waiting requests.
type WakeStats struct {
	// Wakeups is the number of times a waiting request was woken since the manager started.
	Wakeups int64
	// Parked is the number of requests waiting now.
	Parked int
}

// WakeStats reports the wake-up counters.
func (m *Manager) WakeStats() WakeStats {
	m.mu.Lock()
	defer m.mu.Unlock()
	return WakeStats{Wakeups: m.wakeups, Parked: len(m.waitq)}
}

// memoryLeaderLocked reports whether another request of e already waits for memory to load it; the others
// wait their turn behind it instead of repeating what it does.
func (m *Manager) memoryLeaderLocked(e *entry, w *waiter) bool {
	return slices.ContainsFunc(m.waitq, func(p *parked) bool {
		return p.e == e && p != w.p && p.kind == parkMemory && p.forLoad
	})
}

// arriveLocked gives a request its place in the queue; the first call fixes it.
func (m *Manager) arriveLocked(w *waiter) {
	if w.seq == 0 {
		m.seq++
		w.seq = m.seq
	}
}

// parkReq describes what a request that cannot proceed waits for.
type parkReq struct {
	kind parkKind
	// need is the memory a parkMemory request asks for; forLoad tells a load from a KV lease.
	need    int64
	forLoad bool
}

// parkLocked lists the request as waiting and returns the channel its wake-up arrives on.
func (m *Manager) parkLocked(e *entry, w *waiter, r parkReq) <-chan struct{} {
	p := w.p
	if p == nil {
		p = &parked{seq: w.seq, e: e, w: w, ch: make(chan struct{}, 1)}
		i, _ := slices.BinarySearchFunc(m.waitq, p.seq, func(x *parked, seq uint64) int {
			switch {
			case x.seq < seq:
				return -1
			case x.seq > seq:
				return 1
			}
			return 0
		})
		m.waitq = slices.Insert(m.waitq, i, p)
		w.p = p
	}
	select {
	case <-p.ch:
	default:
	}
	wasWoken := p.woken
	p.kind, p.state, p.need, p.forLoad = r.kind, e.state, r.need, r.forLoad
	p.readyEpoch, p.events, p.woken = m.readyEpoch, m.events, false
	if wasWoken {
		// The request no longer holds back the ones behind it.
		m.passLocked(p)
	}
	return p.ch
}

// unparkLocked removes the request from the queue; it reports whether it was listed.
func (m *Manager) unparkLocked(w *waiter) bool {
	p := w.p
	if p == nil {
		return false
	}
	w.p = nil
	m.waitq = slices.DeleteFunc(m.waitq, func(x *parked) bool { return x == p })
	return true
}

func (m *Manager) signalLocked(p *parked) {
	p.woken = true
	p.ch <- struct{}{}
	m.wakeups++
	m.deps.Observer.QueueWakeup()
}

// wakeAllLocked wakes every waiting request: for changes (limits, pins, shutdown) that no request can be
// ruled out for.
func (m *Manager) wakeAllLocked() {
	m.events++
	for _, p := range m.waitq {
		if !p.woken {
			m.signalLocked(p)
		}
	}
}

// settling reports whether a model is between states: its waiters have nothing to do before it settles.
func settling(s State) bool {
	return s == StateLoading || s == StateDraining || s == StateStopping
}

// wakeLocked runs after anything a waiting request may be waiting for has changed. It walks the queue in
// arrival order and wakes a request only when it could now make progress: its model has settled, it is the
// next in line to load, or the memory that came back covers what it asks for after the requests already woken
// for that memory. A request that is woken and then gives up passes the queue on by calling this again.
func (m *Manager) wakeLocked() {
	m.events++
	m.passLocked(nil)
}

// passLocked is one walk over the queue; skip, the request that has just parked, is not woken by it.
func (m *Manager) passLocked(skip *parked) {
	if len(m.waitq) == 0 {
		return
	}
	if m.closing {
		m.wakeAllLocked()
		return
	}
	var consumed int64
	var stale, inflight bool
	st := wakeState{led: map[*entry]bool{}}
	for _, p := range m.waitq {
		if p.kind == parkMemory {
			stale = stale || p.readyEpoch != m.readyEpoch
			inflight = inflight || p.woken
			if p.woken {
				consumed += p.need
			}
		}
		if p.woken || p.kind == parkMemory {
			st.led[p.e] = true
		}
		st.anyWoken = st.anyWoken || p.woken
	}
	// A model that became ready is a new eviction candidate. One memory request, the oldest, is woken to use
	// it; the memory it frees then reaches the others through the budget.
	trigger := stale && !inflight
	st.consumed = consumed
	for _, p := range m.waitq {
		if p.woken || p == skip {
			continue
		}
		wake := false
		if p.kind == parkMemory && trigger && p.readyEpoch != m.readyEpoch {
			wake, trigger = true, false
		} else {
			wake = m.worthWakingLocked(p, &st)
		}
		if !wake {
			continue
		}
		if p.kind == parkMemory {
			st.consumed += p.need
		}
		if p.kind != parkEntry {
			st.led[p.e] = true
		}
		st.anyWoken = true
		m.signalLocked(p)
	}
	if stale {
		for _, p := range m.waitq {
			if p.kind == parkMemory {
				p.readyEpoch = m.readyEpoch
			}
		}
	}
}

// wakeState is what one pass over the queue knows.
type wakeState struct {
	// led marks the models that already have a request woken or waiting to lead their load.
	led map[*entry]bool
	// anyWoken is true while some request has been woken and has not yet acted on it.
	anyWoken bool
	// consumed is the memory the requests woken so far will take.
	consumed int64
	// freeRead tells whether freeLoad and freeKV have been read; they are the memory a load and a KV lease can use.
	freeRead         bool
	freeLoad, freeKV int64
}

func (m *Manager) readFreeLocked(st *wakeState) {
	if st.freeRead {
		return
	}
	st.freeRead = true
	st.freeKV = m.cfg.MemoryLimit - m.reservedLocked()
	st.freeLoad = st.freeKV
	if avail, checked := m.availableLocked(); checked {
		st.freeLoad = min(st.freeKV+m.tearingDownLocked(), avail)
	}
}

func (m *Manager) worthWakingLocked(p *parked, st *wakeState) bool {
	e := p.e
	switch p.kind {
	case parkEntry:
		return !settling(e.state)
	case parkTurn:
		if e.state == StateLoading {
			// What the request does on seeing a load under way, without waking it for that.
			p.w.seen = e.attempt
			p.kind, p.state = parkEntry, e.state
			return false
		}
		if e.state != p.state {
			return true
		}
		// Not while a woken request has yet to act: it may be about to lease the model this one would evict.
		return !st.led[e] && !st.anyWoken && m.loading == nil && len(m.pending) > 0 && m.pending[0] == e
	case parkMemory:
		if e.state != p.state {
			return true
		}
		if p.events == m.events {
			return false
		}
		m.readFreeLocked(st)
		if p.forLoad {
			return p.need <= st.freeLoad-st.consumed
		}
		return p.need <= st.freeKV-st.consumed
	}
	return true
}
