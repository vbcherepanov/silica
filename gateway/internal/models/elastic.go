package models

import (
	"context"
	"sort"
	"time"
)

const (
	// ElasticHeadroomBytes is the allowance added to the measured need of a chat model under fixed sizing; under
	// automatic sizing it is the pass reserve the engine reports.
	ElasticHeadroomBytes int64 = 256 << 20
	// UnknownKVReserveBytes is what a request reserves in a chat model whose per-token KV cost is unknown under
	// fixed sizing; under automatic sizing it is a share of the model's KV budget.
	UnknownKVReserveBytes int64 = 1 << 30

	// reloadFloor keeps the idle/reload ratio finite for a model that reloads instantly.
	reloadFloor = 100 * time.Millisecond
	// reloadPerGiB is the assumed reload time per GiB of weights when no load was measured yet.
	reloadPerGiB = 2 * time.Second
	gibibyte     = 1 << 30
)

// KVNeed is what one request asks of a chat model's KV cache: the prompt and the tokens it may generate.
type KVNeed struct {
	// Tokens is the context of one sequence (prompt plus generation); Seqs the sequences, at least one.
	Tokens, Seqs int
}

type kvNeedKey struct{}

// WithKVNeed attaches the KV need of a request to the context handed to Acquire, so that admission
// reserves what the request can use instead of the model's whole KV budget.
func WithKVNeed(ctx context.Context, n KVNeed) context.Context {
	return context.WithValue(ctx, kvNeedKey{}, n)
}

func kvNeedFrom(ctx context.Context) KVNeed {
	n, _ := ctx.Value(kvNeedKey{}).(KVNeed)
	return n
}

// kvBytesFor is the KV memory a request of n tokens takes in e, capped by the model's KV budget.
func kvBytesFor(e *entry, n KVNeed) int64 {
	if n.Tokens <= 0 || !IsChatKind(kindLocked(e)) {
		return 0
	}
	if e.kvCost.PerToken <= 0 {
		return e.sizing.UnknownKVReserve(e.kv)
	}
	tokens := int64(n.Tokens)
	if e.maxLen > 0 {
		tokens = min(tokens, int64(e.maxLen))
	}
	return min(int64(max(n.Seqs, 1))*(tokens*e.kvCost.PerToken+e.kvCost.PerSeq), e.kv)
}

// needOf is the memory e takes to be loaded (or to run one more request) with kv bytes of KV cache in use.
// A model without a KV cache keeps its whole footprint; the footprint is also the ceiling for the rest.
func needOf(e *entry, kv int64) int64 {
	if !IsChatKind(kindLocked(e)) {
		return e.footprint
	}
	return min(e.idle+kv+e.headroom, e.footprint)
}

// reserveOf is what e holds against the memory limit: the measured process footprint once the engine
// reports one, never less than weights plus the KV its leases need, never more than its hard limit.
func reserveOf(e *entry) int64 {
	if !holdsMemory(e.state) {
		return 0
	}
	kv := e.loadKV
	if e.run != nil {
		kv = e.run.kvLeased
	}
	want := needOf(e, kv)
	if e.stats != nil && IsChatKind(kindLocked(e)) {
		want = max(want, min(e.stats.FootprintBytes+e.headroom, e.footprint))
	}
	return want
}

// reloadCost is how long bringing e back takes: measured when it was loaded before, else estimated from its weights.
func reloadCost(e *entry) time.Duration {
	if e.loadMS > 0 {
		return max(time.Duration(e.loadMS*float64(time.Millisecond)), reloadFloor)
	}
	return max(time.Duration(float64(e.weights)/gibibyte*float64(reloadPerGiB)), reloadFloor)
}

// victimsLocked orders the ready unpinned models other than target by how little their eviction costs:
// idle ones first, then by idle time over reload time, so a model that is cheap to bring back and has
// not been used for long goes before one that is slow to reload.
func (m *Manager) victimsLocked(target *entry) []*entry {
	var cands []*entry
	for _, x := range m.entries {
		if x != target && x.state == StateReady && !x.spec.Pinned {
			cands = append(cands, x)
		}
	}
	now := time.Now()
	score := func(x *entry) float64 { return float64(now.Sub(x.lastUsed)) / float64(reloadCost(x)) }
	sort.SliceStable(cands, func(i, j int) bool {
		a, b := cands[i], cands[j]
		if busyA, busyB := a.run.inflight > 0, b.run.inflight > 0; busyA != busyB {
			return busyB
		}
		return score(a) > score(b)
	})
	return cands
}

// tearingDownLocked is the memory held by models that are draining or stopping.
func (m *Manager) tearingDownLocked() int64 {
	var sum int64
	for _, x := range m.entries {
		if x.state == StateDraining || x.state == StateStopping {
			sum += reserveOf(x)
		}
	}
	return sum
}

// leasesHoldKVLocked reports whether any model has requests whose end gives memory back.
func (m *Manager) leasesHoldKVLocked() bool {
	for _, x := range m.entries {
		if x.run != nil && x.run.kvLeased > 0 {
			return true
		}
	}
	return false
}
