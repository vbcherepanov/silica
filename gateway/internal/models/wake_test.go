package models_test

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

// maxWakeupsPerServed bounds how often a waiter may be woken per request it ends up serving or abandoning.
const maxWakeupsPerServed = 4

type arrival struct {
	id     string
	cancel context.CancelFunc
	done   chan error
}

// waitWaiting blocks until the model has n requests parked in the queue.
func (h *harness) waitWaiting(id string, n int) {
	h.t.Helper()
	deadline := time.Now().Add(waitTimeout)
	for {
		info, err := h.m.Get(id)
		if err != nil {
			h.t.Fatal(err)
		}
		if info.Waiting == n {
			return
		}
		if time.Now().After(deadline) {
			h.t.Fatalf("model %s: %d waiting, want %d", id, info.Waiting, n)
		}
		time.Sleep(time.Millisecond)
	}
}

// queueUp starts one request per id, strictly in the given order: each one is parked before the next starts.
func (h *harness) queueUp(ctx context.Context, ids []string, tokens int, served chan<- string) []*arrival {
	h.t.Helper()
	out := make([]*arrival, 0, len(ids))
	for _, id := range ids {
		rctx, cancel := context.WithCancel(models.WithKVNeed(ctx, models.KVNeed{Tokens: tokens, Seqs: 1}))
		a := &arrival{id: id, cancel: cancel, done: make(chan error, 1)}
		go func() {
			l, err := h.m.Acquire(rctx, id)
			if err == nil {
				served <- id
				l.Release()
			}
			a.done <- err
		}()
		h.waitWaiting(id, 1)
		out = append(out, a)
	}
	return out
}

func waitGoroutines(t *testing.T, base int) {
	t.Helper()
	deadline := time.Now().Add(waitTimeout)
	for runtime.NumGoroutine() > base {
		if time.Now().After(deadline) {
			t.Fatalf("goroutine leak: %d running, %d before", runtime.NumGoroutine(), base)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func modelIDs(n int) []string {
	ids := make([]string, n)
	for i := range ids {
		ids[i] = fmt.Sprintf("w%03d", i)
	}
	return ids
}

// herdHarness has room for one model at a time, and that model is leased, so every other request waits.
func herdHarness(t *testing.T, n int) (*harness, *models.Lease, []string) {
	t.Helper()
	ids := modelIDs(n)
	h := newHarness(t, options{ids: append([]string{"hold"}, ids...), limit: oneFits(), config: denseConfig})
	return h, h.acquire("hold"), ids
}

func TestWaitersForDifferentModelsAreServedInArrivalOrder(t *testing.T) {
	const n = 24
	h, hold, ids := herdHarness(t, n)
	base := runtime.NumGoroutine()
	served := make(chan string, n)
	arrivals := h.queueUp(context.Background(), ids, 0, served)
	hold.Release()
	for i, id := range ids {
		select {
		case got := <-served:
			if got != id {
				t.Fatalf("position %d served %s, want %s", i, got, id)
			}
		case <-time.After(waitTimeout):
			t.Fatalf("position %d (%s) never served", i, id)
		}
	}
	for _, a := range arrivals {
		if err := <-a.done; err != nil {
			t.Fatalf("%s: %v", a.id, err)
		}
		a.cancel()
	}
	waitGoroutines(t, base)
}

func TestCancelledWaiterPassesTheQueueOn(t *testing.T) {
	const n = 12
	h, hold, ids := herdHarness(t, n)
	base := runtime.NumGoroutine()
	served := make(chan string, n)
	arrivals := h.queueUp(context.Background(), ids, 0, served)
	cancelled := map[int]bool{0: true, 5: true, n - 1: true}
	for i := range cancelled {
		arrivals[i].cancel()
		if err := <-arrivals[i].done; !errors.Is(err, context.Canceled) {
			t.Fatalf("%s: %v", ids[i], err)
		}
	}
	hold.Release()
	for i, id := range ids {
		if cancelled[i] {
			continue
		}
		select {
		case got := <-served:
			if got != id {
				t.Fatalf("served %s, want %s", got, id)
			}
		case <-time.After(waitTimeout):
			t.Fatalf("%s never served after the others gave up", id)
		}
	}
	for i, a := range arrivals {
		if !cancelled[i] {
			if err := <-a.done; err != nil {
				t.Fatalf("%s: %v", a.id, err)
			}
		}
		a.cancel()
	}
	waitGoroutines(t, base)
}

func TestWokenWaiterThatTimesOutDoesNotStallTheQueue(t *testing.T) {
	const n = 6
	h, hold, ids := herdHarness(t, n)
	served := make(chan string, n)
	arrivals := h.queueUp(context.Background(), ids, 0, served)
	// The head gives up at the very moment the memory comes back; whoever is next must still be served.
	go arrivals[0].cancel()
	hold.Release()
	for _, id := range ids[1:] {
		select {
		case got := <-served:
			if got != id {
				t.Fatalf("served %s, want %s", got, id)
			}
		case <-time.After(waitTimeout):
			t.Fatalf("%s never served", id)
		}
	}
	<-arrivals[0].done
}

func TestWakeupsGrowWithServedRequestsNotWithWaiters(t *testing.T) {
	const n = 64
	h, hold, ids := herdHarness(t, n)
	served := make(chan string, n)
	h.queueUp(context.Background(), ids, 0, served)
	before := h.m.WakeStats().Wakeups
	hold.Release()
	for range ids {
		select {
		case <-served:
		case <-time.After(waitTimeout):
			t.Fatal("a waiter was never served")
		}
	}
	got := h.m.WakeStats().Wakeups - before
	t.Logf("%d wake-ups for %d waiters", got, n)
	if limit := int64(maxWakeupsPerServed * n); got > limit {
		t.Fatalf("%d wake-ups for %d served requests, want at most %d", got, n, limit)
	}
}

func TestKVWaitersAreServedInArrivalOrder(t *testing.T) {
	const n = 10
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: 2*elastic + 600<<20, config: denseConfig})
	h.loadIdle("a", "b")
	first := h.acquireNeeding("a", 4000)
	var wg sync.WaitGroup
	order := make(chan int, n)
	for i := range n {
		wg.Add(1)
		ctx := models.WithKVNeed(context.Background(), models.KVNeed{Tokens: 4000, Seqs: 1})
		go func() {
			defer wg.Done()
			l, err := h.m.Acquire(ctx, "b")
			if err != nil {
				t.Errorf("request %d: %v", i, err)
				return
			}
			order <- i
			l.Release()
		}()
		h.waitWaiting("b", i+1)
	}
	before := h.m.WakeStats().Wakeups
	first.Release()
	wg.Wait()
	close(order)
	next := 0
	for got := range order {
		if got != next {
			t.Fatalf("served request %d, want %d", got, next)
		}
		next++
	}
	if got, limit := h.m.WakeStats().Wakeups-before, int64(maxWakeupsPerServed*n); got > limit {
		t.Fatalf("%d wake-ups for %d served requests, want at most %d", got, n, limit)
	}
}
