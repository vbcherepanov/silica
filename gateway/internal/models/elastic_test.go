package models_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
)

const (
	// denseConfig is a dense transformer: 2 x 32 layers x 8 kv heads x 128 dims x 2 bytes = 128 KiB per token.
	denseConfig = `{"num_hidden_layers":32,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"hidden_size":4096}`
	kvPerToken  = int64(128 << 10)
	spare       = int64(100 << 20)
)

func (h *harness) acquireNeeding(id string, tokens int) *models.Lease {
	h.t.Helper()
	ctx, cancel := context.WithTimeout(models.WithKVNeed(context.Background(), models.KVNeed{Tokens: tokens, Seqs: 1}), waitTimeout)
	defer cancel()
	l, err := h.m.Acquire(ctx, id)
	if err != nil {
		h.t.Fatalf("acquire %s: %v", id, err)
	}
	h.checkInvariant()
	return l
}

func TestModelsThatFitTogetherAreNeverEvicted(t *testing.T) {
	ids := []string{"m1", "m2", "m3", "m4", "m5", "m6"}
	h := newHarness(t, options{ids: ids, limit: int64(len(ids))*elastic + 1})
	for range 3 {
		for _, id := range ids {
			h.acquire(id).Release()
		}
	}
	for _, id := range ids {
		if n := h.fake.Starts(id); n != 1 {
			t.Fatalf("%s started %d times", id, n)
		}
	}
	if len(h.obs.swaps) != 0 {
		t.Fatalf("swaps: %v", h.obs.swaps)
	}
	if got := h.m.Memory().ReservedBytes; got != int64(len(ids))*elastic {
		t.Fatalf("reserved %d want %d", got, int64(len(ids))*elastic)
	}
	if sum := int64(len(ids)) * footprint; sum <= h.m.Memory().LimitBytes {
		t.Fatalf("the test is only meaningful when the hard limits (%d) exceed the memory limit (%d)", sum, h.m.Memory().LimitBytes)
	}
}

func TestOnlyWhatTheLoadNeedsIsEvicted(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b", "c"}, limit: 2*elastic + 1})
	h.loadIdle("a", "b")
	h.acquire("c").Release()
	h.wantStates(map[string]models.State{"a": models.StateUnloaded, "b": models.StateReady, "c": models.StateReady})
	if len(h.obs.swaps) != 1 {
		t.Fatalf("swaps: %v", h.obs.swaps)
	}
}

func TestBusyModelIsKeptAndAnIdleOneEvicted(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b", "c"}, limit: 2*elastic + 1, behavior: hang})
	busy := h.acquire("a")
	defer busy.Release()
	h.loadIdle("b")
	h.acquire("c").Release()
	h.wantStates(map[string]models.State{"a": models.StateReady, "b": models.StateUnloaded, "c": models.StateReady})
}

func TestRequestReservesTheKVItCanUse(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: 2*elastic + spare, config: denseConfig})
	h.loadIdle("b", "a")

	h.acquireNeeding("a", 10).Release()
	h.wantStates(map[string]models.State{"a": models.StateReady, "b": models.StateReady})

	const tokens = 4000
	l := h.acquireNeeding("a", tokens)
	defer l.Release()
	h.wantStates(map[string]models.State{"a": models.StateReady, "b": models.StateUnloaded})
	info, err := h.m.Get("a")
	if err != nil {
		t.Fatal(err)
	}
	if want := elastic + tokens*kvPerToken; info.ReservedBytes != want {
		t.Fatalf("reserved %d want %d", info.ReservedBytes, want)
	}
	l.Release()
	if info, _ = h.m.Get("a"); info.ReservedBytes != elastic {
		t.Fatalf("the reservation must return to %d once the request ends, got %d", elastic, info.ReservedBytes)
	}
}

func TestRequestWaitsForTheModelThatHoldsTheMemory(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: 2*elastic + 600<<20, config: denseConfig})
	h.loadIdle("a", "b")
	first := h.acquireNeeding("a", 4000)
	ctx, cancel := context.WithTimeout(models.WithKVNeed(context.Background(), models.KVNeed{Tokens: 4000, Seqs: 1}), waitTimeout)
	defer cancel()
	got := make(chan error, 1)
	go func() {
		l, err := h.m.Acquire(ctx, "b")
		if err == nil {
			l.Release()
		}
		got <- err
	}()
	select {
	case err := <-got:
		t.Fatalf("the second request must wait for the first one: %v", err)
	case <-time.After(settleWindow):
	}
	first.Release()
	if err := <-got; err != nil {
		t.Fatal(err)
	}
}

func TestRequestThatCannotFitFailsWithTheMemoryError(t *testing.T) {
	o := options{ids: []string{"a", "b"}, limit: 2*elastic + spare, config: denseConfig}
	o.specs = func(s *models.Spec) { s.Pinned = s.ID == "b" }
	h := newHarness(t, o)
	h.loadIdle("b", "a")
	ctx, cancel := context.WithTimeout(models.WithKVNeed(context.Background(), models.KVNeed{Tokens: 4000, Seqs: 1}), waitTimeout)
	defer cancel()
	_, err := h.m.Acquire(ctx, "a")
	var me *models.MemoryError
	if !errors.As(err, &me) || !errors.Is(err, models.ErrInsufficientMemory) {
		t.Fatalf("got %v", err)
	}
}

func TestMeasuredFootprintCountsAgainstTheLimit(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b", "c"}, limit: 3*elastic + 1, behavior: hang})
	h.loadIdle("a", "b")
	h.sendFootprint("a", elastic+elastic/2)
	h.acquire("c").Release()
	h.wantStates(map[string]models.State{"a": models.StateUnloaded, "b": models.StateReady, "c": models.StateReady})
}

func TestLoadDoesNotWaitForTheVictimWhenTheMacHasTheMemory(t *testing.T) {
	sys := enginetest.NewSystem(swapBase)
	sys.SetAvailable(4 * footprint)
	h := newHarness(t, options{ids: []string{"a", "b", "c"}, limit: 2*elastic + 1, sys: sys,
		cfg: func(c *models.Config) { c.RequireAvailable = true }})
	h.loadIdle("a", "b")
	h.acquire("c").Release()
	h.wantStates(map[string]models.State{"a": models.StateUnloaded, "b": models.StateReady, "c": models.StateReady})
}
