package models_test

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

const (
	reclaimDelay = 150 * time.Millisecond
	reclaimGrace = 2 * time.Second
)

// crashedHarness loads a, makes the Mac short of memory and crashes the engine. The returned flag, once
// set, gives the memory back.
func crashedHarness(t *testing.T, grace time.Duration) (*harness, *atomic.Bool) {
	t.Helper()
	o := availOptions([]string{"a"}, 2*footprint)
	o.cfg = func(c *models.Config) {
		c.RequireAvailable = true
		c.ReclaimGrace = grace
		c.ReclaimPoll = 10 * time.Millisecond
	}
	h := newHarness(t, o)
	h.loadIdle("a")
	var back atomic.Bool
	o.sys.SetAvailableFunc(func() int64 {
		if back.Load() {
			return 2 * footprint
		}
		return footprint / 2
	})
	h.fake.Last("a").Crash()
	h.waitState("a", models.StateFailed)
	return h, &back
}

func TestReloadAfterACrashWaitsForTheMemoryToComeBack(t *testing.T) {
	h, back := crashedHarness(t, reclaimGrace)
	time.AfterFunc(reclaimDelay, func() { back.Store(true) })
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	started := time.Now()
	l, err := h.m.Acquire(ctx, "a")
	if err != nil {
		t.Fatalf("acquire after the crash: %v", err)
	}
	l.Release()
	if waited := time.Since(started); waited < reclaimDelay {
		t.Fatalf("loaded after %v, before the memory was back", waited)
	}
	if h.fake.Starts("a") != 2 {
		t.Fatalf("starts = %d", h.fake.Starts("a"))
	}
}

func TestReloadAfterACrashGivesUpWhenTheMemoryDoesNotComeBack(t *testing.T) {
	h, _ := crashedHarness(t, 100*time.Millisecond)
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	started := time.Now()
	_, err := h.m.Acquire(ctx, "a")
	var me *models.MemoryError
	if !errors.As(err, &me) || me.Cause != models.MemoryCauseOthers {
		t.Fatalf("got %v, want a memory error", err)
	}
	if waited := time.Since(started); waited < 20*time.Millisecond || waited > 5*time.Second {
		t.Fatalf("gave up after %v, the grace is 100ms", waited)
	}
	if h.fake.Starts("a") != 1 {
		t.Fatal("a refused load must not start an engine")
	}
}

func TestAShortageWithoutAnyExitFailsAtOnce(t *testing.T) {
	o := availOptions([]string{"a"}, footprint/2)
	h := newHarness(t, o)
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	started := time.Now()
	if _, err := h.m.Acquire(ctx, "a"); !errors.Is(err, models.ErrInsufficientMemory) {
		t.Fatalf("got %v", err)
	}
	if waited := time.Since(started); waited > time.Second {
		t.Fatalf("waited %v with no engine having exited", waited)
	}
}

func TestKernelKillThatOutlivesItsConnectionIsStillReported(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: hang})
	h.acquire("a").Release()
	h.fake.Last("a").KernelKillLate(100 * time.Millisecond)
	h.waitState("a", models.StateFailed)
	info, _ := h.m.Get("a")
	if !strings.Contains(info.Error, "killed by the kernel at its memory limit") {
		t.Fatalf("error text: %q", info.Error)
	}
}
