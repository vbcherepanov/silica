package models_test

import (
	"context"
	"errors"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	swapLimit    = int64(1000)
	swapBase     = int64(5000)
	swapPollStep = 2 * time.Millisecond
	// settleWindow is how long a negative assertion (nothing gets evicted) watches the manager.
	settleWindow = 100 * time.Millisecond
)

func swapOptions(ids []string, limit int64) options {
	return options{
		ids: ids, limit: 4 * footprint, behavior: hang, sys: enginetest.NewSystem(swapBase),
		cfg: func(c *models.Config) { c.SwapLimit = limit },
	}
}

// sendFootprint pushes a stats event with the engine's actual footprint and waits until it is applied.
func (h *harness) sendFootprint(id string, actual int64) {
	h.t.Helper()
	h.fake.Last(id).SendStats(wire.Stats{FootprintBytes: actual})
	deadline := time.Now().Add(waitTimeout)
	for {
		info, err := h.m.Get(id)
		if err != nil {
			h.t.Fatal(err)
		}
		if info.FootprintActualBytes == actual {
			return
		}
		if time.Now().After(deadline) {
			h.t.Fatalf("stats of %s not applied: %+v", id, info)
		}
		time.Sleep(swapPollStep)
	}
}

// growSwap moves the fake system swap to baseline+growth and samples it once.
func (h *harness) growSwap(sys *enginetest.System, growth int64) {
	sys.SetSwapUsed(swapBase + growth)
	h.m.PollSwap()
}

func (h *harness) loadIdle(ids ...string) {
	h.t.Helper()
	for _, id := range ids {
		h.acquire(id).Release()
	}
}

func (h *harness) wantStates(want map[string]models.State) {
	h.t.Helper()
	for id, st := range want {
		h.waitState(id, st)
	}
}

func (h *harness) wantStable(want map[string]models.State) {
	h.t.Helper()
	time.Sleep(settleWindow)
	for id, st := range want {
		if got := h.state(id); got != st {
			h.t.Fatalf("model %s: state %s, want %s", id, got, st)
		}
	}
}

func TestSwapGrowthAtOrBelowLimitIsAllowed(t *testing.T) {
	o := swapOptions([]string{"a", "b", "w"}, swapLimit)
	h := newHarness(t, o)
	defer h.acquire("w").Release()
	h.loadIdle("a", "b")
	h.growSwap(o.sys, 0)
	h.growSwap(o.sys, swapLimit)
	h.wantStable(map[string]models.State{"a": models.StateReady, "b": models.StateReady})
	if got := h.m.Memory().SwapGrowthBytes; got != swapLimit {
		t.Fatalf("growth = %d", got)
	}
	if got := h.obs.evictions(); len(got) != 0 {
		t.Fatalf("evictions = %v", got)
	}
}

func TestSwapShrinkingBelowBaselineIsZeroGrowth(t *testing.T) {
	o := swapOptions([]string{"a"}, swapLimit)
	h := newHarness(t, o)
	h.loadIdle("a")
	o.sys.SetSwapUsed(swapBase / 2)
	h.m.PollSwap()
	if got := h.m.Memory().SwapGrowthBytes; got != 0 {
		t.Fatalf("growth = %d", got)
	}
}

func TestSwapEvictsIdleUnpinnedWithLargestFootprint(t *testing.T) {
	o := swapOptions([]string{"a", "b", "c", "w"}, swapLimit)
	h := newHarness(t, o)
	defer h.acquire("w").Release()
	h.loadIdle("a", "b", "c")
	h.sendFootprint("a", 100)
	h.sendFootprint("b", 300)
	h.sendFootprint("c", 200)
	h.growSwap(o.sys, swapLimit+1)
	h.waitState("b", models.StateUnloaded)
	h.wantStates(map[string]models.State{"a": models.StateReady, "c": models.StateReady})
	if got := h.obs.evictions(); len(got) != 1 || got[0] != models.EvictionReasonSwap {
		t.Fatalf("evictions = %v", got)
	}
	h.acquire("b").Release()
	if h.fake.Starts("b") != 2 {
		t.Fatalf("evicted model must reload on demand, starts = %d", h.fake.Starts("b"))
	}
}

func TestSwapBaselineResetsAfterEviction(t *testing.T) {
	o := swapOptions([]string{"a", "b", "w"}, swapLimit)
	h := newHarness(t, o)
	defer h.acquire("w").Release()
	h.loadIdle("a", "b")
	h.growSwap(o.sys, swapLimit+500)
	h.waitState("a", models.StateUnloaded)
	deadline := time.Now().Add(waitTimeout)
	for h.m.Memory().SwapGrowthBytes != 0 {
		if time.Now().After(deadline) {
			t.Fatalf("baseline not reset, growth %d", h.m.Memory().SwapGrowthBytes)
		}
		time.Sleep(swapPollStep)
	}
	// the swap that was already written stays: no more evictions for it
	h.m.PollSwap()
	h.wantStable(map[string]models.State{"b": models.StateReady})
	if got := h.obs.evictions(); len(got) != 1 {
		t.Fatalf("evictions = %v", got)
	}
	// growth counted from the new baseline evicts again, once the engine's own memory grew past the limit too
	h.sendFootprint("b", footprint+swapLimit+1)
	h.growSwap(o.sys, swapLimit+500+swapLimit+1)
	h.waitState("b", models.StateUnloaded)
	if got := h.obs.evictions(); len(got) != 2 {
		t.Fatalf("evictions = %v", got)
	}
}

func TestSwapNoEvictionWithoutEngines(t *testing.T) {
	o := swapOptions([]string{"a"}, swapLimit)
	h := newHarness(t, o)
	h.growSwap(o.sys, 100*swapLimit)
	h.wantStable(map[string]models.State{"a": models.StateUnloaded})
	if got := h.obs.evictions(); len(got) != 0 {
		t.Fatalf("evictions = %v", got)
	}
	if h.m.Memory().SwapGrowthBytes != 0 {
		t.Fatal("swap growth while nothing runs is re-baselined, not counted")
	}
}

func TestSwapDisabledAtZero(t *testing.T) {
	o := swapOptions([]string{"a", "b"}, 0)
	h := newHarness(t, o)
	h.loadIdle("a", "b")
	h.growSwap(o.sys, 1<<40)
	h.wantStable(map[string]models.State{"a": models.StateReady, "b": models.StateReady})
	if got := h.obs.evictions(); len(got) != 0 {
		t.Fatalf("evictions = %v", got)
	}
}

func TestSwapUnreadableSystemDoesNotEvict(t *testing.T) {
	o := swapOptions([]string{"a"}, swapLimit)
	h := newHarness(t, o)
	h.loadIdle("a")
	o.sys.FailSwap(errors.New("sysctl failed"))
	o.sys.SetSwapUsed(swapBase + 10*swapLimit)
	h.m.PollSwap()
	h.wantStable(map[string]models.State{"a": models.StateReady})
}

func TestSwapPrefersIdleOverBusy(t *testing.T) {
	o := swapOptions([]string{"a", "b"}, swapLimit)
	h := newHarness(t, o)
	busy := h.acquire("a")
	defer busy.Release()
	h.loadIdle("b")
	h.sendFootprint("a", 900)
	h.sendFootprint("b", 200)
	h.growSwap(o.sys, swapLimit+1)
	h.waitState("b", models.StateUnloaded)
	if h.state("a") != models.StateReady {
		t.Fatalf("busy model touched: %s", h.state("a"))
	}
}

func TestSwapAllBusyEvictsLargestAndFailsStreams(t *testing.T) {
	o := swapOptions([]string{"a", "b"}, swapLimit)
	h := newHarness(t, o)
	la, lb := h.acquire("a"), h.acquire("b")
	defer la.Release()
	defer lb.Release()
	sa, sb := startSeq(t, la, "sa"), startSeq(t, lb, "sb")
	h.sendFootprint("a", 300)
	h.sendFootprint("b", 800)
	h.growSwap(o.sys, swapLimit+1)
	drain(t, sb)
	if !errors.Is(sb.Err(), engine.ErrEngineCrashed) || !errors.Is(sb.Err(), models.ErrSwapLimitExceeded) {
		t.Fatalf("victim stream err: %v", sb.Err())
	}
	h.waitState("b", models.StateUnloaded)
	if h.state("a") != models.StateReady || sa.Err() != nil {
		t.Fatalf("survivor disturbed: %s %v", h.state("a"), sa.Err())
	}
}

func TestSwapPinnedIdleNotChosenWhileUnpinnedExists(t *testing.T) {
	o := swapOptions([]string{"a", "b"}, swapLimit)
	o.specs = func(s *models.Spec) { s.Pinned = s.ID == "a" }
	h := newHarness(t, o)
	h.loadIdle("a")
	busy := h.acquire("b")
	defer busy.Release()
	h.sendFootprint("a", 900)
	h.sendFootprint("b", 200)
	h.growSwap(o.sys, swapLimit+1)
	h.waitState("b", models.StateUnloaded)
	if h.state("a") != models.StateReady {
		t.Fatalf("pinned model evicted: %s", h.state("a"))
	}
}

func TestSwapPinnedEvictedWhenNothingElse(t *testing.T) {
	o := swapOptions([]string{"a"}, swapLimit)
	o.specs = func(s *models.Spec) { s.Pinned = true }
	h := newHarness(t, o)
	defer h.acquire("a").Release()
	h.growSwap(o.sys, 2*swapLimit)
	h.waitState("a", models.StateUnloaded)
}

func TestSwapNoSecondEvictionWhileVictimStops(t *testing.T) {
	o := swapOptions([]string{"a", "b", "c", "w"}, swapLimit)
	o.behavior = func(spec engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{IgnoreShutdown: spec.ModelID == "a"}
	}
	o.supervise = func(so *engine.Options) {
		so.ShutdownGrace = 600 * time.Millisecond
		so.TermGrace = 200 * time.Millisecond
	}
	h := newHarness(t, o)
	defer h.acquire("w").Release()
	h.loadIdle("a", "b", "c")
	h.sendFootprint("a", 900)
	h.growSwap(o.sys, 2*swapLimit)
	h.waitState("a", models.StateStopping)
	h.growSwap(o.sys, 3*swapLimit)
	h.wantStable(map[string]models.State{"b": models.StateReady, "c": models.StateReady})
	if got := h.obs.evictions(); len(got) != 1 {
		t.Fatalf("evictions = %v", got)
	}
	h.waitState("a", models.StateUnloaded)
}

func TestRunPollsSwapOnTicker(t *testing.T) {
	o := swapOptions([]string{"a"}, swapLimit)
	cfg := o.cfg
	o.cfg = func(c *models.Config) { cfg(c); c.SwapPollInterval = swapPollStep }
	h := newHarness(t, o)
	defer h.acquire("a").Release()
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		h.m.Run(ctx)
	}()
	o.sys.SetSwapUsed(swapBase + 2*swapLimit)
	h.waitState("a", models.StateUnloaded)
	cancel()
	select {
	case <-done:
	case <-time.After(waitTimeout):
		t.Fatal("Run did not stop with its context")
	}
}

func availOptions(ids []string, avail int64) options {
	o := swapOptions(ids, 0)
	o.sys.SetAvailable(avail)
	o.cfg = func(c *models.Config) { c.RequireAvailable = true }
	return o
}

func TestAdmissionPassesWhenEnoughAvailable(t *testing.T) {
	h := newHarness(t, availOptions([]string{"a"}, elastic))
	h.loadIdle("a")
}

func TestAdmissionFailsWithBothNumbers(t *testing.T) {
	h := newHarness(t, availOptions([]string{"a"}, elastic-1))
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	_, err := h.m.Acquire(ctx, "a")
	if !errors.Is(err, models.ErrInsufficientMemory) {
		t.Fatalf("got %v", err)
	}
	var me *models.MemoryError
	if !errors.As(err, &me) || me.Cause != models.MemoryCauseOthers || me.NeedBytes != elastic || me.AvailableBytes != elastic-1 {
		t.Fatalf("typed error: %+v", me)
	}
	want := "needs " + models.GiB(elastic) + ", the Mac has " + models.GiB(elastic-1) + " available right now; other applications"
	if !strings.Contains(err.Error(), want) || strings.Contains(err.Error(), "pinned") {
		t.Fatalf("error %q lacks %q", err, want)
	}
	if h.fake.Starts("a") != 0 || h.m.Memory().ReservedBytes != 0 {
		t.Fatal("a refused load must not start or reserve anything")
	}
}

func TestAdmissionDisabledIgnoresAvailable(t *testing.T) {
	o := availOptions([]string{"a"}, 0)
	o.cfg = func(c *models.Config) { c.RequireAvailable = false }
	h := newHarness(t, o)
	h.loadIdle("a")
}

func TestAdmissionSkippedWhenUnreadable(t *testing.T) {
	o := availOptions([]string{"a"}, 0)
	o.sys.FailAvailable(errors.New("sysctl failed"))
	h := newHarness(t, o)
	h.loadIdle("a")
}

func TestAdmissionEvictsIdleModelToFreeRealMemory(t *testing.T) {
	o := availOptions([]string{"a", "b"}, 2*footprint)
	h := newHarness(t, o)
	h.loadIdle("a")
	// the Mac only has room for b once a's process is gone
	o.sys.SetAvailableFunc(func() int64 {
		select {
		case <-h.fake.Last("a").Done():
			return 2 * footprint
		default:
			return footprint / 2
		}
	})
	h.acquire("b").Release()
	h.waitState("a", models.StateUnloaded)
	if h.fake.Starts("b") != 1 {
		t.Fatalf("b starts = %d", h.fake.Starts("b"))
	}
}

func TestAdmissionFailsWhenEvictionCannotHelp(t *testing.T) {
	o := availOptions([]string{"a", "b"}, footprint/2)
	o.specs = func(s *models.Spec) { s.Pinned = s.ID == "a" }
	h := newHarness(t, o)
	// pinned a is loaded before the Mac gets short of memory
	o.sys.SetAvailable(2 * footprint)
	h.loadIdle("a")
	o.sys.SetAvailable(footprint / 2)
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "b"); !errors.Is(err, models.ErrInsufficientMemory) {
		t.Fatalf("got %v", err)
	}
	if h.state("a") != models.StateReady {
		t.Fatal("pinned model must stay")
	}
}

func TestEngineSpecCarriesLimits(t *testing.T) {
	h := newHarness(t, swapOptions([]string{"a"}, 123456))
	h.loadIdle("a")
	spec := h.fake.Last("a").Spec
	if spec.HardLimitBytes != footprint || spec.MemoryLimitBytes != footprint-models.FootprintProcessOverheadBytes || spec.SwapLimitBytes != 123456 {
		t.Fatalf("spec limits: hard=%d mlx=%d swap=%d", spec.HardLimitBytes, spec.MemoryLimitBytes, spec.SwapLimitBytes)
	}
	args := strings.Join(spec.Args(), " ")
	for _, want := range []string{"--hard-limit-bytes", "--memory-limit-bytes", "--swap-limit-bytes 123456"} {
		if !strings.Contains(args, want) {
			t.Fatalf("args %q lack %q", args, want)
		}
	}
	info, _ := h.m.Get("a")
	if info.HardLimitBytes != footprint {
		t.Fatalf("hard limit from ready = %d", info.HardLimitBytes)
	}
}

func TestFootprintFormula(t *testing.T) {
	const w, kv = int64(1000), int64(50)
	want := w*105/100 + kv + models.FootprintScratchBytes + models.FootprintProcessOverheadBytes
	if got := models.Footprint(w, kv); got != want {
		t.Fatalf("footprint = %d, want %d", got, want)
	}
	if models.FootprintProcessOverheadBytes != 1<<30 || models.FootprintScratchBytes != 512<<20 {
		t.Fatal("overhead constants changed")
	}
	if got := models.MLXLimit(want); got != want-1<<30 {
		t.Fatalf("mlx limit = %d", got)
	}
}

func TestKernelKillIsReportedWithHardLimit(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: hang})
	l := h.acquire("a")
	s := startSeq(t, l, "s1")
	h.fake.Last("a").KernelKill()
	drain(t, s)
	h.waitState("a", models.StateFailed)
	l.Release()
	info, _ := h.m.Get("a")
	if !strings.Contains(info.Error, "killed by the kernel at its memory limit") ||
		!strings.Contains(info.Error, "hard limit "+itoa(footprint)+" bytes") {
		t.Fatalf("error text: %q", info.Error)
	}
}

func TestGatewayKillIsNotReportedAsKernelKill(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: hang})
	h.acquire("a").Release()
	h.fake.Last("a").Crash()
	h.waitState("a", models.StateFailed)
	info, _ := h.m.Get("a")
	if strings.Contains(info.Error, "kernel") {
		t.Fatalf("plain crash reported as kernel kill: %q", info.Error)
	}
}

func TestKernelKillDuringLoadNamesHardLimit(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{NoSocket: true, ExitKernelKill: true}
	}})
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	_, err := h.m.Acquire(ctx, "a")
	if !errors.Is(err, engine.ErrKernelKilled) || !strings.Contains(err.Error(), "hard limit "+itoa(footprint)+" bytes") {
		t.Fatalf("load error: %v", err)
	}
}

func itoa(v int64) string { return strconv.FormatInt(v, 10) }

func TestZeroSwapLimitIsStillPassedToTheEngine(t *testing.T) {
	h := newHarness(t, swapOptions([]string{"a"}, 0))
	h.loadIdle("a")
	args := h.fake.Last("a").Spec.Args()
	for i, a := range args {
		if a == "--swap-limit-bytes" {
			if args[i+1] != "0" {
				t.Fatalf("swap limit value %q", args[i+1])
			}
			return
		}
	}
	t.Fatalf("--swap-limit-bytes missing from %v", args)
}

func TestSwapGrowthWhileIdleStopsNothingAndRebaselines(t *testing.T) {
	o := swapOptions([]string{"a", "b"}, swapLimit)
	h := newHarness(t, o)
	h.loadIdle("a", "b")
	h.growSwap(o.sys, 50*swapLimit)
	h.wantStable(map[string]models.State{"a": models.StateReady, "b": models.StateReady})
	if got := h.m.Memory().SwapGrowthBytes; got != 0 {
		t.Fatalf("growth = %d, want a fresh baseline", got)
	}
	if got := h.obs.evictions(); len(got) != 0 {
		t.Fatalf("evictions = %v", got)
	}
	if h.m.GlobalLimits().SwapEnforcing {
		t.Fatal("nothing runs, the limit is not being enforced")
	}
	// growth that happens once a request is running is measured from the idle baseline
	busy := h.acquire("a")
	defer busy.Release()
	if !h.m.GlobalLimits().SwapEnforcing {
		t.Fatal("a request is running, the limit must be enforced")
	}
	h.sendFootprint("b", footprint+swapLimit+1)
	h.growSwap(o.sys, 50*swapLimit+swapLimit+1)
	h.waitState("b", models.StateUnloaded)
	if got := h.obs.evictions(); len(got) != 1 {
		t.Fatalf("evictions = %v", got)
	}
}

func TestPinnedModelsAreNamedAsTheCause(t *testing.T) {
	o := swapOptions([]string{"a", "b"}, 0)
	o.limit = footprint + footprint/2
	o.specs = func(s *models.Spec) { s.Pinned = s.ID == "a" }
	h := newHarness(t, o)
	h.loadIdle("a")
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	_, err := h.m.Acquire(ctx, "b")
	var me *models.MemoryError
	if !errors.As(err, &me) || me.Cause != models.MemoryCausePinned || me.PinnedBytes != elastic {
		t.Fatalf("%v", err)
	}
	if !strings.Contains(err.Error(), "pinned models hold "+models.GiB(elastic)) || strings.Contains(err.Error(), "bytes") {
		t.Fatalf("%q", err)
	}
}
