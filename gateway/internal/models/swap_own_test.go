package models_test

import (
	"errors"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestSwapIsCountedAgainstTheEnginesUpToTheirOwnGrowth(t *testing.T) {
	cases := []struct {
		name string
		// own is how much the memory the engine holds grew, system how much system swap grew.
		own, system int64
		stopped     bool
		counted     int64
	}{
		{"other programs only, footprints flat", 0, 50 * swapLimit, false, 0},
		{"own growth over the limit", swapLimit + 500, 3 * swapLimit, true, swapLimit + 500},
		{"own growth under the limit, system swap far over", swapLimit / 2, 5 * swapLimit, false, swapLimit / 2},
		{"system growth under own growth", 4 * swapLimit, swapLimit / 2, false, swapLimit / 2},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			o := swapOptions([]string{"a"}, swapLimit)
			h := newHarness(t, o)
			h.loadIdle("a")
			h.sendFootprint("a", footprint)
			// Idle: the baselines follow what is there now.
			h.m.PollSwap()
			busy := h.acquire("a")
			defer busy.Release()
			h.sendFootprint("a", footprint+c.own)
			h.growSwap(o.sys, c.system)
			if c.stopped {
				h.waitState("a", models.StateUnloaded)
			} else {
				h.wantStable(map[string]models.State{"a": models.StateReady})
				if got := h.m.Memory(); got.SwapGrowthBytes != c.counted || got.SwapSystemGrowthBytes != c.system {
					t.Fatalf("memory: counted %d system %d, want %d and %d", got.SwapGrowthBytes, got.SwapSystemGrowthBytes, c.counted, c.system)
				}
				if g := h.m.GlobalLimits(); g.SwapGrowth != c.counted || g.SwapSystemGrowth != c.system || !g.SwapEnforcing {
					t.Fatalf("global limits: %+v", g)
				}
			}
			if got := h.obs.evictions(); (len(got) == 1) != c.stopped {
				t.Fatalf("evictions = %v, stopped %v", got, c.stopped)
			}
		})
	}
}

func TestSwapBaselineResetMovesTheOwnMemoryBaselineToo(t *testing.T) {
	o := swapOptions([]string{"a", "b", "w"}, swapLimit)
	h := newHarness(t, o)
	h.loadIdle("a", "b", "w")
	h.sendFootprint("a", footprint)
	h.sendFootprint("b", footprint/2)
	h.m.PollSwap()
	busy := h.acquire("w")
	defer busy.Release()
	h.sendFootprint("a", footprint+swapLimit+1)
	h.growSwap(o.sys, 3*swapLimit)
	h.waitState("a", models.StateUnloaded)
	for h.m.Memory().SwapGrowthBytes != 0 || h.m.Memory().SwapSystemGrowthBytes != 0 {
		h.growSwap(o.sys, 3*swapLimit)
	}
	// The memory of the stopped engine is gone from the baseline: growth is counted from where it is now.
	h.sendFootprint("b", footprint/2+swapLimit+1)
	h.growSwap(o.sys, 3*swapLimit+swapLimit+1)
	h.waitState("b", models.StateUnloaded)
	if got := h.obs.evictions(); len(got) != 2 {
		t.Fatalf("evictions = %v", got)
	}
}

// swapMoe is the mixture-of-experts model "m" on a Mac with plenty of available memory and a swap limit of gib; it
// returns a function that stops the model for swap: its engine holds held bytes, which is grew more than at the
// start, and system swap grew by more than the limit.
func swapMoe(t *testing.T, mod func(*autoOptions)) (*harness, *enginetest.System, func(held, grew int64)) {
	t.Helper()
	sys := enginetest.NewSystem(0)
	o := autoOptions{limit: availMoeLimit, sys: sys, cfg: func(c *models.Config) { c.SwapLimit = gib }}
	if mod != nil {
		mod(&o)
	}
	h := moeHarness(t, o)
	h.waitSizing("m", models.SizingAuto)
	var swap int64
	stop := func(held, grew int64) {
		t.Helper()
		h.sendFootprint("m", held-grew)
		sys.SetSwapUsed(swap)
		h.m.PollSwap()
		busy := h.acquire("m")
		defer busy.Release()
		h.sendFootprint("m", held)
		swap += grew + gib
		sys.SetSwapUsed(swap)
		h.m.PollSwap()
		h.waitState("m", models.StateUnloaded)
	}
	return h, sys, stop
}

func TestAModelStoppedForSwapLoadsWithItsExpertsOnDiskOnce(t *testing.T) {
	h, _, stop := swapMoe(t, nil)
	h.loadIdle("m")
	whole := limitsOf(h, "m")
	// The ceiling is below what the whole model needs with its smallest KV budget, and above the offload minimum.
	held := whole.HardLimit
	grew := held - (whole.MinimumBytes - 2*gib)
	if least := offloadOf(t, whole).MinimumBytes; offloadOf(t, whole).On || held-grew <= least {
		t.Fatalf("setup: %+v, room %d above the offload minimum %d", offloadOf(t, whole), held-grew, least)
	}
	stop(held, grew)
	o := offloadOf(t, limitsOf(h, "m"))
	if want := held - grew; !o.On || !o.ForSwapStop || o.SwapCeilingBytes != want || o.ForAvailable || o.AvailableCeilingBytes != 0 {
		t.Fatalf("after the stop: %+v, want a ceiling of %d", o, want)
	}
	if l := limitsOf(h, "m"); l.MemoryCap != nil || l.Override.MemoryCap != nil || l.HardLimit > held-grew {
		t.Fatalf("limits: cap %v / %v hard %d", l.MemoryCap, l.Override.MemoryCap, l.HardLimit)
	}
	h.loadIdle("m")
	if spec := h.fake.Last("m").Spec; spec.Offload != wire.OffloadOn || spec.OffloadCacheBytes <= 0 || spec.HardLimitBytes > held-grew {
		t.Fatalf("engine spec: offload %q cache %d hard %d, want on under %d", spec.Offload, spec.OffloadCacheBytes, spec.HardLimitBytes, held-grew)
	}
	if o := offloadOf(t, limitsOf(h, "m")); !o.ForSwapStop {
		t.Fatalf("the running model does not say why: %+v", o)
	}
	h.unloadIdle("m")
	if o := offloadOf(t, limitsOf(h, "m")); o.On || o.ForSwapStop || o.SwapCeilingBytes != 0 {
		t.Fatalf("after the unload: %+v", o)
	}
	h.loadIdle("m")
	if spec := h.fake.Last("m").Spec; spec.Offload != wire.OffloadOff || spec.HardLimitBytes != held {
		t.Fatalf("third load: offload %q hard %d, want the whole model %d", spec.Offload, spec.HardLimitBytes, held)
	}
}

func TestSwapStopsInARowLowerTheCeilingUntilTheLoadIsRefused(t *testing.T) {
	h, _, stop := swapMoe(t, nil)
	h.loadIdle("m")
	wholeLimits := limitsOf(h, "m")
	whole := wholeLimits.HardLimit
	stop(whole, whole-(wholeLimits.MinimumBytes-2*gib))
	least := offloadOf(t, limitsOf(h, "m")).MinimumBytes
	first := offloadOf(t, limitsOf(h, "m")).SwapCeilingBytes
	steps := []struct {
		name       string
		held, grew int64
		want       int64
	}{
		{"lower", first - gib, 2 * gib, first - 3*gib},
		{"below the minimum once", least + gib, 2 * gib, least},
	}
	h.loadIdle("m")
	for _, s := range steps {
		if s.want < least || s.want >= first {
			t.Fatalf("setup %s: want %d outside [%d, %d)", s.name, s.want, least, first)
		}
		stop(s.held, s.grew)
		if got := offloadOf(t, limitsOf(h, "m")).SwapCeilingBytes; got != s.want {
			t.Fatalf("%s: ceiling %d, want %d", s.name, got, s.want)
		}
		h.loadIdle("m")
		if hard := h.fake.Last("m").Spec.HardLimitBytes; hard > s.want {
			t.Fatalf("%s: engine hard limit %d over the ceiling %d", s.name, hard, s.want)
		}
	}
	// Stopped at the offload minimum there is nothing smaller to load.
	stop(least, 2*gib)
	starts := h.fake.Starts("m")
	err := acquireErr(h, "m")
	var me *models.MemoryError
	if !errors.As(err, &me) || me.OffloadMinimumBytes != least || h.fake.Starts("m") != starts {
		t.Fatalf("got %v, want a refusal naming the offload minimum %d", err, least)
	}
	if o := offloadOf(t, limitsOf(h, "m")); o.ForSwapStop {
		t.Fatalf("a refused load keeps no ceiling: %+v", o)
	}
}

func TestAModelThatCannotOffloadIsPlannedAsBeforeAfterASwapStop(t *testing.T) {
	cases := []struct {
		name string
		mod  func(*autoOptions)
	}{
		{"not a mixture of experts", func(o *autoOptions) {
			o.probe = func(pr *wire.ProbeResult) { pr.Features = []string{wire.FeatureSizing} }
		}},
		{"offload off", func(o *autoOptions) { o.specs = func(s *models.Spec) { s.Offload = wire.OffloadOff } }},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h, _, stop := swapMoe(t, c.mod)
			h.loadIdle("m")
			before := limitsOf(h, "m")
			stop(before.HardLimit, 3*gib)
			after := limitsOf(h, "m")
			if after.HardLimit != before.HardLimit || after.KVBudget != before.KVBudget || after.Offload != nil && (after.Offload.On || after.Offload.ForSwapStop) {
				t.Fatalf("plan changed: %+v -> %+v", before, after)
			}
			h.loadIdle("m")
			if spec := h.fake.Last("m").Spec; spec.Offload == wire.OffloadOn || spec.HardLimitBytes != before.HardLimit {
				t.Fatalf("engine spec: offload %q hard %d, want the plan as before %d", spec.Offload, spec.HardLimitBytes, before.HardLimit)
			}
		})
	}
}
