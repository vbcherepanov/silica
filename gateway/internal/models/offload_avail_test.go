package models_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	// availMoeLimit holds the whole mixture-of-experts model.
	availMoeLimit = 24 * gib
	// availTight is less than the whole model needs and more than it needs with its experts on disk.
	availTight  = 8 * gib
	availPlenty = 64 * gib
)

// availMoe is an autoHarness of the mixture-of-experts model "m" under the memory limit availMoeLimit whose
// Mac has avail bytes available; mod changes the options.
func availMoe(t *testing.T, avail int64, mod func(*autoOptions)) (*harness, *enginetest.System) {
	t.Helper()
	sys := enginetest.NewSystem(0)
	sys.SetAvailable(avail)
	o := autoOptions{limit: availMoeLimit, sys: sys, cfg: func(c *models.Config) { c.RequireAvailable = true }}
	if mod != nil {
		mod(&o)
	}
	h := moeHarness(t, o)
	if o.noRuntime {
		return h, sys
	}
	h.waitSizing("m", models.SizingAuto)
	return h, sys
}

func acquireErr(h *harness, id string) error {
	h.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	l, err := h.m.Acquire(ctx, id)
	if err == nil {
		l.Release()
	}
	return err
}

func TestMoeLoadsWithExpertsOnDiskWhenTheMacIsShort(t *testing.T) {
	h, _ := availMoe(t, availTight, nil)
	whole := limitsOf(h, "m")
	if o := offloadOf(t, whole); o.On || o.ForAvailable || whole.HardLimit <= availTight {
		t.Fatalf("before the load: %+v hard %d, want the whole model that does not fit %d", o, whole.HardLimit, availTight)
	}
	h.loadIdle("m")
	spec := h.fake.Last("m").Spec
	l := limitsOf(h, "m")
	o := offloadOf(t, l)
	if spec.Offload != wire.OffloadOn || spec.OffloadCacheBytes <= 0 || spec.OffloadCacheBytes >= moeExperts8GiB || spec.HardLimitBytes > availTight {
		t.Fatalf("engine spec: offload %q cache %d hard %d, want on under %d", spec.Offload, spec.OffloadCacheBytes, spec.HardLimitBytes, availTight)
	}
	if !o.On || !o.Auto || !o.ForAvailable || o.AvailableCeilingBytes != availTight || o.CacheBytes != spec.OffloadCacheBytes ||
		o.WholeBytes <= availTight || o.Setting != wire.OffloadAuto {
		t.Fatalf("offload view %+v", o)
	}
	if l.MemoryCap != nil || l.HardLimit > availTight {
		t.Fatalf("limits: cap %v hard %d", l.MemoryCap, l.HardLimit)
	}
}

func TestMoeIsLoadedWholeWhenEvictingAnIdleModelIsEnough(t *testing.T) {
	var sys *enginetest.System
	var h *harness
	b := wire.ProbeResult{Kind: wire.KindChatModel, KindSource: wire.KindSourceDetected, WeightsBytes: 6 * gib, Supported: true,
		Features: []string{wire.FeatureSizing}}
	sys = enginetest.NewSystem(0)
	sys.SetAvailableFunc(func() int64 {
		// The memory of "b" is back once its engine has exited.
		if e := h.fake.Last("b"); e != nil {
			select {
			case <-e.Done():
				return availPlenty
			default:
			}
		}
		return availTight
	})
	h = moeHarness(t, autoOptions{limit: availMoeLimit, sys: sys, cfg: func(c *models.Config) { c.RequireAvailable = true },
		others: []otherModel{{id: "b", probe: b}}})
	h.waitSizing("m", models.SizingAuto)
	h.loadIdle("b")
	h.loadIdle("m")
	if h.state("b") == models.StateReady {
		t.Fatal("the idle model was not evicted")
	}
	if spec := h.fake.Last("m").Spec; spec.Offload != wire.OffloadOff || spec.OffloadCacheBytes != 0 {
		t.Fatalf("engine spec: offload %q cache %d, want the whole model", spec.Offload, spec.OffloadCacheBytes)
	}
	if o := offloadOf(t, limitsOf(h, "m")); o.On || o.ForAvailable {
		t.Fatalf("offload view %+v", o)
	}
}

func TestMoeBelowTheOffloadMinimumIsRefusedWithTheMinimum(t *testing.T) {
	h, _ := availMoe(t, gib/2, nil)
	err := acquireErr(h, "m")
	var me *models.MemoryError
	if !errors.As(err, &me) || me.Cause != models.MemoryCauseOthers || me.AvailableBytes != gib/2 {
		t.Fatalf("got %v, want an insufficient memory error for other applications", err)
	}
	l := limitsOf(h, "m")
	if least := offloadOf(t, l).MinimumBytes; me.OffloadMinimumBytes <= gib/2 || me.OffloadMinimumBytes >= l.HardLimit || least != 0 && least != me.OffloadMinimumBytes {
		t.Fatalf("offload minimum %d, hard limit %d", me.OffloadMinimumBytes, l.HardLimit)
	}
	if !strings.Contains(err.Error(), "experts on disk") || h.fake.Starts("m") != 0 {
		t.Fatalf("message %q, starts %d", err, h.fake.Starts("m"))
	}
	if o := offloadOf(t, limitsOf(h, "m")); o.ForAvailable || o.On {
		t.Fatalf("a refused load leaves no plan behind: %+v", o)
	}
}

func TestTheAvailableCeilingEndsWithTheLoad(t *testing.T) {
	h, sys := availMoe(t, availTight, nil)
	h.loadIdle("m")
	if !offloadOf(t, limitsOf(h, "m")).ForAvailable {
		t.Fatal("the first load was not planned for the available memory")
	}
	h.unloadIdle("m")
	h.waitState("m", models.StateUnloaded)
	if o := offloadOf(t, limitsOf(h, "m")); o.On || o.ForAvailable || o.AvailableCeilingBytes != 0 {
		t.Fatalf("after the unload: %+v", o)
	}
	sys.SetAvailable(availPlenty)
	h.loadIdle("m")
	if spec := h.fake.Last("m").Spec; spec.Offload != wire.OffloadOff {
		t.Fatalf("second load: offload %q, want the whole model", spec.Offload)
	}
}

func TestAvailableOffloadLeavesOtherCasesAlone(t *testing.T) {
	notMoe := func(o *autoOptions) {
		o.probe = func(pr *wire.ProbeResult) { pr.Features = []string{wire.FeatureSizing} }
	}
	cases := []struct {
		name string
		mod  func(*autoOptions)
		// refused is true when the load fails for lack of memory.
		refused bool
	}{
		{"offload off", func(o *autoOptions) { o.specs = func(s *models.Spec) { s.Offload = wire.OffloadOff } }, true},
		{"fixed sizing", func(o *autoOptions) {
			o.noRuntime = true
			o.cfg = func(c *models.Config) { c.RequireAvailable, c.Sizing = true, models.SizingFixed }
		}, true},
		{"not a mixture of experts", notMoe, true},
		{"no available-memory check", func(o *autoOptions) { o.cfg = func(c *models.Config) { c.RequireAvailable = false } }, false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h, _ := availMoe(t, availTight, c.mod)
			err := acquireErr(h, "m")
			var me *models.MemoryError
			if got := errors.As(err, &me); got != c.refused {
				t.Fatalf("got %v, refused = %v", err, c.refused)
			}
			if me != nil && (me.Cause != models.MemoryCauseOthers || me.OffloadMinimumBytes != 0) {
				t.Fatalf("typed error %+v", me)
			}
			if c.refused && h.fake.Starts("m") != 0 {
				t.Fatal("a refused load started an engine")
			}
			if !c.refused && h.fake.Last("m").Spec.Offload == wire.OffloadOn && c.name != "offload off" {
				t.Fatalf("offload %q, want the whole model", h.fake.Last("m").Spec.Offload)
			}
		})
	}
}

func TestUserCapAndAvailableMemoryTakeTheLower(t *testing.T) {
	for _, c := range []struct {
		name       string
		capBytes   int64
		ceiling    int64
		forAvail   bool
		wantHardLE int64
	}{
		{"cap below available", 5 * gib, 5 * gib, false, 5 * gib},
		{"cap above available", 12 * gib, availTight, true, availTight},
	} {
		t.Run(c.name, func(t *testing.T) {
			h, _ := availMoe(t, availTight, nil)
			if _, err := h.m.SetModelOverride("m", models.ModelOverride{MemoryCap: &c.capBytes}); err != nil {
				t.Fatal(err)
			}
			h.loadIdle("m")
			l := limitsOf(h, "m")
			o := offloadOf(t, l)
			if !o.On || o.ForAvailable != c.forAvail || l.HardLimit > c.wantHardLE || h.fake.Last("m").Spec.HardLimitBytes > c.wantHardLE {
				t.Fatalf("offload %+v hard %d", o, l.HardLimit)
			}
			if c.forAvail && o.AvailableCeilingBytes != c.ceiling {
				t.Fatalf("ceiling %d, want %d", o.AvailableCeilingBytes, c.ceiling)
			}
			if l.MemoryCap == nil || *l.MemoryCap != c.capBytes || l.Override.MemoryCap == nil || *l.Override.MemoryCap != c.capBytes {
				t.Fatalf("the user's cap is %v / %v, want %d", l.MemoryCap, l.Override.MemoryCap, c.capBytes)
			}
		})
	}
}

func TestReservationsFollowTheAvailablePlan(t *testing.T) {
	var sys *enginetest.System
	b := wire.ProbeResult{Kind: wire.KindChatModel, KindSource: wire.KindSourceDetected, WeightsBytes: 4 * gib, Supported: true,
		Features: []string{wire.FeatureSizing}}
	sys = enginetest.NewSystem(0)
	sys.SetAvailable(availTight)
	h := moeHarness(t, autoOptions{limit: availMoeLimit, sys: sys, cfg: func(c *models.Config) { c.RequireAvailable = true },
		others: []otherModel{{id: "b", probe: b}}})
	h.waitSizing("m", models.SizingAuto)
	whole := limitsOf(h, "m").HardLimit
	h.loadIdle("m")
	planned := limitsOf(h, "m")
	if reserved := h.m.Memory().ReservedBytes; reserved >= whole || reserved > planned.ActiveHardLimit || planned.ActiveHardLimit != planned.HardLimit {
		t.Fatalf("reserved %d, planned hard %d, whole %d: the reservation does not follow the plan", reserved, planned.HardLimit, whole)
	}
	// Room is left for "b" only because "m" holds its re-planned figure: with the whole one it would not.
	sys.SetAvailable(availPlenty)
	if left := availMoeLimit - h.m.Memory().ReservedBytes; left <= 0 {
		t.Fatalf("nothing left under the limit: %d", left)
	}
	h.loadIdle("b")
	if h.state("m") != models.StateReady || h.state("b") != models.StateReady {
		t.Fatalf("states: m %s, b %s", h.state("m"), h.state("b"))
	}
}
