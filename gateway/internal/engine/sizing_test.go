package engine_test

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
)

const (
	mib         = int64(1) << 20
	physical64  = 64 * gib
	physical8   = 8 * gib
	utilization = 70
)

// On a 64 GiB machine the rule gives, for hard limits from 16 GiB up to 32 GiB, exactly what the fixed
// allowances gave: 1 GiB to 2 GiB of looseness and a 256 MiB grid.
func TestStandbyRuleOn64GiBEqualsTheFixedRuleBetween16And32GiB(t *testing.T) {
	rule := engine.StandbyRule{Physical: physical64}
	var limits []int64
	for h := 16 * gib; h < 32*gib; h += 137 * mib {
		limits = append(limits, h)
		if rule.Bound(h) != engine.StandbyBound(h) || rule.Grid(h) != engine.StandbyGrid {
			t.Fatalf("limit %d: bound %d grid %d, fixed %d and %d", h, rule.Bound(h), rule.Grid(h), engine.StandbyBound(h), engine.StandbyGrid)
		}
	}
	limits = append(limits, 32*gib-1, 16*gib+1)
	for _, tiers := range []int{1, 3, 16} {
		if got, want := rule.Tiers(limits, tiers), engine.StandbyTiers(limits, tiers); !slices.Equal(got, want) {
			t.Fatalf("%d tiers: %v, fixed %v", tiers, got, want)
		}
	}
}

// On an 8 GiB machine a standby ceiling is at most 256 MiB above the limit of the model it serves, where the
// fixed allowances let it be 1 GiB above.
func TestStandbyRuleOn8GiBKeepsTheKernelLimitTight(t *testing.T) {
	rule := engine.StandbyRule{Physical: physical8}
	limit := physical8 * utilization / 100
	var limits []int64
	for h := 300 * mib; h <= limit; h += 53 * mib {
		limits = append(limits, h+12345)
	}
	tiers := rule.Tiers(limits, len(limits))
	for _, h := range limits {
		if loose := rule.Bound(h) - h; loose > physical8/engine.StandbyCapDivisor || loose < 0 {
			t.Fatalf("limit %d may be %d bytes loose", h, loose)
		}
		if g := rule.Grid(h); g%mib != 0 || g > physical8/engine.StandbyExtraDivisor {
			t.Fatalf("limit %d: grid %d", h, g)
		}
		covered := false
		for _, c := range tiers {
			if c%mib != 0 {
				t.Fatalf("ceiling %d is not whole MiB", c)
			}
			covered = covered || (c >= h && c <= rule.Bound(h))
		}
		if !covered {
			t.Fatalf("limit %d has no tier in %v", h, tiers)
		}
	}
	if fixed := engine.StandbyBound(2*gib) - 2*gib; fixed != gib {
		t.Fatalf("the fixed rule is %d loose", fixed)
	}
}

func TestStandbyGridFollowsTheLimit(t *testing.T) {
	rule := engine.StandbyRule{Physical: physical64}
	for limit, want := range map[int64]int64{4 * gib: 64 * mib, 8*gib - 1: 64 * mib, 8 * gib: 128 * mib, 40 * gib: 512 * mib, 1: mib, 0: mib} {
		if got := rule.Grid(limit); got != want {
			t.Errorf("grid of %d = %d, want %d", limit, got, want)
		}
	}
}

func TestMeasureRuntimeReadsTheStandbyFrameAndEndsTheProcess(t *testing.T) {
	f := enginetest.New(nil)
	f.SetStandbyFootprint(700 * mib)
	sup := enginetest.NewSupervisor(t, f)
	rt, err := sup.MeasureRuntime(context.Background(), "")
	if err != nil || rt.FootprintBytes != 700*mib || rt.EngineVersion != "fake" {
		t.Fatalf("%+v %v", rt, err)
	}
	if f.StandbyStarts() != 1 || sup.Standbys() != 0 || sup.StandbyHeld() != 0 {
		t.Fatalf("starts %d, kept %d", f.StandbyStarts(), sup.StandbyHeld())
	}
	// An engine that predates the field reports nothing to plan from.
	f.SetStandbyFootprint(0)
	if _, err := sup.MeasureRuntime(context.Background(), ""); !errors.Is(err, engine.ErrNoRuntimeFootprint) {
		t.Fatalf("got %v", err)
	}
}

func TestStandbyPoolReportsFrameFootprintsAndPassesSizing(t *testing.T) {
	f := enginetest.New(nil)
	f.SetStandbyFootprint(600 * mib)
	sup := standbySupervisor(t, f)
	sup.SetStandbySizing("", "auto")
	ceiling := engine.StandbyTiers([]int64{modelLimit}, 1)[0]
	sup.SetStandbyTiers("", []int64{ceiling})
	inst := launchModel(t, sup, "first", modelLimit)
	if err := inst.Stop(); err != nil {
		t.Fatal(err)
	}
	waitStandbys(t, sup, 1)
	st := sup.StandbyStatus()
	if len(st) != 1 || !slices.Equal(st[0].Footprints, []int64{600 * mib}) || st[0].Held != 1 {
		t.Fatalf("status: %+v", st)
	}
	waiting := f.Engines("standby")
	if len(waiting) == 0 || waiting[len(waiting)-1].Spec.Sizing != "auto" {
		t.Fatalf("the pool did not start its standby with the sizing mode: %d waiting", len(waiting))
	}
	args := strings.Join(engine.Spec{Standby: true, Socket: "/s", Sizing: "auto", HardLimitBytes: ceiling}.Args(), " ")
	if !strings.Contains(args, "--standby") || !strings.Contains(args, "--sizing auto") {
		t.Fatalf("standby arguments: %s", args)
	}
	if plain := strings.Join(engine.Spec{Standby: true, Socket: "/s"}.Args(), " "); strings.Contains(plain, "--sizing") {
		t.Fatalf("a standby of an engine without the feature must get no --sizing: %s", plain)
	}
}

func TestSpecSizingOptions(t *testing.T) {
	s := engine.Spec{ModelPath: "/m", Socket: "/s", Sizing: "auto", WorkingReserveBytes: 3 * gib, HardLimitBytes: 20 * gib}
	args := strings.Join(s.Args(), " ")
	if !strings.Contains(args, "--sizing auto") || !strings.Contains(args, "--working-reserve-bytes 3221225472") || strings.Contains(args, "--memory-limit-bytes") {
		t.Fatalf("arguments: %s", args)
	}
	frame, err := s.LoadFrame()
	if err != nil || !strings.Contains(string(frame), `"sizing":"auto"`) || !strings.Contains(string(frame), `"working_reserve_bytes":3221225472`) {
		t.Fatalf("load frame: %s %v", frame, err)
	}
	plain, err := engine.Spec{ModelPath: "/m", Socket: "/s", MemoryLimitBytes: gib}.LoadFrame()
	if err != nil || strings.Contains(string(plain), "sizing") || strings.Contains(string(plain), "working_reserve_bytes") {
		t.Fatalf("an engine without the feature must get neither key: %s %v", plain, err)
	}
}
