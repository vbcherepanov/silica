package models_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// The reranker of the report this file answers: weights 335 MB, a runtime of 214 MB, an idle footprint of
// 680 MB, a load that peaked at 1090 MB and a probe that plans 604 MB of working memory.
const (
	rerankBaseline = 680 * mib
	rerankLoadPeak = 1090 * mib
	rerankScratch  = 576 * mib
)

func TestAutoScratchOfAModelWithoutKVCache(t *testing.T) {
	tests := []struct {
		name      string
		probe     int64
		v         models.Variant
		want      int64
		wantKnown bool
	}{
		{"nothing known", 0, models.Variant{}, 0, false},
		{"probe only", rerankScratch, models.Variant{}, rerankScratch, true},
		{"a light run does not lower the probe", rerankScratch, models.Variant{WorkingPeakBytes: 7 * mib}, rerankScratch, true},
		{"a heavy run raises it", rerankScratch, models.Variant{WorkingPeakBytes: 800 * mib}, 1000 * mib, true},
		{"without a probe the peak stands", 0, models.Variant{WorkingPeakBytes: 8 * mib}, 10 * mib, true},
		{"a measured pass replaces the probe", rerankScratch, models.Variant{PassFit: true, PassBytes: 200 * mib}, 250 * mib, true},
		{"a measured pass is not lowered by a light run", rerankScratch, models.Variant{PassFit: true, PassBytes: 1000 * mib, WorkingPeakBytes: 7 * mib}, 1250 * mib, true},
		{"a pass of 0.2.3, charged per token, is not trusted", rerankScratch, models.Variant{PassBytes: 9000 * mib}, rerankScratch, true},
		{"a pass cut short by the ceiling leaves the probe", rerankScratch, models.Variant{PassFit: true}, rerankScratch, true},
		{"a peak above the pass counts", rerankScratch, models.Variant{PassFit: true, PassBytes: 400 * mib, WorkingPeakBytes: 800 * mib}, 1000 * mib, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, known := models.AutoScratch(tt.probe, tt.v)
			if got != tt.want || known != tt.wantKnown {
				t.Fatalf("AutoScratch = %d, %v; want %d, %v", got, known, tt.want, tt.wantKnown)
			}
		})
	}
}

func rerankSizing() models.Sizing {
	return models.Sizing{Auto: true, Runtime: 214 * mib, Baseline: rerankBaseline}
}

func TestHardLimitOfAutoSizingCoversTheLoad(t *testing.T) {
	const weights = 335 * mib
	margin := func(peak int64) int64 {
		return (peak*100 + 96) / 97
	}
	tests := []struct {
		name    string
		mutate  func(*models.Sizing)
		kv      int64
		atLeast int64
	}{
		{"load peak below the plan", func(s *models.Sizing) { s.LoadPeak = rerankLoadPeak }, rerankScratch, 0},
		{"kv shrunk below the load peak", func(s *models.Sizing) { s.LoadPeak = rerankLoadPeak }, 9 * mib, margin(rerankLoadPeak)},
		{"load floor after a kill", func(s *models.Sizing) { s.LoadFloor = 1500 * mib }, 9 * mib, 1500 * mib},
		{"both", func(s *models.Sizing) { s.LoadPeak, s.LoadFloor = rerankLoadPeak, 2000*mib }, 9 * mib, 2000 * mib},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			s := rerankSizing()
			plain := s.Hard(weights, tt.kv)
			tt.mutate(&s)
			got := s.Hard(weights, tt.kv)
			if got < plain || got < tt.atLeast {
				t.Fatalf("hard %d, want at least %d and the plain %d", got, tt.atLeast, plain)
			}
			if tt.atLeast == 0 && got != plain {
				t.Fatalf("a load peak the plan already covers changed the limit: %d -> %d", plain, got)
			}
			if got%(1<<20) != 0 {
				t.Fatalf("hard %d is not whole MiB", got)
			}
		})
	}
}

func TestFixedSizingIgnoresTheLoadFigures(t *testing.T) {
	s := models.Sizing{LoadPeak: 4 * gib, LoadFloor: 5 * gib}
	if got, want := s.Hard(335*mib, rerankScratch), models.Footprint(335*mib, rerankScratch); got != want {
		t.Fatalf("fixed hard %d, want %d", got, want)
	}
}

// rerankHarness is an automatic-sizing harness with one reranker whose engine reports memory.
func rerankHarness(t *testing.T, mem *wire.MemoryReport, cfg func(*models.Config)) *harness {
	t.Helper()
	return rerankHarnessWith(t, rerankScratch, mem, cfg)
}

func rerankHarnessWith(t *testing.T, scratch int64, mem *wire.MemoryReport, cfg func(*models.Config)) *harness {
	t.Helper()
	return autoHarness(t, autoOptions{
		kind: wire.KindRerankModel, weights: 335 * mib, scratch: scratch,
		behavior: func(engine.Spec) enginetest.Behavior {
			return enginetest.Behavior{ModelInfo: wire.ModelInfo{Kind: wire.KindRerankModel}, Memory: mem}
		},
		cfg: cfg,
	})
}

func (h *harness) unloadIdle(id string) {
	h.t.Helper()
	if err := h.m.Unload(id, true); err != nil {
		h.t.Fatal(err)
	}
	h.waitState(id, models.StateUnloaded)
}

func TestTheLoadPeakOfAnEngineIsKeptUnderTheNextLimit(t *testing.T) {
	// A load that peaks far above the idle footprint, with a probe that plans little working memory: the plan is
	// below the load peak, which only the engine's report shows.
	const loadPeak = 2 * gib
	h := rerankHarnessWith(t, 16*mib, &wire.MemoryReport{Sizing: "auto", RuntimeBytes: autoRuntime, BaselineBytes: rerankBaseline, LoadPeakBytes: loadPeak}, nil)
	first := h.waitSizing("m", models.SizingAuto)
	h.loadIdle("m")
	h.unloadIdle("m")
	second := limitsOf(h, "m")
	if second.SizingBasis != models.SizingBasisCalibrated {
		t.Fatalf("basis %s", second.SizingBasis)
	}
	if need := (loadPeak*100 + 96) / 97; second.HardLimit < need || first.HardLimit >= need {
		t.Fatalf("hard limit %d (first plan %d) must be at least the load peak %d with its margin", second.HardLimit, first.HardLimit, need)
	}
}

func TestAMeasuredPassSetsTheWorkingMemoryOfTheNextLoad(t *testing.T) {
	tests := []struct {
		name string
		pass int64
		want int64
	}{
		{"a pass larger than the probe", 1000 * mib, 1250 * mib},
		{"a pass smaller than the probe", 200 * mib, 250 * mib},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := rerankHarness(t, &wire.MemoryReport{Sizing: "auto", RuntimeBytes: 214 * mib, BaselineBytes: rerankBaseline, PassBytes: tt.pass}, nil)
			if first := h.waitSizing("m", models.SizingAuto); first.KVBudget != rerankScratch {
				t.Fatalf("the first plan is the probe's: %d", first.KVBudget)
			}
			h.loadIdle("m")
			h.unloadIdle("m")
			if got := limitsOf(h, "m").KVBudget; got != tt.want {
				t.Fatalf("scratch %d, want %d", got, tt.want)
			}
		})
	}
}

// sendStats pushes a stats event and waits until its footprint is applied.
func (h *harness) sendStats(id string, st wire.Stats) {
	h.t.Helper()
	h.fake.Last(id).SendStats(st)
	for deadline := time.Now().Add(waitTimeout); ; time.Sleep(2 * time.Millisecond) {
		info, err := h.m.Get(id)
		if err != nil {
			h.t.Fatal(err)
		}
		if info.FootprintActualBytes == st.FootprintBytes {
			return
		}
		if time.Now().After(deadline) {
			h.t.Fatalf("stats of %s not applied: %+v", id, info)
		}
	}
}

// serveAndDie loads "m", keeps a request in flight, reports a footprint far below the limit (as the last stats
// before a pass that outruns them) and lets the kernel kill the engine.
func (h *harness) serveAndDie(id string, footprint int64, peak int64) {
	h.t.Helper()
	lease := h.acquire(id)
	defer lease.Release()
	h.sendStats(id, wire.Stats{FootprintBytes: footprint, WorkingPeakBytes: peak})
	h.fake.Last(id).KernelKill()
	h.waitState(id, models.StateFailed)
}

func TestAKillWhileServingNeverNarrowsTheNextPlan(t *testing.T) {
	// The memory report of the engine says nothing of the working memory; the stats before the kill show a light run.
	mem := &wire.MemoryReport{Sizing: "auto", RuntimeBytes: 214 * mib, BaselineBytes: rerankBaseline}
	h := rerankHarness(t, mem, func(c *models.Config) { c.LoadFailThreshold = 99 })
	h.waitSizing("m", models.SizingAuto)
	prev := limitsOf(h, "m")
	for kills := 1; kills <= 4; kills++ {
		h.serveAndDie("m", rerankBaseline+8*mib, 7*mib)
		got := limitsOf(h, "m")
		if got.LimitKills != kills || got.PressureKills != 0 {
			t.Fatalf("after %d kills: %+v", kills, got)
		}
		if got.KVBudget < prev.KVBudget || got.HardLimit <= prev.HardLimit {
			t.Fatalf("kill %d: hard %d -> %d, scratch %d -> %d; the plan must only grow", kills, prev.HardLimit, got.HardLimit, prev.KVBudget, got.KVBudget)
		}
		if got.KVBudget < rerankScratch {
			t.Fatalf("kill %d: scratch %d is below the probe's %d", kills, got.KVBudget, rerankScratch)
		}
		prev = got
	}
}

func TestAKillWhileServingAChatModelStaysClassifiedByItsFootprint(t *testing.T) {
	h := autoHarness(t, autoOptions{})
	h.waitSizing("m", models.SizingAuto)
	h.serveAndDie("m", 2*gib, 0)
	if got := limitsOf(h, "m"); got.LimitKills != 0 || got.PressureKills != 1 {
		t.Fatalf("kills: %+v", got)
	}
}

func TestAKillWhileLoadingGivesANonChatModelMoreRoomEachTime(t *testing.T) {
	h := autoHarness(t, autoOptions{
		kind: wire.KindRerankModel, weights: 335 * mib, scratch: rerankScratch,
		behavior: func(engine.Spec) enginetest.Behavior {
			return enginetest.Behavior{NoSocket: true, ExitKernelKill: true}
		},
		cfg: func(c *models.Config) { c.LoadFailThreshold = 99 },
	})
	prev := h.waitSizing("m", models.SizingAuto)
	for kills := 1; kills <= 3; kills++ {
		ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
		_, err := h.m.Acquire(ctx, "m")
		cancel()
		if !errors.Is(err, engine.ErrKernelKilled) {
			t.Fatalf("kill %d: %v", kills, err)
		}
		got := limitsOf(h, "m")
		if got.LimitKills != kills {
			t.Fatalf("kills %d, want %d", got.LimitKills, kills)
		}
		if want := prev.HardLimit * models.WorkingFloorWidenPercent / 100; got.HardLimit < want {
			t.Fatalf("kill %d: hard %d -> %d, want at least %d", kills, prev.HardLimit, got.HardLimit, want)
		}
		if got.KVBudget != rerankScratch {
			t.Fatalf("kill %d: a load that never became ready changed the scratch to %d", kills, got.KVBudget)
		}
		if got.SizingBasis != models.SizingBasisPrior {
			t.Fatalf("kill %d: basis %s, a failed load measured nothing", kills, got.SizingBasis)
		}
		prev = got
	}
}

func TestAKillWhileLoadingAChatModelKeepsTheBaselineRule(t *testing.T) {
	h := autoHarness(t, autoOptions{
		behavior: func(engine.Spec) enginetest.Behavior {
			return enginetest.Behavior{NoSocket: true, ExitKernelKill: true}
		},
		cfg: func(c *models.Config) { c.LoadFailThreshold = 99 },
	})
	before := h.waitSizing("m", models.SizingAuto)
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "m"); !errors.Is(err, engine.ErrKernelKilled) {
		t.Fatal(err)
	}
	if got := limitsOf(h, "m"); got.HardLimit >= before.HardLimit*models.WorkingFloorWidenPercent/100 {
		t.Fatalf("a chat model was given the widened load floor: %d -> %d", before.HardLimit, got.HardLimit)
	}
}

func TestALightRunDoesNotLowerTheScratchOfTheProbe(t *testing.T) {
	h := rerankHarness(t, &wire.MemoryReport{Sizing: "auto", RuntimeBytes: autoRuntime, BaselineBytes: rerankBaseline}, nil)
	before := h.waitSizing("m", models.SizingAuto)
	h.loadIdle("m")
	h.sendStats("m", wire.Stats{FootprintBytes: rerankBaseline + 8*mib, WorkingPeakBytes: 7 * mib})
	h.unloadIdle("m")
	after := limitsOf(h, "m")
	if after.KVBudget < before.KVBudget {
		t.Fatalf("scratch %d -> %d after a run that peaked at 7 MiB; the probe's worst request is still the least", before.KVBudget, after.KVBudget)
	}
	if after.SizingBasis != models.SizingBasisCalibrated {
		t.Fatalf("basis %s", after.SizingBasis)
	}
}
