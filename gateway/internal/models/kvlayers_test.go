package models_test

import (
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	hybridLayers   = 40
	hybridInterval = 4
	hybridKVLayers = hybridLayers / hybridInterval
)

// hybridLayerTypes lists one attention layer after every three recurrent ones, as a Qwen4 config does.
func hybridLayerTypes() string {
	types := make([]string, hybridLayers)
	for i := range types {
		types[i] = `"linear_attention"`
		if (i+1)%hybridInterval == 0 {
			types[i] = `"full_attention"`
		}
	}
	return "[" + strings.Join(types, ",") + "]"
}

func TestParseKVLayersCountsTheLayersThatHoldKV(t *testing.T) {
	cases := []struct {
		name, config string
		want         int
	}{
		{"dense", `{"num_hidden_layers":36}`, 36},
		{"dense under text_config", `{"text_config":{"num_hidden_layers":28}}`, 28},
		{"hybrid under text_config", `{"text_config":{"num_hidden_layers":40,"layer_types":` + hybridLayerTypes() + `}}`, hybridKVLayers},
		{"hybrid at the top", `{"num_hidden_layers":40,"layer_types":` + hybridLayerTypes() + `}`, hybridKVLayers},
		{"a list that does not cover every layer is not trusted", `{"num_hidden_layers":40,"layer_types":["full_attention"]}`, 40},
		{"no layer count", `{"layer_types":["full_attention"]}`, 0},
		{"not json", `{`, 0},
	}
	for _, c := range cases {
		if got := models.ParseKVLayers([]byte(c.config)); got != c.want {
			t.Errorf("%s: %d layers, want %d", c.name, got, c.want)
		}
	}
}

func TestCalibrationKeepsTheLatestReportedKVLayers(t *testing.T) {
	dir := mkModel(t, t.TempDir(), "m")
	path := filepath.Join(t.TempDir(), "state", models.CalibrationFileName)
	c := models.OpenCalibration(path, 64*gib, nil)
	k := calibrationKey(t, dir)
	// A record written while every layer was counted is corrected by the next ready.
	c.ObserveReady(k, wire.MemoryReport{BaselineBytes: 5 * gib, KVLayers: hybridLayers})
	if v := c.ObserveReady(k, wire.MemoryReport{BaselineBytes: 5 * gib, KVLayers: hybridKVLayers}); v.KVLayers != hybridKVLayers {
		t.Fatalf("after the true count: %d layers, want %d", v.KVLayers, hybridKVLayers)
	}
	// An engine that reports none leaves the recorded count.
	if v := c.ObserveReady(k, wire.MemoryReport{BaselineBytes: 5 * gib}); v.KVLayers != hybridKVLayers {
		t.Fatalf("after a report without a count: %d layers, want %d", v.KVLayers, hybridKVLayers)
	}
	if v, ok := models.OpenCalibration(path, 64*gib, nil).Lookup(k); !ok || v.KVLayers != hybridKVLayers {
		t.Fatalf("after a restart: %+v %v", v, ok)
	}
}

func TestPlanUsesTheKVLayersTheEngineReported(t *testing.T) {
	const baseline, runtime = 5 * gib, 600 * mib
	var loads atomic.Int32
	h := autoHarness(t, autoOptions{behavior: func(engine.Spec) enginetest.Behavior {
		report := &wire.MemoryReport{Sizing: "auto", RuntimeBytes: runtime, BaselineBytes: baseline, ReserveBytes: gib, PassReserveBytes: 200 * mib}
		// The first engine reports its count; a later one reports none, as an older engine would.
		if loads.Add(1) == 1 {
			report.KVLayers = hybridKVLayers
		}
		return enginetest.Behavior{Memory: report, EngineVersion: "fake", MLXVersion: "0.30"}
	}})
	prior := h.waitSizing("m", models.SizingAuto)
	if want := models.PlanHard(autoPrior(autoWeights), prior.KVBudget); prior.HardLimit != want {
		t.Fatalf("first plan: hard %d, want %d from the config's %d layers", prior.HardLimit, want, autoLayers)
	}
	cycle := func() models.ModelLimits {
		t.Helper()
		h.acquire("m").Release()
		if err := h.m.Unload("m", true); err != nil {
			t.Fatal(err)
		}
		h.waitState("m", models.StateUnloaded)
		return limitsOf(h, "m")
	}
	measured := models.SizingInput{Weights: autoWeights, Baseline: baseline, Runtime: runtime, KVLayers: hybridKVLayers}
	stale := measured
	stale.KVLayers = autoLayers
	for _, step := range []string{"after the engine reported its count", "after an engine that reported none"} {
		got := cycle()
		want := models.PlanHard(measured, got.KVBudget)
		if got.HardLimit != want || want == models.PlanHard(stale, got.KVBudget) {
			t.Fatalf("%s: hard %d, want %d (with the config's count %d)", step, got.HardLimit, want, models.PlanHard(stale, got.KVBudget))
		}
		// What the gateway plans is what the shared formula grants under that ceiling.
		in := measured
		in.Hard = got.HardLimit
		if granted := models.GrantedKV(in); granted < got.KVBudget {
			t.Fatalf("%s: the plan grants %d of the %d planned", step, granted, got.KVBudget)
		}
	}
	if loads.Load() != 2 {
		t.Fatalf("%d loads, want 2", loads.Load())
	}
}
