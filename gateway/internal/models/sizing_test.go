package models_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

// sizingVectorsFile is the table the engine and the gateway both compute GrantedKV against.
var sizingVectorsFile = filepath.Join("..", "..", "..", "docs", "sizing-vectors.json")

const mib = int64(1) << 20

type sizingFraction struct {
	Numerator   int64 `json:"numerator"`
	Denominator int64 `json:"denominator"`
}

type sizingVectors struct {
	Version   int `json:"version"`
	Fractions struct {
		RuntimeGrowthFactor int64          `json:"runtime_growth_factor"`
		FootprintMargin     sizingFraction `json:"footprint_margin"`
		ActivationReserve   sizingFraction `json:"activation_reserve"`
		BufferCache         sizingFraction `json:"buffer_cache"`
		ScratchReserve      sizingFraction `json:"scratch_reserve"`
		StreamLayerCopies   int64          `json:"stream_layer_copies"`
	} `json:"fractions"`
	Vectors []struct {
		Name         string `json:"name"`
		Hard         int64  `json:"hard"`
		Weights      int64  `json:"weights"`
		Baseline     int64  `json:"baseline"`
		Runtime      int64  `json:"runtime"`
		KVLayers     int    `json:"kv_layers"`
		WorkingFloor int64  `json:"working_floor"`
		GrantedKV    int64  `json:"granted_kv"`
	} `json:"vectors"`
}

func loadSizingVectors(t *testing.T) sizingVectors {
	t.Helper()
	raw, err := os.ReadFile(sizingVectorsFile)
	if err != nil {
		t.Fatalf("the shared sizing vectors are missing: %v", err)
	}
	var v sizingVectors
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	if v.Version != 1 || len(v.Vectors) == 0 {
		t.Fatalf("version %d with %d vectors", v.Version, len(v.Vectors))
	}
	return v
}

func TestSizingFractionsMatchTheSharedTable(t *testing.T) {
	f := loadSizingVectors(t).Fractions
	percent := func(name string, fr sizingFraction, want int64) {
		if fr.Denominator <= 0 || fr.Numerator*100 != want*fr.Denominator {
			t.Errorf("%s = %d/%d, the gateway uses %d%%", name, fr.Numerator, fr.Denominator, want)
		}
	}
	percent("footprint_margin", f.FootprintMargin, models.SizingFootprintMarginPercent)
	percent("activation_reserve", f.ActivationReserve, models.SizingActivationReservePercent)
	percent("buffer_cache", f.BufferCache, models.SizingBufferCachePercent)
	percent("scratch_reserve", f.ScratchReserve, models.SizingScratchReservePercent)
	if f.RuntimeGrowthFactor != models.SizingRuntimeGrowthFactor || f.StreamLayerCopies != models.SizingStreamLayerCopies {
		t.Errorf("runtime growth %d, stream layer copies %d", f.RuntimeGrowthFactor, f.StreamLayerCopies)
	}
}

func TestGrantedKVMatchesEverySharedVector(t *testing.T) {
	for _, v := range loadSizingVectors(t).Vectors {
		in := models.SizingInput{Hard: v.Hard, Weights: v.Weights, Baseline: v.Baseline, Runtime: v.Runtime, KVLayers: v.KVLayers, WorkingFloor: v.WorkingFloor}
		if got := models.GrantedKV(in); got != v.GrantedKV {
			t.Errorf("%s: granted %d, the table says %d (off by %d)", v.Name, got, v.GrantedKV, got-v.GrantedKV)
		}
	}
}

func TestPlanHardIsTheSmallestLimitThatGrantsTheBudget(t *testing.T) {
	seen := 0
	for _, v := range loadSizingVectors(t).Vectors {
		in := models.SizingInput{Weights: v.Weights, Baseline: v.Baseline, Runtime: v.Runtime, KVLayers: v.KVLayers, WorkingFloor: v.WorkingFloor}
		for _, kv := range []int64{1, 256 * mib, gib, 3*gib + 12345, 11*gib + gib/5, 40 * gib} {
			hard := models.PlanHard(in, kv)
			if hard%mib != 0 {
				t.Fatalf("%s: hard limit %d is not whole MiB", v.Name, hard)
			}
			in.Hard = hard
			if got := models.GrantedKV(in); got < kv {
				t.Errorf("%s: %d bytes under the planned limit %d, asked for %d", v.Name, got, hard, kv)
			}
			in.Hard = hard - mib
			if got := models.GrantedKV(in); got >= kv {
				t.Errorf("%s: one MiB below the planned limit still grants %d of %d", v.Name, got, kv)
			}
			seen++
		}
	}
	if seen == 0 {
		t.Fatal("no vectors")
	}
}

// The reference model of the design: 4.5 GiB of weights, a runtime of 0.5 GiB, 5 GiB idle and 36 layers get
// 11.2 GiB of KV under a hard limit of about 19.06 GiB, where the fixed allowances gave 17.43 GiB.
func TestPlanHardReferenceModel(t *testing.T) {
	w, kv := 9*gib/2, 112*gib/10
	in := models.SizingInput{Weights: w, Baseline: 5 * gib, Runtime: gib / 2, KVLayers: 36}
	hard := models.PlanHard(in, kv)
	if lo, hi := 1905*gib/100, 1907*gib/100; hard < lo || hard > hi {
		t.Fatalf("hard limit %d, want about 19.06 GiB", hard)
	}
	if fixed := models.Footprint(w, kv); fixed < 1742*gib/100 || fixed > 1744*gib/100 {
		t.Fatalf("fixed footprint %d, want about 17.43 GiB", fixed)
	}
}

func TestFixedSizingIsTheOldArithmetic(t *testing.T) {
	var s models.Sizing
	w, kv, limit := 3*gib, 2*gib, 8*gib
	if s.Hard(w, kv) != models.Footprint(w, kv) || s.MLXLimit(s.Hard(w, kv)) != models.MLXLimit(models.Footprint(w, kv)) {
		t.Fatal("hard or MLX limit differs from Footprint and MLXLimit")
	}
	if s.MinKV(models.KVCost{PerToken: 1}) != models.MinKVBudget || s.Idle(w) != models.Footprint(w, 0) || s.Headroom(limit) != models.ElasticHeadroomBytes {
		t.Fatal("floor, idle need or headroom differs from the constants")
	}
	if got, shrunk := s.FitKV(6*gib, w, limit, models.KVCost{}); got != limit-models.Footprint(w, 0) || !shrunk {
		t.Fatalf("fit: %d %v", got, shrunk)
	}
	if got := s.UnknownKVReserve(4 * gib); got != models.UnknownKVReserveBytes {
		t.Fatalf("unknown reserve %d", got)
	}
	cost := models.KVCost{PerToken: 147456, PerSeq: 1 << 20}
	if s.DerivedKV(cost, 2, 4096, 64*gib) != models.KVBudgetFor(cost, 2, 4096, 64*gib) {
		t.Fatal("derived KV differs from KVBudgetFor")
	}
}

func TestAutoSizingFloorsAndReserves(t *testing.T) {
	s := models.Sizing{Auto: true, Runtime: gib / 2, KVLayers: 36}
	cost := models.KVCost{PerToken: 147456, PerSeq: 1 << 20}
	if got := s.MinKV(cost); got != 1<<20+models.MinKVContextTokens*147456 {
		t.Fatalf("floor %d", got)
	}
	if got := s.MinKV(models.KVCost{}); got != 0 {
		t.Fatalf("a model of unknown cost has no floor, got %d", got)
	}
	if got := s.UnknownKVReserve(8 * gib); got != gib {
		t.Fatalf("unknown reserve %d, want an eighth", got)
	}
	if got := s.DerivedKV(cost, 2, 4096, 64*gib); got != models.DefaultKVBudget(64*gib) {
		t.Fatalf("derived %d, want a quarter of the limit whatever the context", got)
	}
	if got := s.MLXLimit(20 * gib); got != 0 {
		t.Fatalf("the MLX limit is the engine's to derive, got %d", got)
	}
}
