package models_test

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

type offloadVectors struct {
	Fractions struct {
		KVShare       sizingFraction `json:"kv_share"`
		BaselinePrior sizingFraction `json:"baseline_prior"`
	} `json:"offload_fractions"`
	Vectors []struct {
		Name            string `json:"name"`
		Hard            int64  `json:"hard"`
		Resident        int64  `json:"resident"`
		Baseline        int64  `json:"baseline"`
		Runtime         int64  `json:"runtime"`
		KVLayers        int    `json:"kv_layers"`
		WorkingFloor    int64  `json:"working_floor"`
		KV              int64  `json:"kv"`
		ExpertBytes     int64  `json:"expert_bytes"`
		Layers          int    `json:"layers"`
		Experts         int    `json:"experts"`
		ExpertsPerToken int    `json:"experts_per_token"`
		ExpertsBytes    int64  `json:"experts_bytes"`
		RowsPerStep     int    `json:"rows_per_step"`
		KVRoom          int64  `json:"kv_room"`
		KVDerived       int64  `json:"kv_derived"`
		KVMinimum       int64  `json:"kv_minimum"`
		OffloadKV       int64  `json:"offload_kv"`
		CacheFloor      int64  `json:"cache_floor"`
		CacheBytes      int64  `json:"cache_bytes"`
		SlotsPerLayer   int    `json:"slots_per_layer"`
		Rows            int    `json:"rows"`
	} `json:"offload_vectors"`
}

func loadOffloadVectors(t *testing.T) offloadVectors {
	t.Helper()
	raw, err := os.ReadFile(sizingVectorsFile)
	if err != nil {
		t.Fatalf("the shared sizing vectors are missing: %v", err)
	}
	var v offloadVectors
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatal(err)
	}
	if len(v.Vectors) == 0 {
		t.Fatal("no offload vectors")
	}
	return v
}

func TestExpertCacheMatchesTheSharedVectors(t *testing.T) {
	v := loadOffloadVectors(t)
	if f := v.Fractions; f.KVShare != (sizingFraction{Numerator: 1, Denominator: models.OffloadKVShareDivisor}) ||
		f.BaselinePrior != (sizingFraction{Numerator: models.FootprintOverheadPercent, Denominator: 100}) {
		t.Fatalf("fractions %+v", f)
	}
	for _, row := range v.Vectors {
		t.Run(row.Name, func(t *testing.T) {
			sh := models.ExpertShape{ExpertsBytes: row.ExpertsBytes, ExpertBytes: row.ExpertBytes, Layers: row.Layers, Experts: row.Experts, ExpertsPerToken: row.ExpertsPerToken}
			in := models.SizingInput{Hard: row.Hard, Weights: row.Resident, Baseline: row.Baseline, Runtime: row.Runtime, KVLayers: row.KVLayers, WorkingFloor: row.WorkingFloor}
			cache := models.ExpertCacheBytes(in, row.KV, row.ExpertsBytes)
			if cache != row.CacheBytes || models.ExpertCacheFloor(sh, row.RowsPerStep) != row.CacheFloor || models.ExpertSlots(cache, sh) != row.SlotsPerLayer {
				t.Fatalf("cache %d floor %d slots %d, want %d %d %d", cache, models.ExpertCacheFloor(sh, row.RowsPerStep), models.ExpertSlots(cache, sh),
					row.CacheBytes, row.CacheFloor, row.SlotsPerLayer)
			}
			if got := models.OffloadKV(row.KVRoom, row.KVDerived, row.KVMinimum); got != row.OffloadKV {
				t.Fatalf("offload kv %d, want %d", got, row.OffloadKV)
			}
			if got := models.ExpertRows(cache, sh, row.RowsPerStep); got != row.Rows {
				t.Fatalf("rows %d, want %d", got, row.Rows)
			}
			if cache == 0 {
				return
			}
			// An engine that holds the cache still grants the budget.
			in.Weights, in.Baseline = in.Weights+cache, in.Baseline+cache
			if got := models.GrantedKV(in); got < row.KV {
				t.Fatalf("with the cache the engine grants %d, less than %d", got, row.KV)
			}
		})
	}
}

const (
	moeExpertBytes = mib
	moeLayers      = 32
	moeExperts     = 256
	moeTopK        = 8
	moeExperts8GiB = int64(moeLayers) * moeExperts * moeExpertBytes
	moeResident    = gib
	moeWeights     = moeResident + moeExperts8GiB
	moeLimit       = 6 * gib
)

var moeShape = models.ExpertShape{ExpertsBytes: moeExperts8GiB, ExpertBytes: moeExpertBytes, Layers: moeLayers, Experts: moeExperts, ExpertsPerToken: moeTopK}

// moeProbe makes the probed model a mixture of experts of 8 GiB next to 1 GiB of other weights.
func moeProbe(feature bool) func(*wire.ProbeResult) {
	return func(pr *wire.ProbeResult) {
		pr.Offload = &wire.ExpertLayout{ExpertsBytes: moeExperts8GiB, ExpertBytes: moeExpertBytes, Layers: moeLayers, Experts: moeExperts, ExpertsPerToken: moeTopK}
		if feature {
			pr.Features = append(pr.Features, wire.FeatureOffload)
		}
	}
}

func moeHarness(t *testing.T, o autoOptions) *harness {
	t.Helper()
	o.weights = moeWeights
	if o.limit == 0 {
		o.limit = moeLimit
	}
	if o.probe == nil {
		o.probe = moeProbe(true)
	}
	return autoHarness(t, o)
}

// moeResidentInput is the prior of the model with its experts on disk and a cache of this size.
func moeResidentInput(cache int64) models.SizingInput {
	return models.SizingInput{
		Weights: moeResident + cache, Baseline: moeResident*models.FootprintOverheadPercent/100 + autoRuntime + cache,
		Runtime: autoRuntime, KVLayers: autoLayers,
	}
}

func offloadOf(t *testing.T, l models.ModelLimits) models.OffloadLimits {
	t.Helper()
	if l.Offload == nil {
		t.Fatalf("no offload view: %+v", l)
	}
	return *l.Offload
}

func TestOffloadStaysOffForAModelThatFits(t *testing.T) {
	h := moeHarness(t, autoOptions{limit: 24 * gib})
	l := h.waitSizing("m", models.SizingAuto)
	o := offloadOf(t, l)
	if o.On || !o.Auto || o.Setting != wire.OffloadAuto || o.CacheBytes != 0 || o.ExpertsBytes != moeExperts8GiB {
		t.Fatalf("offload %+v", o)
	}
	if want := models.PlanHard(autoPrior(moeWeights), l.KVBudget); l.HardLimit != want {
		t.Fatalf("hard limit %d, want the plan with all weights in memory %d", l.HardLimit, want)
	}
	h.loadIdle("m")
	spec := h.fake.Last("m").Spec
	if spec.Offload != wire.OffloadOff || spec.OffloadCacheBytes != 0 || !strings.Contains(strings.Join(spec.Args(), " "), "--offload off") {
		t.Fatalf("engine spec: offload %q cache %d args %v", spec.Offload, spec.OffloadCacheBytes, spec.Args())
	}
}

func TestOffloadTurnsOnForAModelThatDoesNotFitAtItsSmallestKV(t *testing.T) {
	h := moeHarness(t, autoOptions{specs: func(s *models.Spec) { s.MaxNumSeqs = 16 }})
	l := h.waitSizing("m", models.SizingAuto)
	o := offloadOf(t, l)
	in := moeResidentInput(0)
	in.Hard = moeLimit
	kv := models.OffloadKV(models.GrantedKV(in), models.DefaultKVBudget(moeLimit), l.MinimumKV)
	cache := models.ExpertCacheBytes(in, kv, moeExperts8GiB)
	floor := models.ExpertCacheFloor(moeShape, 1)
	if !o.On || !o.Auto || o.CacheBytes != cache || o.MinimumCacheBytes != floor || o.ResidentBytes != moeResident || cache < floor || cache >= moeExperts8GiB {
		t.Fatalf("offload %+v, want a cache of %d above the floor %d", o, cache, floor)
	}
	if l.KVBudget != kv || kv < l.MinimumKV || !l.KVShrunkToFit {
		t.Fatalf("kv %d shrunk %v, want %d", l.KVBudget, l.KVShrunkToFit, kv)
	}
	want := models.PlanHard(moeResidentInput(cache), kv)
	if l.HardLimit != want || l.HardLimit > moeLimit {
		t.Fatalf("hard limit %d, want %d within %d", l.HardLimit, want, moeLimit)
	}
	if least := models.PlanHard(moeResidentInput(floor), l.MinimumKV); l.MinimumBytes != least || o.MinimumBytes != least {
		t.Fatalf("minimum %d / %d, want %d", l.MinimumBytes, o.MinimumBytes, least)
	}
	// The cache holds fewer sequences in one step than the 16 configured: the model runs with what it holds.
	if seqs := models.ExpertRows(cache, moeShape, 16); l.MaxNumSeqs != seqs || o.MaxNumSeqs != seqs || seqs < 1 || seqs >= 16 {
		t.Fatalf("sequences %d / %d, want %d", l.MaxNumSeqs, o.MaxNumSeqs, seqs)
	}
	if o.SlotsPerLayer != models.ExpertSlots(cache, moeShape) || o.ExpertsPerLayer != moeExperts || o.PagedLayers != moeLayers || o.FullLayers != 0 {
		t.Fatalf("layers of the plan: %+v", o)
	}
	lease := h.acquire("m")
	defer lease.Release()
	spec := h.fake.Last("m").Spec
	args := strings.Join(spec.Args(), " ")
	if spec.Offload != wire.OffloadOn || spec.OffloadCacheBytes != cache || spec.HardLimitBytes != want || spec.KVBudgetBytes != kv || spec.MaxNumSeqs != l.MaxNumSeqs {
		t.Fatalf("engine spec: offload %q cache %d hard %d kv %d", spec.Offload, spec.OffloadCacheBytes, spec.HardLimitBytes, spec.KVBudgetBytes)
	}
	if !strings.Contains(args, "--offload on") || !strings.Contains(args, "--offload-cache-bytes") {
		t.Fatalf("engine arguments: %s", args)
	}
	// The reservation counts the resident weights, the cache and the KV, not all the weights.
	if got := h.m.Memory().ReservedBytes; got > moeLimit || got < moeResident+cache {
		t.Fatalf("reserved %d under a limit of %d with a cache of %d", got, moeLimit, cache)
	}
}

func TestOffloadRefusesALimitBelowItsFloor(t *testing.T) {
	h := moeHarness(t, autoOptions{limit: 2 * gib})
	l := h.waitSizing("m", models.SizingAuto)
	o := offloadOf(t, l)
	if !o.On || o.CacheBytes != o.MinimumCacheBytes || l.HardLimit <= 2*gib || o.MinimumBytes <= 2*gib {
		t.Fatalf("offload %+v hard %d", o, l.HardLimit)
	}
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	_, err := h.m.Acquire(ctx, "m")
	if !errors.Is(err, models.ErrModelTooLarge) || !strings.Contains(err.Error(), "experts on disk") {
		t.Fatalf("got %v", err)
	}
	if h.fake.Starts("m") != 0 {
		t.Fatal("the engine was started")
	}
}

func TestExplicitOffloadOnPagesAModelThatFits(t *testing.T) {
	h := moeHarness(t, autoOptions{limit: 24 * gib, specs: func(s *models.Spec) { s.Offload, s.MaxNumSeqs = wire.OffloadOn, 8 }})
	l := h.waitSizing("m", models.SizingAuto)
	o := offloadOf(t, l)
	if !o.On || o.Auto || o.Setting != wire.OffloadOn || o.CacheBytes != moeExperts8GiB || o.FullLayers != moeLayers || o.PagedLayers != 0 {
		t.Fatalf("offload %+v", o)
	}
	if l.MaxNumSeqs != 8 || o.MaxNumSeqs != 8 {
		t.Fatalf("sequences %d: a cache that holds every expert takes the configured number", l.MaxNumSeqs)
	}
	if l.KVBudget != models.DefaultKVBudget(24*gib) || l.KVShrunkToFit {
		t.Fatalf("kv %d shrunk %v: a model with room keeps its derived budget", l.KVBudget, l.KVShrunkToFit)
	}
}

func TestExplicitOffloadCacheIsKeptAboveTheFloor(t *testing.T) {
	want := 2 * gib
	h := moeHarness(t, autoOptions{cfg: func(c *models.Config) { c.Defaults.OffloadCache = want }})
	if o := offloadOf(t, h.waitSizing("m", models.SizingAuto)); !o.On || o.CacheBytes != want {
		t.Fatalf("offload %+v, want a cache of %d", o, want)
	}
	h = moeHarness(t, autoOptions{specs: func(s *models.Spec) { s.OffloadCache = mib }})
	if o := offloadOf(t, h.waitSizing("m", models.SizingAuto)); o.CacheBytes != o.MinimumCacheBytes {
		t.Fatalf("offload %+v, want the floor", o)
	}
}

func TestExplicitOffloadOffRefusesAModelThatDoesNotFit(t *testing.T) {
	h := moeHarness(t, autoOptions{cfg: func(c *models.Config) { c.Defaults.Offload = wire.OffloadOff }})
	l := h.waitSizing("m", models.SizingAuto)
	if o := offloadOf(t, l); o.On || o.Auto || l.HardLimit <= moeLimit {
		t.Fatalf("offload %+v hard %d", o, l.HardLimit)
	}
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "m"); !errors.Is(err, models.ErrModelTooLarge) || strings.Contains(err.Error(), "experts on disk") {
		t.Fatalf("got %v", err)
	}
}

func TestEngineWithoutTheOffloadFeatureIsLeftAlone(t *testing.T) {
	h := moeHarness(t, autoOptions{limit: 24 * gib, probe: moeProbe(false), specs: func(s *models.Spec) { s.Offload = wire.OffloadOn }})
	l := h.waitSizing("m", models.SizingAuto)
	if l.Offload != nil {
		t.Fatalf("offload view %+v for an engine that cannot page", *l.Offload)
	}
	if want := models.PlanHard(autoPrior(moeWeights), l.KVBudget); l.HardLimit != want {
		t.Fatalf("hard limit %d, want %d", l.HardLimit, want)
	}
	h.loadIdle("m")
	spec := h.fake.Last("m").Spec
	if args := strings.Join(spec.Args(), " "); spec.Offload != "" || strings.Contains(args, "offload") {
		t.Fatalf("an engine without the feature was given %s", args)
	}
	frame, err := spec.LoadFrame()
	if err != nil || strings.Contains(string(frame), "offload") {
		t.Fatalf("load frame %s (%v)", frame, err)
	}
}

func TestOffloadNeedsAutomaticSizing(t *testing.T) {
	h := moeHarness(t, autoOptions{noRuntime: true, specs: func(s *models.Spec) { s.Offload = wire.OffloadOn }})
	l := h.waitSizing("m", models.SizingFixed)
	if o := offloadOf(t, l); o.On || o.Reason == "" {
		t.Fatalf("offload %+v, want it off with a reason", o)
	}
}

func TestMemoryCapBelowTheWholeModelIsAllowedWithOffload(t *testing.T) {
	h := moeHarness(t, autoOptions{limit: 24 * gib})
	h.waitSizing("m", models.SizingAuto)
	whole := models.PlanHard(autoPrior(moeWeights), 0)
	b, err := h.m.CapBounds("m", 6*gib)
	if err != nil {
		t.Fatal(err)
	}
	if b.MinimumBytes >= whole || b.MinimumBytes > 6*gib || b.KVRoom < b.MinKV {
		t.Fatalf("bounds %+v, want a minimum below the whole model (%d)", b, whole)
	}
	capBytes := 6 * gib
	l, err := h.m.SetModelOverride("m", models.ModelOverride{MemoryCap: &capBytes})
	if err != nil {
		t.Fatal(err)
	}
	if o := offloadOf(t, l); !o.On || !o.Auto || l.HardLimit > capBytes {
		t.Fatalf("under a cap of %d: offload %+v hard %d", capBytes, o, l.HardLimit)
	}
}

func TestOffloadMeasurementsAreCalibratedAndShown(t *testing.T) {
	paged, full := moeLayers-2, 2
	h := moeHarness(t, autoOptions{behavior: func(spec engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{EngineVersion: "fake", MLXVersion: "0.30", Memory: &wire.MemoryReport{
			Sizing: "auto", RuntimeBytes: autoRuntime, BaselineBytes: moeResident + gib/2 + spec.OffloadCacheBytes, KVLayers: autoLayers,
			Offload: &wire.OffloadReport{
				Mode: wire.OffloadOn, Auto: false, CacheBytes: spec.OffloadCacheBytes, SlotsPerLayer: 100, ResidentBytes: moeResident,
				ReadBytesPerS: 2e9, SelfCheck: true, FullLayers: &full, PagedLayers: &paged,
			},
		}}
	}})
	first := h.waitSizing("m", models.SizingAuto)
	h.loadIdle("m")
	loaded := limitsOf(h, "m")
	o := offloadOf(t, loaded)
	perToken := float64(paged) * moeTopK * float64(moeExpertBytes)
	if !o.Active || o.ActiveCacheBytes != offloadOf(t, first).CacheBytes || o.SlotsPerLayer != 100 || o.FullLayers != full || o.PagedLayers != paged {
		t.Fatalf("running engine: %+v", o)
	}
	if o.HitRate != nil || o.Speed.Basis != models.OffloadSpeedCold || o.Speed.ColdTokensPerS != 2e9/perToken || o.Speed.TokensPerS != 0 {
		t.Fatalf("before any request: %+v", o)
	}
	if loaded.ReloadRequired {
		t.Fatalf("a measurement must not ask for a reload: %+v", loaded)
	}
	// 100 token rows in 5 s: 1 s reading 1 GiB, 1.5 s syncing, 90 percent of the lookups answered from the cache.
	stats := wire.OffloadStats{Hits: 900, Misses: 100, BytesRead: gib, ReadS: 1, SyncS: 1.5, Tokens: 100, StepS: 5, CacheBytes: o.ActiveCacheBytes, SlotsPerLayer: 100}
	h.fake.Last("m").SendStats(wire.Stats{FootprintBytes: 3 * gib, Offload: &stats})
	deadline := time.Now().Add(waitTimeout)
	for offloadOf(t, limitsOf(h, "m")).HitRate == nil {
		if time.Now().After(deadline) {
			t.Fatal("the offload stats were not applied")
		}
		time.Sleep(2 * time.Millisecond)
	}
	o = offloadOf(t, limitsOf(h, "m"))
	rate := float64(gib)
	seconds := 2.5/100 + 1.5/100 + (1-0.9)*perToken/rate
	if *o.HitRate != 0.9 || *o.BytesReadPerToken != float64(gib)/100 || o.ReadBytesPerS != rate || o.Speed.Basis != models.OffloadSpeedLive {
		t.Fatalf("live: %+v", o)
	}
	if diff := o.Speed.TokensPerS - 1/seconds; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("estimate %f tok/s, want %f", o.Speed.TokensPerS, 1/seconds)
	}
	if err := h.m.Unload("m", true); err != nil {
		t.Fatal(err)
	}
	h.waitState("m", models.StateUnloaded)
	next := limitsOf(h, "m")
	o = offloadOf(t, next)
	if o.Active || o.HitRate != nil || o.Speed.Basis != models.OffloadSpeedCalibrated || o.ReadBytesPerS != rate || o.Speed.TokensPerS <= 0 {
		t.Fatalf("after the unload: %+v", o)
	}
	// The variant keeps the idle footprint without the cache, so the next plan does not count the cache twice.
	in := models.SizingInput{Weights: moeResident + o.CacheBytes, Baseline: moeResident + gib/2 + o.CacheBytes, Runtime: autoRuntime, KVLayers: autoLayers}
	if want := models.PlanHard(in, next.KVBudget); next.HardLimit != want || next.SizingBasis != models.SizingBasisCalibrated || next.HardLimit > moeLimit {
		t.Fatalf("second plan: hard %d basis %s, want %d", next.HardLimit, next.SizingBasis, want)
	}
}

func TestCalibrationKeepsABoundedWindowOfOffloadHitRates(t *testing.T) {
	c := models.OpenCalibration("", autoPhysical, nil)
	key := models.VariantKey{Model: "k", ID: "m", EngineVersion: "1", MLXVersion: "0.30", Options: models.OptionsHash("chat", "", "", nil, nil, 0, "", true)}
	if v := c.ObserveOffloadRead(key, 3e9); v.OffloadReadBytesPerS != 3e9 {
		t.Fatalf("read rate %v", v.OffloadReadBytesPerS)
	}
	if v := c.ObserveOffload(key, models.OffloadMeasure{ReadRate: 1e9, Hit: 0.5}); len(v.OffloadHitSamples) != 0 || v.OffloadReadBytesPerS != 3e9 {
		t.Fatalf("an engine that served nothing was recorded: %+v", v)
	}
	var v models.Variant
	for _, hit := range []float64{0.5, 0.6, 0.7, 0.8, 0.9} {
		v = c.ObserveOffload(key, models.OffloadMeasure{ReadRate: 2e9, RAMS: 0.02, SyncS: 0.001, Hit: hit, Served: true})
	}
	if !slices.Equal(v.OffloadHitSamples, []float64{0.7, 0.8, 0.9}) || len(v.OffloadHitSamples) != models.OffloadHitWindow {
		t.Fatalf("samples %v", v.OffloadHitSamples)
	}
	if got := v.OffloadHitRate(); got < 0.8-1e-9 || got > 0.8+1e-9 {
		t.Fatalf("mean hit rate %v", got)
	}
	if v.OffloadReadBytesPerS != 2e9 || v.OffloadRAMSPerToken != 0.02 || v.OffloadSyncSPerLayer != 0.001 {
		t.Fatalf("latest readings: %+v", v)
	}
	if on, off := key.Options, models.OptionsHash("chat", "", "", nil, nil, 0, "", false); on == off {
		t.Fatal("a variant with its experts on disk shares the key of the one without")
	}
}

func TestOffloadSpeedNeedsAReadRate(t *testing.T) {
	if s := (models.OffloadMeasure{Served: true, Hit: 1}).Speed(moeShape, moeLayers, models.OffloadSpeedLive); s.Basis != models.OffloadSpeedNone || s.TokensPerS != 0 {
		t.Fatalf("speed %+v without a read rate", s)
	}
	ms := models.MeasureOffload(wire.OffloadStats{Hits: 10, Misses: 0, Tokens: 10, StepS: 1, SyncS: 0.5}, moeLayers, 1e9)
	s := ms.Speed(moeShape, moeLayers, models.OffloadSpeedLive)
	// Every lookup answered from the cache: 0.05 s of compute and 0.05 s of syncs per token.
	if diff := s.TokensPerS - 10; diff > 1e-9 || diff < -1e-9 {
		t.Fatalf("speed %+v, want 10 tok/s", s)
	}
}
