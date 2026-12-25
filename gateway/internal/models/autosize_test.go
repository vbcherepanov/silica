package models_test

import (
	"bytes"
	"context"
	"errors"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	autoRuntime = gib / 2
	autoLayers  = 36
	// autoConfig is a config.json of 36 layers: 2 x 36 x 8 x 128 x 2 = 147456 bytes of KV per token.
	autoConfig      = `{"num_hidden_layers":36,"num_attention_heads":8,"num_key_value_heads":8,"head_dim":128}`
	autoPerToken    = int64(2 * autoLayers * 8 * 128 * 2)
	autoWeights     = 9 * gib / 2
	autoLimit       = 112 * gib / 10
	autoPhysical    = 16 * gib
	autoLimitKillAt = 97
	autoPressureAt  = 40
)

// lockedBuffer collects the manager's log lines from its goroutines.
type lockedBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *lockedBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *lockedBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

type autoOptions struct {
	limit    int64
	weights  int64
	kind     string
	scratch  int64
	behavior func(engine.Spec) enginetest.Behavior
	cfg      func(*models.Config)
	specs    func(*models.Spec)
	// noFeature makes the probe leave the sizing feature out, like an older engine; noRuntime makes standby
	// engines report no footprint.
	noFeature, noRuntime bool
	// activation adds the activation feature to the probe.
	activation bool
	// probe changes the probe result of the model.
	probe       func(*wire.ProbeResult)
	standby     int
	calibration *models.Calibration
	logs        *lockedBuffer
	// sys is the system the available memory is read from; others are further models, each of the given probe.
	sys    *enginetest.System
	others []otherModel
}

// otherModel is a model besides "m" of an autoHarness.
type otherModel struct {
	id    string
	probe wire.ProbeResult
}

// autoHarness builds a manager under automatic sizing with one model "m": its probe reports the weights and the
// sizing feature, the runtime of its interpreter measures 0.5 GiB and the KV budget is derived.
func autoHarness(t *testing.T, o autoOptions) *harness {
	t.Helper()
	if o.limit == 0 {
		o.limit = autoLimit
	}
	if o.weights == 0 {
		o.weights = autoWeights
	}
	if o.kind == "" {
		o.kind = wire.KindChatModel
	}
	pr := wire.ProbeResult{Kind: o.kind, KindSource: wire.KindSourceDetected, WeightsBytes: o.weights, ScratchBytes: o.scratch, Supported: true}
	if !o.noFeature {
		pr.Features = []string{wire.FeatureSizing}
	}
	if o.activation {
		pr.Features = append(pr.Features, wire.FeatureActivation)
	}
	if o.probe != nil {
		o.probe(&pr)
	}
	byName, ids := map[string]wire.ProbeResult{"m": pr}, []string{"m"}
	for _, x := range o.others {
		byName[x.id], ids = x.probe, append(ids, x.id)
	}
	opts := options{
		ids: ids, limit: o.limit, prober: &fakeProber{byName: byName}, config: autoConfig, sys: o.sys,
		behavior: o.behavior, calibration: o.calibration, standbyFootprint: autoRuntime,
		specs: func(s *models.Spec) {
			s.KVBudget = 0
			if o.specs != nil {
				o.specs(s)
			}
		},
		cfg: func(c *models.Config) {
			c.Sizing, c.PhysicalMemory = models.SizingAuto, autoPhysical
			if o.cfg != nil {
				o.cfg(c)
			}
		},
		supervise: func(so *engine.Options) {
			so.Standby, so.StandbyRule = o.standby, engine.StandbyRule{Physical: autoPhysical}
		},
	}
	if o.noRuntime {
		opts.standbyFootprint = 0
	}
	if o.logs != nil {
		opts.logs = o.logs
	}
	return newHarness(t, opts)
}

// waitSizing waits until the runtime measurement has ended and the model is planned in the given mode.
func (h *harness) waitSizing(id string, want models.SizingMode) models.ModelLimits {
	h.t.Helper()
	deadline := time.Now().Add(waitTimeout)
	for {
		l := limitsOf(h, id)
		if l.Sizing == want && h.fake.StandbyStarts() > 0 {
			return l
		}
		if time.Now().After(deadline) {
			h.t.Fatalf("model %s is planned %s (%s), want %s", id, l.Sizing, l.SizingBasis, want)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func autoPrior(weights int64) models.SizingInput {
	return models.SizingInput{Weights: weights, Baseline: weights*models.FootprintOverheadPercent/100 + autoRuntime, Runtime: autoRuntime, KVLayers: autoLayers}
}

func TestAutoSizingPlansFromTheWeightsAndTheMeasuredRuntime(t *testing.T) {
	h := autoHarness(t, autoOptions{})
	l := h.waitSizing("m", models.SizingAuto)
	kv := models.DefaultKVBudget(autoLimit)
	if l.KVBudget != kv || l.KVShrunkToFit || l.SizingBasis != models.SizingBasisPrior {
		t.Fatalf("kv %d shrunk %v basis %s, want a quarter of the limit (%d) from the prior", l.KVBudget, l.KVShrunkToFit, l.SizingBasis, kv)
	}
	want := models.PlanHard(autoPrior(autoWeights), kv)
	if l.HardLimit != want || l.HardLimit > autoLimit {
		t.Fatalf("hard limit %d, want %d within the limit %d", l.HardLimit, want, autoLimit)
	}
	if l.MinimumKV != models.MinKVContextTokens*autoPerToken || l.MinimumBytes != models.PlanHard(autoPrior(autoWeights), l.MinimumKV) {
		t.Fatalf("floor %d, minimum %d", l.MinimumKV, l.MinimumBytes)
	}
	h.loadIdle("m")
	spec := h.fake.Last("m").Spec
	args := strings.Join(spec.Args(), " ")
	if spec.Sizing != string(models.SizingAuto) || spec.MemoryLimitBytes != 0 || spec.HardLimitBytes != want || spec.KVBudgetBytes != kv {
		t.Fatalf("engine spec: sizing %q memory limit %d hard %d kv %d", spec.Sizing, spec.MemoryLimitBytes, spec.HardLimitBytes, spec.KVBudgetBytes)
	}
	if !strings.Contains(args, "--sizing auto") || strings.Contains(args, "--memory-limit-bytes") || strings.Contains(args, "--working-reserve-bytes") {
		t.Fatalf("engine arguments: %s", args)
	}
	if l := limitsOf(h, "m"); l.ReloadRequired || l.ActiveHardLimit != want {
		t.Fatalf("after the load: %+v", l)
	}
}

func TestAutoSizingRefusesAModelThatCannotHoldItsFloor(t *testing.T) {
	h := autoHarness(t, autoOptions{limit: 56 * gib / 10})
	l := h.waitSizing("m", models.SizingAuto)
	if !l.KVShrunkToFit || l.KVBudget != l.MinimumKV || l.HardLimit <= 56*gib/10 {
		t.Fatalf("kv %d (floor %d) shrunk %v hard %d", l.KVBudget, l.MinimumKV, l.KVShrunkToFit, l.HardLimit)
	}
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "m"); !errors.Is(err, models.ErrModelTooLarge) {
		t.Fatalf("got %v", err)
	}
	if h.fake.Starts("m") != 0 {
		t.Fatal("an engine was started for a model that does not fit")
	}
}

func TestAutoSizingShrinksADerivedBudgetToWhatTheLimitGrants(t *testing.T) {
	limit := 7 * gib
	h := autoHarness(t, autoOptions{limit: limit})
	l := h.waitSizing("m", models.SizingAuto)
	in := autoPrior(autoWeights)
	in.Hard = limit
	granted := models.GrantedKV(in)
	if granted <= l.MinimumKV || granted >= models.DefaultKVBudget(limit) {
		t.Fatalf("the case must shrink without reaching the floor: granted %d", granted)
	}
	if l.KVBudget != granted || !l.KVShrunkToFit || l.HardLimit > limit {
		t.Fatalf("kv %d shrunk %v hard %d, want %d within %d", l.KVBudget, l.KVShrunkToFit, l.HardLimit, granted, limit)
	}
	h.loadIdle("m")
}

func TestFixedSizingReproducesTheFixedAllowances(t *testing.T) {
	for name, mod := range map[string]func(*autoOptions){
		"configured fixed":       func(o *autoOptions) { o.cfg = func(c *models.Config) { c.Sizing = models.SizingFixed } },
		"machine size not known": func(o *autoOptions) { o.cfg = func(c *models.Config) { c.PhysicalMemory = 0 } },
	} {
		t.Run(name, func(t *testing.T) {
			o := autoOptions{}
			mod(&o)
			h := autoHarness(t, o)
			l := limitsOf(h, "m")
			cost := models.KVCost{PerToken: autoPerToken, Basis: models.BasisConfig}
			kv := models.KVBudgetFor(cost, 0, 0, autoLimit)
			if room := autoLimit - models.Footprint(autoWeights, 0); room < kv {
				kv = max(room, models.MinKVBudget)
			}
			if l.Sizing != models.SizingFixed || l.KVBudget != kv || l.HardLimit != models.Footprint(autoWeights, kv) ||
				l.MinimumKV != models.MinKVBudget || l.MinimumBytes != models.MinimumBytes(autoWeights) {
				t.Fatalf("%+v, want kv %d", l, kv)
			}
			h.loadIdle("m")
			spec := h.fake.Last("m").Spec
			// The engine knows the option, so it is told to keep its fixed allowances too.
			if spec.Sizing != string(models.SizingFixed) || spec.MemoryLimitBytes != models.MLXLimit(l.HardLimit) || spec.WorkingReserveBytes != 0 {
				t.Fatalf("engine spec: sizing %q memory limit %d", spec.Sizing, spec.MemoryLimitBytes)
			}
			if h.fake.StandbyStarts() != 0 {
				t.Fatal("fixed sizing measured a runtime")
			}
			if got := h.m.Memory().ReservedBytes; got != models.Footprint(autoWeights, 0)+models.ElasticHeadroomBytes {
				t.Fatalf("reserved %d", got)
			}
		})
	}
}

func TestEngineWithoutTheSizingFeatureGetsNoSizingOptions(t *testing.T) {
	logs := &lockedBuffer{}
	h := autoHarness(t, autoOptions{noFeature: true, logs: logs})
	l := limitsOf(h, "m")
	if l.Sizing != models.SizingFixed || l.SizingBasis != models.SizingBasisFixed {
		t.Fatalf("%+v", l)
	}
	h.loadIdle("m")
	spec := h.fake.Last("m").Spec
	args := spec.Args()
	if spec.Sizing != "" || spec.WorkingReserveBytes != 0 || slices.Contains(args, "--sizing") || slices.Contains(args, "--working-reserve-bytes") {
		t.Fatalf("an engine without the feature was sent a sizing option: %v", args)
	}
	if spec.MemoryLimitBytes != models.MLXLimit(l.HardLimit) || !slices.Contains(args, "--memory-limit-bytes") {
		t.Fatalf("the fixed MLX limit must still be sent: %v", args)
	}
	if h.fake.StandbyStarts() != 0 {
		t.Fatal("the runtime of an engine without the feature was measured")
	}
	if !strings.Contains(logs.String(), `"msg":"sizing_fallback"`) {
		t.Fatalf("no sizing_fallback line in the log: %s", logs)
	}
}

func TestAutoSizingFallsBackWhenTheRuntimeCannotBeMeasured(t *testing.T) {
	logs := &lockedBuffer{}
	h := autoHarness(t, autoOptions{noRuntime: true, logs: logs})
	l := h.waitSizing("m", models.SizingFixed)
	if l.HardLimit != models.Footprint(autoWeights, l.KVBudget) {
		t.Fatalf("%+v", l)
	}
	h.loadIdle("m")
	if spec := h.fake.Last("m").Spec; spec.Sizing != string(models.SizingFixed) || spec.MemoryLimitBytes != models.MLXLimit(l.HardLimit) {
		t.Fatalf("engine spec: sizing %q memory limit %d", spec.Sizing, spec.MemoryLimitBytes)
	}
	if !strings.Contains(logs.String(), `"msg":"sizing_fallback"`) || !strings.Contains(logs.String(), "does not report the footprint of its runtime") {
		t.Fatalf("the fallback and its reason are not logged: %s", logs)
	}
}

func TestGrantedKVOfReadyIsWhatRequestsCanLease(t *testing.T) {
	var granted int64
	h := autoHarness(t, autoOptions{behavior: func(s engine.Spec) enginetest.Behavior {
		granted = s.KVBudgetBytes / 2
		return enginetest.Behavior{GrantKV: granted, ModelInfo: wire.ModelInfo{KVBytesPerToken: autoPerToken}}
	}})
	planned := h.waitSizing("m", models.SizingAuto)
	l := h.acquireNeeding("m", int(planned.KVBudget/autoPerToken))
	defer l.Release()
	after := limitsOf(h, "m")
	if after.ActiveKVBudget != granted || after.KVBudget != planned.KVBudget || after.ReloadRequired {
		t.Fatalf("active %d (granted %d), next %d, reload %v", after.ActiveKVBudget, granted, after.KVBudget, after.ReloadRequired)
	}
	idle := autoPrior(autoWeights).Baseline
	want := min(idle+granted+planned.HardLimit*models.PassReservePercent/100, planned.HardLimit)
	if got := h.m.Memory().ReservedBytes; got != want {
		t.Fatalf("a request for the whole planned budget reserves %d, want %d: the lease is capped by the granted %d", got, want, granted)
	}
	// Once unloaded, the model is planned from its settings again, not from what one engine granted.
	l.Release()
	if err := h.m.Unload("m", true); err != nil {
		t.Fatal(err)
	}
	h.waitState("m", models.StateUnloaded)
	if l := limitsOf(h, "m"); l.KVBudget != planned.KVBudget {
		t.Fatalf("kv after unload %d, want %d", l.KVBudget, planned.KVBudget)
	}
}

func TestSecondLoadIsPlannedFromTheMeasuredBaseline(t *testing.T) {
	measured := &wire.MemoryReport{
		Sizing: "auto", RuntimeBytes: 600 * mib, BaselineBytes: 5 * gib, KVLayers: 40, ActivationBytesPerToken: 4096,
		ReserveBytes: gib, PassReserveBytes: 200 * mib,
	}
	logs := &lockedBuffer{}
	h := autoHarness(t, autoOptions{logs: logs, behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Memory: measured, EngineVersion: "fake", MLXVersion: "0.30"}
	}})
	first := h.waitSizing("m", models.SizingAuto)
	lease := h.acquire("m")
	loaded := limitsOf(h, "m")
	if loaded.ReloadRequired || loaded.ActiveHardLimit != first.HardLimit || loaded.SizingBasis != models.SizingBasisCalibrated {
		t.Fatalf("a measurement must not ask for a reload: %+v", loaded)
	}
	// Loaded and idle, the model reserves what the engine measured: its baseline and its own pass reserve.
	lease.Release()
	if got := h.m.Memory().ReservedBytes; got != measured.BaselineBytes+measured.PassReserveBytes {
		t.Fatalf("reserved %d, want the measured baseline and pass reserve", got)
	}
	if err := h.m.Unload("m", true); err != nil {
		t.Fatal(err)
	}
	h.waitState("m", models.StateUnloaded)
	second := limitsOf(h, "m")
	// The runtime is the largest one seen: the engine reported more at load than the bare interpreter did.
	in := models.SizingInput{Weights: autoWeights, Baseline: measured.BaselineBytes, Runtime: measured.RuntimeBytes, KVLayers: measured.KVLayers}
	if want := models.PlanHard(in, second.KVBudget); second.HardLimit != want || second.HardLimit == first.HardLimit || second.SizingBasis != models.SizingBasisCalibrated {
		t.Fatalf("second plan: hard %d basis %s, want %d (first %d)", second.HardLimit, second.SizingBasis, want, first.HardLimit)
	}
	for _, line := range []string{`"msg":"sizing plan"`, `"msg":"sizing measured"`, `"at":"ready"`, `"at":"unload"`} {
		if !strings.Contains(logs.String(), line) {
			t.Errorf("the log has no %s", line)
		}
	}
	h.m.ResetCalibration()
	if l := limitsOf(h, "m"); l.HardLimit != first.HardLimit || l.SizingBasis != models.SizingBasisPrior {
		t.Fatalf("after a reset: hard %d basis %s, want the prior %d", l.HardLimit, l.SizingBasis, first.HardLimit)
	}
}

func (h *harness) killAt(id string, percent int64) {
	h.t.Helper()
	h.loadIdle(id)
	h.sendFootprint(id, limitsOf(h, id).KernelLimit*percent/100)
	h.fake.Last(id).KernelKill()
	h.waitState(id, models.StateFailed)
}

func TestKernelKillAtTheLimitWidensThePlanAndThenHoldsOff(t *testing.T) {
	h := autoHarness(t, autoOptions{cfg: func(c *models.Config) { c.LoadBackoffBase = time.Hour }})
	before := h.waitSizing("m", models.SizingAuto)
	h.killAt("m", autoLimitKillAt)
	after := limitsOf(h, "m")
	if after.LimitKills != 1 || after.PressureKills != 0 {
		t.Fatalf("kills: %+v", after)
	}
	if after.HardLimit <= before.HardLimit && after.KVBudget >= before.KVBudget {
		t.Fatalf("the plan did not widen: hard %d -> %d, kv %d -> %d", before.HardLimit, after.HardLimit, before.KVBudget, after.KVBudget)
	}
	in := autoPrior(autoWeights)
	in.Hard = before.HardLimit
	in.WorkingFloor = in.Reserve() * models.WorkingFloorWidenPercent / 100
	if want := models.PlanHard(in, after.KVBudget); after.HardLimit != want && !after.KVShrunkToFit {
		t.Fatalf("hard limit %d, want %d with the reserve widened by half", after.HardLimit, want)
	}
	// One kill is below the threshold: the next request loads the model under the wider plan.
	h.killAt("m", autoLimitKillAt)
	if spec := h.fake.Last("m").Spec; spec.WorkingReserveBytes != in.WorkingFloor || spec.HardLimitBytes != after.HardLimit {
		t.Fatalf("second engine: working reserve %d hard %d, want %d and %d", spec.WorkingReserveBytes, spec.HardLimitBytes, in.WorkingFloor, after.HardLimit)
	}
	third := limitsOf(h, "m")
	if third.LimitKills != 2 || third.HardLimit < after.HardLimit && third.KVBudget >= after.KVBudget {
		t.Fatalf("after the second kill: %+v", third)
	}
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	var held *models.LoadBackoffError
	if _, err := h.m.Acquire(ctx, "m"); !errors.As(err, &held) || held.Failures != 2 {
		t.Fatalf("the second kill in a row must hold the model off, got %v", err)
	}
	if h.fake.Starts("m") != 2 {
		t.Fatalf("starts %d", h.fake.Starts("m"))
	}
	// An operator's load is a fresh try.
	if err := h.m.Load("m"); err != nil {
		t.Fatal(err)
	}
	h.waitState("m", models.StateReady)
}

func TestWidenedExplicitBudgetIsRefusedNamingTheKills(t *testing.T) {
	kv := 3 * gib
	h := autoHarness(t, autoOptions{specs: func(s *models.Spec) { s.KVBudget = kv }, cfg: func(c *models.Config) { c.LoadFailThreshold = 9 }})
	before := h.waitSizing("m", models.SizingAuto)
	if before.HardLimit > autoLimit || before.KVBudget != kv {
		t.Fatalf("the case must fit before any kill: %+v", before)
	}
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	for kills := 1; ; kills++ {
		if kills > 8 {
			t.Fatal("the plan never outgrew the limit")
		}
		h.killAt("m", autoLimitKillAt)
		l := limitsOf(h, "m")
		// An explicit budget is never lowered: the hard limit grows instead.
		if l.KVBudget != kv || l.LimitKills != kills {
			t.Fatalf("after %d kills: %+v", kills, l)
		}
		if l.HardLimit <= autoLimit {
			continue
		}
		_, err := h.m.Acquire(ctx, "m")
		if !errors.Is(err, models.ErrModelTooLarge) || !strings.Contains(err.Error(), "kernel kills at its limit") {
			t.Fatalf("got %v", err)
		}
		return
	}
}

func TestKernelKillUnderPressureLeavesThePlan(t *testing.T) {
	h := autoHarness(t, autoOptions{})
	before := h.waitSizing("m", models.SizingAuto)
	h.killAt("m", autoPressureAt)
	after := limitsOf(h, "m")
	if after.PressureKills != 1 || after.LimitKills != 0 {
		t.Fatalf("kills: %+v", after)
	}
	if after.HardLimit != before.HardLimit || after.KVBudget != before.KVBudget {
		t.Fatalf("a kill under pressure changed the plan: hard %d -> %d, kv %d -> %d", before.HardLimit, after.HardLimit, before.KVBudget, after.KVBudget)
	}
	h.loadIdle("m")
	if spec := h.fake.Last("m").Spec; spec.WorkingReserveBytes != 0 {
		t.Fatalf("working reserve %d", spec.WorkingReserveBytes)
	}
}

func TestKernelKillWhileLoadingRaisesTheExpectedBaseline(t *testing.T) {
	h := autoHarness(t, autoOptions{
		behavior: func(engine.Spec) enginetest.Behavior {
			return enginetest.Behavior{NoSocket: true, ExitKernelKill: true}
		},
		cfg: func(c *models.Config) { c.LoadFailThreshold = 9 },
	})
	before := h.waitSizing("m", models.SizingAuto)
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "m"); !errors.Is(err, engine.ErrKernelKilled) {
		t.Fatalf("got %v", err)
	}
	after := limitsOf(h, "m")
	in := autoPrior(autoWeights)
	in.Baseline = in.Baseline * models.BaselineWidenPercent / 100
	if want := models.PlanHard(in, after.KVBudget); after.LimitKills != 1 || after.HardLimit != want || after.HardLimit <= before.HardLimit {
		t.Fatalf("hard %d -> %d, want %d; kills %d", before.HardLimit, after.HardLimit, want, after.LimitKills)
	}
}

func TestStandbyEnginesReserveTheirMeasuredFootprint(t *testing.T) {
	h := autoHarness(t, autoOptions{standby: 1})
	h.waitSizing("m", models.SizingAuto)
	if got := h.m.Memory().ReservedBytes; got != 0 {
		t.Fatalf("the only tier is the largest one and is not prewarmed: reserved %d", got)
	}
	// Standbys started from now on hold more than the runtime that was measured first.
	frame := autoRuntime + 300*mib
	h.fake.SetStandbyFootprint(frame)
	h.loadIdle("m")
	l := limitsOf(h, "m")
	model := autoPrior(autoWeights).Baseline + l.HardLimit*models.PassReservePercent/100
	h.waitReserved(model + frame)
	tiers := h.m.StandbyTiers()
	rule := engine.StandbyRule{Physical: autoPhysical}
	if len(tiers) != 1 || tiers[0].CeilingBytes < l.HardLimit || tiers[0].CeilingBytes > rule.Bound(l.HardLimit) || !slices.Equal(tiers[0].Models, []string{"m"}) {
		t.Fatalf("tiers %+v for a hard limit of %d", tiers, l.HardLimit)
	}
	if loose := tiers[0].CeilingBytes - l.HardLimit; loose > autoPhysical/engine.StandbyCapDivisor {
		t.Fatalf("the kernel limit of the model is %d bytes loose", loose)
	}
}

func TestNonChatModelIsSizedFromItsMeasuredWorkingPeak(t *testing.T) {
	scratch := 300 * mib
	h := autoHarness(t, autoOptions{kind: wire.KindEmbeddingModel, weights: gib, scratch: scratch, behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{
			ModelInfo: wire.ModelInfo{Kind: wire.KindEmbeddingModel},
			Memory:    &wire.MemoryReport{Sizing: "auto", RuntimeBytes: autoRuntime, BaselineBytes: 3 * gib / 2},
		}
	}})
	first := h.waitSizing("m", models.SizingAuto)
	in := models.SizingInput{Weights: gib, Baseline: gib*models.FootprintOverheadPercent/100 + autoRuntime, Runtime: autoRuntime}
	if first.KVBudget != scratch || first.HardLimit != models.PlanHard(in, scratch) {
		t.Fatalf("first plan: scratch %d hard %d", first.KVBudget, first.HardLimit)
	}
	h.loadIdle("m")
	peak := 800 * mib
	h.fake.Last("m").SendStats(wire.Stats{FootprintBytes: 2 * gib, WorkingPeakBytes: peak})
	for deadline := time.Now().Add(waitTimeout); limitsOf(h, "m").FootprintActual != 2*gib; time.Sleep(2 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the stats were not applied")
		}
	}
	if err := h.m.Unload("m", true); err != nil {
		t.Fatal(err)
	}
	h.waitState("m", models.StateUnloaded)
	second := limitsOf(h, "m")
	in.Baseline = 3 * gib / 2
	if want := peak * models.ScratchGrowthPercent / 100; second.KVBudget != want || second.HardLimit != models.PlanHard(in, want) {
		t.Fatalf("second plan: scratch %d hard %d, want scratch %d", second.KVBudget, second.HardLimit, want)
	}
}

// reloadWith loads "m" idle, lets the engine report the working memory per prompt token in its stats and unloads it.
func (h *harness) reloadWith(activation int64) *enginetest.Engine {
	h.t.Helper()
	h.loadIdle("m")
	eng := h.fake.Last("m")
	footprint := gib + activation
	eng.SendStats(wire.Stats{FootprintBytes: footprint, ActivationBytesPerToken: activation})
	for deadline := time.Now().Add(waitTimeout); limitsOf(h, "m").FootprintActual != footprint; time.Sleep(2 * time.Millisecond) {
		if time.Now().After(deadline) {
			h.t.Fatal("the stats were not applied")
		}
	}
	if err := h.m.Unload("m", true); err != nil {
		h.t.Fatal(err)
	}
	h.waitState("m", models.StateUnloaded)
	return eng
}

func TestMeasuredActivationIsGivenBackOnlyToAnEngineWithTheFeature(t *testing.T) {
	behavior := func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{EngineVersion: "fake", MLXVersion: "0.30", Memory: &wire.MemoryReport{Sizing: "auto", RuntimeBytes: autoRuntime, BaselineBytes: 5 * gib}}
	}
	for _, tc := range []struct {
		name       string
		activation bool
		want       int64
	}{{"with the feature", true, 300000}, {"without the feature", false, 0}} {
		t.Run(tc.name, func(t *testing.T) {
			h := autoHarness(t, autoOptions{activation: tc.activation, behavior: behavior})
			h.waitSizing("m", models.SizingAuto)
			if first := h.reloadWith(300000); first.Spec.ActivationBytesPerToken != 0 {
				t.Fatalf("the first load was given %d", first.Spec.ActivationBytesPerToken)
			}
			second := h.reloadWith(300000)
			if got := second.Spec.ActivationBytesPerToken; got != tc.want {
				t.Fatalf("the second load was given %d, want %d", got, tc.want)
			}
			_, passed := second.LoadKeys()["activation_bytes_per_token"]
			if slices.Contains(second.Spec.Args(), "--activation-bytes-per-token") != (tc.want > 0) || passed && tc.want == 0 {
				t.Fatalf("option on the command line or in the load frame against the feature: %v %v", second.Spec.Args(), passed)
			}
		})
	}
}

func TestEveryFewLoadsMeasureActivationAnew(t *testing.T) {
	h := autoHarness(t, autoOptions{activation: true, behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{EngineVersion: "fake", MLXVersion: "0.30", Memory: &wire.MemoryReport{Sizing: "auto", RuntimeBytes: autoRuntime, BaselineBytes: 5 * gib}}
	}})
	h.waitSizing("m", models.SizingAuto)
	// One high reading, then engines that only hand the value back: it stays until a load measures anew.
	var sent []int64
	sent = append(sent, h.reloadWith(900000).Spec.ActivationBytesPerToken)
	for load := 2; load <= 2*models.ActivationRemeasureLoads*models.ActivationWindow; load++ {
		sent = append(sent, h.reloadWith(0).Spec.ActivationBytesPerToken)
	}
	if sent[0] != 0 || sent[1] != 900000 {
		t.Fatalf("sent %v: the first load has nothing, the second the reading", sent)
	}
	for i, v := range sent {
		if load := i + 1; load%models.ActivationRemeasureLoads == 0 && v != 0 {
			t.Fatalf("load %d was given %d, want none: it measures anew (%v)", load, v, sent)
		}
	}
}

func TestGGUFBaselineLeavesOutThePreallocatedContext(t *testing.T) {
	kv := 2 * gib
	baseline := 8 * gib
	h := autoHarness(t, autoOptions{activation: true, behavior: func(s engine.Spec) enginetest.Behavior {
		// llama.cpp: no MLX version, the context is allocated at load and is part of the baseline.
		return enginetest.Behavior{EngineVersion: "fake", GrantKV: kv, Memory: &wire.MemoryReport{
			Sizing: "auto", RuntimeBytes: autoRuntime, BaselineBytes: baseline, KVRequestedBytes: s.KVBudgetBytes, KVPlannedBytes: kv, ReserveBytes: gib,
		}}
	}})
	h.waitSizing("m", models.SizingAuto)
	h.loadIdle("m")
	peak := 400 * mib
	h.fake.Last("m").SendStats(wire.Stats{FootprintBytes: baseline + peak, FootprintPeakBytes: baseline + peak, WorkingPeakBytes: peak, KVPeakBytes: kv})
	for deadline := time.Now().Add(waitTimeout); limitsOf(h, "m").FootprintActual != baseline+peak; time.Sleep(2 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the stats were not applied")
		}
	}
	if err := h.m.Unload("m", true); err != nil {
		t.Fatal(err)
	}
	h.waitState("m", models.StateUnloaded)
	second := limitsOf(h, "m")
	in := models.SizingInput{Weights: autoWeights, Baseline: baseline - kv, Runtime: autoRuntime, KVLayers: autoLayers, WorkingFloor: peak}
	if want := models.PlanHard(in, second.KVBudget); second.HardLimit != want || second.SizingBasis != models.SizingBasisCalibrated {
		t.Fatalf("second plan: hard %d basis %s, want %d: the context must be counted once", second.HardLimit, second.SizingBasis, want)
	}
	counted := in
	counted.Baseline = baseline
	if twice := models.PlanHard(counted, second.KVBudget); second.HardLimit >= twice {
		t.Fatalf("hard %d is not below the plan that counts the context twice (%d)", second.HardLimit, twice)
	}
}

func TestUnloadLogsThePrefixWritesSkippedOnAFullDisk(t *testing.T) {
	logs := &lockedBuffer{}
	h := autoHarness(t, autoOptions{logs: logs})
	h.waitSizing("m", models.SizingAuto)
	h.loadIdle("m")
	h.fake.Last("m").SendStats(wire.Stats{FootprintBytes: gib, PrefixDiskFullTotal: 3})
	for deadline := time.Now().Add(waitTimeout); limitsOf(h, "m").FootprintActual != gib; time.Sleep(2 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatal("the stats were not applied")
		}
	}
	if err := h.m.Unload("m", true); err != nil {
		t.Fatal(err)
	}
	h.waitState("m", models.StateUnloaded)
	var unloaded string
	for line := range strings.SplitSeq(logs.String(), "\n") {
		if strings.Contains(line, `"msg":"model unloaded"`) {
			unloaded = line
		}
	}
	if !strings.Contains(unloaded, `"prefix_disk_full_total":3`) {
		t.Fatalf("the unload line does not carry the counter: %q", unloaded)
	}
}
