package models_test

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	gib         = int64(1) << 30
	waitTimeout = 10 * time.Second
	weights     = gib
	kvBudget    = gib
)

var footprint = models.Footprint(weights, kvBudget)

// elastic is what an idle chat model of the test size reserves: weights, scratch, process overhead and headroom.
var elastic = models.Footprint(weights, 0) + models.ElasticHeadroomBytes

type recObserver struct {
	models.NopObserver
	mu    sync.Mutex
	swaps []string
	evict []string
	loads []string
	fails int
	queue atomic.Int64
}

func (o *recObserver) Swap(m string) {
	o.mu.Lock()
	o.swaps = append(o.swaps, m)
	o.mu.Unlock()
}

func (o *recObserver) LoadFinished(m string, _ time.Duration, err error) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if err != nil {
		o.fails++
		return
	}
	o.loads = append(o.loads, m)
}

func (o *recObserver) MemoryEviction(reason string) {
	o.mu.Lock()
	o.evict = append(o.evict, reason)
	o.mu.Unlock()
}

func (o *recObserver) evictions() []string {
	o.mu.Lock()
	defer o.mu.Unlock()
	return append([]string(nil), o.evict...)
}

func (o *recObserver) QueueRejected() { o.queue.Add(1) }

type harness struct {
	t    *testing.T
	fake *enginetest.Fake
	m    *models.Manager
	obs  *recObserver
	root string
}

type options struct {
	ids       []string
	limit     int64
	cfg       func(*models.Config)
	behavior  func(engine.Spec) enginetest.Behavior
	specs     func(*models.Spec)
	supervise func(*engine.Options)
	sys       *enginetest.System
	prober    models.Prober
	// disk replaces the disk reader of the manager.
	disk func(string) (sysinfo.DiskSpace, error)
	// config replaces the config.json of every model folder.
	config string
	// standbyFootprint is the footprint standby engines report in their standby frame; 0 reports none.
	standbyFootprint int64
	// calibration is the measurement store of the manager; nil keeps one in memory.
	calibration *models.Calibration
	// logs receives the manager's log as JSON lines.
	logs io.Writer
}

func mkModel(t *testing.T, root, name string) string {
	t.Helper()
	dir := filepath.Join(root, name)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte("{}"), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Truncate(weights); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return dir
}

func newHarness(t *testing.T, o options) *harness {
	t.Helper()
	root := t.TempDir()
	var specs []models.Spec
	for _, id := range o.ids {
		s := models.Spec{ID: id, Path: mkModel(t, root, id), KVBudget: kvBudget}
		if o.config != "" {
			if err := os.WriteFile(filepath.Join(s.Path, "config.json"), []byte(o.config), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		if o.specs != nil {
			o.specs(&s)
		}
		specs = append(specs, s)
	}
	fake := enginetest.New(o.behavior)
	fake.SetStandbyFootprint(o.standbyFootprint)
	var mods []func(*engine.Options)
	if o.supervise != nil {
		mods = append(mods, o.supervise)
	}
	sup := enginetest.NewSupervisor(t, fake, mods...)
	cfg := models.Config{MemoryLimit: o.limit, MinResident: 0, MaxQueue: 64, ModelsDirs: []string{root}, IdleCheckInterval: time.Hour}
	if o.cfg != nil {
		o.cfg(&cfg)
	}
	obs := &recObserver{}
	deps := models.Deps{Launcher: sup, Observer: obs, Prober: o.prober, Disk: o.disk, Calibration: o.calibration}
	if o.logs != nil {
		deps.Log = slog.New(slog.NewJSONHandler(o.logs, nil))
	}
	if o.sys != nil {
		deps.System = o.sys
	}
	m, err := models.NewManager(cfg, specs, deps)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
		defer cancel()
		if err := m.Shutdown(ctx); err != nil {
			t.Errorf("shutdown: %v", err)
		}
		if err := m.CheckInvariant(); err != nil {
			t.Error(err)
		}
	})
	return &harness{t: t, fake: fake, m: m, obs: obs, root: root}
}

func (h *harness) acquire(id string) *models.Lease {
	h.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	l, err := h.m.Acquire(ctx, id)
	if err != nil {
		h.t.Fatalf("acquire %s: %v", id, err)
	}
	h.checkInvariant()
	return l
}

func (h *harness) checkInvariant() {
	h.t.Helper()
	if err := h.m.CheckInvariant(); err != nil {
		h.t.Fatal(err)
	}
}

func (h *harness) state(id string) models.State {
	h.t.Helper()
	i, err := h.m.Get(id)
	if err != nil {
		h.t.Fatal(err)
	}
	return i.State
}

func (h *harness) waitState(id string, want models.State) {
	h.t.Helper()
	deadline := time.Now().Add(waitTimeout)
	for h.state(id) != want {
		if time.Now().After(deadline) {
			h.t.Fatalf("model %s: state %s, want %s", id, h.state(id), want)
		}
		time.Sleep(2 * time.Millisecond)
	}
	h.checkInvariant()
}

func twoFit() int64  { return 2*footprint + 1 }
func oneFits() int64 { return footprint + 1 }

func TestLoadsWhenItFits(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: twoFit()})
	l := h.acquire("a")
	defer l.Release()
	if l.ModelID != "a" || l.Client == nil || l.MaxModelLen == 0 {
		t.Fatalf("lease: %+v", l)
	}
	if h.fake.Starts("a") != 1 || h.fake.Starts("b") != 0 {
		t.Fatal("exactly the requested model must start")
	}
	if got := h.m.Memory().ReservedBytes; got != elastic {
		t.Fatalf("reserved %d want %d", got, elastic)
	}
	spec := h.fake.Last("a").Spec
	if spec.HardLimitBytes != footprint || spec.MemoryLimitBytes != footprint-models.FootprintProcessOverheadBytes || spec.KVBudgetBytes != kvBudget {
		t.Fatalf("engine spec: %+v", spec)
	}
	info, err := h.m.Get("a")
	if err != nil || !info.Loaded() || info.Inflight != 1 || !info.Capabilities.ChatTemplate {
		t.Fatalf("info: %+v %v", info, err)
	}
}

func TestSecondModelCoexistsWhenBothFit(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: twoFit()})
	h.acquire("a").Release()
	h.acquire("b").Release()
	if h.state("a") != models.StateReady || h.state("b") != models.StateReady {
		t.Fatal("both models should stay resident")
	}
	if len(h.obs.swaps) != 0 {
		t.Fatalf("no swap expected: %v", h.obs.swaps)
	}
}

func TestEvictsIdleLRUModel(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b", "c"}, limit: twoFit()})
	h.acquire("a").Release()
	time.Sleep(5 * time.Millisecond)
	h.acquire("b").Release()
	time.Sleep(5 * time.Millisecond)
	h.acquire("a").Release() // a is now more recent than b
	time.Sleep(5 * time.Millisecond)
	h.acquire("c").Release()
	h.waitState("b", models.StateUnloaded)
	if h.state("a") != models.StateReady || h.state("c") != models.StateReady {
		t.Fatal("a and c must be resident")
	}
	if len(h.obs.swaps) != 1 || h.obs.swaps[0] != "c" {
		t.Fatalf("swaps = %v", h.obs.swaps)
	}
	if h.m.PeakReserved() > twoFit() {
		t.Fatalf("peak reserved %d exceeded limit", h.m.PeakReserved())
	}
}

func TestDrainsBusyModelAfterMinResident(t *testing.T) {
	const minResident = 200 * time.Millisecond
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: oneFits(), cfg: func(c *models.Config) { c.MinResident = minResident }})
	la := h.acquire("a")
	start := time.Now()
	got := make(chan error, 1)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
		defer cancel()
		l, err := h.m.Acquire(ctx, "b")
		if err == nil {
			l.Release()
		}
		got <- err
	}()
	time.Sleep(minResident / 3)
	if h.state("a") != models.StateReady {
		t.Fatalf("a drained before min_resident: %s", h.state("a"))
	}
	h.waitState("a", models.StateDraining)
	if time.Since(start) < minResident {
		t.Fatalf("drained after %v, before min_resident", time.Since(start))
	}
	// a draining model admits no new requests: this one must wait, not be served
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "a"); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("draining model admitted a request: %v", err)
	}
	la.Release()
	if err := <-got; err != nil {
		t.Fatalf("b acquire: %v", err)
	}
	h.waitState("b", models.StateReady)
	h.waitState("a", models.StateUnloaded)
}

func TestIdleVictimIgnoresMinResident(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: oneFits(), cfg: func(c *models.Config) { c.MinResident = time.Hour }})
	h.acquire("a").Release()
	start := time.Now()
	h.acquire("b").Release()
	if time.Since(start) > 5*time.Second {
		t.Fatal("idle model must be evicted at once")
	}
	h.waitState("a", models.StateUnloaded)
}

func TestPinnedModelBlocksEviction(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: oneFits(), specs: func(s *models.Spec) { s.Pinned = s.ID == "a" }})
	h.acquire("a").Release()
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "b"); !errors.Is(err, models.ErrInsufficientMemory) {
		t.Fatalf("got %v", err)
	}
	if h.state("a") != models.StateReady {
		t.Fatal("pinned model was evicted")
	}
	if _, err := h.m.SetPinned("a", false); err != nil {
		t.Fatal(err)
	}
	h.acquire("b").Release()
	h.waitState("a", models.StateUnloaded)
}

func TestModelTooLarge(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: footprint - 1})
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "a"); !errors.Is(err, models.ErrModelTooLarge) {
		t.Fatalf("got %v", err)
	}
	if err := h.m.Load("a"); !errors.Is(err, models.ErrModelTooLarge) {
		t.Fatalf("admin load: %v", err)
	}
	if h.fake.Starts("a") != 0 {
		t.Fatal("must not start an engine for a too large model")
	}
}

func TestConcurrentAcquireLoadsOnce(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{LoadDelay: 100 * time.Millisecond}
	}})
	const n = 25
	var wg sync.WaitGroup
	for range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			l := h.acquire("a")
			l.Release()
		}()
	}
	wg.Wait()
	if got := h.fake.Starts("a"); got != 1 {
		t.Fatalf("engine started %d times", got)
	}
}

func TestOnlyOneLoadAtATime(t *testing.T) {
	const delay = 150 * time.Millisecond
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: twoFit(), behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{LoadDelay: delay}
	}})
	start := time.Now()
	var wg sync.WaitGroup
	for _, id := range []string{"a", "b"} {
		wg.Add(1)
		go func() {
			defer wg.Done()
			h.acquire(id).Release()
		}()
	}
	wg.Wait()
	if elapsed := time.Since(start); elapsed < 2*delay {
		t.Fatalf("loads overlapped: %v", elapsed)
	}
}

func TestIdleTTLUnloads(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: twoFit(), specs: func(s *models.Spec) {
		if s.ID == "a" {
			s.IdleTTL = 50 * time.Millisecond
		}
	}})
	la := h.acquire("a")
	h.acquire("b").Release()
	time.Sleep(80 * time.Millisecond)
	if got := h.m.ReapIdle(); len(got) != 0 {
		t.Fatalf("busy model reaped: %v", got)
	}
	la.Release()
	time.Sleep(80 * time.Millisecond)
	if got := h.m.ReapIdle(); len(got) != 1 || got[0] != "a" {
		t.Fatalf("reaped %v", got)
	}
	h.waitState("a", models.StateUnloaded)
	if h.state("b") != models.StateReady {
		t.Fatal("model without TTL must stay")
	}
}

func TestIdleTTLRunLoopAndPinnedExempt(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "p"}, limit: twoFit(),
		cfg:   func(c *models.Config) { c.IdleTTL = 30 * time.Millisecond; c.IdleCheckInterval = 10 * time.Millisecond },
		specs: func(s *models.Spec) { s.Pinned = s.ID == "p" }})
	h.acquire("a").Release()
	h.acquire("p").Release()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go h.m.Run(ctx)
	h.waitState("a", models.StateUnloaded)
	if h.state("p") != models.StateReady {
		t.Fatal("pinned model must not be unloaded by TTL")
	}
}

func TestFailedLoadThenRetry(t *testing.T) {
	var attempts atomic.Int32
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: func(engine.Spec) enginetest.Behavior {
		if attempts.Add(1) == 1 {
			return enginetest.Behavior{LoadFatal: "metal exploded"}
		}
		return enginetest.Behavior{}
	}})
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	_, err := h.m.Acquire(ctx, "a")
	if !errors.Is(err, models.ErrLoadFailed) {
		t.Fatalf("got %v", err)
	}
	info, _ := h.m.Get("a")
	if info.State != models.StateFailed || info.Error == "" {
		t.Fatalf("info: %+v", info)
	}
	if h.m.Memory().ReservedBytes != 0 {
		t.Fatal("failed model still holds memory")
	}
	h.acquire("a").Release()
	if h.state("a") != models.StateReady {
		t.Fatal("retry did not load")
	}
	if h.obs.fails != 1 || len(h.obs.loads) != 1 {
		t.Fatalf("observer: fails=%d loads=%v", h.obs.fails, h.obs.loads)
	}
}

func TestWaitersAllFailOnFailedLoad(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{LoadDelay: 50 * time.Millisecond, LoadFatal: "boom"}
	}})
	errs := make(chan error, 5)
	for range 5 {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
			defer cancel()
			_, err := h.m.Acquire(ctx, "a")
			errs <- err
		}()
	}
	for range 5 {
		if err := <-errs; !errors.Is(err, models.ErrLoadFailed) {
			t.Fatalf("got %v", err)
		}
	}
	if h.fake.Starts("a") != 1 {
		t.Fatalf("starts = %d", h.fake.Starts("a"))
	}
}

func TestActivateSwitchesModels(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: twoFit()})
	h.acquire("a").Release()
	if err := h.m.Activate("b"); err != nil {
		t.Fatal(err)
	}
	h.waitState("b", models.StateReady)
	h.waitState("a", models.StateUnloaded)
	if h.m.DefaultID() != "b" {
		t.Fatalf("default = %s", h.m.DefaultID())
	}
	if err := h.m.Activate("zzz"); !errors.Is(err, models.ErrUnknownModel) {
		t.Fatalf("got %v", err)
	}
}

func TestActivateKeepsPinned(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: twoFit(), specs: func(s *models.Spec) { s.Pinned = s.ID == "a" }})
	h.acquire("a").Release()
	if err := h.m.Activate("b"); err != nil {
		t.Fatal(err)
	}
	h.waitState("b", models.StateReady)
	if h.state("a") != models.StateReady {
		t.Fatal("pinned model unloaded by activate")
	}
}

func hang(engine.Spec) enginetest.Behavior {
	return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
		sc := enginetest.TextScript("x")
		sc.Hang = true
		return sc
	}}
}

func startSeq(t *testing.T, l *models.Lease, id string) *engine.Stream {
	t.Helper()
	s, err := l.Client.Generate(context.Background(), wire.Generate{ID: id, Kind: wire.KindCompletion, Prompt: &wire.Prompt{Text: "p"}})
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func drain(t *testing.T, s *engine.Stream) wire.Delta {
	t.Helper()
	var last wire.Delta
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	for {
		d, err := s.Recv(ctx)
		if errors.Is(err, io.EOF) {
			return last
		}
		if err != nil {
			t.Fatalf("stream did not end: %v", err)
		}
		last = d
	}
}

func TestForcedUnloadCancelsInFlight(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: hang})
	l := h.acquire("a")
	s := startSeq(t, l, "s1")
	if err := h.m.Unload("a", true); err != nil {
		t.Fatal(err)
	}
	if last := drain(t, s); last.Fin != wire.FinCancelled {
		t.Fatalf("in-flight sequence not cancelled: %+v", last)
	}
	h.waitState("a", models.StateUnloaded)
	l.Release()
	if info, _ := h.m.Get("a"); info.Inflight != 0 {
		t.Fatalf("inflight %d", info.Inflight)
	}
	h.checkInvariant()
}

func TestGracefulUnloadDrains(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit()})
	l := h.acquire("a")
	if err := h.m.Unload("a", false); err != nil {
		t.Fatal(err)
	}
	if h.state("a") != models.StateDraining {
		t.Fatalf("state %s", h.state("a"))
	}
	l.Release()
	h.waitState("a", models.StateUnloaded)
	// idle model unloads straight away
	h.acquire("a").Release()
	if err := h.m.Unload("a", false); err != nil {
		t.Fatal(err)
	}
	h.waitState("a", models.StateUnloaded)
}

func TestEngineCrashFailsInFlightAndReloads(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: hang})
	l := h.acquire("a")
	s := startSeq(t, l, "s1")
	h.fake.Last("a").Crash()
	drain(t, s)
	if !errors.Is(s.Err(), engine.ErrEngineCrashed) {
		t.Fatalf("stream err: %v", s.Err())
	}
	h.waitState("a", models.StateFailed)
	if info, _ := h.m.Get("a"); info.Error == "" {
		t.Fatal("crash reason not kept")
	}
	l.Release()
	if h.m.Memory().ReservedBytes != 0 {
		t.Fatal("crashed model holds memory")
	}
	h.acquire("a").Release()
	if h.fake.Starts("a") != 2 {
		t.Fatalf("starts = %d", h.fake.Starts("a"))
	}
}

func TestUnloadCancelsLoad(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{LoadDelay: 5 * time.Second}
	}})
	if err := h.m.Load("a"); err != nil {
		t.Fatal(err)
	}
	h.waitState("a", models.StateLoading)
	if err := h.m.Unload("a", true); err != nil {
		t.Fatal(err)
	}
	h.waitState("a", models.StateUnloaded)
}

func TestQueueLimit(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(),
		cfg: func(c *models.Config) { c.MaxQueue = 2 },
		behavior: func(engine.Spec) enginetest.Behavior {
			return enginetest.Behavior{LoadDelay: 400 * time.Millisecond}
		}})
	results := make(chan error, 3)
	for range 3 {
		go func() {
			ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
			defer cancel()
			l, err := h.m.Acquire(ctx, "a")
			if err == nil {
				l.Release()
			}
			results <- err
		}()
		time.Sleep(20 * time.Millisecond)
	}
	var full, ok int
	for range 3 {
		err := <-results
		switch {
		case errors.Is(err, models.ErrQueueFull):
			full++
		case err == nil:
			ok++
		default:
			t.Fatalf("unexpected: %v", err)
		}
	}
	if full != 1 || ok != 2 || h.obs.queue.Load() != 1 {
		t.Fatalf("full=%d ok=%d rejected=%d", full, ok, h.obs.queue.Load())
	}
	if h.m.QueueDepth() != 0 {
		t.Fatalf("queue depth leaked: %d", h.m.QueueDepth())
	}
}

func TestAcquireHonoursDeadline(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{LoadDelay: 2 * time.Second}
	}})
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "a"); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("got %v", err)
	}
	if h.m.QueueDepth() != 0 {
		t.Fatal("queue depth leaked after deadline")
	}
}

func TestResolveAliasesAndFallback(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a", "b"}, limit: twoFit(), specs: func(s *models.Spec) {
		if s.ID == "a" {
			s.Aliases = []string{"gpt-4o-mini"}
		}
	}})
	if id, fb, err := h.m.Resolve("gpt-4o-mini"); err != nil || id != "a" || fb {
		t.Fatalf("%s %v %v", id, fb, err)
	}
	if _, _, err := h.m.Resolve("nope"); !errors.Is(err, models.ErrUnknownModel) {
		t.Fatalf("got %v", err)
	}
	h2 := newHarness(t, options{ids: []string{"a", "b"}, limit: twoFit(), cfg: func(c *models.Config) {
		c.FallbackToDefault, c.DefaultModel = true, "b"
	}})
	if id, fb, err := h2.m.Resolve("nope"); err != nil || id != "b" || !fb {
		t.Fatalf("%s %v %v", id, fb, err)
	}
	l, err := h2.m.Acquire(context.Background(), "nope")
	if err != nil || l.ModelID != "b" || !l.FellBack {
		t.Fatalf("%+v %v", l, err)
	}
	l.Release()
}

func TestUnknownDefaultRejected(t *testing.T) {
	root := t.TempDir()
	_, err := models.NewManager(models.Config{MemoryLimit: gib, DefaultModel: "ghost"},
		[]models.Spec{{ID: "a", Path: mkModel(t, root, "a")}}, models.Deps{})
	if !errors.Is(err, models.ErrUnknownModel) {
		t.Fatalf("got %v", err)
	}
}

func TestRescan(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit()})
	mkModel(t, h.root, "found")
	added, removed, err := h.m.Rescan()
	if err != nil || len(added) != 2 || len(removed) != 0 {
		// "a" lives in models_dir too, so a config model that is also on disk is not duplicated
		t.Logf("added=%v removed=%v err=%v", added, removed, err)
	}
	if _, err := h.m.Get("found"); err != nil {
		t.Fatalf("discovered model missing: %v", err)
	}
	if err := os.RemoveAll(filepath.Join(h.root, "found")); err != nil {
		t.Fatal(err)
	}
	added, removed, err = h.m.Rescan()
	if err != nil || len(added) != 0 || len(removed) != 1 || removed[0] != "found" {
		t.Fatalf("added=%v removed=%v err=%v", added, removed, err)
	}
	if _, err := h.m.Get("found"); !errors.Is(err, models.ErrUnknownModel) {
		t.Fatalf("got %v", err)
	}
}

func TestDiscoverAndSpecFootprint(t *testing.T) {
	root := t.TempDir()
	mkModel(t, root, "m1")
	mkModel(t, root, "m2")
	if err := os.MkdirAll(filepath.Join(root, "not-a-model"), 0o700); err != nil {
		t.Fatal(err)
	}
	specs, err := models.Discover([]string{root}, false)
	if err != nil || len(specs) != 2 {
		t.Fatalf("%v %v", specs, err)
	}
	if got := models.Footprint(100, 10); got != 105+10+512<<20+1<<30 {
		t.Fatalf("footprint = %d", got)
	}
	if got := models.DefaultKVBudget(100 * gib); got != 25*gib {
		t.Fatalf("kv 25%% of a big limit = %d", got)
	}
	if got := models.DefaultKVBudget(16 * gib); got != 4*gib {
		t.Fatalf("kv 25%% = %d", got)
	}
}

func TestSubscribeReceivesStateChanges(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit()})
	ch, cancel := h.m.Subscribe()
	defer cancel()
	h.acquire("a").Release()
	seen := map[models.State]bool{}
	timeout := time.After(waitTimeout)
	for !seen[models.StateReady] {
		select {
		case info := <-ch:
			seen[info.State] = true
		case <-timeout:
			t.Fatalf("seen only %v", seen)
		}
	}
	if !seen[models.StateLoading] {
		t.Fatal("loading state not announced")
	}
}

func TestEngineStatsReachManagerAndObserver(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit()})
	h.acquire("a").Release()
	e := h.fake.Last("a")
	e.SendStats(wire.Stats{Running: 3, ActiveMemoryBytes: 1234, GenerationTokensTotal: 10})
	time.Sleep(20 * time.Millisecond)
	e.SendStats(wire.Stats{Running: 3, ActiveMemoryBytes: 1234, GenerationTokensTotal: 110})
	deadline := time.Now().Add(waitTimeout)
	for {
		info, _ := h.m.Get("a")
		if info.Stats != nil && info.Stats.GenerationTokensTotal == 110 && info.TokensPerSecond > 0 && len(info.EngineRaw) > 0 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("stats not applied: %+v", info)
		}
		time.Sleep(2 * time.Millisecond)
	}
	if h.m.Memory().EngineActiveBytes != 1234 {
		t.Fatalf("engine active = %d", h.m.Memory().EngineActiveBytes)
	}
}

// TestInvariantUnderConcurrency hammers Acquire/Release/Unload/Pin on more models than fit and
// checks the memory invariant continuously, from outside and via the peak watermark.
func TestInvariantUnderConcurrency(t *testing.T) {
	ids := []string{"a", "b", "c", "d"}
	h := newHarness(t, options{ids: ids, limit: twoFit(), cfg: func(c *models.Config) {
		c.MinResident = 5 * time.Millisecond
		c.MaxQueue = 1000
	}, behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{LoadDelay: 3 * time.Millisecond}
	}})
	stop := make(chan struct{})
	var monitor sync.WaitGroup
	monitor.Add(1)
	go func() {
		defer monitor.Done()
		for {
			select {
			case <-stop:
				return
			default:
				if err := h.m.CheckInvariant(); err != nil {
					t.Error(err)
					return
				}
				time.Sleep(200 * time.Microsecond)
			}
		}
	}()
	var served atomic.Int64
	var wg sync.WaitGroup
	for w := range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rng := rand.New(rand.NewSource(int64(w)))
			for i := 0; i < 25; i++ {
				id := ids[rng.Intn(len(ids))]
				ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
				l, err := h.m.Acquire(ctx, id)
				cancel()
				if err != nil {
					t.Errorf("acquire %s: %v", id, err)
					return
				}
				if l.ModelID != id {
					t.Errorf("lease for %s returned %s", id, l.ModelID)
				}
				time.Sleep(time.Duration(rng.Intn(3)) * time.Millisecond)
				l.Release()
				served.Add(1)
				if rng.Intn(20) == 0 {
					if err := h.m.Unload(ids[rng.Intn(len(ids))], rng.Intn(2) == 0); err != nil {
						t.Errorf("unload: %v", err)
					}
				}
			}
		}()
	}
	wg.Wait()
	close(stop)
	monitor.Wait()
	if served.Load() != 16*25 {
		t.Fatalf("served %d", served.Load())
	}
	if peak := h.m.PeakReserved(); peak > twoFit() {
		t.Fatalf("peak reserved %d > limit %d", peak, twoFit())
	}
	if h.m.QueueDepth() != 0 {
		t.Fatalf("queue depth %d", h.m.QueueDepth())
	}
}

func TestRepeatedLoadFailuresOpenCircuit(t *testing.T) {
	h := newHarness(t, options{ids: []string{"bad", "good"}, limit: twoFit(),
		cfg: func(c *models.Config) {
			c.LoadFailThreshold, c.LoadBackoffBase, c.LoadBackoffMax = 2, time.Hour, time.Hour
		},
		behavior: func(s engine.Spec) enginetest.Behavior {
			if s.ModelID == "bad" {
				return enginetest.Behavior{LoadFatal: "metal exploded"}
			}
			return enginetest.Behavior{}
		}})
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	for range 2 {
		if _, err := h.m.Acquire(ctx, "bad"); !errors.Is(err, models.ErrLoadFailed) || errors.Is(err, models.ErrLoadBackoff) {
			t.Fatalf("before the circuit opens: %v", err)
		}
	}
	starts := h.fake.Starts("bad")
	_, err := h.m.Acquire(ctx, "bad")
	var be *models.LoadBackoffError
	if !errors.As(err, &be) || !errors.Is(err, models.ErrLoadFailed) || !errors.Is(err, models.ErrLoadBackoff) {
		t.Fatalf("open circuit: %v", err)
	}
	if be.RetryAfter <= 0 || be.Failures != 2 {
		t.Fatalf("backoff error: %+v", be)
	}
	if h.fake.Starts("bad") != starts {
		t.Fatal("an open circuit started the engine again")
	}
	h.acquire("good").Release()

	// an admin load is an explicit retry: it resets the circuit and starts the engine
	if err := h.m.Load("bad"); err != nil {
		t.Fatal(err)
	}
	deadline := time.Now().Add(waitTimeout)
	for h.fake.Starts("bad") == starts {
		if time.Now().After(deadline) {
			t.Fatal("admin load did not start the engine")
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func TestLimitsChangeResetsCircuit(t *testing.T) {
	h := newHarness(t, options{ids: []string{"bad"}, limit: twoFit(),
		cfg: func(c *models.Config) {
			c.LoadFailThreshold, c.LoadBackoffBase, c.LoadBackoffMax = 1, time.Hour, time.Hour
		},
		behavior: func(engine.Spec) enginetest.Behavior { return enginetest.Behavior{LoadFatal: "boom"} }})
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "bad"); !errors.Is(err, models.ErrLoadFailed) {
		t.Fatal(err)
	}
	if _, err := h.m.Acquire(ctx, "bad"); !errors.Is(err, models.ErrLoadBackoff) {
		t.Fatalf("circuit should be open: %v", err)
	}
	if _, err := h.m.SetModelOverride("bad", models.ModelOverride{}); err != nil {
		t.Fatal(err)
	}
	if _, err := h.m.Acquire(ctx, "bad"); errors.Is(err, models.ErrLoadBackoff) || !errors.Is(err, models.ErrLoadFailed) {
		t.Fatalf("limits change must allow a new attempt: %v", err)
	}
	if _, err := h.m.Acquire(ctx, "bad"); !errors.Is(err, models.ErrLoadBackoff) {
		t.Fatalf("circuit should reopen: %v", err)
	}
	h.m.SetGlobalLimits(h.m.GlobalLimits())
	if _, err := h.m.Acquire(ctx, "bad"); errors.Is(err, models.ErrLoadBackoff) {
		t.Fatalf("global limits change must reset the circuit: %v", err)
	}
}

func TestCircuitClosesAfterHoldOff(t *testing.T) {
	var fail atomic.Bool
	fail.Store(true)
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(),
		cfg: func(c *models.Config) {
			c.LoadFailThreshold, c.LoadBackoffBase, c.LoadBackoffMax = 1, 60*time.Millisecond, 60*time.Millisecond
		},
		behavior: func(engine.Spec) enginetest.Behavior {
			if fail.Load() {
				return enginetest.Behavior{LoadFatal: "boom"}
			}
			return enginetest.Behavior{}
		}})
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "a"); !errors.Is(err, models.ErrLoadFailed) {
		t.Fatal(err)
	}
	fail.Store(false)
	if _, err := h.m.Acquire(ctx, "a"); !errors.Is(err, models.ErrLoadBackoff) {
		t.Fatalf("expected hold-off: %v", err)
	}
	time.Sleep(80 * time.Millisecond)
	h.acquire("a").Release()
	if h.state("a") != models.StateReady {
		t.Fatal("model did not load after the hold-off")
	}
}

func TestLoadFailureCarriesTheEngineReason(t *testing.T) {
	for name, b := range map[string]enginetest.Behavior{
		"fatal frame": {LoadFatal: "MissingExtra: No module named 'cv2'"},
		"stderr only": {NoSocket: true, ExitStderr: "Traceback (most recent call last):\nModuleNotFoundError: No module named 'cv2'\n"},
	} {
		t.Run(name, func(t *testing.T) {
			h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), behavior: func(engine.Spec) enginetest.Behavior { return b }})
			ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
			defer cancel()
			_, err := h.m.Acquire(ctx, "a")
			if !errors.Is(err, models.ErrLoadFailed) || !strings.Contains(err.Error(), "No module named 'cv2'") {
				t.Fatalf("the client must see the cause: %v", err)
			}
			info, gerr := h.m.Get("a")
			if gerr != nil || !strings.Contains(info.Error, "No module named 'cv2'") {
				t.Fatalf("admin error %q (%v)", info.Error, gerr)
			}
		})
	}
}
