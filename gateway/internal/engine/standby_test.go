package engine_test

import (
	"context"
	"encoding/json"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	modelLimit = int64(3 << 30)
	gib        = int64(1 << 30)
)

func standbySupervisor(t *testing.T, f *enginetest.Fake, mod ...func(*engine.Options)) *engine.Supervisor {
	t.Helper()
	sup := enginetest.NewSupervisor(t, f, append([]func(*engine.Options){func(o *engine.Options) { o.Standby = 1 }}, mod...)...)
	t.Cleanup(sup.Close)
	return sup
}

func waitStandbys(t *testing.T, sup *engine.Supervisor, want int) {
	t.Helper()
	deadline := time.Now().Add(testTimeout)
	for sup.Standbys() != want {
		if time.Now().After(deadline) {
			t.Fatalf("standbys = %d, want %d", sup.Standbys(), want)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func launchModel(t *testing.T, sup *engine.Supervisor, id string, limit int64) *engine.Instance {
	t.Helper()
	inst, err := sup.Launch(context.Background(), engine.Spec{ModelID: id, ModelPath: "/models/" + id, HardLimitBytes: limit}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := inst.Stop(); err != nil {
			t.Errorf("stop: %v", err)
		}
	})
	return inst
}

// warmedTier sets one tier around modelLimit and loads one model from it, which starts its standby.
func warmedTier(t *testing.T, f *enginetest.Fake) (*engine.Supervisor, int64) {
	t.Helper()
	sup := standbySupervisor(t, f)
	ceiling := engine.StandbyTiers([]int64{modelLimit}, 1)[0]
	sup.SetStandbyTiers("", []int64{ceiling})
	inst := launchModel(t, sup, "first", modelLimit)
	if err := inst.Stop(); err != nil {
		t.Fatal(err)
	}
	waitStandbys(t, sup, 1)
	return sup, ceiling
}

func TestLaunchTakesAStandbyAndRefillsThePool(t *testing.T) {
	f := enginetest.New(nil)
	sup, _ := warmedTier(t, f)
	inst := launchModel(t, sup, "m", modelLimit-1)
	if got := f.Starts("m"); got != 1 {
		t.Fatalf("model engines: %d", got)
	}
	if inst.Client.Ready().Protocol == 0 {
		t.Fatal("the engine must have answered with ready")
	}
	waitStandbys(t, sup, 1)
	if n := len(f.Engines("standby")); n != 1 {
		t.Fatalf("the used standby must be replaced by a new process: %d standby processes", n)
	}
	if spec := f.Last("m").Spec; spec.HardLimitBytes != modelLimit-1 || spec.Standby {
		t.Fatalf("spec: %+v", spec)
	}
}

func TestModelOutsideTheBoundStartsColdAndKeepsTheStandby(t *testing.T) {
	f := enginetest.New(nil)
	sup, ceiling := warmedTier(t, f)
	for _, limit := range []int64{modelLimit / 4, ceiling + 1} {
		if bound := engine.StandbyBound(limit); ceiling <= bound && ceiling >= limit {
			t.Fatalf("the test needs models the standby may not serve: ceiling %d, limit %d, bound %d", ceiling, limit, bound)
		}
		inst := launchModel(t, sup, "other", limit)
		if err := inst.Stop(); err != nil {
			t.Fatal(err)
		}
		if got := f.Last("other").Spec; got.Standby {
			t.Fatalf("a model outside the bound must start cold: %+v", got)
		}
	}
	if sup.Standbys() != 1 {
		t.Fatalf("the standby of the tier must stay: %d", sup.Standbys())
	}
}

func TestStandbyLoadFailureFailsTheLaunchAndLeavesNoProcess(t *testing.T) {
	f := enginetest.New(func(s engine.Spec) enginetest.Behavior {
		if s.ModelID == "first" {
			return enginetest.Behavior{}
		}
		return enginetest.Behavior{LoadFatal: "cannot load " + s.ModelID}
	})
	sup, _ := warmedTier(t, f)
	_, err := sup.Launch(context.Background(), engine.Spec{ModelID: "m", ModelPath: "/models/m", HardLimitBytes: modelLimit}, nil)
	if err == nil || !strings.Contains(err.Error(), "cannot load m") {
		t.Fatalf("got %v", err)
	}
	select {
	case <-f.Last("m").Done():
	case <-time.After(testTimeout):
		t.Fatal("the failed engine must be gone")
	}
}

func TestCloseEndsTheStandbys(t *testing.T) {
	f := enginetest.New(nil)
	sup, _ := warmedTier(t, f)
	sup.Close()
	select {
	case <-f.Engines("standby")[0].Done():
	case <-time.After(testTimeout):
		t.Fatal("the standby must be gone")
	}
	if sup.Standbys() != 0 {
		t.Fatal("no standby may remain")
	}
}

func TestWithoutStandbyOptionLaunchStartsCold(t *testing.T) {
	f := enginetest.New(nil)
	sup := enginetest.NewSupervisor(t, f)
	sup.SetStandbyTiers("", []int64{modelLimit})
	sup.Warm("", modelLimit)
	if sup.Standbys() != 0 || len(f.Engines("standby")) != 0 {
		t.Fatal("no standby may start without the option")
	}
}

func TestTheLargestTierIsNotPrewarmedButASmallerOneIs(t *testing.T) {
	f := enginetest.New(nil)
	sup := standbySupervisor(t, f)
	small, large := 2*gib, 8*gib
	sup.SetStandbyTiers("", []int64{small, large})
	sup.Warm("", large-gib)
	time.Sleep(50 * time.Millisecond)
	if sup.Standbys() != 0 || len(f.Engines("standby")) != 0 {
		t.Fatal("the largest tier must wait until a model of it is loaded")
	}
	sup.Warm("", small-gib/2)
	waitStandbys(t, sup, 1)
	status := sup.StandbyStatus()
	if len(status) != 2 || !status[0].Warm || status[0].CeilingBytes != small || status[0].Ready != 1 || status[1].Warm {
		t.Fatalf("status: %+v", status)
	}
}

func TestATierNobodyUsesLosesItsStandby(t *testing.T) {
	f := enginetest.New(nil)
	sup := standbySupervisor(t, f, func(o *engine.Options) { o.StandbyIdle = 300 * time.Millisecond })
	sup.SetStandbyTiers("", []int64{2 * gib, 8 * gib})
	sup.Warm("", gib)
	waitStandbys(t, sup, 1)
	waitStandbys(t, sup, 0)
	if sup.StandbyStatus()[0].Warm {
		t.Fatal("an idle tier is not warm")
	}
}

func TestStandbyTiersClusterTheLimitsWithinTheBound(t *testing.T) {
	limits := []int64{2_565_865_472, 2_565_865_472, 5_210_374_144, 9_479_028_617, 10_103_029_760, 10_551_820_288, 11_216_617_472, 13_447_987_200, 15_038_676_992}
	tiers := engine.StandbyTiers(limits, 3)
	if len(tiers) != 3 {
		t.Fatalf("tiers: %v", tiers)
	}
	for _, c := range tiers {
		if c%(1<<20) != 0 {
			t.Fatalf("tier %d is not in whole MiB", c)
		}
	}
	all := engine.StandbyTiers(limits, 16)
	for _, l := range limits {
		var covered bool
		for _, c := range all {
			covered = covered || (c >= l && c <= engine.StandbyBound(l))
		}
		if !covered {
			t.Fatalf("limit %d has no tier within the bound among %v", l, all)
		}
	}
	if len(all) < len(tiers) {
		t.Fatalf("a cap cannot create tiers: %v vs %v", all, tiers)
	}
	if got := engine.StandbyTiers([]int64{0, -1}, 3); len(got) != 0 {
		t.Fatalf("no limit, no tier: %v", got)
	}
}

func TestStandbyArgsNameTheStacksOfRecentlyUsedKinds(t *testing.T) {
	f := enginetest.New(nil)
	sup := standbySupervisor(t, f)
	ceiling := engine.StandbyTiers([]int64{modelLimit}, 1)[0]
	sup.SetStandbyTiers("", []int64{ceiling})
	inst, err := sup.Launch(context.Background(), engine.Spec{ModelID: "v", ModelPath: "/models/v", HardLimitBytes: modelLimit, Kind: wire.KindVisionModel}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = inst.Stop() })
	waitStandbys(t, sup, 1)
	standbys := f.Engines("standby")
	if len(standbys) == 0 || !slices.Equal(standbys[len(standbys)-1].Spec.Preimport, []string{"vision"}) {
		t.Fatalf("standbys started: %d", len(standbys))
	}
	args := engine.Spec{Standby: true, Socket: "s", Preimport: []string{"tts", "vision"}}.Args()
	if !slices.Contains(args, "--preimport") || !slices.Contains(args, "tts,vision") {
		t.Fatalf("args: %v", args)
	}
	if engine.PreimportStack(wire.KindChatModel) != "" || engine.PreimportStack(wire.KindASRModel) != "speech" {
		t.Fatal("only vision, tts and asr kinds have a stack to import")
	}
}

func TestStandbyBound(t *testing.T) {
	if got := engine.StandbyBound(2 * gib); got != 3*gib {
		t.Fatalf("a small model may get +1 GiB: %d", got)
	}
	if got := engine.StandbyBound(6 * gib); got != 7*gib+gib/2 {
		t.Fatalf("a mid-size one may get +25%%: %d", got)
	}
	if got := engine.StandbyBound(30 * gib); got != 32*gib {
		t.Fatalf("a large one may get +2 GiB at most: %d", got)
	}
}

func TestLoadFrameKeepsOnlyWhatALoadTakes(t *testing.T) {
	frame, err := engine.Spec{
		ModelPath: "/models/m", MemoryLimitBytes: 5, HardLimitBytes: 7, LogLevel: "info", Kind: "chat",
		ChatTemplateKwargs: json.RawMessage(`{"enable_thinking":false}`),
	}.LoadFrame()
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(frame, &got); err != nil {
		t.Fatal(err)
	}
	if got["op"] != "load" || got["model"] != "/models/m" || got["memory_limit_bytes"] != float64(5) || got["swap_limit_bytes"] != float64(0) {
		t.Fatalf("%v", got)
	}
	if _, ok := got["chat_template_kwargs"].(map[string]any); !ok {
		t.Fatalf("chat_template_kwargs must be an object: %v", got["chat_template_kwargs"])
	}
	for _, key := range []string{"log_level", "socket", "parent_pid"} {
		if _, ok := got[key]; ok {
			t.Fatalf("%s belongs to the command line of the standby: %v", key, got)
		}
	}
}

func TestLoadFrameSendsCacheDirWithDiskTierOff(t *testing.T) {
	frame, err := engine.Spec{ModelPath: "/models/m", CacheDir: "/cache/m", CacheDiskBytes: 0}.LoadFrame()
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(frame, &got); err != nil {
		t.Fatal(err)
	}
	if got["cache_dir"] != "/cache/m" || got["cache_disk_bytes"] != float64(0) {
		t.Fatalf("cache_dir must be sent with the disk tier off: %v", got)
	}
}

func TestRefusedLoadStartsColdAndKeepsTheStandbyForOthers(t *testing.T) {
	f := enginetest.New(func(s engine.Spec) enginetest.Behavior {
		if s.ModelID == "vl" {
			return enginetest.Behavior{RefuseStandby: "ceiling too far above the model's hard limit"}
		}
		return enginetest.Behavior{}
	})
	sup, _ := warmedTier(t, f)

	inst := launchModel(t, sup, "vl", modelLimit)
	if inst.Client.Ready().Protocol == 0 {
		t.Fatal("the cold engine must have answered with ready")
	}
	if sup.Standbys() != 1 {
		t.Fatalf("a refusing standby stays in the pool: %d", sup.Standbys())
	}
	launchModel(t, sup, "m", modelLimit)
	if f.Last("m").Spec.Standby {
		t.Fatal("the standby must have taken the next model")
	}
	waitStandbys(t, sup, 1)
}

func TestUnexpectedFirstFrameIsNamedInTheError(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{FirstFrame: `{"ev":"stats","footprint_bytes":1}`}
	})
	sup := enginetest.NewSupervisor(t, f)
	_, err := sup.Launch(context.Background(), engine.Spec{ModelID: "m", ModelPath: "/models/m"}, nil)
	if err == nil || !strings.Contains(err.Error(), `ev "stats"`) || !strings.Contains(err.Error(), "footprint_bytes") {
		t.Fatalf("got %v", err)
	}
}

func TestStandbyLoadFrameCarriesDtypeAndMoeOptionsOnlyWhenSet(t *testing.T) {
	f := enginetest.New(nil)
	sup, _ := warmedTier(t, f)
	seeded := false
	spec := engine.Spec{
		ModelID: "opts", ModelPath: "/models/opts", HardLimitBytes: modelLimit - 1,
		ComputeDtype: "float16", MoeActiveExperts: 5, MoeRescale: "token-alpha", Draft: "lookup", DraftSeeded: &seeded,
	}
	inst, err := sup.Launch(context.Background(), spec, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := inst.Stop(); err != nil {
			t.Errorf("stop: %v", err)
		}
	})
	keys := f.Last("opts").LoadKeys()
	for key, want := range map[string]string{"compute_dtype": `"float16"`, "moe_active_experts": `5`, "moe_rescale": `"token-alpha"`, "draft": `"lookup"`, "draft_seeded": `false`} {
		if got := string(keys[key]); got != want {
			t.Errorf("load key %s = %s, want %s", key, got, want)
		}
	}
	if _, ok := keys["vision_dtype"]; ok {
		t.Errorf("unset vision_dtype sent: %v", keys)
	}
	got := f.Last("opts").Spec
	if got.ComputeDtype != "float16" || got.MoeActiveExperts != 5 || got.MoeRescale != "token-alpha" || got.Draft != "lookup" || got.DraftSeeded == nil || *got.DraftSeeded {
		t.Fatalf("fake engine recorded %+v", got)
	}

	launchModel(t, sup, "plain", modelLimit-1)
	for _, key := range []string{"compute_dtype", "vision_dtype", "moe_active_experts", "moe_rescale", "draft", "draft_seeded"} {
		if _, ok := f.Last("plain").LoadKeys()[key]; ok {
			t.Errorf("unset %s sent in the load frame", key)
		}
	}
}
