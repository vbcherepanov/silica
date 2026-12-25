package server_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/limits"
	"github.com/vbcherepanov/silica/gateway/internal/models"
)

const limitsPath = "/admin/api/limits"

func (e *env) put(path, body string) (int, []byte) {
	e.t.Helper()
	resp, raw := e.do("PUT", path, body)
	return resp.StatusCode, raw
}

func (e *env) limitsModel(id string) []byte {
	e.t.Helper()
	_, raw := e.get(limitsPath)
	for i := range 8 {
		if jget(e.t, raw, "models."+strconv.Itoa(i)+".id") == id {
			return []byte(mustJSON(e.t, jget(e.t, raw, "models."+strconv.Itoa(i))))
		}
	}
	e.t.Fatalf("model %s not in %s", id, raw)
	return nil
}

func errFields(t *testing.T, body []byte) map[string]string {
	t.Helper()
	out := map[string]string{}
	fields, _ := jget(t, body, "error.fields").([]any)
	for _, f := range fields {
		m := f.(map[string]any)
		out[m["path"].(string)] = m["message"].(string)
	}
	return out
}

func TestLimitsViewReportsEffectiveValuesAndSources(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: func(c *config.Config) {
		c.Models[0].MaxNumSeqs = 8
		c.Swap.MinResident = 0
	}})
	resp, body := e.get(limitsPath)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "global.memory_limit_bytes", 2*testFootprint+1)
	want(t, body, "global.source", "utilization")
	want(t, body, "global.physical_memory_bytes", 64*gib)
	want(t, body, "global.swap_limit_bytes", config.DefaultSwapLimit)
	want(t, body, "global.swap_limit_source", "default")
	want(t, body, "global.require_available", true)
	want(t, body, "global.require_available_source", "default")
	want(t, body, "global.minimum_memory_limit_bytes", 0)
	if jget(t, body, "global.available_memory_bytes") != nil {
		t.Fatalf("no system reader, must be null: %s", body)
	}
	a := e.limitsModel("a")
	want(t, a, "weights_bytes", testWeight)
	want(t, a, "kv_budget_bytes", testKV)
	want(t, a, "kv_budget_source", "config")
	want(t, a, "max_num_seqs", 8)
	want(t, a, "max_num_seqs_source", "config")
	want(t, a, "max_model_len", 0)
	want(t, a, "max_model_len_source", "default")
	want(t, a, "hard_limit_bytes", testFootprint)
	want(t, a, "minimum_bytes", models.MinimumBytes(testWeight))
	want(t, a, "memory_cap_source", "default")
	want(t, a, "loaded", false)
	want(t, a, "reload_required", false)
	if jget(t, a, "memory_cap_bytes") != nil {
		t.Fatal("cap must be null")
	}
	if resp, _ := e.get(limitsPath, onTCP()); resp.StatusCode != 404 {
		t.Fatalf("limits must not exist on TCP: %d", resp.StatusCode)
	}
}

func TestGlobalLimitsPutValidatesAppliesAndResets(t *testing.T) {
	sys := enginetest.NewSystem(0)
	sys.SetAvailable(20 * gib)
	e := newEnv(t, envOptions{sys: sys, logOut: &syncBuffer{}})
	_, view := e.get(limitsPath)
	want(t, view, "global.available_memory_bytes", 20*gib)
	base := 2*testFootprint + 1

	code, body := e.put(limitsPath+"/global", `{"memory_limit_bytes":`+strconv.FormatInt(10*gib, 10)+`,"swap_limit_bytes":0,"require_available":false}`)
	if code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	want(t, body, "applies", "immediate")
	want(t, body, "pending_until_idle", false)
	want(t, body, "limits.memory_limit_bytes", 10*gib)
	want(t, body, "limits.source", "override")
	want(t, body, "limits.swap_limit_bytes", 0)
	want(t, body, "limits.swap_limit_source", "override")
	want(t, body, "limits.require_available", false)
	if got := e.srv.Manager.GlobalLimits(); got.MemoryLimit != 10*gib || got.SwapLimit != 0 || got.RequireAvailable {
		t.Fatalf("manager did not take the limits: %+v", got)
	}

	code, body = e.put(limitsPath+"/global", `{"utilization":0.5}`)
	if code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	want(t, body, "limits.memory_limit_bytes", 32*gib)
	want(t, body, "limits.utilization", 0.5)
	want(t, body, "limits.swap_limit_bytes", 0) // untouched fields keep their override

	for name, tc := range map[string]struct{ body, path string }{
		"both":         {`{"memory_limit_bytes":1000000000,"utilization":0.5}`, "utilization"},
		"above ram":    {`{"memory_limit_bytes":` + strconv.FormatInt(65*gib, 10) + `}`, "memory_limit_bytes"},
		"zero":         {`{"memory_limit_bytes":0}`, "memory_limit_bytes"},
		"utilization":  {`{"utilization":1.5}`, "utilization"},
		"negative":     {`{"swap_limit_bytes":-1}`, "swap_limit_bytes"},
		"wrong type":   {`{"swap_limit_bytes":"1GiB"}`, "swap_limit_bytes"},
		"unknown":      {`{"bogus":1}`, "bogus"},
		"fractional":   {`{"memory_limit_bytes":1.5}`, "memory_limit_bytes"},
		"bool for int": {`{"swap_limit_bytes":true}`, "swap_limit_bytes"},
	} {
		code, body := e.put(limitsPath+"/global", tc.body)
		if code != 400 {
			t.Errorf("%s: %d %s", name, code, body)
			continue
		}
		want(t, body, "error.code", "invalid_limits")
		if _, ok := errFields(t, body)[tc.path]; !ok {
			t.Errorf("%s: no field error for %s: %s", name, tc.path, body)
		}
	}
	if got := e.srv.Manager.GlobalLimits().MemoryLimit; got != 32*gib {
		t.Fatalf("a rejected request changed the limit: %d", got)
	}

	code, body = e.put(limitsPath+"/global", `{"utilization":null,"swap_limit_bytes":null}`)
	if code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	want(t, body, "limits.memory_limit_bytes", base)
	want(t, body, "limits.source", "utilization")
	want(t, body, "limits.swap_limit_bytes", config.DefaultSwapLimit)
	want(t, body, "limits.swap_limit_source", "default")
	want(t, body, "limits.require_available", false) // still overridden

	if code, body = e.put(limitsPath+"/global", `{"memory_limit_bytes":`+strconv.FormatInt(8*gib, 10)+`}`); code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	resp, body := e.do("DELETE", limitsPath+"/global", "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "limits.memory_limit_bytes", base)
	want(t, body, "limits.require_available", true)
	want(t, body, "limits.require_available_source", "default")
	if got := e.srv.Manager.GlobalLimits(); got.MemoryLimit != base || got.SwapLimit != int64(config.DefaultSwapLimit) || !got.RequireAvailable {
		t.Fatalf("reset did not restore the base: %+v", got)
	}
}

func mustJSON(t *testing.T, v any) string {
	t.Helper()
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

func chatOn(e *env, model string) {
	e.t.Helper()
	if resp, body := chatTo(e, model); resp.StatusCode != 200 {
		e.t.Fatalf("%s: %d %s", model, resp.StatusCode, body)
	}
}

func TestLoweringTheMemoryLimitNeedsForceAndEvictsIdleModelsLRUFirst(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, limit: 3 * testFootprint})
	chatOn(e, "a")
	chatOn(e, "b")
	_, view := e.get(limitsPath)
	want(t, view, "global.minimum_memory_limit_bytes", testFootprint)

	below := strconv.FormatInt(testFootprint-1, 10)
	code, body := e.put(limitsPath+"/global", `{"memory_limit_bytes":`+below+`}`)
	if code != 400 || errFields(t, body)["memory_limit_bytes"] == "" {
		t.Fatalf("below what a loaded model needs: %d %s", code, body)
	}
	code, body = e.put(limitsPath+"/global", `{"utilization":0.01}`)
	if code != 400 || errFields(t, body)["utilization"] == "" {
		t.Fatalf("%d %s", code, body)
	}

	code, body = e.put(limitsPath+"/global", `{"memory_limit_bytes":`+strconv.FormatInt(testFootprint+1, 10)+`}`)
	if code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	want(t, body, "evicting.0", "a")
	want(t, body, "pending_until_idle", false)
	waitFor(t, "the least recently used model to stop", func() bool {
		a, _ := e.srv.Manager.Get("a")
		return a.State == models.StateUnloaded
	})
	if b, _ := e.srv.Manager.Get("b"); b.State != models.StateReady {
		t.Fatalf("the newer model must stay: %s", b.State)
	}
	if err := e.srv.Manager.CheckInvariant(); err != nil {
		t.Fatal(err)
	}

	kept, _ := e.srv.Manager.Get("b")
	under := strconv.FormatInt(kept.ReservedBytes-1, 10)
	code, body = e.put(limitsPath+"/global", `{"memory_limit_bytes":`+under+`,"force":true}`)
	if code != 200 {
		t.Fatalf("force: %d %s", code, body)
	}
	want(t, body, "limits.memory_limit_bytes", kept.ReservedBytes-1)
	want(t, body, "evicting.0", "b")
}

func TestLoweringTheLimitNeverKillsABusyModelAndRetriesWhenItIsIdle(t *testing.T) {
	slow := enginetest.TextScript("a", "b")
	slow.Steps[1].Delay = 700 * time.Millisecond
	e := newEnv(t, envOptions{ids: []string{"a"}, limit: 3 * testFootprint, behavior: script(slow)})
	e.fire("/v1/chat/completions", `{"model":"a","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
	waitFor(t, "the request to be in flight", func() bool { i, _ := e.srv.Manager.Get("a"); return i.Inflight == 1 })

	code, body := e.put(limitsPath+"/global", `{"memory_limit_bytes":`+strconv.FormatInt(testElastic-1, 10)+`,"force":true}`)
	if code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	want(t, body, "pending_until_idle", true)
	want(t, body, "evicting", "[]")
	if a, _ := e.srv.Manager.Get("a"); a.State != models.StateReady || a.Inflight != 1 {
		t.Fatalf("a busy model must keep running: %+v", a)
	}
	waitFor(t, "the model to be stopped once idle", func() bool {
		a, _ := e.srv.Manager.Get("a")
		return a.State == models.StateUnloaded
	})
}

func TestLoweringTheSwapLimitEvictsAtOnce(t *testing.T) {
	sys := enginetest.NewSystem(0)
	e := newEnv(t, envOptions{sys: sys, cfg: func(c *config.Config) { c.Memory.SwapLimit = 8 * config.AutoSize(gib) }})
	chatOn(e, "m")
	hold, err := e.srv.Manager.Acquire(context.Background(), "m")
	if err != nil {
		t.Fatal(err)
	}
	defer hold.Release()
	sys.SetSwapUsed(3 * gib)
	e.srv.Manager.PollSwap()
	if i, _ := e.srv.Manager.Get("m"); i.State != models.StateReady {
		t.Fatalf("growth is under the limit: %s", i.State)
	}
	code, body := e.put(limitsPath+"/global", `{"swap_limit_bytes":`+strconv.FormatInt(gib, 10)+`}`)
	if code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	want(t, body, "limits.swap_limit_source", "override")
	waitFor(t, "the swap eviction", func() bool { i, _ := e.srv.Manager.Get("m"); return i.State == models.StateUnloaded })
}

func TestModelLimitsApplyAtTheNextLoadOnly(t *testing.T) {
	logs := &syncBuffer{}
	e := newEnv(t, envOptions{logOut: logs})
	newKV := 2 * gib
	newFootprint := models.Footprint(testWeight, newKV)

	code, body := e.put(limitsPath+"/models/m", `{"kv_budget_bytes":`+strconv.FormatInt(newKV, 10)+`,"max_num_seqs":4,"max_model_len":2048}`)
	if code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	want(t, body, "applies", "next_load")
	want(t, body, "reload_required", false)
	want(t, body, "limits.kv_budget_bytes", newKV)
	want(t, body, "limits.kv_budget_source", "override")
	want(t, body, "limits.hard_limit_bytes", newFootprint)
	want(t, body, "limits.max_num_seqs_source", "override")
	if info, _ := e.srv.Manager.Get("m"); info.FootprintBytes != newFootprint {
		t.Fatalf("an unloaded model takes the footprint at once: %d", info.FootprintBytes)
	}
	chatOn(e, "m")
	spec := e.fake.Last("m").Spec
	if spec.KVBudgetBytes != newKV || spec.HardLimitBytes != newFootprint || spec.MaxNumSeqs != 4 || spec.MaxModelLen != 2048 || spec.MemoryLimitBytes != models.MLXLimit(newFootprint) {
		t.Fatalf("the engine did not start with the override: %+v", spec)
	}
	_, metrics := e.get("/metrics")
	if v := metricValue(t, metrics, `silica:model_hard_limit_bytes{model_name="m"}`); int64(v) != newFootprint {
		t.Fatalf("hard limit gauge = %v", v)
	}

	code, body = e.put(limitsPath+"/models/m", `{"kv_budget_bytes":`+strconv.FormatInt(gib/2, 10)+`,"max_num_seqs":null}`)
	if code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	want(t, body, "reload_required", true)
	want(t, body, "limits.loaded", true)
	want(t, body, "limits.kv_budget_bytes", gib/2)
	want(t, body, "limits.active_kv_budget_bytes", newKV)
	want(t, body, "limits.active_hard_limit_bytes", newFootprint)
	want(t, body, "limits.max_num_seqs_source", "config")
	if info, _ := e.srv.Manager.Get("m"); info.FootprintBytes != newFootprint || info.MaxNumSeqs != 4 {
		t.Fatalf("a running engine must not be patched: %+v", info)
	}
	if err := e.srv.Manager.Unload("m", false); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "unload", func() bool { i, _ := e.srv.Manager.Get("m"); return i.State == models.StateUnloaded })
	if info, _ := e.srv.Manager.Get("m"); info.FootprintBytes != models.Footprint(testWeight, gib/2) {
		t.Fatalf("the footprint follows once nothing is running: %d", info.FootprintBytes)
	}
	chatOn(e, "m")
	if spec := e.fake.Last("m").Spec; spec.KVBudgetBytes != gib/2 || spec.MaxNumSeqs != 32 {
		t.Fatalf("%+v", spec)
	}
	out := logs.String()
	if strings.Count(out, `"msg":"limits changed"`) != 2 || !strings.Contains(out, `"scope":"model"`) || !strings.Contains(out, `"old":{`) ||
		!strings.Contains(out, `"kv_budget_bytes":`+strconv.FormatInt(newKV, 10)) {
		t.Fatalf("every change must be logged with old and new values:\n%s", out)
	}

	resp, body := e.do("DELETE", limitsPath+"/models/m", "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "limits.kv_budget_source", "config")
	want(t, body, "limits.kv_budget_bytes", testKV)
	want(t, body, "reload_required", true)
}

func TestModelMemoryCapShrinksTheKVBudgetAndIsValidated(t *testing.T) {
	e := newEnv(t, envOptions{})
	minimum := models.MinimumBytes(testWeight)
	capBytes := models.Footprint(testWeight, 512<<20)

	for name, tc := range map[string]struct{ body, path string }{
		"below minimum": {`{"memory_cap_bytes":` + strconv.FormatInt(minimum-1, 10) + `}`, "memory_cap_bytes"},
		"above limit":   {`{"memory_cap_bytes":` + strconv.FormatInt(3*testFootprint, 10) + `}`, "memory_cap_bytes"},
		"kv too small":  {`{"kv_budget_bytes":1}`, "kv_budget_bytes"},
		"kv over cap":   {`{"memory_cap_bytes":` + strconv.FormatInt(capBytes, 10) + `,"kv_budget_bytes":` + strconv.FormatInt(gib, 10) + `}`, "kv_budget_bytes"},
		"seqs zero":     {`{"max_num_seqs":0}`, "max_num_seqs"},
		"seqs huge":     {`{"max_num_seqs":100000}`, "max_num_seqs"},
		"len negative":  {`{"max_model_len":-5}`, "max_model_len"},
		"unknown":       {`{"kv":1}`, "kv"},
	} {
		code, body := e.put(limitsPath+"/models/m", tc.body)
		if code != 400 || errFields(t, body)[tc.path] == "" {
			t.Errorf("%s: %d %s", name, code, body)
		}
	}
	if code, _ := e.put(limitsPath+"/models/ghost", `{}`); code != 404 {
		t.Fatalf("unknown model: %d", code)
	}
	if resp, _ := e.do("DELETE", limitsPath+"/models/ghost", ""); resp.StatusCode != 404 {
		t.Fatalf("unknown model: %d", resp.StatusCode)
	}

	code, body := e.put(limitsPath+"/models/m", `{"memory_cap_bytes":`+strconv.FormatInt(capBytes, 10)+`}`)
	if code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	want(t, body, "limits.memory_cap_bytes", capBytes)
	want(t, body, "limits.memory_cap_source", "override")
	want(t, body, "limits.kv_budget_bytes", 512<<20)
	want(t, body, "limits.kv_budget_source", "config")
	want(t, body, "limits.kv_limited_by_cap", true)
	want(t, body, "limits.hard_limit_bytes", capBytes)
	chatOn(e, "m")
	if spec := e.fake.Last("m").Spec; spec.HardLimitBytes != capBytes || spec.KVBudgetBytes != 512<<20 {
		t.Fatalf("the cap is the engine's hard limit: %+v", spec)
	}

	big := strconv.FormatInt(2*testFootprint, 10)
	code, body = e.put(limitsPath+"/models/m", `{"memory_cap_bytes":`+big+`}`)
	if code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	want(t, body, "limits.kv_limited_by_cap", false)
	want(t, body, "limits.hard_limit_bytes", testFootprint) // a cap above the derived footprint changes nothing

	code, body = e.put(limitsPath+"/models/m", `{"memory_cap_bytes":null}`)
	if code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	want(t, body, "limits.memory_cap_source", "default")
	if jget(t, body, "limits.memory_cap_bytes") != nil {
		t.Fatalf("%s", body)
	}
}

func TestLimitsSurviveARestartAndBadFilesAreHandled(t *testing.T) {
	root := t.TempDir()
	state := filepath.Join(root, "state")
	mod := func(c *config.Config) { c.Server.AdminSocket = filepath.Join(state, "admin.sock") }
	first := newEnv(t, envOptions{cfg: mod, limit: 3 * testFootprint})
	if code, body := first.put(limitsPath+"/global", `{"memory_limit_bytes":`+strconv.FormatInt(5*gib, 10)+`,"require_available":false}`); code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	if code, body := first.put(limitsPath+"/models/m", `{"kv_budget_bytes":`+strconv.FormatInt(gib/2, 10)+`,"max_num_seqs":3}`); code != 200 {
		t.Fatalf("%d %s", code, body)
	}
	path := filepath.Join(state, limits.FileName)
	if fi, err := os.Stat(path); err != nil || fi.Mode().Perm() != 0o600 {
		t.Fatalf("limits.json: %v %v", fi, err)
	}

	second := newEnv(t, envOptions{cfg: mod, limit: 3 * testFootprint})
	_, view := second.get(limitsPath)
	want(t, view, "global.memory_limit_bytes", 5*gib)
	want(t, view, "global.source", "override")
	want(t, view, "global.require_available", false)
	m := second.limitsModel("m")
	want(t, m, "kv_budget_bytes", gib/2)
	want(t, m, "max_num_seqs", 3)

	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	bad := strings.Replace(string(raw), `"models": {`, `"models": {"ghost":{"max_num_seqs":2},"m2":{"memory_cap_bytes":1},`, 1)
	if err := os.WriteFile(path, []byte(bad), 0o600); err != nil {
		t.Fatal(err)
	}
	logs := &syncBuffer{}
	third := newEnv(t, envOptions{cfg: mod, logOut: logs, limit: 3 * testFootprint})
	if m := third.limitsModel("m"); jget(t, m, "max_num_seqs") != float64(3) {
		t.Fatalf("valid overrides still apply: %s", m)
	}
	if !strings.Contains(logs.String(), "override of an unknown model skipped") {
		t.Fatalf("an unknown model must be skipped with a warning:\n%s", logs.String())
	}

	if err := os.WriteFile(path, []byte(`{"version":1,"global":{"bogus":1}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	fourth := newEnv(t, envOptions{cfg: mod, limit: 3 * testFootprint})
	_, view = fourth.get(limitsPath)
	want(t, view, "global.memory_limit_bytes", 3*testFootprint)
	want(t, view, "global.source", "utilization")
	if matches, _ := filepath.Glob(path + ".corrupt-*"); len(matches) != 1 {
		t.Fatalf("the corrupt file must be kept aside: %v", matches)
	}
}

func TestLimitsConcurrentUseIsRaceFree(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, limit: 3 * testFootprint})
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			for j := range 10 {
				switch (i + j) % 4 {
				case 0:
					e.put(limitsPath+"/global", `{"swap_limit_bytes":`+strconv.Itoa(j)+`}`)
				case 1:
					e.put(limitsPath+"/models/a", `{"max_num_seqs":`+strconv.Itoa(j+1)+`}`)
				case 2:
					e.get(limitsPath)
				default:
					e.fire("/v1/chat/completions", chatBody(""))
				}
			}
		})
	}
	wg.Wait()
	e.do("DELETE", limitsPath+"/global", "")
}

func TestOverridesOfAModelFoundByARescanAreApplied(t *testing.T) {
	models := t.TempDir()
	e := newEnv(t, envOptions{cfg: func(c *config.Config) {
		c.ModelsDir = []string{models}
		state := filepath.Dir(c.Server.AdminSocket)
		if err := os.MkdirAll(state, 0o700); err != nil {
			t.Fatal(err)
		}
		file := `{"version":1,"global":{},"models":{"late":{"max_num_seqs":5}}}`
		if err := os.WriteFile(filepath.Join(state, limits.FileName), []byte(file), 0o600); err != nil {
			t.Fatal(err)
		}
	}})
	mkModelDir(t, models, "late")
	resp, body := e.post("/admin/api/rescan", "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	late := e.limitsModel("late")
	want(t, late, "max_num_seqs", 5)
	want(t, late, "max_num_seqs_source", "override")
}

func TestSwapLimitFollowsTheMachineUnlessConfigured(t *testing.T) {
	for _, physical := range []int64{8 * gib, 64 * gib} {
		e := newEnv(t, envOptions{ids: []string{"a"}, physical: physical, cfg: func(c *config.Config) { c.Memory.SwapLimit = config.SizeAuto }})
		_, body := e.get(limitsPath)
		want(t, body, "global.swap_limit_bytes", physical/config.SwapLimitDivisor)
		want(t, body, "global.swap_limit_source", "default")
	}
	e := newEnv(t, envOptions{ids: []string{"a"}, physical: 8 * gib, cfg: func(c *config.Config) { c.Memory.Sizing = config.SizingFixed }})
	_, body := e.get(limitsPath)
	want(t, body, "global.swap_limit_bytes", config.DefaultSwapLimit)
}

func TestLimitsViewNamesTheSizingAndCalibrationCanBeReset(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a"}})
	a := e.limitsModel("a")
	want(t, a, "sizing", "fixed")
	want(t, a, "sizing_basis", "fixed")
	want(t, a, "limit_kills", 0)
	want(t, a, "pressure_kills", 0)
	want(t, a, "minimum_kv_budget_bytes", models.MinKVBudget)
	resp, body := e.do("DELETE", limitsPath+"/calibration", "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "global.memory_limit_bytes", 2*testFootprint+1)
	if resp, body := e.do("DELETE", limitsPath+"/calibration", "", onTCP(), bearer("sk-api")); resp.StatusCode != 404 {
		t.Fatalf("on TCP: %d %s", resp.StatusCode, body)
	}
}
