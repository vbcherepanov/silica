package server_test

import (
	"bufio"
	"context"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func adminEnv(t *testing.T, o envOptions) *env {
	t.Helper()
	prev := o.cfg
	o.cfg = func(c *config.Config) {
		c.Server.APIKeys = []string{"sk-api"}
		if prev != nil {
			prev(c)
		}
	}
	return newEnv(t, o)
}

func TestAdminSocketNeedsNoKey(t *testing.T) {
	e := adminEnv(t, envOptions{})
	if resp, body := e.get("/admin/api/overview"); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	} else {
		want(t, body, "auth_required", false)
	}
	if resp, body := e.post("/admin/api/rescan", ""); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if resp, body := e.get("/admin/api/nope"); resp.StatusCode != 404 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if resp, _ := e.get("/metrics"); resp.StatusCode != 200 {
		t.Fatalf("metrics on the socket: %d", resp.StatusCode)
	}
	for _, path := range []string{"/v1/models", "/health", "/version"} {
		if resp, _ := e.get(path, onTCP()); resp.StatusCode == 404 {
			t.Fatalf("%s must stay on TCP", path)
		}
	}
}

func TestAdminSocketServesNoPublicRoutes(t *testing.T) {
	e := adminEnv(t, envOptions{})
	for _, path := range []string{"/v1/models", "/health", "/version", "/", "/admin/"} {
		resp, err := http.Get(e.as.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != 404 {
			t.Fatalf("%s on the socket: %d", path, resp.StatusCode)
		}
	}
}

func TestAdminRoutesAreNotMountedOnTCP(t *testing.T) {
	e := adminEnv(t, envOptions{})
	for _, tc := range []struct{ method, path string }{
		{"GET", "/admin/api/overview"}, {"GET", "/admin/api/models"}, {"POST", "/admin/api/rescan"},
		{"POST", "/admin/api/models/m/unload"}, {"GET", "/admin/api/events"}, {"POST", "/admin/api/stream-ticket"},
		{"GET", "/metrics"}, {"GET", "/"}, {"GET", "/admin/"}, {"GET", "/admin/index.html"},
	} {
		for _, opts := range [][]reqOpt{{onTCP()}, {onTCP(), bearer("sk-api")}} {
			resp, body := e.do(tc.method, tc.path, "", opts...)
			if resp.StatusCode != 404 {
				t.Fatalf("%s %s on TCP: %d %s", tc.method, tc.path, resp.StatusCode, body)
			}
		}
	}
}

func TestAdminOverview(t *testing.T) {
	e := adminEnv(t, envOptions{})
	e.post("/v1/chat/completions", chatBody(""), bearer("sk-api"))
	_, body := e.get("/admin/api/overview")
	want(t, body, "version", "test-1.2.3")
	want(t, body, "host.chip", "Test Chip")
	want(t, body, "host.memory_total_bytes", 64*gib)
	want(t, body, "memory.limit_bytes", 2*testFootprint+1)
	want(t, body, "memory.reserved_bytes", testElastic)
	want(t, body, "totals.requests_total", 1)
	want(t, body, "totals.errors_total", 0)
	want(t, body, "totals.prompt_tokens_total", 5)
	want(t, body, "totals.generation_tokens_total", 2)
	want(t, body, "default_model", "m")
	if ms, _ := jget(t, body, "uptime_ms").(float64); ms < 0 {
		t.Fatalf("uptime %v", ms)
	}
	if s, _ := jget(t, body, "started_at").(string); s == "" {
		t.Fatal("started_at missing")
	} else if _, err := time.Parse(time.RFC3339, s); err != nil {
		t.Fatalf("started_at %q is not RFC 3339", s)
	}
	if rps, _ := jget(t, body, "totals.requests_per_second").(float64); rps <= 0 {
		t.Fatalf("requests_per_second = %v", rps)
	}
}

func TestAdminModels(t *testing.T) {
	e := adminEnv(t, envOptions{ids: []string{"a", "b"}, aliases: map[string][]string{"a": {"alias-a"}}})
	_, body := e.get("/admin/api/models")
	want(t, body, "models.0.id", "a")
	want(t, body, "models.0.aliases", "[alias-a]")
	want(t, body, "models.0.source", "config")
	want(t, body, "models.0.state", "unloaded")
	want(t, body, "models.0.is_default", true)
	want(t, body, "models.0.pinned", false)
	want(t, body, "models.0.error", "<nil>")
	want(t, body, "models.0.weights_bytes", testWeight)
	want(t, body, "models.0.footprint_bytes", testFootprint)
	want(t, body, "models.0.kv_budget_bytes", testKV)
	want(t, body, "models.0.overhead_bytes", testFootprint-testWeight-testKV)
	if seqs, _ := jget(t, body, "models.0.kv_sequences").(float64); seqs < 1 {
		t.Errorf("kv_sequences = %v", jget(t, body, "models.0.kv_sequences"))
	}
	want(t, body, "models.0.engine", "<nil>")
	want(t, body, "models.0.loaded_at", "<nil>")
	want(t, body, "models.1.aliases", "[]")
	e.post("/v1/chat/completions", `{"model":"a","messages":[{"role":"user","content":"x"}]}`, bearer("sk-api"))
	e.fake.Last("a").SendStats(wireStats(3))
	waitFor(t, "engine stats in admin", func() bool {
		_, b := e.get("/admin/api/models")
		return jget(t, b, "models.0.engine.running") == float64(3)
	})
	_, body = e.get("/admin/api/models")
	want(t, body, "models.0.state", "ready")
	want(t, body, "models.0.capabilities.chat_template", true)
	want(t, body, "models.0.capabilities.tool_calling", true)
	if s, _ := jget(t, body, "models.0.loaded_at").(string); s == "" {
		t.Fatal("loaded_at missing")
	}
	if mml, _ := jget(t, body, "models.0.max_model_len").(float64); mml != 32768 {
		t.Fatalf("max_model_len %v", mml)
	}
}

func TestAdminLoadUnloadPinDefault(t *testing.T) {
	e := adminEnv(t, envOptions{ids: []string{"a", "b"}})
	state := func(id string) string {
		_, b := e.get("/admin/api/models")
		for i := range 2 {
			if jget(t, b, "models."+string(rune('0'+i))+".id") == id {
				return jget(t, b, "models."+string(rune('0'+i))+".state").(string)
			}
		}
		return ""
	}
	resp, body := e.post("/admin/api/models/b/load", "")
	if resp.StatusCode != 202 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "state", "loading")
	waitFor(t, "b ready", func() bool { return state("b") == "ready" })
	if e.fake.Starts("a") != 0 {
		t.Fatal("load of b started a")
	}

	resp, body = e.post("/admin/api/models/b/pin", `{"pinned":true}`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "id", "b")
	want(t, body, "pinned", true)

	resp, body = e.post("/admin/api/models/b/default", "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "is_default", true)
	_, ov := e.get("/admin/api/overview")
	want(t, ov, "default_model", "b")

	resp, body = e.post("/admin/api/models/b/unload", `{"force":false}`)
	if resp.StatusCode != 202 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	waitFor(t, "b unloaded", func() bool { return state("b") == "unloaded" })
	resp, _ = e.post("/admin/api/models/b/unload", "")
	if resp.StatusCode != 202 {
		t.Fatalf("unload with empty body: %d", resp.StatusCode)
	}
	for _, p := range []string{"load", "unload", "pin", "default", "activate"} {
		if resp, body := e.post("/admin/api/models/ghost/"+p, "{}"); resp.StatusCode != 404 {
			t.Fatalf("%s ghost: %d %s", p, resp.StatusCode, body)
		} else {
			want(t, body, "error.code", "not_found")
		}
	}
	if resp, _ := e.post("/admin/api/models/b/pin", `{`); resp.StatusCode != 400 {
		t.Fatalf("bad body: %d", resp.StatusCode)
	}
}

func TestAdminForcedUnloadCancelsInFlight(t *testing.T) {
	e := adminEnv(t, envOptions{behavior: script(hangScript())})
	done := make(chan []byte, 1)
	go func() {
		_, body := e.post("/v1/chat/completions", chatBody(`"stream":true`), bearer("sk-api"))
		done <- body
	}()
	waitFor(t, "request in flight", func() bool { i, _ := e.srv.Manager.Get("m"); return i.Inflight == 1 })
	resp, _ := e.post("/admin/api/models/m/unload", `{"force":true}`)
	if resp.StatusCode != 202 {
		t.Fatalf("%d", resp.StatusCode)
	}
	body := <-done
	if !strings.Contains(string(body), `request_cancelled`) || !strings.HasSuffix(string(body), "data: [DONE]\n\n") {
		t.Fatalf("stream after forced unload: %s", body)
	}
	waitFor(t, "unloaded", func() bool { i, _ := e.srv.Manager.Get("m"); return i.State == "unloaded" })
}

func TestAdminActivate(t *testing.T) {
	e := adminEnv(t, envOptions{ids: []string{"a", "b"}, limit: 2*testFootprint + 1})
	e.post("/v1/chat/completions", `{"model":"a","messages":[{"role":"user","content":"x"}]}`, bearer("sk-api"))
	resp, body := e.post("/admin/api/models/b/activate", "")
	if resp.StatusCode != 202 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	waitFor(t, "b ready, a unloaded", func() bool {
		a, _ := e.srv.Manager.Get("a")
		b, _ := e.srv.Manager.Get("b")
		return b.State == "ready" && a.State == "unloaded" && b.IsDefault
	})
}

func TestAdminRescan(t *testing.T) {
	e := adminEnv(t, envOptions{})
	e.srv.Manager.Rescan() // models_dir is not configured: nothing changes
	resp, body := e.post("/admin/api/rescan", "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "added", "[]")
	want(t, body, "removed", "[]")

	dir := t.TempDir()
	d := adminEnv(t, envOptions{cfg: func(c *config.Config) { c.ModelsDir = []string{dir} }})
	mkModelDir(t, dir, "fresh")
	resp, body = d.post("/admin/api/rescan", "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "added", "[fresh]")
	_, models := d.get("/admin/api/models")
	want(t, models, "models.1.id", "fresh")
	want(t, models, "models.1.source", "discovered")
}

func TestAdminRequestsJournal(t *testing.T) {
	e := adminEnv(t, envOptions{})
	for range 3 {
		e.post("/v1/chat/completions", chatBody(`"stream":true`), bearer("sk-api"))
	}
	e.post("/v1/completions", `{"model":"m","prompt":"x"}`, bearer("sk-api"))
	_, body := e.get("/admin/api/requests?limit=3")
	if n := len(jget(t, body, "requests").([]any)); n != 3 {
		t.Fatalf("limit ignored: %d", n)
	}
	want(t, body, "requests.0.route", "completion")
	want(t, body, "requests.0.state", "done")
	want(t, body, "requests.0.model", "m")
	want(t, body, "requests.0.prompt_tokens", 5)
	want(t, body, "requests.0.cached_tokens", 3)
	want(t, body, "requests.0.completion_tokens", 2)
	want(t, body, "requests.0.finish_reason", "stop")
	want(t, body, "requests.0.error", "<nil>")
	want(t, body, "requests.1.route", "chat")
	want(t, body, "requests.1.stream", true)
	if id, _ := jget(t, body, "requests.1.id").(string); !strings.HasPrefix(id, "chatcmpl-") {
		t.Fatalf("id %q", id)
	}
	for _, k := range []string{"started_at", "queue_ms", "ttft_ms", "duration_ms", "tokens_per_second"} {
		if jget(t, body, "requests.0."+k) == nil {
			t.Errorf("field %s is null", k)
		}
	}
	if resp, _ := e.get("/admin/api/requests?limit=abc"); resp.StatusCode != 400 {
		t.Fatalf("bad limit: %d", resp.StatusCode)
	}
	if strings.Contains(string(body), "hi") && strings.Contains(string(body), "Hello") {
		t.Fatal("journal must not carry prompt or completion text")
	}
}

func TestAdminJournalShowsInflightFirstAndErrors(t *testing.T) {
	e := adminEnv(t, envOptions{behavior: script(hangScript())})
	e.post("/v1/chat/completions", `{"model":"ghost","messages":[{"role":"user","content":"x"}]}`, bearer("sk-api"))
	e.fire("/v1/chat/completions", chatBody(""), bearer("sk-api"))
	waitFor(t, "running request in journal", func() bool {
		_, body := e.get("/admin/api/requests")
		return jget(t, body, "requests.0.state") == "running" && jget(t, body, "requests.0.ttft_ms") != nil
	})
	_, body := e.get("/admin/api/requests")
	want(t, body, "requests.0.state", "running")
	want(t, body, "requests.1.state", "error")
	if msg, _ := jget(t, body, "requests.1.error").(string); msg == "" {
		t.Fatal("error message missing")
	}
	_, ov := e.get("/admin/api/overview")
	want(t, ov, "totals.errors_total", 1)
}

func readSSE(t *testing.T, resp *http.Response, n int) []sseFrame {
	t.Helper()
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 1<<20), 1<<20)
	var frames []sseFrame
	var cur sseFrame
	for sc.Scan() {
		line := sc.Text()
		switch {
		case strings.HasPrefix(line, "event: "):
			cur.event = strings.TrimPrefix(line, "event: ")
		case strings.HasPrefix(line, "data: "):
			cur.data = strings.TrimPrefix(line, "data: ")
		case line == "":
			frames = append(frames, cur)
			cur = sseFrame{}
			if len(frames) == n {
				return frames
			}
		}
	}
	t.Fatalf("stream ended after %d frames: %v", len(frames), sc.Err())
	return nil
}

type sseFrame struct{ event, data string }

func TestAdminEventsSnapshotAndModelChange(t *testing.T) {
	e := adminEnv(t, envOptions{})
	ctx, cancel := context.WithTimeout(context.Background(), testWait)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, e.as.URL+"/admin/api/events", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("%d %v", resp.StatusCode, resp.Header)
	}
	e.fire("/v1/chat/completions", chatBody(""), bearer("sk-api"))
	frames := readSSE(t, resp, 4)
	if frames[0].event != "snapshot" {
		t.Fatalf("first frame: %+v", frames[0])
	}
	want(t, []byte(frames[0].data), "overview.version", "test-1.2.3")
	want(t, []byte(frames[0].data), "models.0.id", "m")
	var sawModel bool
	for _, f := range frames {
		if f.event == "model" {
			sawModel = true
			want(t, []byte(f.data), "id", "m")
		}
	}
	if !sawModel {
		t.Fatalf("no model event in %+v", frames)
	}
}

func TestAdminSnapshotEveryInterval(t *testing.T) {
	e := adminEnv(t, envOptions{})
	ctx, cancel := context.WithTimeout(context.Background(), testWait)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, e.as.URL+"/admin/api/events", nil)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	start := time.Now()
	frames := readSSE(t, resp, 2)
	if frames[1].event != "snapshot" || time.Since(start) < 500*time.Millisecond {
		t.Fatalf("second snapshot after %v: %+v", time.Since(start), frames[1])
	}
}

func wireStats(running int) wire.Stats { return wire.Stats{Running: running} }

func TestAdminMemoryAndModelSwapFields(t *testing.T) {
	const swapLimit = 4096
	sys := enginetest.NewSystem(swapBase)
	e := adminEnv(t, envOptions{sys: sys, cfg: func(c *config.Config) { c.Memory.SwapLimit = swapLimit; c.Memory.RequireAvailable = false }})
	_, body := e.get("/admin/api/models")
	want(t, body, "models.0.footprint_actual_bytes", 0)
	want(t, body, "models.0.swapped_bytes", 0)
	want(t, body, "models.0.hard_limit_bytes", 0)
	e.post("/v1/chat/completions", chatBody(""), bearer("sk-api"))
	hold, err := e.srv.Manager.Acquire(context.Background(), "m")
	if err != nil {
		t.Fatal(err)
	}
	defer hold.Release()
	sys.SetSwapUsed(swapBase + 700)
	e.srv.Manager.PollSwap()
	e.fake.Last("m").SendStats(wire.Stats{FootprintBytes: 2500, SwappedBytes: 9})
	waitFor(t, "stats in overview", func() bool {
		_, b := e.get("/admin/api/models")
		v, _ := jget(t, b, "models.0.swapped_bytes").(float64)
		return v == 9
	})
	_, body = e.get("/admin/api/overview")
	want(t, body, "memory.swap_limit_bytes", swapLimit)
	want(t, body, "memory.engine_footprint_bytes", 2500)
	want(t, body, "memory.engine_swapped_bytes", 700)
	want(t, body, "memory.limit_bytes", 2*testFootprint+1)
	_, body = e.get("/admin/api/models")
	want(t, body, "models.0.footprint_actual_bytes", 2500)
	want(t, body, "models.0.swapped_bytes", 9)
	want(t, body, "models.0.hard_limit_bytes", testFootprint)
	want(t, body, "models.0.footprint_bytes", testFootprint)
}

func TestPinNeedsAnExplicitValue(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a"}})
	if resp, _ := e.post("/admin/api/models/a/pin", `{"pinned":true}`); resp.StatusCode != 200 {
		t.Fatalf("%d", resp.StatusCode)
	}
	for _, body := range []string{``, `{}`, `{"pin":false}`, `{"pinned":null}`} {
		resp, out := e.post("/admin/api/models/a/pin", body)
		if resp.StatusCode != 400 {
			t.Errorf("%q: %d %s", body, resp.StatusCode, out)
		}
		if info, _ := e.srv.Manager.Get("a"); !info.Pinned {
			t.Fatalf("%q silently unpinned the model", body)
		}
	}
	if resp, _ := e.post("/admin/api/models/a/pin", `{"pinned":false}`); resp.StatusCode != 200 {
		t.Fatalf("%d", resp.StatusCode)
	}
	if info, _ := e.srv.Manager.Get("a"); info.Pinned {
		t.Fatal("an explicit false must unpin")
	}
}
