package server_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/live"
	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/server"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	gib        = int64(1) << 30
	testWait   = 10 * time.Second
	testWeight = gib
	testKV     = gib
)

// testVolumeBytes is the size of the volume the test server sees: 1% of it is the fixed hub.min_free default.
const testVolumeBytes = 100 * gib

var testFootprint = models.Footprint(testWeight, testKV)

// testElastic is what an idle chat model reserves: weights, scratch, process overhead and headroom.
var testElastic = models.Footprint(testWeight, 0) + models.ElasticHeadroomBytes

type envOptions struct {
	ids      []string
	aliases  map[string][]string
	limit    int64
	behavior func(engine.Spec) enginetest.Behavior
	cfg      func(*config.Config)
	sys      *enginetest.System
	logOut   io.Writer
	// mediaMax caps the total size of the gateway-written files per engine; 0 means no cap.
	mediaMax int64
	// prober answers the model probes; nil means no probing.
	prober models.Prober
	// physical is the physical memory of the machine the server sees (default 64 GiB) and volume the size of
	// the volume its models directory is on (default testVolumeBytes).
	physical, volume int64
	// liveClock and liveTiming replace the clock and the timeouts of the live transcription sockets.
	liveClock  live.Clock
	liveTiming live.Timing
}

type env struct {
	t    *testing.T
	fake *enginetest.Fake
	srv  *server.Server
	ts   *httptest.Server
	as   *httptest.Server
	cfg  config.Config
	root string
	// engineID is the identity of the installed engine the response cache keys on; setEngine changes it.
	engineID atomic.Pointer[string]
	// enginePython is the interpreter the response cache last asked the engine identity for.
	enginePython atomic.Pointer[string]
}

func (e *env) setEngine(id string) { e.engineID.Store(&id) }

func mkModelDir(t testing.TB, root, name string) string {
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
	if err := f.Truncate(testWeight); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return dir
}

func newEnv(t *testing.T, o envOptions) *env {
	t.Helper()
	if len(o.ids) == 0 {
		o.ids = []string{"m"}
	}
	if o.limit == 0 {
		o.limit = 2*testFootprint + 1
	}
	root := t.TempDir()
	cfg := config.Default()
	cfg.Swap.MinResident = 0
	cfg.Engine.Defaults.KVBudget = config.Size(testKV)
	cfg.Engine.CacheDisk = 0
	cfg.Server.AdminSocket = filepath.Join(root, "state", "admin.sock")
	for _, id := range o.ids {
		cfg.Models = append(cfg.Models, config.Model{ID: id, Path: mkModelDir(t, root, id), Aliases: o.aliases[id], Source: config.SourceConfig})
	}
	if o.cfg != nil {
		o.cfg(&cfg)
	}
	fake := enginetest.New(o.behavior)
	var system sysinfo.System
	if o.sys != nil {
		system = o.sys
	}
	// The models volume is a fixed 100 GiB, so that what follows from its size does not depend on the disk the
	// tests run on.
	if o.volume == 0 {
		o.volume = testVolumeBytes
	}
	if o.physical == 0 {
		o.physical = 64 * gib
	}
	disk := func(string) (sysinfo.DiskSpace, error) {
		return sysinfo.DiskSpace{TotalBytes: o.volume, FreeBytes: o.volume}, nil
	}
	e := &env{t: t, fake: fake, cfg: cfg, root: root}
	e.setEngine("engine-1")
	srv, err := server.New(server.Options{System: system, Disk: disk,
		EngineIdentity: func(python string) (string, error) {
			e.enginePython.Store(&python)
			return *e.engineID.Load(), nil
		},
		Config: cfg, Version: "test-1.2.3", MemoryLimit: o.limit, Host: sysinfo.Host{Chip: "Test Chip", MemoryTotalBytes: o.physical},
		Launcher: supervisorFor(t, fake, o.mediaMax), Prober: o.prober, Log: logger(o.logOut),
		LiveClock: o.liveClock, LiveTiming: o.liveTiming,
	})
	if err != nil {
		t.Fatal(err)
	}
	srv.Start()
	ts := httptest.NewServer(srv.Handler)
	as := httptest.NewServer(srv.AdminHandler)
	e.srv, e.ts, e.as = srv, ts, as
	t.Cleanup(func() {
		ts.CloseClientConnections()
		as.CloseClientConnections()
		srv.BeginShutdown()
		ts.Close()
		as.Close()
		ctx, cancel := context.WithTimeout(context.Background(), testWait)
		defer cancel()
		if err := srv.Close(ctx); err != nil {
			t.Errorf("close: %v", err)
		}
		if err := srv.Manager.CheckInvariant(); err != nil {
			t.Error(err)
		}
	})
	return e
}

func supervisorFor(t testing.TB, fake *enginetest.Fake, mediaMax int64) models.Launcher {
	t.Helper()
	if mediaMax <= 0 {
		return enginetest.NewSupervisor(t, fake)
	}
	store, err := media.NewStore(filepath.Join(t.TempDir(), "media"), mediaMax, nil)
	if err != nil {
		t.Fatal(err)
	}
	return enginetest.NewSupervisor(t, fake, func(o *engine.Options) { o.Media = store })
}

type reqOpt func(*http.Request)

func bearer(key string) reqOpt {
	return func(r *http.Request) { r.Header.Set("Authorization", "Bearer "+key) }
}

// tcpHeader marks a request that must go to the TCP listener even when the route normally lives on the admin socket.
const tcpHeader = "X-Test-TCP"

// onTCP sends the request to the TCP listener.
func onTCP() reqOpt { return header(tcpHeader, "1") }

// baseFor picks the listener that serves the path: admin routes and /metrics live on the admin socket only.
func (e *env) baseFor(path string) string {
	if strings.HasPrefix(path, "/admin/api") || strings.HasPrefix(path, "/metrics") {
		return e.as.URL
	}
	return e.ts.URL
}

func (e *env) do(method, path, body string, opts ...reqOpt) (*http.Response, []byte) {
	e.t.Helper()
	req, err := http.NewRequest(method, e.baseFor(path)+path, strings.NewReader(body))
	if err != nil {
		e.t.Fatal(err)
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	for _, o := range opts {
		o(req)
	}
	if req.Header.Get(tcpHeader) != "" {
		req.Header.Del(tcpHeader)
		req.URL, err = req.URL.Parse(e.ts.URL + path)
		if err != nil {
			e.t.Fatal(err)
		}
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		e.t.Fatal(err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		e.t.Fatal(err)
	}
	return resp, data
}

func (e *env) post(path, body string, opts ...reqOpt) (*http.Response, []byte) {
	e.t.Helper()
	return e.do(http.MethodPost, path, body, opts...)
}

func (e *env) get(path string, opts ...reqOpt) (*http.Response, []byte) {
	e.t.Helper()
	return e.do(http.MethodGet, path, "", opts...)
}

// jget walks a decoded JSON document by a dotted path ("choices.0.message.content").
func jget(t *testing.T, body []byte, path string) any {
	t.Helper()
	var v any
	if err := json.Unmarshal(body, &v); err != nil {
		t.Fatalf("invalid JSON %q: %v", body, err)
	}
	return jwalk(t, v, path)
}

func jwalk(t *testing.T, v any, path string) any {
	t.Helper()
	if path == "" {
		return v
	}
	for _, key := range strings.Split(path, ".") {
		switch node := v.(type) {
		case map[string]any:
			v = node[key]
		case []any:
			i, err := strconv.Atoi(key)
			if err != nil || i >= len(node) {
				t.Fatalf("path %q: bad index %q in %v", path, key, node)
			}
			v = node[i]
		default:
			return nil
		}
	}
	return v
}

func want(t *testing.T, body []byte, path string, expected any) {
	t.Helper()
	got := jget(t, body, path)
	if f, ok := got.(float64); ok {
		got = strconv.FormatFloat(f, 'f', -1, 64)
	}
	if fmt.Sprint(got) != fmt.Sprint(expected) {
		t.Fatalf("%s = %v (%T), want %v\nbody: %s", path, got, got, expected, body)
	}
}

func chatBody(extra string) string {
	body := `{"model":"m","messages":[{"role":"user","content":"hi"}]`
	if extra != "" {
		body += "," + extra
	}
	return body + "}"
}

// sseEvents splits an SSE body into its data payloads and checks the framing.
func sseEvents(t *testing.T, body []byte) []string {
	t.Helper()
	text := string(body)
	if !strings.HasSuffix(text, "\n\n") {
		t.Fatalf("SSE body must end with a blank line: %q", text)
	}
	var out []string
	for _, block := range strings.Split(strings.TrimSuffix(text, "\n\n"), "\n\n") {
		if !strings.HasPrefix(block, "data: ") || strings.Contains(block, "\n") {
			t.Fatalf("bad SSE block %q in %q", block, text)
		}
		out = append(out, strings.TrimPrefix(block, "data: "))
	}
	return out
}

func script(sc enginetest.Script) func(engine.Spec) enginetest.Behavior {
	return func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script { return sc }}
	}
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(testWait)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

// fire sends a request in the background and ignores the outcome; the test asserts on server state.
func (e *env) fire(path, body string, opts ...reqOpt) {
	req, err := http.NewRequest(http.MethodPost, e.ts.URL+path, strings.NewReader(body))
	if err != nil {
		return
	}
	for _, o := range opts {
		o(req)
	}
	go func() {
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			return // the server may be closed while the request hangs on purpose
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
	}()
}

func logger(w io.Writer) *slog.Logger {
	if w == nil {
		return slog.New(slog.DiscardHandler)
	}
	return slog.New(slog.NewJSONHandler(w, nil))
}

func header(key, value string) reqOpt {
	return func(r *http.Request) { r.Header.Set(key, value) }
}
