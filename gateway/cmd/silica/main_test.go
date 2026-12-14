package main

import (
	"bytes"
	"context"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/server"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func runCmd(args ...string) (int, string, string) {
	var out, errb bytes.Buffer
	code := run(args, &out, &errb)
	return code, out.String(), errb.String()
}

func TestVersionAndUsage(t *testing.T) {
	if code, out, _ := runCmd("version"); code != exitOK || strings.TrimSpace(out) != version {
		t.Fatalf("%d %q", code, out)
	}
	if code, _, errOut := runCmd(); code != exitUsage || !strings.Contains(errOut, "silica serve") {
		t.Fatalf("%d %q", code, errOut)
	}
	if code, _, errOut := runCmd("bogus"); code != exitUsage || !strings.Contains(errOut, "bogus") {
		t.Fatalf("%d %q", code, errOut)
	}
	if code, out, _ := runCmd("help"); code != exitOK || !strings.Contains(out, "silica models") {
		t.Fatalf("%d %q", code, out)
	}
}

func writeModel(t *testing.T, root, name string) string {
	t.Helper()
	dir := filepath.Join(root, name)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte("{}"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "w.safetensors"), make([]byte, 1024), 0o600); err != nil {
		t.Fatal(err)
	}
	return dir
}

func TestModelsCommand(t *testing.T) {
	root := t.TempDir()
	dir := writeModel(t, root, "qwen")
	writeModel(t, root, "found-in-dir")
	cfgPath := filepath.Join(root, "silica.yaml")
	yaml := "memory: {limit: 40GiB}\nmodels_dir: [" + root + "]\nmodels:\n  - id: qwen3\n    path: " + dir + "\n    aliases: [gpt-4o-mini]\n    kv_budget: 1GiB\n"
	if err := os.WriteFile(cfgPath, []byte(yaml), 0o600); err != nil {
		t.Fatal(err)
	}
	code, out, errOut := runCmd("models", "--config", cfgPath)
	if code != exitOK {
		t.Fatalf("%d %s", code, errOut)
	}
	for _, want := range []string{"qwen3", "config", "[gpt-4o-mini]", "found-in-dir", "discovered", "FOOTPRINT"} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
}

func TestInvalidConfigExitsWithFieldName(t *testing.T) {
	cfgPath := filepath.Join(t.TempDir(), "bad.yaml")
	if err := os.WriteFile(cfgPath, []byte("server: {port: 99999}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{{"serve", "--config", cfgPath}, {"models", "--config", cfgPath}} {
		code, _, errOut := runCmd(args...)
		if code != exitUsage || !strings.Contains(errOut, "server.port") {
			t.Fatalf("%v: %d %q", args, code, errOut)
		}
	}
	if code, _, _ := runCmd("serve", "--no-such-flag"); code != exitUsage {
		t.Fatalf("bad flag: %d", code)
	}
	if code, _, errOut := runCmd("serve", "--log-level", "loud", "--memory-limit", "1GiB"); code != exitUsage || !strings.Contains(errOut, "log level") {
		t.Fatalf("bad level: %d %q", code, errOut)
	}
}

func TestGracefulShutdownDrainsInFlightRequests(t *testing.T) {
	root := t.TempDir()
	cfg := config.Default()
	cfg.Engine.CacheDisk = 0
	cfg.Server.AdminSocket = filepath.Join(root, "state", "admin.sock")
	cfg.Engine.CacheDir = filepath.Join(root, "cache")
	cfg.Models = []config.Model{{ID: "m", Path: writeModel(t, root, "m"), Source: config.SourceConfig}}
	fake := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			sc := enginetest.TextScript("a", "b")
			sc.Steps[1].Delay = 400 * time.Millisecond
			return sc
		}}
	})
	srv, err := server.New(server.Options{
		Config: cfg, Version: "t", MemoryLimit: 64 << 30, Launcher: enginetest.NewSupervisor(t, fake), Log: slog.New(slog.DiscardHandler),
	})
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	result := make(chan error, 1)
	go func() { result <- serveUntilSignal(srv, ln, nil, slog.New(slog.DiscardHandler)) }()

	base := "http://" + ln.Addr().String()
	waitHealthy(t, base)
	body := make(chan string, 1)
	go func() {
		resp, err := http.Post(base+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			body <- "error: " + err.Error()
			return
		}
		defer resp.Body.Close()
		data, _ := io.ReadAll(resp.Body)
		body <- string(data)
	}()
	deadline := time.Now().Add(5 * time.Second)
	for info, _ := srv.Manager.Get("m"); info.Inflight == 0; info, _ = srv.Manager.Get("m") {
		if time.Now().After(deadline) {
			t.Fatal("request never started")
		}
		time.Sleep(5 * time.Millisecond)
	}
	if err := syscall.Kill(os.Getpid(), syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-result:
		if err != nil {
			t.Fatalf("shutdown error: %v", err)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("shutdown did not finish")
	}
	if got := <-body; !strings.HasSuffix(got, "data: [DONE]\n\n") || !strings.Contains(got, `"finish_reason":"stop"`) {
		t.Fatalf("in-flight request was not completed: %q", got)
	}
	select {
	case <-fake.Last("m").Done():
	default:
		t.Fatal("engine still running after shutdown")
	}
	if _, err := http.Get(base + "/health"); err == nil {
		t.Fatal("server still accepting connections")
	}
}

func waitHealthy(t *testing.T, base string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	for ctx.Err() == nil {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/health", nil)
		if err != nil {
			t.Fatal(err)
		}
		if resp, err := http.DefaultClient.Do(req); err == nil {
			resp.Body.Close()
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("server did not become healthy")
}

// A configuration that was never Normalize()d still holds "~" paths. Building a server from it must not
// create a directory named "~" (or anything else) under the working directory.
func TestUnnormalizedConfigCreatesNothingInTheWorkingDirectory(t *testing.T) {
	list := func() []string {
		entries, err := os.ReadDir(".")
		if err != nil {
			t.Fatal(err)
		}
		names := make([]string, len(entries))
		for i, e := range entries {
			names[i] = e.Name()
		}
		return names
	}
	before := list()
	root := t.TempDir()
	cfg := config.Default()
	cfg.Engine.CacheDisk = 0
	cfg.Models = []config.Model{{ID: "m", Path: writeModel(t, root, "m"), Source: config.SourceConfig}}
	srv, err := server.New(server.Options{
		Config: cfg, Version: "t", MemoryLimit: 64 << 30, Launcher: enginetest.NewSupervisor(t, enginetest.New(nil)), Log: slog.New(slog.DiscardHandler),
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := srv.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if after := list(); !slices.Equal(before, after) {
		t.Fatalf("working directory changed: before %v, after %v", before, after)
	}
}
