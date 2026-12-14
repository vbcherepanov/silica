package main

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/server"
)

// stopSignalWriter cancels its context once the body shows the first SSE snapshot frame.
type stopSignalWriter struct {
	buf    bytes.Buffer
	cancel context.CancelFunc
}

func (w *stopSignalWriter) Write(p []byte) (int, error) {
	n, err := w.buf.Write(p)
	if strings.Contains(w.buf.String(), "event: snapshot\n") && strings.HasSuffix(w.buf.String(), "\n\n") {
		w.cancel()
	}
	return n, err
}

func TestAdminSocketEndToEndWithTheAdminSubcommand(t *testing.T) {
	root := t.TempDir()
	sockDir, err := os.MkdirTemp("/tmp", "sil")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(sockDir) })
	sock := filepath.Join(sockDir, "run", "admin.sock")

	cfg := config.Default()
	cfg.Engine.CacheDisk = 0
	cfg.Server.AdminSocket = sock
	cfg.Models = []config.Model{{ID: "m", Path: writeModel(t, root, "m"), Source: config.SourceConfig}}
	srv, err := server.New(server.Options{
		Config: cfg, Version: "t", MemoryLimit: 64 << 30, Launcher: enginetest.NewSupervisor(t, enginetest.New(nil)), Log: slog.New(slog.DiscardHandler),
	})
	if err != nil {
		t.Fatal(err)
	}
	log := slog.New(slog.DiscardHandler)
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	adminLn, err := listenAdmin(cfg, log)
	if err != nil {
		t.Fatal(err)
	}
	result := make(chan error, 1)
	go func() { result <- serveUntilSignal(srv, ln, adminLn, log) }()

	code, out, errOut := runCmd("admin", "--socket", sock, "overview")
	if code != exitOK || !strings.Contains(out, `"version":"t"`) {
		t.Fatalf("overview: %d %q %q", code, out, errOut)
	}
	if code, out, _ := runCmd("admin", "--socket", sock, "/metrics"); code != exitOK || !strings.Contains(out, "silica:") {
		t.Fatalf("metrics: %d %q", code, out)
	}
	if code, out, _ := runCmd("admin", "--socket", sock, "--method", "POST", "--data", `{"pinned":true}`, "models/m/pin"); code != exitOK || !strings.Contains(out, `"m"`) {
		t.Fatalf("pin: %d %q", code, out)
	}
	if code, _, errOut := runCmd("admin", "--socket", sock, "nope"); code != exitFailure || !strings.Contains(errOut, "404") {
		t.Fatalf("unknown route must fail: %d %q", code, errOut)
	}
	if code, _, _ := runCmd("admin", "--socket", filepath.Join(sockDir, "missing.sock"), "overview"); code != exitFailure {
		t.Fatalf("no gateway: %d", code)
	}
	if code, _, _ := runCmd("admin"); code != exitUsage {
		t.Fatalf("missing route: %d", code)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	w := &stopSignalWriter{cancel: cancel}
	status, err := adminRequest(ctx, sock, "GET", "/admin/api/events", "", w)
	if status != 200 || !errors.Is(err, context.Canceled) || !strings.Contains(w.buf.String(), "event: snapshot") {
		t.Fatalf("event stream over the socket without a ticket: %d %v %q", status, err, w.buf.String())
	}

	if err := syscall.Kill(os.Getpid(), syscall.SIGTERM); err != nil {
		t.Fatal(err)
	}
	select {
	case err := <-result:
		if err != nil {
			t.Fatalf("shutdown: %v", err)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("shutdown did not finish")
	}
	if _, err := os.Lstat(sock); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("the socket must be removed on shutdown: %v", err)
	}
}

func TestAdminRoute(t *testing.T) {
	for in, want := range map[string]string{"overview": "/admin/api/overview", "models/m/pin": "/admin/api/models/m/pin", "/metrics": "/metrics", "/admin/api/events": "/admin/api/events"} {
		if got := adminRoute(in); got != want {
			t.Errorf("adminRoute(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestListenAdminCanBeDisabled(t *testing.T) {
	cfg := config.Default()
	cfg.Server.AdminSocket = ""
	ln, err := listenAdmin(cfg, slog.New(slog.DiscardHandler))
	if ln != nil || err != nil {
		t.Fatalf("%v %v", ln, err)
	}
}
