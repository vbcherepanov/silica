package main

import (
	"bytes"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/server"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
)

func TestKeygenPrintsRandom32ByteHexKeys(t *testing.T) {
	code1, k1, _ := runCmd("keygen")
	code2, k2, _ := runCmd("keygen")
	re := regexp.MustCompile(`^[0-9a-f]{64}\n$`)
	if code1 != exitOK || code2 != exitOK || !re.MatchString(k1) || !re.MatchString(k2) || k1 == k2 {
		t.Fatalf("%q %q", k1, k2)
	}
	if _, out, _ := runCmd("help"); !strings.Contains(out, "silica keygen") {
		t.Fatal("usage does not mention keygen")
	}
}

func TestServeRejectsRemovedFlags(t *testing.T) {
	for _, f := range []string{"--tls-self-signed", "--admin-remote", "--admin-key=x", "--insecure-http"} {
		code, _, errOut := runCmd("serve", f)
		if code != exitUsage || !strings.Contains(errOut, "was removed") {
			t.Fatalf("%s: %d %q", f, code, errOut)
		}
	}
}

func testConfig(t *testing.T) config.Config {
	t.Helper()
	cfg := config.Default()
	cfg.Server.Port = 0
	dir := t.TempDir()
	cfg.Engine.CacheDir = filepath.Join(dir, "cache")
	cfg.Server.AdminSocket = filepath.Join(dir, "state", "admin.sock")
	return cfg
}

func TestListenCapsConnectionsAndRestrictsTheCacheDirectory(t *testing.T) {
	cfg := testConfig(t)
	cfg.Server.MaxConnections = 1
	if err := os.MkdirAll(cfg.Engine.CacheDir, 0o755); err != nil {
		t.Fatal(err)
	}
	var logs bytes.Buffer
	ln, err := listen(cfg, server.Transport{}, newTestLogger(&logs))
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	if info, _ := os.Stat(cfg.Engine.CacheDir); info.Mode().Perm()&0o077 != 0 {
		t.Fatalf("cache directory is accessible to others: %v", info.Mode().Perm())
	}
	if !strings.Contains(logs.String(), "cache directory was accessible") {
		t.Fatalf("no warning about the loose directory:\n%s", logs.String())
	}
}

func newTestLogger(w *bytes.Buffer) *slog.Logger { return slog.New(slog.NewJSONHandler(w, nil)) }

func TestServeRefusesAMemoryLimitAbovePhysicalMemory(t *testing.T) {
	if _, err := sysinfo.Detect(); err != nil {
		t.Skip("physical memory is not readable on this platform")
	}
	code, _, errOut := runCmd("serve", "--memory-limit", "99999GiB", "--port", "0")
	if code != exitUsage || !strings.Contains(errOut, "above the physical memory") {
		t.Fatalf("%d %q", code, errOut)
	}
}
