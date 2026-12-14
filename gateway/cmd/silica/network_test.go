package main

import (
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"io"
	stdlog "log"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/admin"
	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/security"
	"github.com/vbcherepanov/silica/gateway/internal/server"
	"github.com/vbcherepanov/silica/gateway/internal/tokens"
)

var key32 = strings.Repeat("k", 32)

func stateArgs(t *testing.T) (dir string, serveArgs []string) {
	t.Helper()
	dir = t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "models"), 0o700); err != nil {
		t.Fatal(err)
	}
	return dir, []string{"--admin-socket", filepath.Join(dir, "admin.sock"), "--cache-dir", filepath.Join(dir, "cache"), "--memory-limit", "8GiB", "--models-dir", filepath.Join(dir, "models")}
}

func TestServeRefusesEveryIncompleteNetworkSetup(t *testing.T) {
	dir, base := stateArgs(t)
	serve := func(extra ...string) (int, string) {
		code, _, errOut := runCmd(append(append([]string{"serve"}, base...), extra...)...)
		return code, errOut
	}
	for name, tc := range map[string]struct {
		args []string
		want []string
	}{
		"no certificate source": {[]string{"--host", "0.0.0.0", "--api-key", key32}, []string{"silica tls init", "no local CA", "server.tls.cert_file"}},
		"short config token":    {[]string{"--host", "0.0.0.0", "--api-key", "short"}, []string{"server.api_keys[0]", "silica keygen"}},
		"cert without key":      {[]string{"--tls-cert", "/c.pem"}, []string{"server.tls", "together"}},
		"key without cert":      {[]string{"--tls-key", "/k.pem"}, []string{"server.tls", "together"}},
		"unreadable pair":       {[]string{"--host", "0.0.0.0", "--api-key", key32, "--tls-cert", "/nope.crt", "--tls-key", "/nope.key"}, []string{"server.tls", "/nope.crt"}},
		"removed flag":          {[]string{"--insecure-http"}, []string{"removed", "TLS"}},
	} {
		t.Run(name, func(t *testing.T) {
			code, errOut := serve(tc.args...)
			if code != exitUsage {
				t.Fatalf("exit %d: %s", code, errOut)
			}
			for _, w := range tc.want {
				if !strings.Contains(errOut, w) {
					t.Errorf("message lacks %q: %s", w, errOut)
				}
			}
		})
	}
	if code, _, errOut := runCmd("tls", "init", "--state-dir", dir); code != exitOK {
		t.Fatalf("%d %s", code, errOut)
	}
	code, errOut := serve("--host", "0.0.0.0")
	if code != exitUsage || !strings.Contains(errOut, "silica token create") {
		t.Fatalf("a network bind without tokens: %d %s", code, errOut)
	}
	code, errOut = serve("--host", "0.0.0.0", "--tls-cert", filepath.Join(dir, "x.crt"), "--tls-key", filepath.Join(dir, "x.key"))
	if code != exitUsage || !strings.Contains(errOut, "x.crt") {
		t.Fatalf("operator pair wins over the CA and must be loadable: %d %s", code, errOut)
	}
	badMin := t.TempDir()
	if err := os.WriteFile(filepath.Join(badMin, "c.yaml"), []byte("server: {tls: {min_version: \"1.1\"}}\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if code, errOut := serve("--config", filepath.Join(badMin, "c.yaml")); code != exitUsage || !strings.Contains(errOut, "min_version") {
		t.Fatalf("%d %s", code, errOut)
	}
}

func TestTLSCommands(t *testing.T) {
	dir := t.TempDir()
	if code, _, errOut := runCmd("tls", "status", "--state-dir", dir); code != exitFailure || !strings.Contains(errOut, "no local CA") {
		t.Fatalf("%d %s", code, errOut)
	}
	if code, _, _ := runCmd("tls", "ca", "--state-dir", dir); code != exitFailure {
		t.Fatalf("ca before init: %d", code)
	}
	code, out, errOut := runCmd("tls", "init", "--state-dir", dir, "--name", "silica.test", "--ip", "192.0.2.10")
	if code != exitOK {
		t.Fatalf("%d %s", code, errOut)
	}
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) < 4 || lines[0] != "ca_certificate: "+security.CACertPath(dir) || !regexp.MustCompile(`^ca_sha256: ([0-9A-F]{2}:){31}[0-9A-F]{2}$`).MatchString(lines[1]) {
		t.Fatalf("output:\n%s", out)
	}
	if !strings.Contains(out, "silica.test") || !strings.Contains(out, "192.0.2.10") || !strings.Contains(out, "server_valid_until:") {
		t.Fatalf("SANs missing:\n%s", out)
	}
	code, pemOut, _ := runCmd("tls", "ca", "--state-dir", dir)
	if code != exitOK || !strings.HasPrefix(pemOut, "-----BEGIN CERTIFICATE-----") || strings.Contains(pemOut, "PRIVATE") {
		t.Fatalf("%d %q", code, pemOut)
	}
	code, status, _ := runCmd("tls", "status", "--state-dir", dir)
	if code != exitOK || !strings.Contains(status, "ca_sha256: ") || !strings.Contains(status, "server_names:") || strings.Contains(status, "warning:") {
		t.Fatalf("%d %s", code, status)
	}
	if code, _, _ := runCmd("tls"); code != exitUsage {
		t.Fatalf("%d", code)
	}
	if code, _, _ := runCmd("tls", "bogus"); code != exitUsage {
		t.Fatalf("%d", code)
	}
}

func TestNetworkServerSpeaksTLSOnlyToClientsThatTrustTheCAAndNeedsATokenEverywhere(t *testing.T) {
	root := t.TempDir()
	state := filepath.Join(root, "state")
	if code, _, errOut := runCmd("tls", "init", "--state-dir", state, "--name", "silica.test"); code != exitOK {
		t.Fatalf("%s", errOut)
	}
	code, out, errOut := runCmd("token", "create", "--state-dir", state, "--socket", filepath.Join(root, "none.sock"), "--label", "laptop", "--models", "m")
	if code != exitOK || !strings.Contains(errOut, "editing") {
		t.Fatalf("%d %s", code, errOut)
	}
	secret := strings.SplitN(out, "\n", 2)[0]
	if !tokens.WellFormed(secret) {
		t.Fatalf("not a token: %q", secret)
	}

	cfg := config.Default()
	cfg.Server.Host = "0.0.0.0"
	cfg.Server.Port = 0
	cfg.Server.AdminSocket = filepath.Join(state, "admin.sock")
	cfg.Engine.CacheDisk = 0
	cfg.Engine.CacheDir = filepath.Join(root, "cache")
	cfg.Models = []config.Model{{ID: "m", Path: writeModel(t, root, "m"), Source: config.SourceConfig}, {ID: "other", Path: writeModel(t, root, "other"), Source: config.SourceConfig}}
	log := slog.New(slog.DiscardHandler)
	tr, err := buildTransport(cfg, log)
	if err != nil || tr.Mode != server.ModeLocalCA {
		t.Fatalf("%v %v", tr, err)
	}
	srv, err := server.New(server.Options{Config: cfg, Version: "t", MemoryLimit: 64 << 30, Launcher: enginetest.NewSupervisor(t, enginetest.New(nil)), Transport: tr, Log: log})
	if err != nil {
		t.Fatal(err)
	}
	ln, err := listen(cfg, tr, log)
	if err != nil {
		t.Fatal(err)
	}
	httpSrv := &http.Server{Handler: srv.Handler, ReadHeaderTimeout: time.Second, ErrorLog: stdlog.New(io.Discard, "", 0)}
	go httpSrv.Serve(ln) //nolint:errcheck // returns ErrServerClosed on Close
	t.Cleanup(func() { _ = httpSrv.Close() })

	caPEM, err := os.ReadFile(security.CACertPath(state))
	if err != nil {
		t.Fatal(err)
	}
	pool := x509.NewCertPool()
	if !pool.AppendCertsFromPEM(caPEM) {
		t.Fatal("bad CA PEM")
	}
	port := ln.Addr().(*net.TCPAddr).Port
	client := func(roots *x509.CertPool) *http.Client {
		return &http.Client{Timeout: 5 * time.Second, Transport: &http.Transport{
			DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
				return (&net.Dialer{}).DialContext(ctx, "tcp", net.JoinHostPort("127.0.0.1", strconv.Itoa(port)))
			},
			TLSClientConfig: &tls.Config{RootCAs: roots, ServerName: "silica.test"},
		}}
	}
	get := func(c *http.Client, path, token, host string) int {
		t.Helper()
		req, err := http.NewRequest(http.MethodGet, "https://silica.test"+path, nil)
		if err != nil {
			t.Fatal(err)
		}
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
		if host != "" {
			req.Host = host
		}
		resp, err := c.Do(req)
		if err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		defer resp.Body.Close()
		if path == "/health" && resp.Header.Get("Strict-Transport-Security") == "" {
			t.Fatal("HSTS missing")
		}
		return resp.StatusCode
	}
	good := client(pool)
	for path, want := range map[string]int{"/health": 200} {
		if got := get(good, path, "", ""); got != want {
			t.Errorf("%s: %d", path, got)
		}
	}
	if got := get(good, "/v1/models", "", ""); got != 401 {
		t.Errorf("no token: %d", got)
	}
	if got := get(good, "/version", "", ""); got != 401 {
		t.Errorf("version without token: %d", got)
	}
	if got := get(good, "/v1/models", secret, ""); got != 200 {
		t.Errorf("token: %d", got)
	}
	if got := get(good, "/v1/models", secret, "evil.example"); got != 403 {
		t.Errorf("foreign Host: %d", got)
	}
	if _, err := client(x509.NewCertPool()).Get("https://silica.test/health"); err == nil {
		t.Fatal("a client without the CA connected")
	}
	plain, err := (&http.Client{Timeout: 2 * time.Second}).Get("http://" + net.JoinHostPort("127.0.0.1", strconv.Itoa(port)) + "/health")
	if err == nil {
		defer plain.Body.Close()
		if plain.StatusCode == 200 {
			t.Fatal("plain HTTP is served on a network bind")
		}
	}
}

func TestTokenCommandsOnTheStateFile(t *testing.T) {
	state := t.TempDir()
	sock := filepath.Join(state, "none.sock")
	tok := func(args ...string) (int, string, string) {
		return runCmd(append([]string{"token"}, append(args, "--state-dir", state, "--socket", sock)...)...)
	}
	if code, _, errOut := tok("create"); code != exitFailure || !strings.Contains(errOut, "label") {
		t.Fatalf("%d %s", code, errOut)
	}
	if code, _, errOut := tok("create", "--label", "x", "--expires", "soon"); code != exitFailure || !strings.Contains(errOut, "expires_in") {
		t.Fatalf("%d %s", code, errOut)
	}
	code, out, errOut := tok("create", "--label", "ci", "--models", "a,b", "--expires", "90d", "--rate", "30/min", "--max-parallel", "2", "--cidr", "10.0.0.0/8", "--cidr", "192.168.1.5")
	if code != exitOK {
		t.Fatalf("%d %s", code, errOut)
	}
	lines := strings.Split(strings.TrimSpace(out), "\n")
	if len(lines) != 2 || !tokens.WellFormed(lines[0]) || !strings.HasPrefix(lines[1], "id: tk_") {
		t.Fatalf("stdout must be the token and the id only:\n%s", out)
	}
	id := strings.TrimPrefix(lines[1], "id: ")
	raw, err := os.ReadFile(filepath.Join(state, tokens.FileName))
	if err != nil || strings.Contains(string(raw), lines[0]) {
		t.Fatalf("the token file must exist and hold no secret: %v", err)
	}
	code, list, _ := tok("list")
	for _, want := range []string{id, "ci", "active", "a,b", "30/min", "10.0.0.0/8,192.168.1.5"} {
		if code != exitOK || !strings.Contains(list, want) {
			t.Fatalf("list lacks %q:\n%s", want, list)
		}
	}
	code, rot, _ := tok("rotate", id, "--overlap", "10m")
	rl := strings.Split(strings.TrimSpace(rot), "\n")
	if code != exitOK || rl[0] == lines[0] || !tokens.WellFormed(rl[0]) {
		t.Fatalf("%d %s", code, rot)
	}
	if code, _, errOut := tok("rotate", id, "--overlap", "48h"); code != exitFailure || !strings.Contains(errOut, "overlap") {
		t.Fatalf("%d %s", code, errOut)
	}
	if code, out, _ := tok("revoke", id); code != exitOK || !strings.Contains(out, "revoked: "+id) {
		t.Fatalf("%d %s", code, out)
	}
	if _, list, _ := tok("list"); !strings.Contains(list, "revoked") {
		t.Fatalf("%s", list)
	}
	if code, _, errOut := tok("revoke", "tk_missing"); code != exitFailure || !strings.Contains(errOut, "not found") {
		t.Fatalf("%d %s", code, errOut)
	}
	if code, _, _ := tok("bogus"); code != exitUsage {
		t.Fatalf("%d", code)
	}
	if code, _, _ := tok("revoke"); code != exitUsage {
		t.Fatalf("revoke needs an id: %d", code)
	}
}

func TestTokenCommandsThroughTheAdminSocket(t *testing.T) {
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
	cfg.Server.APIKeys = []string{"sk-config"}
	cfg.Server.APIKeyLabels = map[string]string{"sk-config": "ide"}
	cfg.Models = []config.Model{{ID: "m", Path: writeModel(t, root, "m"), Source: config.SourceConfig}}
	srv, err := server.New(server.Options{Config: cfg, Version: "t", MemoryLimit: 64 << 30, Launcher: enginetest.NewSupervisor(t, enginetest.New(nil)), Log: slog.New(slog.DiscardHandler)})
	if err != nil {
		t.Fatal(err)
	}
	adminLn, err := listenAdmin(cfg, slog.New(slog.DiscardHandler))
	if err != nil {
		t.Fatal(err)
	}
	httpSrv := &http.Server{Handler: srv.AdminHandler, ReadHeaderTimeout: time.Second}
	go httpSrv.Serve(adminLn) //nolint:errcheck // returns ErrServerClosed on Close
	t.Cleanup(func() { _ = httpSrv.Close() })

	tok := func(args ...string) (int, string, string) {
		return runCmd(append([]string{"token"}, append(args, "--socket", sock, "--state-dir", filepath.Join(root, "unused"))...)...)
	}
	if code, _, errOut := tok("create", "--label", "x", "--models", "nope"); code != exitFailure || !strings.Contains(errOut, "models[0]") {
		t.Fatalf("an unknown model must be refused by the gateway: %d %s", code, errOut)
	}
	code, out, errOut := tok("create", "--label", "laptop", "--models", "m")
	if code != exitOK || strings.Contains(errOut, "editing") {
		t.Fatalf("%d %s", code, errOut)
	}
	secret, id := strings.Split(out, "\n")[0], strings.TrimPrefix(strings.Split(out, "\n")[1], "id: ")
	code, list, _ := tok("list")
	if code != exitOK || !strings.Contains(list, id) || !strings.Contains(list, "config") || !strings.Contains(list, "ide") {
		t.Fatalf("%s", list)
	}
	_ = secret
	rec := &bytes.Buffer{}
	status, err := adminRequest(context.Background(), sock, http.MethodGet, "/admin/api/tokens", "", rec)
	if err != nil || status != 200 {
		t.Fatal(err, status)
	}
	var got admin.TokenList
	if err := json.Unmarshal(rec.Bytes(), &got); err != nil || len(got.Tokens) != 1 || len(got.ConfigTokens) != 1 {
		t.Fatalf("%v %s", err, rec)
	}
	if code, _, errOut := tok("revoke", got.ConfigTokens[0].ID); code != exitFailure || !strings.Contains(errOut, "read-only") {
		t.Fatalf("%d %s", code, errOut)
	}
	if code, _, _ := tok("rotate", id, "--overlap", "1m"); code != exitOK {
		t.Fatalf("rotate: %d", code)
	}
	if code, out, _ := tok("revoke", id); code != exitOK || !strings.Contains(out, id) {
		t.Fatalf("%d %s", code, out)
	}
	if code, _, errOut := tok("rotate", id); code != exitFailure || !strings.Contains(errOut, "revoked") {
		t.Fatalf("%d %s", code, errOut)
	}
}
