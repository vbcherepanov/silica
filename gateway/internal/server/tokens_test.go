package server_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/admin"
	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/security"
	"github.com/vbcherepanov/silica/gateway/internal/server"
	"github.com/vbcherepanov/silica/gateway/internal/tokens"
)

type created struct{ secret, id string }

func (e *env) mkToken(body string) created {
	e.t.Helper()
	resp, raw := e.post("/admin/api/tokens", body)
	if resp.StatusCode != 201 {
		e.t.Fatalf("create token: %d %s", resp.StatusCode, raw)
	}
	var out admin.TokenCreated
	if err := json.Unmarshal(raw, &out); err != nil {
		e.t.Fatal(err)
	}
	return created{secret: out.Token, id: out.Info.ID}
}

func errCode(t *testing.T, body []byte) string {
	t.Helper()
	var eb struct{ Error struct{ Code string } }
	if err := json.Unmarshal(body, &eb); err != nil {
		t.Fatalf("%v: %s", err, body)
	}
	return eb.Error.Code
}

func TestTokenLifecycleThroughTheAdminAPI(t *testing.T) {
	e := newEnv(t, envOptions{})
	if resp, _ := e.get("/v1/models"); resp.StatusCode != 200 {
		t.Fatalf("no token exists yet, the loopback gateway is open: %d", resp.StatusCode)
	}
	tok := e.mkToken(`{"label":"laptop"}`)
	if !tokens.WellFormed(tok.secret) || !strings.HasPrefix(tok.id, "tk_") {
		t.Fatalf("%+v", tok)
	}
	if resp, _ := e.get("/v1/models"); resp.StatusCode != 401 {
		t.Fatalf("a managed token closes the gateway: %d", resp.StatusCode)
	}
	if resp, _ := e.get("/v1/models", bearer(tok.secret)); resp.StatusCode != 200 {
		t.Fatalf("%d", resp.StatusCode)
	}
	_, list := e.get("/admin/api/tokens")
	want(t, list, "tokens.0.id", tok.id)
	want(t, list, "tokens.0.label", "laptop")
	want(t, list, "tokens.0.state", "active")
	want(t, list, "tokens.0.source", "managed")
	if strings.Contains(string(list), tok.secret) || strings.Contains(string(list), "sha256") {
		t.Fatalf("the list leaks secret material: %s", list)
	}
	if v := jget(t, list, "tokens.0.last_used_at"); v == nil {
		t.Fatal("last_used_at was not recorded")
	}

	resp, raw := e.post("/admin/api/tokens/"+tok.id+"/rotate", `{"overlap":"10m"}`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, raw)
	}
	var rotated admin.TokenCreated
	if err := json.Unmarshal(raw, &rotated); err != nil || rotated.Token == tok.secret || rotated.Info.PreviousValidUntil == nil {
		t.Fatalf("%v %s", err, raw)
	}
	for _, s := range []string{tok.secret, rotated.Token} {
		if resp, _ := e.get("/v1/models", bearer(s)); resp.StatusCode != 200 {
			t.Fatalf("during the overlap both secrets work: %d", resp.StatusCode)
		}
	}
	resp, raw = e.post("/admin/api/tokens/"+tok.id+"/rotate", `{}`)
	var fresh admin.TokenCreated
	if err := json.Unmarshal(raw, &fresh); err != nil || resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, raw)
	}
	if resp, _ := e.get("/v1/models", bearer(rotated.Token)); resp.StatusCode != 401 {
		t.Fatalf("without overlap the previous secret stops working: %d", resp.StatusCode)
	}

	if resp, raw := e.do("DELETE", "/admin/api/tokens/"+tok.id, ""); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, raw)
	} else {
		want(t, raw, "revoked", true)
		want(t, raw, "state", "revoked")
	}
	resp, body := e.get("/v1/models", bearer(fresh.Token))
	if resp.StatusCode != 401 || errCode(t, body) != "token_revoked" {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if resp, body := e.post("/admin/api/tokens/"+tok.id+"/rotate", ""); resp.StatusCode != 409 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	} else {
		want(t, body, "error.code", "token_revoked")
	}
	if resp, body := e.do("DELETE", "/admin/api/tokens/tk_nope", ""); resp.StatusCode != 404 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	} else {
		want(t, body, "error.code", "token_not_found")
	}
	if resp, _ := e.get("/v1/models"); resp.StatusCode != 401 {
		t.Fatalf("revoking the last token must not open the gateway: %d", resp.StatusCode)
	}
}

func TestTokenCreateValidationAndConfigTokensAreReadOnly(t *testing.T) {
	e := newEnv(t, envOptions{cfg: func(c *config.Config) {
		c.Server.APIKeys = []string{"sk-config"}
		c.Server.APIKeyLabels = map[string]string{"sk-config": "ide"}
	}})
	resp, body := e.post("/admin/api/tokens", `{"label":"","models":["ghost"],"expires_in":"soon","rate_per_min":-1,"cidrs":["x"],"bogus":1}`)
	if resp.StatusCode != 400 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "error.code", "invalid_token_spec")
	_, body = e.post("/admin/api/tokens", `{"label":"","models":["ghost"],"expires_in":"soon","rate_per_min":-1,"cidrs":["x"]}`)
	paths := map[string]bool{}
	for i := range 5 {
		paths[jget(t, body, "error.fields."+strconv.Itoa(i)+".path").(string)] = true
	}
	for _, p := range []string{"label", "models[0]", "expires_in", "rate_per_min", "cidrs[0]"} {
		if !paths[p] {
			t.Errorf("no field error for %s: %s", p, body)
		}
	}
	if resp, _ := e.post("/admin/api/tokens", `{not json`); resp.StatusCode != 400 {
		t.Fatalf("%d", resp.StatusCode)
	}
	_, list := e.get("/admin/api/tokens")
	cfgID := jget(t, list, "config_tokens.0.id").(string)
	want(t, list, "config_tokens.0.label", "ide")
	want(t, list, "config_tokens.0.source", "config")
	for _, r := range []struct{ method, path string }{{"DELETE", "/admin/api/tokens/" + cfgID}, {"POST", "/admin/api/tokens/" + cfgID + "/rotate"}} {
		resp, body := e.do(r.method, r.path, "")
		if resp.StatusCode != 409 {
			t.Fatalf("%s: %d %s", r.path, resp.StatusCode, body)
		}
		want(t, body, "error.code", "token_read_only")
	}
	if resp, _ := e.get("/v1/models", bearer("sk-config")); resp.StatusCode != 200 {
		t.Fatalf("config tokens keep working next to managed ones: %d", resp.StatusCode)
	}
	for _, p := range []string{"/admin/api/tokens", "/admin/api/network"} {
		if resp, _ := e.get(p, onTCP(), bearer("sk-config")); resp.StatusCode != 404 {
			t.Fatalf("%s must not exist on TCP: %d", p, resp.StatusCode)
		}
	}
}

func TestTokenEnforcement(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, aliases: map[string][]string{"a": {"alpha"}}, cfg: func(c *config.Config) {
		c.Routing.Rules = []routing.Definition{autoTo("to b", "", "b")}
	}})
	onlyA := e.mkToken(`{"label":"only-a","models":["alpha"]}`)
	all := e.mkToken(`{"label":"all"}`)

	t.Run("models: named, alias, auto, listing", func(t *testing.T) {
		resp, body := chatTo(e, "a", bearer(onlyA.secret))
		if resp.StatusCode != 200 {
			t.Fatalf("canonical id of an allowed alias: %d %s", resp.StatusCode, body)
		}
		if resp, _ := chatTo(e, "alpha", bearer(onlyA.secret)); resp.StatusCode != 200 {
			t.Fatalf("alias: %d", resp.StatusCode)
		}
		resp, body = chatTo(e, "b", bearer(onlyA.secret))
		if resp.StatusCode != 403 || errCode(t, body) != "model_not_allowed" {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
		if e.fake.Last("b") != nil {
			t.Fatal("a refused named model must not be loaded")
		}
		resp, body = chatTo(e, "auto", bearer(onlyA.secret))
		if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "a" || e.fake.Last("b") != nil {
			t.Fatalf("a rule that picks a forbidden model is skipped: %d %s", resp.StatusCode, body)
		}
		if resp, _ := chatTo(e, "auto", bearer(all.secret)); resp.Header.Get("X-Silica-Model") != "b" {
			t.Fatalf("%v", resp.Header)
		}
		_, models := e.get("/v1/models", bearer(onlyA.secret))
		if !strings.Contains(string(models), `"id":"a"`) || strings.Contains(string(models), `"id":"b"`) {
			t.Fatalf("the listing must show allowed models only: %s", models)
		}
		if resp, _ := chatTo(e, "ghost", bearer(onlyA.secret)); resp.StatusCode != 404 {
			t.Fatalf("an unknown model stays a 404: %d", resp.StatusCode)
		}
	})

	t.Run("expiry", func(t *testing.T) {
		short := e.mkToken(`{"label":"short","expires_in":"1ms"}`)
		time.Sleep(20 * time.Millisecond)
		resp, body := e.get("/v1/models", bearer(short.secret))
		if resp.StatusCode != 401 || errCode(t, body) != "token_expired" {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
	})

	t.Run("source CIDR", func(t *testing.T) {
		lan := e.mkToken(`{"label":"lan","cidrs":["10.0.0.0/8"]}`)
		resp, body := e.get("/v1/models", bearer(lan.secret))
		if resp.StatusCode != 403 || errCode(t, body) != "ip_not_allowed" {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
		local := e.mkToken(`{"label":"local","cidrs":["127.0.0.0/8","::1"]}`)
		if resp, _ := e.get("/v1/models", bearer(local.secret)); resp.StatusCode != 200 {
			t.Fatalf("%d", resp.StatusCode)
		}
	})

	t.Run("rate", func(t *testing.T) {
		slow := e.mkToken(`{"label":"slow","rate_per_min":2}`)
		for range 2 {
			if resp, _ := e.get("/v1/models", bearer(slow.secret)); resp.StatusCode != 200 {
				t.Fatalf("%d", resp.StatusCode)
			}
		}
		resp, body := e.get("/v1/models", bearer(slow.secret))
		retry, err := strconv.Atoi(resp.Header.Get("Retry-After"))
		if resp.StatusCode != 429 || errCode(t, body) != "rate_limit_exceeded" || err != nil || retry < 1 || retry > 31 {
			t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, body)
		}
	})

	t.Run("malformed and unknown tokens", func(t *testing.T) {
		typo := []byte(all.secret)
		typo[len(typo)-2] ^= 1
		for _, bad := range []string{string(typo), tokens.Prefix + "x", "sk-anything"} {
			if resp, body := e.get("/v1/models", bearer(bad)); resp.StatusCode != 401 || errCode(t, body) != "invalid_api_key" {
				t.Fatalf("%q: %d %s", bad, resp.StatusCode, body)
			}
		}
	})

	t.Run("health and version", func(t *testing.T) {
		resp, body := e.get("/health")
		if resp.StatusCode != 200 || strings.TrimSpace(string(body)) != `{"status":"ok"}` {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
		if resp, _ := e.get("/version"); resp.StatusCode != 401 {
			t.Fatalf("%d", resp.StatusCode)
		}
	})
}

func TestMaxParallelHoldsTheSlotUntilTheStreamEnds(t *testing.T) {
	slow := enginetest.TextScript("a", "b")
	slow.Steps[1].Delay = 600 * time.Millisecond
	e := newEnv(t, envOptions{behavior: script(slow)})
	tok := e.mkToken(`{"label":"par","max_parallel":1}`)
	e.fire("/v1/chat/completions", chatBody(`"stream":true`), bearer(tok.secret))
	waitFor(t, "the first request to be in flight", func() bool { return e.srv.Journal.Active() == 1 })
	resp, body := e.get("/v1/models", bearer(tok.secret))
	if resp.StatusCode != 429 || errCode(t, body) != "too_many_parallel_requests" || resp.Header.Get("Retry-After") != "1" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, body)
	}
	waitFor(t, "the slot to be released", func() bool {
		resp, _ := e.get("/v1/models", bearer(tok.secret))
		return resp.StatusCode == 200
	})
}

func TestRoutingClientConditionMatchesManagedTokenLabels(t *testing.T) {
	d := routing.Definition{Name: "ide", When: routing.When{Client: []string{"ide"}}, Use: []string{"b"}}
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: func(c *config.Config) {
		c.Routing.Rules = []routing.Definition{d}
		c.Server.APIKeys = []string{"key-ide"}
		c.Server.APIKeyLabels = map[string]string{"key-ide": "ide"}
	}})
	managed := e.mkToken(`{"label":"ide"}`)
	other := e.mkToken(`{"label":"ci"}`)
	for name, tc := range map[string]struct {
		key  string
		want string
	}{"config key": {"key-ide", "b"}, "managed token": {managed.secret, "b"}, "other label": {other.secret, "a"}} {
		if resp, _ := chatTo(e, "a", bearer(tc.key)); resp.Header.Get("X-Silica-Model") != tc.want {
			t.Errorf("%s: %v", name, resp.Header)
		}
	}
}

func TestJournalAndMetricsNameTheTokenButNeverTheSecret(t *testing.T) {
	logs := &syncBuffer{}
	e := newEnv(t, envOptions{logOut: logs, cfg: func(c *config.Config) { c.Server.APIKeys = []string{"sk-config"} }})
	tok := e.mkToken(`{"label":"laptop","rate_per_min":1}`)
	if resp, _ := chatTo(e, "m", bearer(tok.secret)); resp.StatusCode != 200 {
		t.Fatalf("%d", resp.StatusCode)
	}
	e.get("/v1/models", bearer(tok.secret)) // rate limited
	e.get("/v1/models", bearer("sk-nope"))
	_, journal := e.get("/admin/api/requests")
	want(t, journal, "requests.0.token_id", tok.id)
	want(t, journal, "requests.0.client", "laptop")
	_, m := e.get("/metrics")
	if v := metricValue(t, m, `silica:token_requests_total{token="`+tok.id+`"}`); v != 1 {
		t.Fatalf("token requests = %v", v)
	}
	for reason, n := range map[string]float64{"rate_limit": 1, "unknown": 1} {
		if v := metricValue(t, m, `silica:token_rejections_total{reason="`+reason+`"}`); v != n {
			t.Errorf("rejections{%s} = %v", reason, v)
		}
	}
	out := logs.String()
	if !strings.Contains(out, `"token":"`+tok.id+`"`) || !strings.Contains(out, `"client":"laptop"`) {
		t.Fatalf("the access log must carry token id and label:\n%s", out)
	}
	for _, secret := range []string{tok.secret, "sk-nope", "sk-config"} {
		if strings.Contains(out, secret) {
			t.Fatalf("the log leaks %q", secret)
		}
	}
}

func TestTokensSurviveARestartAndACorruptFileIsSetAside(t *testing.T) {
	root := t.TempDir()
	state := filepath.Join(root, "state")
	mod := func(c *config.Config) { c.Server.AdminSocket = filepath.Join(state, "admin.sock") }
	first := newEnv(t, envOptions{cfg: mod})
	tok := first.mkToken(`{"label":"keeps"}`)
	second := newEnv(t, envOptions{cfg: mod})
	if resp, _ := second.get("/v1/models", bearer(tok.secret)); resp.StatusCode != 200 {
		t.Fatalf("a token must outlive a restart: %d", resp.StatusCode)
	}
	if err := os.WriteFile(filepath.Join(state, tokens.FileName), []byte("{broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	third := newEnv(t, envOptions{cfg: mod})
	_, list := third.get("/admin/api/tokens")
	if v := jget(t, list, "tokens"); len(v.([]any)) != 0 {
		t.Fatalf("%v", v)
	}
	if matches, _ := filepath.Glob(filepath.Join(state, tokens.FileName+".corrupt-*")); len(matches) != 1 {
		t.Fatalf("the corrupt file was not kept aside: %v", matches)
	}
}

// localTransport initialises a local CA in state and returns the transport built on it.
func localTransport(t *testing.T, state string) server.Transport {
	t.Helper()
	if _, err := security.InitCA(state, security.Names{DNS: []string{"silica.test"}, IPs: []string{"192.0.2.10"}}, "", time.Now()); err != nil {
		t.Fatal(err)
	}
	certFile, keyFile := security.LeafPaths(state)
	p, err := security.NewCertProvider(certFile, keyFile, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	return server.Transport{Mode: server.ModeLocalCA, Certs: p}
}

func buildServer(t *testing.T, state string, mod func(*config.Config), tr server.Transport) (*server.Server, error) {
	t.Helper()
	cfg := config.Default()
	cfg.Server.Host = "0.0.0.0"
	cfg.Server.AdminSocket = filepath.Join(state, "admin.sock")
	cfg.Engine.CacheDisk = 0
	if mod != nil {
		mod(&cfg)
	}
	return server.New(server.Options{Config: cfg, Version: "t", MemoryLimit: 1 << 30, Launcher: enginetest.NewSupervisor(t, enginetest.New(nil)), Transport: tr, Log: slog.New(slog.DiscardHandler)})
}

func TestNetworkBindRefusesToStartWithoutTLSOrTokens(t *testing.T) {
	state := t.TempDir()
	withKey := func(c *config.Config) { c.Server.APIKeys = []string{strings.Repeat("k", 32)} }
	if _, err := buildServer(t, state, withKey, server.Transport{}); !errors.Is(err, server.ErrNoTLS) {
		t.Fatalf("without TLS: %v", err)
	}
	tr := localTransport(t, state)
	if _, err := buildServer(t, state, nil, tr); !errors.Is(err, server.ErrNoTokens) {
		t.Fatalf("without tokens: %v", err)
	}
	if _, err := buildServer(t, state, withKey, tr); err != nil {
		t.Fatalf("a config token is enough: %v", err)
	}
	store := tokens.OpenStore(filepath.Join(state, tokens.FileName), nil)
	_, expired, err := store.Create(tokens.Spec{Label: "old", ExpiresIn: "1ms"})
	if err != nil {
		t.Fatal(err)
	}
	time.Sleep(10 * time.Millisecond)
	if _, err := buildServer(t, state, nil, tr); !errors.Is(err, server.ErrNoTokens) {
		t.Fatalf("an expired token does not count: %v", err)
	}
	if _, err := store.Revoke(expired.ID); err != nil {
		t.Fatal(err)
	}
	if _, _, err := store.Create(tokens.Spec{Label: "live"}); err != nil {
		t.Fatal(err)
	}
	if _, err := buildServer(t, state, nil, tr); err != nil {
		t.Fatalf("a live managed token is enough: %v", err)
	}
	if _, err := buildServer(t, t.TempDir(), func(c *config.Config) { c.Server.Host = "127.0.0.1" }, server.Transport{}); err != nil {
		t.Fatalf("loopback needs neither: %v", err)
	}
}

func TestNetworkViewForLoopbackAndForALocalCA(t *testing.T) {
	e := newEnv(t, envOptions{cfg: func(c *config.Config) { c.Server.Port = 8123 }})
	_, body := e.get("/admin/api/network")
	want(t, body, "listen.host", "127.0.0.1")
	want(t, body, "listen.port", float64(8123))
	want(t, body, "listen.loopback", true)
	want(t, body, "tls.mode", "none")
	want(t, body, "tokens.required", false)
	want(t, body, "tokens.hosts_required", false)
	want(t, body, "base_urls.0", "http://127.0.0.1:8123")

	state := t.TempDir()
	tr := localTransport(t, state)
	srv, err := buildServer(t, state, func(c *config.Config) {
		c.Server.Port = 8443
		c.Server.APIKeys = []string{strings.Repeat("k", 32)}
		c.Server.TLS.MinVersion = "1.2"
	}, tr)
	if err != nil {
		t.Fatal(err)
	}
	ts := httptest.NewServer(srv.AdminHandler)
	t.Cleanup(ts.Close)
	resp, err := http.Get(ts.URL + "/admin/api/network")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	want(t, raw, "listen.loopback", false)
	want(t, raw, "tls.mode", "local_ca")
	want(t, raw, "tls.min_version", "1.2")
	want(t, raw, "tls.hsts", true)
	want(t, raw, "tokens.required", true)
	want(t, raw, "tokens.usable", float64(1))
	if fp := jget(t, raw, "tls.ca.fingerprint_sha256").(string); len(fp) != 95 {
		t.Fatalf("CA fingerprint %q", fp)
	}
	jget(t, raw, "tls.ca.not_after")
	jget(t, raw, "tls.certificate.not_after")
	urls := fmt.Sprint(jget(t, raw, "base_urls"))
	for _, w := range []string{"https://silica.test:8443", "https://192.0.2.10:8443"} {
		if !strings.Contains(urls, w) {
			t.Errorf("base_urls lacks %s: %s", w, urls)
		}
	}
	if strings.Contains(urls, "127.0.0.1") {
		t.Errorf("loopback addresses are not client set-up hints: %s", urls)
	}
}
