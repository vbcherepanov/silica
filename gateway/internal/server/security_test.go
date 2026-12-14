package server_test

import (
	"bytes"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
)

const apiKey = "api-key-0123456789abcdef0123456789abcdef"

// keyedEnv is a gateway with an API key configured.
func keyedEnv(t *testing.T, mod func(*config.Config), logOut io.Writer) *env {
	t.Helper()
	return newEnv(t, envOptions{logOut: logOut, cfg: func(c *config.Config) {
		c.Server.APIKeys = []string{apiKey}
		if mod != nil {
			mod(c)
		}
	}})
}

func TestRouteProtectionMatrix(t *testing.T) {
	e := keyedEnv(t, nil, nil)
	tests := []struct {
		method, path string
		// expected status for: no key, API key
		noKey, withKey int
	}{
		{"GET", "/health", 200, 200},
		{"GET", "/ping", 200, 200},
		{"GET", "/version", 401, 200},
		{"GET", "/v1/models", 401, 200},
		{"POST", "/v1/chat/completions", 401, 200},
		{"POST", "/v1/completions", 401, 400},
		{"POST", "/tokenize", 401, 400},
		{"POST", "/detokenize", 401, 200},
		// the admin API and /metrics exist on the admin socket only
		{"GET", "/metrics", 404, 404},
		{"GET", "/admin/api/overview", 404, 404},
		{"POST", "/admin/api/rescan", 404, 404},
		{"GET", "/admin/api/events", 404, 404},
	}
	for _, tc := range tests {
		for _, key := range []string{"", apiKey} {
			opts := []reqOpt{onTCP()}
			want := tc.noKey
			if key != "" {
				opts = append(opts, bearer(key))
				want = tc.withKey
			}
			body := ""
			if tc.method == "POST" {
				body = "{}"
				if tc.path == "/v1/chat/completions" {
					body = chatBody("")
				}
			}
			if resp, data := e.do(tc.method, tc.path, body, opts...); resp.StatusCode != want {
				t.Errorf("%s %s key=%v: %d, want %d (%s)", tc.method, tc.path, key != "", resp.StatusCode, want, data)
			}
		}
	}
}

func TestLivenessRouteLeaksNothing(t *testing.T) {
	e := keyedEnv(t, nil, nil)
	for _, path := range []string{"/health", "/ping"} {
		resp, body := e.get(path)
		if resp.StatusCode != 200 || strings.TrimSpace(string(body)) != `{"status":"ok"}` {
			t.Fatalf("%s: %d %s", path, resp.StatusCode, body)
		}
	}
}

func TestNoWebSurfaceOnTCP(t *testing.T) {
	e := keyedEnv(t, nil, nil)
	for _, path := range []string{"/", "/admin/", "/admin/index.html", "/admin/assets/app.js", "/admin/api/stream-ticket"} {
		resp, body := e.get(path, onTCP(), bearer(apiKey))
		if resp.StatusCode != 404 {
			t.Fatalf("%s: %d %s", path, resp.StatusCode, body)
		}
		if resp.Header.Get("Content-Security-Policy") != "" {
			t.Fatalf("%s carries a browser policy", path)
		}
	}
}

type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

func TestLogsNeverContainKeys(t *testing.T) {
	logs := &syncBuffer{}
	e := keyedEnv(t, nil, logs)
	e.get("/v1/models?api_key=query-secret-123", bearer("wrong-key-value-that-is-presented"))
	e.get("/v1/models", bearer(apiKey))
	out := logs.String()
	if !strings.Contains(out, `"msg":"http request"`) || !strings.Contains(out, `"msg":"authentication failed"`) {
		t.Fatalf("expected access and failure logs:\n%s", out)
	}
	for _, secret := range []string{apiKey, "query-secret-123", "wrong-key-value-that-is-presented"} {
		if strings.Contains(out, secret) {
			t.Fatalf("log leaks %q:\n%s", secret, out)
		}
	}
	if !strings.Contains(out, `"remote":"127.0.0.1"`) {
		t.Fatalf("failure log lacks the client address:\n%s", out)
	}
}

func TestBruteForceLockoutAndMetrics(t *testing.T) {
	e := keyedEnv(t, func(c *config.Config) { c.Server.Auth.MaxFailures = 3 }, nil)
	for i := range 3 {
		if resp, _ := e.get("/v1/models", bearer("wrong")); resp.StatusCode != 401 {
			t.Fatalf("attempt %d: %d", i, resp.StatusCode)
		}
	}
	resp, _ := e.get("/v1/models", bearer(apiKey))
	if resp.StatusCode != 429 || resp.Header.Get("Retry-After") == "" {
		t.Fatalf("locked client: %d %v", resp.StatusCode, resp.Header)
	}
	if resp, _ := e.get("/version", bearer(apiKey)); resp.StatusCode != 429 {
		t.Fatalf("lockout must cover every protected route: %d", resp.StatusCode)
	}
	_, m := e.get("/metrics")
	if v := metricValue(t, m, `silica:auth_failures_total{route="models"}`); v != 3 {
		t.Fatalf("auth failures = %v", v)
	}
	if v := metricValue(t, m, `silica:auth_lockouts_total`); v != 1 {
		t.Fatalf("lockouts = %v", v)
	}
}

func TestForwardingHeadersDoNotChangeTheClient(t *testing.T) {
	e := keyedEnv(t, func(c *config.Config) { c.Server.Auth.MaxFailures = 2 }, nil)
	for i := range 2 {
		e.get("/v1/models", bearer("wrong"), header("X-Forwarded-For", "198.51.100."+string(rune('1'+i))))
	}
	// the peer is 127.0.0.1 whatever the header says: one counter, so it is locked now
	if resp, _ := e.get("/v1/models", bearer(apiKey), header("X-Forwarded-For", "198.51.100.9")); resp.StatusCode != 429 {
		t.Fatalf("header rotation bypassed the lockout: %d", resp.StatusCode)
	}
}

func hostHeader(h string) reqOpt { return func(r *http.Request) { r.Host = h } }

func TestLoopbackRejectsForeignHostHeaders(t *testing.T) {
	e := newEnv(t, envOptions{})
	for host, want := range map[string]int{"evil.example.com": 403, "192.168.1.9:8000": 403, "localhost:8000": 200, "[::1]:8000": 200, "127.0.0.1": 200} {
		if resp, _ := e.get("/health", hostHeader(host)); resp.StatusCode != want {
			t.Errorf("Host %s: %d, want %d", host, resp.StatusCode, want)
		}
	}
}

func TestNoCORSHeadersAndPreflightIsRefused(t *testing.T) {
	e := keyedEnv(t, nil, nil)
	resp, _ := e.get("/v1/models", bearer(apiKey), header("Origin", "https://app.example.com"))
	for k := range resp.Header {
		if strings.HasPrefix(k, "Access-Control-") || k == "Vary" {
			t.Fatalf("unexpected header %s: %v", k, resp.Header)
		}
	}
	h := resp.Header
	if h.Get("Cache-Control") != "no-store" || h.Get("X-Content-Type-Options") != "nosniff" ||
		h.Get("Content-Security-Policy") != "" || h.Get("Strict-Transport-Security") != "" {
		t.Fatalf("headers: %v", h)
	}
	pre, _ := e.do("OPTIONS", "/v1/chat/completions", "", header("Origin", "https://app.example.com"),
		header("Access-Control-Request-Method", "POST"))
	if pre.StatusCode != 405 && pre.StatusCode != 403 {
		t.Fatalf("preflight: %d", pre.StatusCode)
	}
	for k := range pre.Header {
		if strings.HasPrefix(k, "Access-Control-") {
			t.Fatalf("preflight carries %s", k)
		}
	}
}

func TestOversizedBodiesAreRejectedOnEveryPostRoute(t *testing.T) {
	e := keyedEnv(t, nil, nil)
	big := strings.Repeat("a", int(config.DefaultBodyLimit)+1)
	for _, path := range []string{"/v1/chat/completions", "/v1/completions", "/tokenize", "/detokenize"} {
		if resp, _ := e.post(path, big, bearer(apiKey)); resp.StatusCode != 413 {
			t.Errorf("%s: %d", path, resp.StatusCode)
		}
	}
}
