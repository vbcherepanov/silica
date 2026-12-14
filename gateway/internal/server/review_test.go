package server_test

import (
	"fmt"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestTokenizeAndDetokenizeRespectTheTokenModelScope(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"small", "big"}, aliases: map[string][]string{"big": {"large"}}, cfg: func(c *config.Config) {
		c.Swap.FallbackToDefault = true
		c.DefaultModel = "big"
	}})
	small := e.mkToken(`{"label":"small-only","models":["small"]}`)
	for name, tc := range map[string]struct{ path, body string }{
		"tokenize":       {"/tokenize", `{"model":"big","prompt":"hi"}`},
		"tokenize alias": {"/tokenize", `{"model":"large","prompt":"hi"}`},
		"detokenize":     {"/detokenize", `{"model":"big","tokens":[1,2]}`},
	} {
		resp, body := e.post(tc.path, tc.body, bearer(small.secret))
		if resp.StatusCode != 403 || errCode(t, body) != "model_not_allowed" {
			t.Errorf("%s: %d %s", name, resp.StatusCode, body)
		}
		if e.fake.Last("big") != nil {
			t.Fatalf("%s: a model outside the scope was loaded", name)
		}
	}
	for name, tc := range map[string]struct{ path, body string }{
		"auto":          {"/tokenize", `{"model":"auto","prompt":"hi"}`},
		"unknown":       {"/tokenize", `{"model":"ghost","prompt":"hi"}`},
		"detokenize":    {"/detokenize", `{"model":"auto","tokens":[1]}`},
		"no model name": {"/tokenize", `{"prompt":"hi"}`},
	} {
		resp, body := e.post(tc.path, tc.body, bearer(small.secret))
		if resp.StatusCode != 200 || e.fake.Last("small") == nil {
			t.Errorf("%s must choose among the allowed models: %d %s", name, resp.StatusCode, body)
		}
		if e.fake.Last("big") != nil {
			t.Fatalf("%s: a model outside the scope was loaded", name)
		}
	}
	if resp, body := e.post("/tokenize", `{"model":"small","prompt":"hi"}`, bearer(small.secret)); resp.StatusCode != 200 {
		t.Fatalf("an allowed model must work: %d %s", resp.StatusCode, body)
	}
	all := e.mkToken(`{"label":"all"}`)
	if resp, body := e.post("/tokenize", `{"model":"big","prompt":"hi"}`, bearer(all.secret)); resp.StatusCode != 200 {
		t.Fatalf("an unscoped token is not restricted: %d %s", resp.StatusCode, body)
	}
}

func TestRoutingNeverLoadsAModelOutsideTheTokenScope(t *testing.T) {
	toBig := routing.Definition{Name: "to big", When: routing.When{RequestedModel: []string{"auto"}}, Use: []string{"big", "small"}}
	e := newEnv(t, envOptions{ids: []string{"small", "big"}, cfg: func(c *config.Config) {
		c.Routing.Rules = []routing.Definition{toBig}
		c.DefaultModel = "big"
	}})
	small := e.mkToken(`{"label":"small-only","models":["small"]}`)
	resp, body := chatTo(e, "auto", bearer(small.secret))
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "small" {
		t.Fatalf("a rule candidate outside the scope is skipped for the next one: %d %s", resp.StatusCode, body)
	}
	if e.fake.Last("big") != nil {
		t.Fatal("a forbidden rule candidate was loaded")
	}

	only := newEnv(t, envOptions{ids: []string{"small", "big"}, cfg: func(c *config.Config) {
		c.Routing.Rules = []routing.Definition{{Name: "to big", When: routing.When{RequestedModel: []string{"auto"}}, Use: []string{"big"}}}
		c.DefaultModel = "big"
	}})
	tok := only.mkToken(`{"label":"small-only","models":["small"]}`)
	resp, body = chatTo(only, "auto", bearer(tok.secret))
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "small" {
		t.Fatalf("the best allowed model is used when the rule and the default are forbidden: %d %s", resp.StatusCode, body)
	}
	if only.fake.Last("big") != nil {
		t.Fatal("the default model was loaded for a token that may not use it")
	}

}

// stalledStream sends a request over a raw connection and never reads the response.
func stalledStream(t *testing.T, e *env, token, body string) net.Conn {
	t.Helper()
	conn, err := net.Dial("tcp", strings.TrimPrefix(e.ts.URL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	if tcp, ok := conn.(*net.TCPConn); ok {
		_ = tcp.SetReadBuffer(4096)
	}
	req := fmt.Sprintf("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", token, len(body), body)
	if _, err := conn.Write([]byte(req)); err != nil {
		t.Fatal(err)
	}
	return conn
}

func TestAClientThatStopsReadingDoesNotHoldTheLeaseOrTheSlot(t *testing.T) {
	chunk := strings.Repeat("x", 64<<10)
	steps := make([]enginetest.Step, 600)
	for i := range steps {
		steps[i] = enginetest.Step{Channel: wire.ChannelContent, Text: chunk, Tokens: 1}
	}
	e := newEnv(t, envOptions{behavior: script(enginetest.Script{Steps: steps, Fin: wire.FinStop}), cfg: func(c *config.Config) {
		c.Server.WriteTimeout = 300 * time.Millisecond
	}})
	tok := e.mkToken(`{"label":"stuck","max_parallel":1}`)
	stalledStream(t, e, tok.secret, chatBody(`"stream":true`))
	waitFor(t, "the stream to start", func() bool { i, _ := e.srv.Manager.Get("m"); return i.Inflight == 1 })
	waitFor(t, "the lease and the parallel slot to be released after the write deadline", func() bool {
		i, _ := e.srv.Manager.Get("m")
		resp, _ := e.get("/v1/models", bearer(tok.secret))
		return i.Inflight == 0 && e.srv.Journal.Active() == 0 && resp.StatusCode == http.StatusOK
	})
	if err := e.srv.Manager.CheckInvariant(); err != nil {
		t.Fatal(err)
	}
}

func TestWriteDeadlineDoesNotCutAStreamThatKeepsUp(t *testing.T) {
	slow := enginetest.TextScript("a", "b", "c")
	for i := range slow.Steps {
		slow.Steps[i].Delay = 250 * time.Millisecond
	}
	e := newEnv(t, envOptions{behavior: script(slow), cfg: func(c *config.Config) { c.Server.WriteTimeout = 400 * time.Millisecond }})
	resp, body := e.post("/v1/chat/completions", chatBody(`"stream":true`))
	if resp.StatusCode != 200 || !strings.HasSuffix(string(body), "data: [DONE]\n\n") {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
}

func TestBadTokensStillLockOutWhileValidOnesInterleave(t *testing.T) {
	e := newEnv(t, envOptions{cfg: func(c *config.Config) {
		c.Server.Auth.MaxFailures = 5
		c.Server.Auth.Window = time.Minute
		c.Server.Auth.Lockout = time.Minute
	}})
	good := e.mkToken(`{"label":"ok"}`)
	var last int
	for range 5 {
		if resp, _ := e.get("/v1/models", bearer(good.secret)); resp.StatusCode != 200 {
			t.Fatalf("a valid token must pass: %d", resp.StatusCode)
		}
		resp, _ := e.get("/v1/models", bearer("sk-wrong"))
		last = resp.StatusCode
	}
	if last != 401 {
		t.Fatalf("the failures are still being counted: %d", last)
	}
	resp, _ := e.get("/v1/models", bearer("sk-wrong"))
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("interleaved valid requests must not reset the lockout counter: %d", resp.StatusCode)
	}
}

func TestASlowRequestBodyIsCutOffAndReleasesTheSlot(t *testing.T) {
	e := newModalEnv(t, nil, func(c *config.Config) {
		c.Server.BodyTimeout = 400 * time.Millisecond
		c.Server.UploadTimeout = 5 * time.Second
	}, 0)
	tok := e.mkToken(`{"label":"slow-body","max_parallel":1}`)
	for name, c := range map[string]struct{ path, head string }{
		"chat":          {"/v1/chat/completions", "Content-Type: application/json\r\nContent-Length: 200"},
		"embeddings":    {"/v1/embeddings", "Content-Type: application/json\r\nContent-Length: 200"},
		"transcription": {"/v1/audio/transcriptions", "Content-Type: multipart/form-data; boundary=b\r\nContent-Length: 200"},
	} {
		conn, err := net.Dial("tcp", strings.TrimPrefix(e.ts.URL, "http://"))
		if err != nil {
			t.Fatal(err)
		}
		defer conn.Close()
		req := fmt.Sprintf("POST %s HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer %s\r\n%s\r\n\r\n{\"model\":", c.path, tok.secret, c.head)
		if _, err := conn.Write([]byte(req)); err != nil {
			t.Fatal(err)
		}
		if err := conn.SetReadDeadline(time.Now().Add(3 * time.Second)); err != nil {
			t.Fatal(err)
		}
		started := time.Now()
		_, _ = conn.Read(make([]byte, 1024)) //nolint:errcheck // an answer or a cut connection both end the wait
		if d := time.Since(started); d > 2*time.Second {
			t.Fatalf("%s: a stalled body held the connection for %v", name, d)
		}
		waitFor(t, name+": the parallel slot to be free", func() bool {
			resp, _ := e.get("/v1/models", bearer(tok.secret))
			return resp.StatusCode == 200
		})
	}
	if e.started("emb")+e.started("asr") != 0 {
		t.Fatal("a model was loaded for a request whose body never arrived")
	}
}
