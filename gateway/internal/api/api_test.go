package api

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/tokens"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestToError(t *testing.T) {
	tests := []struct {
		name       string
		err        error
		status     int
		code       string
		retryAfter bool
	}{
		{"unknown model", fmt.Errorf("x: %w", models.ErrUnknownModel), 404, CodeModelNotFound, false},
		{"too large", models.ErrModelTooLarge, 400, CodeModelTooLarge, false},
		{"insufficient", models.ErrInsufficientMemory, 503, CodeInsufficientMem, true},
		{"queue full", models.ErrQueueFull, 503, CodeQueueFull, true},
		{"load failed", fmt.Errorf("a: %w", models.ErrLoadFailed), 503, CodeModelLoadFailed, true},
		{"load backoff", &models.LoadBackoffError{Model: "a", RetryAfter: 1500 * time.Millisecond, Failures: 2, Cause: errors.New("boom")}, 503, CodeModelLoadBackoff, true},
		{"shutting down", models.ErrShuttingDown, 503, CodeShuttingDown, false},
		{"engine 400", &engine.RequestError{Code: "context_length_exceeded", Status: 400, Message: "m"}, 400, "context_length_exceeded", false},
		{"engine overloaded", &engine.RequestError{Code: wire.CodeOverloaded, Status: 503, Message: "m"}, 503, wire.CodeOverloaded, true},
		{"engine 500", &engine.RequestError{Code: wire.CodeInternal, Message: "m"}, 500, wire.CodeInternal, false},
		{"crashed", engine.ErrEngineCrashed, 503, CodeEngineCrashed, true},
		{"slow consumer", engine.ErrSlowConsumer, 503, CodeSlowConsumer, false},
		{"server cancelled", ErrServerCancelled, 503, CodeServerCancelled, true},
		{"request timeout", ErrRequestTimeout, 504, CodeRequestTimeout, false},
		{"queue timeout", fmt.Errorf("%w: %w", ErrQueueTimeout, ErrRequestTimeout), 503, CodeQueueTimeout, true},
		{"deadline", context.DeadlineExceeded, 503, CodeQueueTimeout, true},
		{"canceled", context.Canceled, 499, "client_closed_request", false},
		{"openai error", openai.BadRequest("p", "x"), 400, "", false},
		{"unknown", errors.New("boom secret detail"), 500, CodeInternal, false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			e := ToError(tc.err)
			if e.Status != tc.status || (tc.code != "" && (e.Code == nil || *e.Code != tc.code)) || (e.RetryAfter > 0) != tc.retryAfter {
				t.Fatalf("%+v", e)
			}
			if tc.name == "unknown" && strings.Contains(e.Message, "secret") {
				t.Fatal("internal error details leaked to the client")
			}
		})
	}
}

type nopMetrics struct{}

func (nopMetrics) HTTP(string, int, time.Duration) {}

func TestRecoverMiddleware(t *testing.T) {
	var logs strings.Builder
	log := slog.New(slog.NewJSONHandler(&logs, nil))
	r := NewRouter(log, nopMetrics{}, 1<<20)
	r.Handle("GET /boom", "boom", http.HandlerFunc(func(http.ResponseWriter, *http.Request) { panic("kaboom") }))
	r.Handle("GET /late", "late", http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusTeapot)
		panic("after headers")
	}))
	srv := httptest.NewServer(r.Handler())
	defer srv.Close()

	resp, err := http.Get(srv.URL + "/boom")
	if err != nil {
		t.Fatal(err)
	}
	body, _ := io.ReadAll(resp.Body)
	resp.Body.Close()
	if resp.StatusCode != 500 || !strings.Contains(string(body), `"server_error"`) || strings.Contains(string(body), "kaboom") {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if !strings.Contains(logs.String(), "kaboom") || !strings.Contains(logs.String(), "stack") {
		t.Fatalf("panic not logged: %s", logs.String())
	}
	resp, err = http.Get(srv.URL + "/late")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusTeapot {
		t.Fatalf("headers already sent must be kept: %d", resp.StatusCode)
	}
	if resp, err = http.Get(srv.URL + "/boom"); err != nil || resp.StatusCode != 500 {
		t.Fatal("server must keep serving after a panic")
	}
	resp.Body.Close()
}

func TestAccessLogAndRouteLabel(t *testing.T) {
	var logs strings.Builder
	var gotRoute string
	var gotCode int
	met := metricsFunc(func(route string, code int, _ time.Duration) { gotRoute, gotCode = route, code })
	r := NewRouter(slog.New(slog.NewJSONHandler(&logs, nil)), met, 1<<20)
	r.Handle("GET /x", "xroute", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		SetModel(r.Context(), "qwen")
		w.WriteHeader(http.StatusAccepted)
	}))
	rec := httptest.NewRecorder()
	r.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/x", nil))
	if gotRoute != "xroute" || gotCode != 202 || rec.Header().Get("X-Request-Id") == "" {
		t.Fatalf("route=%q code=%d", gotRoute, gotCode)
	}
	for _, want := range []string{`"route":"xroute"`, `"status":202`, `"model":"qwen"`, `"method":"GET"`, `"request_id"`} {
		if !strings.Contains(logs.String(), want) {
			t.Errorf("access log lacks %s: %s", want, logs.String())
		}
	}
	r.Handler().ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodGet, "/missing", nil))
	if gotRoute != routeUnmatched || gotCode != 404 {
		t.Fatalf("unmatched: %q %d", gotRoute, gotCode)
	}
}

type metricsFunc func(string, int, time.Duration)

func (f metricsFunc) HTTP(route string, code int, d time.Duration) { f(route, code, d) }

func TestBearerToken(t *testing.T) {
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	req.Header.Set("Authorization", "Bearer  tok ")
	if BearerToken(req) != "tok" {
		t.Fatalf("%q", BearerToken(req))
	}
	req.Header.Set("Authorization", "Basic abc")
	if BearerToken(req) != "" {
		t.Fatal("non-bearer scheme accepted")
	}
}

func TestSanitizeAndNewID(t *testing.T) {
	if sanitizeID("ok-123") != "ok-123" || sanitizeID("bad\nid") != "" || sanitizeID(strings.Repeat("x", 200)) != "" {
		t.Fatal("sanitizeID")
	}
	a, b := NewID("cmpl-"), NewID("cmpl-")
	if a == b || len(a) != len("cmpl-")+32 || !strings.HasPrefix(a, "cmpl-") {
		t.Fatalf("%q %q", a, b)
	}
}

func TestBodyLimit(t *testing.T) {
	r := NewRouter(slog.New(slog.DiscardHandler), nopMetrics{}, 16)
	r.Handle("POST /v1/chat/completions", "chat", http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, oerr := decodeBody[openai.ChatRequest](r)
		if oerr != nil {
			WriteError(w, oerr)
		}
	}))
	rec := httptest.NewRecorder()
	r.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(strings.Repeat("x", 100))))
	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
}

func TestRequireTokenRecordsTheClientLabelAndTokenID(t *testing.T) {
	auth := tokens.NewAuth(tokens.Options{Keys: []string{"alpha"}, Labels: map[string]string{"alpha": "ide"}})
	var label, id string
	h := instrument(slog.New(slog.DiscardHandler), nopHTTPMetrics{}, false, RequireToken(auth, nil, http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		label, id = ClientOf(r.Context()), TokenIDOf(r.Context())
	})))
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	req.RemoteAddr = "127.0.0.1:1"
	req.Header.Set("Authorization", "Bearer alpha")
	h.ServeHTTP(httptest.NewRecorder(), req)
	if label != "ide" || !strings.HasPrefix(id, "cfg-") {
		t.Fatalf("client = %q token = %q", label, id)
	}
}

type nopHTTPMetrics struct{}

func (nopHTTPMetrics) HTTP(string, int, time.Duration) {}

func TestQuietReadsLogSuccessfulGetsAtDebug(t *testing.T) {
	var buf bytes.Buffer
	log := slog.New(slog.NewJSONHandler(&buf, &slog.HandlerOptions{Level: slog.LevelInfo}))
	status := http.StatusOK
	h := instrument(log, nopHTTPMetrics{}, true, http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(status) }))
	call := func(method string, code int) {
		status = code
		h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(method, "/admin/api/overview", nil))
	}
	call(http.MethodGet, 200)
	if buf.Len() != 0 {
		t.Fatalf("successful GET logged at info: %s", buf.String())
	}
	call(http.MethodPost, 200)
	call(http.MethodGet, 404)
	call(http.MethodGet, 500)
	if n := strings.Count(buf.String(), "http request"); n != 3 {
		t.Fatalf("POST, 4xx and 5xx must stay visible, got %d lines: %s", n, buf.String())
	}
}

type countHTTPMetrics struct{ calls int }

func (c *countHTTPMetrics) HTTP(string, int, time.Duration) { c.calls++ }

func TestInstrumentRecordsAbortedResponses(t *testing.T) {
	var buf bytes.Buffer
	met := &countHTTPMetrics{}
	h := instrument(slog.New(slog.NewJSONHandler(&buf, nil)), met, false, http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		panic(http.ErrAbortHandler)
	}))
	func() {
		defer func() {
			if rec := recover(); !errors.Is(asError(rec), http.ErrAbortHandler) {
				t.Fatalf("the abort must reach net/http, recovered %v", rec)
			}
		}()
		h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/v1/audio/speech", nil))
	}()
	if met.calls != 1 || strings.Count(buf.String(), "http request") != 1 {
		t.Fatalf("metric calls = %d, log = %q", met.calls, buf.String())
	}
}

func asError(v any) error {
	err, _ := v.(error)
	return err
}
