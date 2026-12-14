package server_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/server"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	benchTokens          = 256
	benchLatencyToks     = 1
	benchTokenText       = " token"
	benchWorkers8        = 8
	benchWorkers64       = 64
	benchStreamBody      = `{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`
	benchMemoryFactor    = 64
	benchLongPromptBytes = 64 << 10
	benchHost            = "127.0.0.1:8080"
	benchRemote          = "127.0.0.1:50000"
)

// discardWriter is an http.ResponseWriter that drops the body and counts flushes, so a benchmark
// measures the gateway and not an HTTP client.
type discardWriter struct {
	header  http.Header
	status  int
	flushes int
	bytes   int
}

func newDiscardWriter() *discardWriter { return &discardWriter{header: make(http.Header)} }

func (w *discardWriter) Header() http.Header  { return w.header }
func (w *discardWriter) WriteHeader(code int) { w.status = code }
func (w *discardWriter) Flush()               { w.flushes++ }
func (w *discardWriter) Write(p []byte) (int, error) {
	w.bytes += len(p)
	return len(p), nil
}

// benchGateway starts the gateway on the fake engine and returns its handler. onGenerate runs in the
// fake engine when it reads a generate frame.
func benchGateway(b *testing.B, tokens int, onGenerate func()) http.Handler {
	b.Helper()
	root := b.TempDir()
	cfg := config.Default()
	cfg.Swap.MinResident = 0
	cfg.Engine.Defaults.KVBudget = config.Size(testKV)
	cfg.Engine.CacheDisk = 0
	cfg.Server.AdminSocket = filepath.Join(root, "state", "admin.sock")
	cfg.Models = append(cfg.Models, config.Model{ID: "m", Path: mkModelDir(b, root, "m"), Source: config.SourceConfig})
	chunks := make([]string, tokens)
	for i := range chunks {
		chunks[i] = benchTokenText
	}
	sc := enginetest.TextScript(chunks...)
	fake := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			if onGenerate != nil {
				onGenerate()
			}
			return sc
		}}
	})
	srv, err := server.New(server.Options{
		Config: cfg, Version: "bench", MemoryLimit: benchMemoryFactor * testFootprint,
		Host:     sysinfo.Host{Chip: "Test Chip", MemoryTotalBytes: benchMemoryFactor * gib},
		Launcher: supervisorFor(b, fake, 0), Log: logger(nil),
	})
	if err != nil {
		b.Fatal(err)
	}
	srv.Start()
	b.Cleanup(func() {
		srv.BeginShutdown()
		ctx, cancel := context.WithTimeout(context.Background(), testWait)
		defer cancel()
		if err := srv.Close(ctx); err != nil {
			b.Errorf("close: %v", err)
		}
	})
	return srv.Handler
}

func serveStream(b *testing.B, h http.Handler) *discardWriter {
	b.Helper()
	return serveStreamBody(b, h, benchStreamBody)
}

func serveStreamBody(b *testing.B, h http.Handler, body string) *discardWriter {
	b.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Host, req.RemoteAddr = benchHost, benchRemote
	w := newDiscardWriter()
	h.ServeHTTP(w, req)
	if w.status != http.StatusOK {
		b.Errorf("status %d", w.status)
	}
	return w
}

// BenchmarkStreamAdmission measures the gateway-added latency from the request entering the handler
// to the generate frame being read by the engine (decode, auth, routing, acquire, socket write).
func BenchmarkStreamAdmission(b *testing.B) { benchAdmission(b, benchStreamBody) }

// BenchmarkStreamAdmissionLongPrompt is the same with a prompt of about benchLongPromptBytes, which
// shows the work that grows with the request body.
func BenchmarkStreamAdmissionLongPrompt(b *testing.B) {
	benchAdmission(b, `{"model":"m","stream":true,"messages":[{"role":"system","content":"`+strings.Repeat("lorem ipsum ", benchLongPromptBytes/len("lorem ipsum "))+`"},{"role":"user","content":"hi"}]}`)
}

func benchAdmission(b *testing.B, body string) {
	var mu sync.Mutex
	var arrived time.Time
	h := benchGateway(b, benchLatencyToks, func() {
		mu.Lock()
		arrived = time.Now()
		mu.Unlock()
	})
	serveStreamBody(b, h, body)
	var total time.Duration
	var n int
	b.ReportAllocs()
	for b.Loop() {
		start := time.Now()
		serveStreamBody(b, h, body)
		mu.Lock()
		total += arrived.Sub(start)
		mu.Unlock()
		n++
	}
	b.ReportMetric(float64(total.Nanoseconds())/float64(n), "ns/to-engine")
}

// benchTokenCost runs `workers` concurrent streams per iteration and reports the cost of one token
// from the engine socket to the flushed SSE chunk (the fake engine's own cost is in the figure).
func benchTokenCost(b *testing.B, workers int) {
	h := benchGateway(b, benchTokens, nil)
	serveStream(b, h)
	var flushes atomic.Int64
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		var wg sync.WaitGroup
		for range workers {
			wg.Go(func() { flushes.Add(int64(serveStream(b, h).flushes)) })
		}
		wg.Wait()
	}
	tokens := float64(b.N * workers * benchTokens)
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/tokens, "ns/token")
	b.ReportMetric(float64(flushes.Load())/tokens, "flush/token")
}

func BenchmarkStreamToken1(b *testing.B)  { benchTokenCost(b, 1) }
func BenchmarkStreamToken8(b *testing.B)  { benchTokenCost(b, benchWorkers8) }
func BenchmarkStreamToken64(b *testing.B) { benchTokenCost(b, benchWorkers64) }
