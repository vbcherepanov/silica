package hub

import (
	"bytes"
	"context"
	"log/slog"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

type fakeRegistry struct {
	mu      sync.Mutex
	rescans int
	err     error
}

func (r *fakeRegistry) Rescan() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.rescans++
	return r.err
}

func (r *fakeRegistry) count() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.rescans
}

type fakeHost struct {
	limit int64
	// free is the memory free now; zero means all of the limit.
	free int64
	ids  []string
}

func (h fakeHost) EstimateFit(kind string, weights int64, cost models.KVCost, modelLen int) models.FitEstimate {
	kv, seqs := models.NonChatScratchBytes, 1
	if models.IsChatKind(kind) {
		kv, seqs = models.KVBudgetFor(cost, 0, modelLen, h.limit), models.EngineDefaultNumSeqs
		if cost.PerToken <= 0 {
			kv = 256 << 20
		}
	}
	free := h.free
	if free == 0 {
		free = h.limit
	}
	return models.FitEstimate{FootprintBytes: models.Footprint(weights, kv), LimitBytes: h.limit, FreeBytes: free, KVBudgetBytes: kv, Sequences: seqs}
}

func (h fakeHost) ModelIDs() []string { return h.ids }

type testObserver struct {
	requests  atomic.Int64
	bytes     atomic.Int64
	retries   atomic.Int64
	completed atomic.Int64
	failed    atomic.Int64
	cancelled atomic.Int64
	mu        sync.Mutex
	reasons   []string
}

func (o *testObserver) HubRequest(string, string, time.Duration) { o.requests.Add(1) }
func (o *testObserver) HubDownloadBytes(n int64)                 { o.bytes.Add(n) }
func (o *testObserver) HubDownloadRetry(reason string) {
	o.retries.Add(1)
	o.mu.Lock()
	o.reasons = append(o.reasons, reason)
	o.mu.Unlock()
}

func (o *testObserver) HubDownloadFinished(outcome string, _ time.Duration) {
	switch outcome {
	case "completed":
		o.completed.Add(1)
	case "failed":
		o.failed.Add(1)
	case "cancelled":
		o.cancelled.Add(1)
	}
}

// testEnv is a download manager wired to a fake hub and temporary directories.
type testEnv struct {
	t      *testing.T
	hub    *fakeHub
	root   string
	state  string
	client *Client
	token  *TokenStore
	dl     *Downloads
	reg    *fakeRegistry
	obs    *testObserver
	logs   *bytes.Buffer
	opt    DownloadOptions
	free   atomic.Int64
}

func (e *testEnv) logText() string { return e.logs.String() }

// syncBuffer is a log sink safe for concurrent writers.
type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func newTestEnv(t *testing.T, tweak ...func(*DownloadOptions)) *testEnv {
	t.Helper()
	e := &testEnv{t: t, hub: newFakeHub(t), root: t.TempDir(), state: t.TempDir(), reg: &fakeRegistry{}, obs: &testObserver{}}
	sb := &syncBuffer{}
	e.logs = &bytes.Buffer{}
	log := slog.New(slog.NewJSONHandler(sb, &slog.HandlerOptions{Level: slog.LevelDebug}))
	t.Cleanup(func() { e.logs.WriteString(sb.buf.String()) })
	e.token = OpenTokenStore(filepath.Join(e.state, TokenFileName), "", log, nil)
	var err error
	e.client, err = NewClient(ClientOptions{BaseURL: e.hub.URL(), UserAgent: "silica/test", RequestTimeout: 5 * time.Second, Token: e.token, Observer: e.obs})
	if err != nil {
		t.Fatal(err)
	}
	e.free.Store(1 << 40)
	e.opt = DownloadOptions{
		Root: e.root, StatePath: filepath.Join(e.state, DownloadsFileName), MaxDownloads: 2, MaxRetries: 4,
		Backoff: time.Millisecond, MaxBackoff: 5 * time.Millisecond, RetryAfterCap: 50 * time.Millisecond, StallTimeout: 5 * time.Second,
		Free: func(string) (int64, error) { return e.free.Load(), nil }, Registry: e.reg, Observer: e.obs, Log: log,
		Rand: func() float64 { return 0.5 },
	}
	for _, f := range tweak {
		f(&e.opt)
	}
	e.dl = NewDownloads(e.client, e.opt)
	e.dl.Start()
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := e.dl.Close(ctx); err != nil {
			t.Errorf("close: %v", err)
		}
	})
	return e
}

// reopen simulates a gateway restart: a new manager over the same state and models directory.
func (e *testEnv) reopen(tweak ...func(*DownloadOptions)) {
	e.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := e.dl.Close(ctx); err != nil {
		e.t.Fatal(err)
	}
	opt := e.opt
	for _, f := range tweak {
		f(&opt)
	}
	e.dl = NewDownloads(e.client, opt)
	e.dl.Start()
}

func (e *testEnv) waitState(id string, states ...string) DownloadView {
	e.t.Helper()
	var last DownloadView
	eventually(e.t, "download "+id+" to reach "+states[0], func() bool {
		v, err := e.dl.Get(id)
		if err != nil {
			e.t.Fatal(err)
		}
		last = v
		for _, s := range states {
			if v.State == s {
				return true
			}
		}
		return false
	})
	return last
}

func (e *testEnv) start(repo string, mut ...func(*StartRequest)) DownloadView {
	e.t.Helper()
	v, err := e.startErr(repo, mut...)
	if err != nil {
		e.t.Fatal(err)
	}
	return v
}

func (e *testEnv) startErr(repo string, mut ...func(*StartRequest)) (DownloadView, error) {
	req := StartRequest{Repo: repo}
	for _, m := range mut {
		m(&req)
	}
	return e.dl.StartDownload(context.Background(), req)
}

func (e *testEnv) readInstalled(name, file string) []byte {
	e.t.Helper()
	b, err := os.ReadFile(filepath.Join(e.root, name, file))
	if err != nil {
		e.t.Fatal(err)
	}
	return b
}

// smallRepo adds a repo with a config.json (git) and a weights file (LFS).
func (h *fakeHub) smallRepo(id string, weightsLen int) *fakeRepo {
	return h.add(&fakeRepo{id: id, library: "mlx", tags: []string{"mlx", "4-bit"}, downloads: 100, files: map[string]*fakeFile{
		"config.json":       {data: []byte(`{"model_type":"x"}`)},
		"model.safetensors": {data: payload(1, weightsLen), lfs: true},
	}})
}
