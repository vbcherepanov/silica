package server_test

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
)

const hubCommit = "0123456789abcdef0123456789abcdef01234567"

// miniHub serves one repository of the Hugging Face Hub API: search, revision info, tree and resolve.
type miniHub struct {
	srv     *httptest.Server
	weights []byte
	gated   bool
	token   string
	mu      sync.Mutex
	gate    chan struct{}
	auths   []string
}

func newMiniHub(t *testing.T) *miniHub {
	t.Helper()
	h := &miniHub{weights: make([]byte, 64<<10)}
	for i := range h.weights {
		h.weights[i] = byte(i % 251)
	}
	h.srv = httptest.NewServer(http.HandlerFunc(h.serve))
	t.Cleanup(h.srv.Close)
	return h
}

func (h *miniHub) sum() string {
	s := sha256.Sum256(h.weights)
	return hex.EncodeToString(s[:])
}

func (h *miniHub) model() map[string]any {
	return map[string]any{
		"id": "acme/tiny-4bit", "author": "acme", "sha": hubCommit, "gated": h.gated, "downloads": 10, "likes": 3,
		"lastModified": "2026-01-01T00:00:00.000Z", "pipeline_tag": "text-generation", "library_name": "mlx",
		"tags": []string{"mlx", "4-bit", "license:mit"},
		"siblings": []map[string]any{
			{"rfilename": "config.json", "size": 2, "blobId": "9e26dfeeb6e641a33dae4961196235bdb965b21b"},
			{"rfilename": "model.safetensors", "size": len(h.weights), "blobId": "x", "lfs": map[string]any{"sha256": h.sum(), "size": len(h.weights)}},
		},
	}
}

func (h *miniHub) serve(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if r.URL.Path != "/api/models" && !strings.Contains(r.URL.Path, "acme/tiny-4bit") {
		w.Header().Set("X-Error-Code", "RepoNotFound")
		http.NotFound(w, r)
		return
	}
	switch {
	case r.URL.Path == "/api/models":
		_ = json.NewEncoder(w).Encode([]any{h.model()})
	case strings.HasSuffix(r.URL.Path, "/revision/main"):
		_ = json.NewEncoder(w).Encode(h.model())
	case strings.Contains(r.URL.Path, "/tree/"):
		_ = json.NewEncoder(w).Encode([]map[string]any{
			{"type": "file", "oid": "9e26dfeeb6e641a33dae4961196235bdb965b21b", "size": 2, "path": "config.json"},
			{"type": "file", "oid": "x", "size": len(h.weights), "path": "model.safetensors", "lfs": map[string]any{"oid": h.sum(), "size": len(h.weights)}},
		})
	case strings.Contains(r.URL.Path, "/resolve/"):
		h.resolve(w, r)
	default:
		http.NotFound(w, r)
	}
}

func (h *miniHub) resolve(w http.ResponseWriter, r *http.Request) {
	h.mu.Lock()
	h.auths = append(h.auths, r.Header.Get("Authorization"))
	gate := h.gate
	h.mu.Unlock()
	if gate != nil {
		select {
		case <-gate:
		case <-r.Context().Done():
			return
		}
	}
	if h.gated && r.Header.Get("Authorization") != "Bearer "+h.token {
		w.Header().Set("X-Error-Code", "GatedRepo")
		w.WriteHeader(http.StatusUnauthorized)
		return
	}
	body := h.weights
	if strings.HasSuffix(r.URL.Path, "config.json") {
		body = []byte("{}")
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(body)))
	_, _ = w.Write(body)
}

func hubEnv(t *testing.T, h *miniHub, withModelsDir bool) (*env, string) {
	t.Helper()
	models := t.TempDir()
	e := adminEnv(t, envOptions{cfg: func(c *config.Config) {
		c.Hub.URL = h.srv.URL
		c.Hub.RetryBackoff, c.Hub.RetryMaxBackoff = time.Millisecond, 2*time.Millisecond
		if withModelsDir {
			c.ModelsDir = []string{models}
		}
	}})
	return e, models
}

func waitDownload(t *testing.T, e *env, id string, states ...string) []byte {
	t.Helper()
	var last []byte
	waitFor(t, "download "+id, func() bool {
		_, last = e.get("/admin/api/hub/downloads/" + id)
		state, _ := jget(t, last, "state").(string)
		for _, s := range states {
			if state == s {
				return true
			}
		}
		return false
	})
	return last
}

func TestHubRoutesLiveOnTheAdminSocketOnly(t *testing.T) {
	h := newMiniHub(t)
	e, _ := hubEnv(t, h, true)
	for _, tc := range []struct{ method, path string }{
		{"GET", "/admin/api/hub"}, {"GET", "/admin/api/hub/search?q=x"}, {"GET", "/admin/api/hub/featured"},
		{"GET", "/admin/api/hub/models/acme/tiny-4bit"}, {"GET", "/admin/api/hub/downloads"}, {"POST", "/admin/api/hub/downloads"},
		{"GET", "/admin/api/hub/token"}, {"PUT", "/admin/api/hub/token"},
	} {
		if resp, body := e.do(tc.method, tc.path, "", onTCP(), bearer("sk-api")); resp.StatusCode != 404 {
			t.Fatalf("%s %s on TCP: %d %s", tc.method, tc.path, resp.StatusCode, body)
		}
	}
	resp, body := e.get("/admin/api/hub")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "base_url", h.srv.URL)
	want(t, body, "downloads_enabled", true)
	want(t, body, "token.configured", false)
	want(t, body, "token.source", "none")
	if free, _ := jget(t, body, "free_bytes").(float64); free <= 0 {
		t.Errorf("free_bytes = %v: %s", jget(t, body, "free_bytes"), body)
	}
	want(t, body, "min_free_bytes", config.DefaultHubMinFree)
	want(t, body, "reserved_bytes", 0)
}

func TestHubInfoHasNoDiskNumbersWithoutModelsDir(t *testing.T) {
	e, _ := hubEnv(t, newMiniHub(t), false)
	_, body := e.get("/admin/api/hub")
	for _, k := range []string{"free_bytes", "min_free_bytes", "reserved_bytes"} {
		if v := jget(t, body, k); v != nil {
			t.Errorf("%s = %v, want null", k, v)
		}
	}
}

func TestHubSearchDetailAndFeatured(t *testing.T) {
	h := newMiniHub(t)
	e, _ := hubEnv(t, h, true)
	resp, body := e.get("/admin/api/hub/search?q=tiny&kind=chat&format=mlx&limit=5&sort=likes")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "results.0.id", "acme/tiny-4bit")
	want(t, body, "results.0.kind", "chat")
	want(t, body, "results.0.format", "mlx")
	want(t, body, "results.0.quantization", "4-bit")
	want(t, body, "results.0.license", "mit")
	want(t, body, "results.0.size_bytes", len(h.weights)+2)
	want(t, body, "results.0.fit.verdict", "fits")
	if free, _ := jget(t, body, "results.0.fit.free_bytes").(float64); free <= 0 {
		t.Fatalf("fit.free_bytes = %v", free)
	}
	want(t, body, "results.0.supported", true)
	want(t, body, "results.0.unsupported_reason", "<nil>")
	want(t, body, "results.0.installed", false)
	want(t, body, "next_cursor", "<nil>")
	want(t, body, "sizes_complete", true)

	for _, bad := range []string{"kind=poem", "format=onnx", "limit=abc", "limit=999", "sizes=maybe", "supported=maybe", "sort=random"} {
		if resp, body := e.get("/admin/api/hub/search?" + bad); resp.StatusCode != 400 {
			t.Fatalf("%s: %d %s", bad, resp.StatusCode, body)
		} else {
			want(t, body, "error.code", "bad_request")
		}
	}

	resp, body = e.get("/admin/api/hub/models/acme/tiny-4bit")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "commit", hubCommit)
	want(t, body, "files.1.path", "model.safetensors")
	want(t, body, "files.1.sha256", h.sum())
	want(t, body, "files.1.lfs", true)
	want(t, body, "variants", "[]")

	resp, body = e.get("/admin/api/hub/models/acme/missing")
	if resp.StatusCode != 404 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}

	resp, body = e.get("/admin/api/hub/featured")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if _, ok := jget(t, body, "models").([]any); !ok {
		t.Fatalf("featured models missing: %s", body)
	}
	want(t, body, "offline", false)
}

func TestHubDownloadInstallsAndRegistersTheModel(t *testing.T) {
	h := newMiniHub(t)
	e, models := hubEnv(t, h, true)
	resp, body := e.post("/admin/api/hub/downloads", `{"repo":"acme/tiny-4bit"}`)
	if resp.StatusCode != 202 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	id, _ := jget(t, body, "id").(string)
	want(t, body, "name", "tiny-4bit")
	want(t, body, "commit", hubCommit)
	want(t, body, "total_bytes", len(h.weights)+2)

	done := waitDownload(t, e, id, "completed", "failed")
	want(t, done, "state", "completed")
	want(t, done, "installed_as", "tiny-4bit")
	want(t, done, "done_bytes", len(h.weights)+2)
	want(t, done, "files.1.state", "done")
	if got, err := os.ReadFile(filepath.Join(models, "tiny-4bit", "model.safetensors")); err != nil || len(got) != len(h.weights) {
		t.Fatalf("installed weights: %d bytes, %v", len(got), err)
	}

	_, list := e.get("/admin/api/models")
	var listed struct {
		Models []struct {
			ID     string `json:"id"`
			Source string `json:"source"`
		} `json:"models"`
	}
	if err := json.Unmarshal(list, &listed); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, m := range listed.Models {
		found = found || m.ID == "tiny-4bit"
	}
	if !found {
		t.Fatalf("the downloaded model was not registered: %s", list)
	}
	_, s := e.get("/admin/api/hub/search?q=tiny")
	want(t, s, "results.0.installed", true)
	want(t, s, "results.0.installed_as", "tiny-4bit")

	_, all := e.get("/admin/api/hub/downloads")
	want(t, all, "downloads.0.id", id)
	if resp, _ := e.post("/admin/api/hub/downloads", `{"repo":"acme/tiny-4bit"}`); resp.StatusCode != 409 {
		t.Fatalf("second download of an installed model: %d", resp.StatusCode)
	}
	resp, body = e.do(http.MethodDelete, "/admin/api/hub/downloads/"+id, "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "removed", 1)
	_, body = e.post("/admin/api/hub/downloads/clear", "")
	want(t, body, "removed", 0)
	if resp, _ := e.get("/admin/api/hub/downloads/" + id); resp.StatusCode != 404 {
		t.Fatalf("removed download still there: %d", resp.StatusCode)
	}
	_, m := e.get("/metrics")
	if !strings.Contains(string(m), `silica:hub_downloads_total{outcome="completed"} 1`) || !strings.Contains(string(m), "silica:hub_request_duration_seconds_count") {
		t.Fatalf("hub metrics missing:\n%s", grepLines(string(m), "silica:hub"))
	}
}

func grepLines(text, sub string) string {
	var out []string
	for _, l := range strings.Split(text, "\n") {
		if strings.Contains(l, sub) {
			out = append(out, l)
		}
	}
	return strings.Join(out, "\n")
}

func TestHubDownloadErrorCodes(t *testing.T) {
	h := newMiniHub(t)
	e, _ := hubEnv(t, h, true)
	for name, tc := range map[string]struct {
		method, path, body string
		status             int
		code               string
	}{
		"bad json":          {"POST", "/admin/api/hub/downloads", `{`, 400, "bad_request"},
		"unknown field":     {"POST", "/admin/api/hub/downloads", `{"repo":"a/b","bogus":1}`, 400, "bad_request"},
		"bad repo":          {"POST", "/admin/api/hub/downloads", `{"repo":"nonsense"}`, 400, "bad_request"},
		"missing repo":      {"POST", "/admin/api/hub/downloads", `{"repo":"acme/none"}`, 404, "not_found"},
		"unknown download":  {"GET", "/admin/api/hub/downloads/dl_0000000000000000", "", 404, "download_not_found"},
		"pause unknown":     {"POST", "/admin/api/hub/downloads/dl_0000000000000000/pause", "", 404, "download_not_found"},
		"remove unknown":    {"DELETE", "/admin/api/hub/downloads/dl_0000000000000000", "", 404, "download_not_found"},
		"empty token":       {"PUT", "/admin/api/hub/token", `{"token":"  "}`, 400, "invalid_hub_token"},
		"token unknown key": {"PUT", "/admin/api/hub/token", `{"tok":"x"}`, 400, "bad_request"},
	} {
		resp, body := e.do(tc.method, tc.path, tc.body)
		if resp.StatusCode != tc.status {
			t.Errorf("%s: %d %s", name, resp.StatusCode, body)
			continue
		}
		want(t, body, "error.code", tc.code)
	}

	none, _ := hubEnv(t, h, false)
	resp, body := none.post("/admin/api/hub/downloads", `{"repo":"acme/tiny-4bit"}`)
	if resp.StatusCode != 409 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "error.code", "no_models_dir")
	_, info := none.get("/admin/api/hub")
	want(t, info, "downloads_enabled", false)
	want(t, info, "models_dir", "<nil>")
	if resp, _ := none.get("/admin/api/hub/search?q=tiny"); resp.StatusCode != 200 {
		t.Fatalf("search without a models dir: %d", resp.StatusCode)
	}
}

func TestHubGatedModelNeedsTheStoredToken(t *testing.T) {
	h := newMiniHub(t)
	h.gated, h.token = true, "hf_goodgoodgoodgood1234"
	e, _ := hubEnv(t, h, true)

	resp, body := e.post("/admin/api/hub/downloads", `{"repo":"acme/tiny-4bit"}`)
	if resp.StatusCode != 403 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "error.code", "gated_repo")

	resp, body = e.do(http.MethodPut, "/admin/api/hub/token", `{"token":"`+h.token+`"}`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "configured", true)
	want(t, body, "source", "file")
	if strings.Contains(string(body), h.token) {
		t.Fatal("the token came back in the response")
	}
	_, st := e.get("/admin/api/hub/token")
	if strings.Contains(string(st), h.token) {
		t.Fatal("the token came back in the status")
	}
	state := filepath.Join(filepath.Dir(e.cfg.Server.AdminSocket), "hub-token.json")
	info, err := os.Stat(state)
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("token file %v %v", info, err)
	}

	resp, body = e.post("/admin/api/hub/downloads", `{"repo":"acme/tiny-4bit"}`)
	if resp.StatusCode != 202 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	id, _ := jget(t, body, "id").(string)
	waitDownload(t, e, id, "completed")

	resp, body = e.do(http.MethodDelete, "/admin/api/hub/token", "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "configured", false)
	if _, err := os.Stat(state); !os.IsNotExist(err) {
		t.Fatalf("token file kept: %v", err)
	}
}

func TestHubDownloadPauseResumeCancelRoutes(t *testing.T) {
	h := newMiniHub(t)
	h.gate = make(chan struct{})
	e, models := hubEnv(t, h, true)
	_, body := e.post("/admin/api/hub/downloads", `{"repo":"acme/tiny-4bit","name":"copy-one"}`)
	id, _ := jget(t, body, "id").(string)
	waitFor(t, "worker at the hub", func() bool { h.mu.Lock(); defer h.mu.Unlock(); return len(h.auths) > 0 })

	resp, body := e.post("/admin/api/hub/downloads/"+id+"/pause", "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "state", "paused")
	if resp, body := e.post("/admin/api/hub/downloads/"+id+"/pause", ""); resp.StatusCode != 409 {
		t.Fatalf("pause twice: %d %s", resp.StatusCode, body)
	}
	if resp, body := e.do(http.MethodDelete, "/admin/api/hub/downloads/"+id, ""); resp.StatusCode != 409 {
		t.Fatalf("remove of a paused download: %d %s", resp.StatusCode, body)
	}
	close(h.gate)
	h.mu.Lock()
	h.gate = nil
	h.mu.Unlock()
	resp, body = e.post("/admin/api/hub/downloads/"+id+"/resume", "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	waitDownload(t, e, id, "completed")
	if _, err := os.Stat(filepath.Join(models, "copy-one", "config.json")); err != nil {
		t.Fatal(err)
	}
	if resp, body := e.post("/admin/api/hub/downloads/"+id+"/cancel", ""); resp.StatusCode != 409 {
		t.Fatalf("cancel of a completed download: %d %s", resp.StatusCode, body)
	}

	h.mu.Lock()
	h.gate = make(chan struct{})
	h.mu.Unlock()
	_, body = e.post("/admin/api/hub/downloads", `{"repo":"acme/tiny-4bit","name":"copy-two"}`)
	two, _ := jget(t, body, "id").(string)
	resp, body = e.post("/admin/api/hub/downloads/"+two+"/cancel", "")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "state", "cancelled")
	if _, err := os.Stat(filepath.Join(models, "copy-two")); !os.IsNotExist(err) {
		t.Fatal("cancelled download was installed")
	}
}

func TestHubDownloadProgressIsStreamedOnTheEventsRoute(t *testing.T) {
	h := newMiniHub(t)
	e, _ := hubEnv(t, h, true)
	resp, err := http.Get(e.as.URL + "/admin/api/events")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	_, body := e.post("/admin/api/hub/downloads", `{"repo":"acme/tiny-4bit"}`)
	id, _ := jget(t, body, "id").(string)

	sc := bufio.NewScanner(resp.Body)
	deadline := time.After(10 * time.Second)
	found := make(chan string, 1)
	go func() {
		event := ""
		for sc.Scan() {
			line := sc.Text()
			if v, ok := strings.CutPrefix(line, "event: "); ok {
				event = v
			}
			if data, ok := strings.CutPrefix(line, "data: "); ok && event == "downloads" && strings.Contains(data, id) {
				found <- data
				return
			}
		}
	}()
	select {
	case data := <-found:
		want(t, []byte(data), "downloads.0.id", id)
	case <-deadline:
		t.Fatal("no downloads event on the event stream")
	}
	waitDownload(t, e, id, "completed")
}

func TestHubMinFreeIsAHundredthOfTheModelsVolume(t *testing.T) {
	h := newMiniHub(t)
	models := t.TempDir()
	volume := int64(40) * gib
	e := adminEnv(t, envOptions{volume: volume, cfg: func(c *config.Config) {
		c.Hub.URL, c.ModelsDir = h.srv.URL, []string{models}
	}})
	_, body := e.get("/admin/api/hub")
	want(t, body, "min_free_bytes", volume*config.HubMinFreePercent/100)

	fixed := adminEnv(t, envOptions{volume: volume, cfg: func(c *config.Config) {
		c.Hub.URL, c.ModelsDir, c.Hub.MinFree = h.srv.URL, []string{models}, config.AutoSize(3*gib)
	}})
	_, body = fixed.get("/admin/api/hub")
	want(t, body, "min_free_bytes", 3*gib)
}
