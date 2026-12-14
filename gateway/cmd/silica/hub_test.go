package main

import (
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

type fakeAdmin struct {
	mu       sync.Mutex
	requests []string
	bodies   []string
	polls    int
}

func (f *fakeAdmin) record(r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	f.mu.Lock()
	defer f.mu.Unlock()
	f.requests = append(f.requests, r.Method+" "+r.URL.RequestURI())
	f.bodies = append(f.bodies, string(raw))
}

func (f *fakeAdmin) saw(want string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, r := range f.requests {
		if r == want {
			return true
		}
	}
	return false
}

func dl(state string, done int, errJSON, installed string) string {
	return fmt.Sprintf(`{"id":"dl_1","repo":"acme/tiny","revision":"main","commit":"0123456789abcdef0123456789abcdef01234567","name":"tiny","variant":null,"state":%q,"phase":null,"error":%s,"interrupted":false,"total_bytes":2048,"done_bytes":%d,"speed_bps":512,"eta_ms":2000,"files_total":1,"files_done":0,"attempt":0,"installed_as":%s}`,
		state, errJSON, done, installed)
}

func startFakeAdmin(t *testing.T) (*fakeAdmin, string) {
	t.Helper()
	f := &fakeAdmin{}
	dir, err := os.MkdirTemp("/tmp", "sil")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	sock := filepath.Join(dir, "a.sock")
	ln, err := net.Listen("unix", sock)
	if err != nil {
		t.Fatal(err)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /admin/api/hub/search", func(w http.ResponseWriter, r *http.Request) {
		f.record(r)
		if r.URL.Query().Get("q") == "boom" {
			w.WriteHeader(http.StatusBadGateway)
			_, _ = w.Write([]byte(`{"error":{"code":"hub_unavailable","message":"the hub is unreachable"}}`))
			return
		}
		_, _ = w.Write([]byte(`{"results":[{"id":"acme/tiny","author":"acme","name":"tiny","kind":"chat","format":"mlx","quantization":"4-bit","downloads":42,"likes":1,"gated":true,"size_bytes":2048,"weights_bytes":2000,"variant_count":0,"fit":{"verdict":"fits"},"installed":true,"installed_as":"tiny"},{"id":"acme/multi-GGUF","kind":"chat","format":"gguf","downloads":5,"size_bytes":null,"variant_count":3,"fit":{"verdict":"unknown"}}],"next_cursor":"CUR","sizes_complete":false}`))
	})
	mux.HandleFunc("POST /admin/api/hub/downloads", func(w http.ResponseWriter, r *http.Request) {
		f.record(r)
		if strings.Contains(f.bodies[len(f.bodies)-1], "multi") {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"code":"variant_required","message":"choose a variant","details":{"variants":["Q4_K_M","Q8_0"]}}}`))
			return
		}
		w.WriteHeader(http.StatusAccepted)
		_, _ = w.Write([]byte(dl("running", 0, "null", "null")))
	})
	mux.HandleFunc("GET /admin/api/hub/downloads/{id}", func(w http.ResponseWriter, r *http.Request) {
		f.record(r)
		f.mu.Lock()
		f.polls++
		n := f.polls
		f.mu.Unlock()
		if n < 2 {
			_, _ = w.Write([]byte(dl("running", 1024, "null", "null")))
			return
		}
		_, _ = w.Write([]byte(dl("completed", 2048, "null", `"tiny"`)))
	})
	mux.HandleFunc("GET /admin/api/hub/downloads", func(w http.ResponseWriter, r *http.Request) {
		f.record(r)
		_, _ = w.Write([]byte(`{"downloads":[` + dl("failed", 1024, `{"code":"checksum_mismatch","message":"checksum mismatch"}`, "null") + `]}`))
	})
	mux.HandleFunc("POST /admin/api/hub/downloads/clear", func(w http.ResponseWriter, r *http.Request) {
		f.record(r)
		_, _ = w.Write([]byte(`{"removed":2}`))
	})
	mux.HandleFunc("POST /admin/api/hub/downloads/{id}/{action}", func(w http.ResponseWriter, r *http.Request) {
		f.record(r)
		_, _ = w.Write([]byte(dl("paused", 1024, "null", "null")))
	})
	mux.HandleFunc("DELETE /admin/api/hub/downloads/{id}", func(w http.ResponseWriter, r *http.Request) {
		f.record(r)
		_, _ = w.Write([]byte(`{"removed":1}`))
	})
	mux.HandleFunc("PUT /admin/api/hub/token", func(w http.ResponseWriter, r *http.Request) {
		f.record(r)
		_, _ = w.Write([]byte(`{"configured":true,"source":"file"}`))
	})
	mux.HandleFunc("GET /admin/api/hub/token", func(w http.ResponseWriter, r *http.Request) {
		f.record(r)
		_, _ = w.Write([]byte(`{"configured":false,"source":"none"}`))
	})
	mux.HandleFunc("DELETE /admin/api/hub/token", func(w http.ResponseWriter, r *http.Request) {
		f.record(r)
		_, _ = w.Write([]byte(`{"configured":false,"source":"none"}`))
	})
	mux.HandleFunc("GET /admin/api/hub", func(w http.ResponseWriter, r *http.Request) {
		f.record(r)
		_, _ = w.Write([]byte(`{"base_url":"https://huggingface.co","downloads_enabled":false,"models_dir":null,"token":{"configured":false,"source":"none"}}`))
	})
	srv := &http.Server{Handler: mux}
	go func() { _ = srv.Serve(ln) }()
	t.Cleanup(func() { _ = srv.Close() })
	return f, sock
}

func TestSearchCommandPrintsTableAndPassesFilters(t *testing.T) {
	f, sock := startFakeAdmin(t)
	code, out, errOut := runCmd("search", "qwen 3", "--kind", "chat", "--format=mlx", "--limit", "5", "--socket", sock)
	if code != exitOK {
		t.Fatalf("%d %s", code, errOut)
	}
	for _, want := range []string{"acme/tiny", "4-bit", "2.0 KiB", "installed,gated", "3 variants", "--cursor CUR", "some sizes could not be looked up"} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	if !f.saw("GET /admin/api/hub/search?format=mlx&kind=chat&limit=5&q=qwen+3") {
		t.Fatalf("requests %v", f.requests)
	}
	if code, out, _ = runCmd("search", "--json", "--socket", sock, "x"); code != exitOK || !strings.Contains(out, `"next_cursor": "CUR"`) {
		t.Fatalf("json: %d %s", code, out)
	}
	code, _, errOut = runCmd("search", "boom", "--socket", sock)
	if code != exitFailure || !strings.Contains(errOut, "the hub is unreachable") {
		t.Fatalf("%d %s", code, errOut)
	}
	if code, _, _ = runCmd("search", "a", "b", "--socket", sock); code != exitUsage {
		t.Fatalf("two queries: %d", code)
	}
	if code, _, errOut = runCmd("search", "x", "--socket", filepath.Join(t.TempDir(), "none.sock")); code != exitFailure || errOut == "" {
		t.Fatalf("no gateway: %d %q", code, errOut)
	}
}

func TestPullCommandFollowsTheDownload(t *testing.T) {
	f, sock := startFakeAdmin(t)
	code, out, errOut := runCmd("pull", "acme/tiny", "--revision", "v1", "--file", "*.json", "--file=*.safetensors", "--name", "mine", "--socket", sock)
	if code != exitOK {
		t.Fatalf("%d %s %s", code, out, errOut)
	}
	for _, want := range []string{"download dl_1: acme/tiny@0123456789ab as tiny, 2.0 KiB", "50%", "100%", "installed as tiny"} {
		if !strings.Contains(out, want) {
			t.Errorf("output lacks %q:\n%s", want, out)
		}
	}
	body := f.bodies[0]
	for _, want := range []string{`"repo":"acme/tiny"`, `"revision":"v1"`, `"files":["*.json","*.safetensors"]`, `"name":"mine"`} {
		if !strings.Contains(body, want) {
			t.Errorf("request body lacks %q: %s", want, body)
		}
	}

	f.mu.Lock()
	f.requests = nil
	f.mu.Unlock()
	if code, out, _ = runCmd("pull", "--detach", "acme/tiny", "--socket", sock); code != exitOK || strings.Contains(out, "100%") {
		t.Fatalf("detach: %d %s", code, out)
	}
	if f.saw("GET /admin/api/hub/downloads/dl_1") {
		t.Fatal("--detach polled the download")
	}
	code, _, errOut = runCmd("pull", "acme/multi", "--socket", sock)
	if code != exitFailure || !strings.Contains(errOut, "variants: Q4_K_M, Q8_0") {
		t.Fatalf("%d %s", code, errOut)
	}
	if code, _, _ = runCmd("pull", "--socket", sock); code != exitUsage {
		t.Fatalf("no repo: %d", code)
	}
}

func TestDownloadsCommand(t *testing.T) {
	f, sock := startFakeAdmin(t)
	code, out, errOut := runCmd("downloads", "--socket", sock)
	if code != exitOK || !strings.Contains(out, "dl_1") || !strings.Contains(out, "checksum mismatch") {
		t.Fatalf("%d %s %s", code, out, errOut)
	}
	for action, route := range map[string]string{
		"pause": "POST /admin/api/hub/downloads/dl_1/pause", "resume": "POST /admin/api/hub/downloads/dl_1/resume",
		"cancel": "POST /admin/api/hub/downloads/dl_1/cancel", "remove": "DELETE /admin/api/hub/downloads/dl_1",
	} {
		if code, _, errOut = runCmd("downloads", action, "dl_1", "--socket", sock); code != exitOK || !f.saw(route) {
			t.Errorf("%s: %d %s %v", action, code, errOut, f.requests)
		}
	}
	if code, out, _ = runCmd("downloads", "clear", "--socket", sock); code != exitOK || !strings.Contains(out, "removed 2") {
		t.Fatalf("clear: %d %s", code, out)
	}
	for _, args := range [][]string{{"pause"}, {"list", "x"}, {"explode", "dl_1"}, {"clear", "dl_1"}} {
		if code, _, _ = runCmd(append([]string{"downloads"}, append(args, "--socket", sock)...)...); code != exitUsage {
			t.Errorf("%v: %d", args, code)
		}
	}
}

func TestHubTokenCommandsNeverTakeTheTokenFromArguments(t *testing.T) {
	f, sock := startFakeAdmin(t)
	file := filepath.Join(t.TempDir(), "tok")
	if err := os.WriteFile(file, []byte("hf_filetokenfiletoken\nsecond line\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	code, out, errOut := runCmd("hub", "token", "set", "--token-file", file, "--socket", sock)
	if code != exitOK || !strings.Contains(out, "configured (file)") || strings.Contains(out+errOut, "hf_filetoken") {
		t.Fatalf("%d %s %s", code, out, errOut)
	}
	if !strings.Contains(f.bodies[len(f.bodies)-1], `"token":"hf_filetokenfiletoken"`) {
		t.Fatalf("body %v", f.bodies)
	}
	if code, out, _ = runCmd("hub", "token", "status", "--socket", sock); code != exitOK || !strings.Contains(out, "no hub token configured") {
		t.Fatalf("status: %d %s", code, out)
	}
	if code, _, _ = runCmd("hub", "token", "delete", "--socket", sock); code != exitOK || !f.saw("DELETE /admin/api/hub/token") {
		t.Fatalf("delete: %d", code)
	}
	if code, out, _ = runCmd("hub", "status", "--socket", sock); code != exitOK || !strings.Contains(out, "downloads disabled") {
		t.Fatalf("hub status: %d %s", code, out)
	}
	empty := filepath.Join(t.TempDir(), "empty")
	if err := os.WriteFile(empty, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if code, _, _ = runCmd("hub", "token", "set", "--token-file", empty, "--socket", sock); code != exitUsage {
		t.Fatalf("empty file: %d", code)
	}
	if code, _, _ = runCmd("hub", "token", "set", "--token-file", filepath.Join(t.TempDir(), "none"), "--socket", sock); code != exitUsage {
		t.Fatalf("missing file: %d", code)
	}
	if code, _, _ = runCmd("hub", "token", "set", "hf_argvtoken", "--socket", sock); code == exitOK {
		t.Fatal("a token on the command line was accepted")
	}
	if code, _, _ = runCmd("hub"); code != exitUsage {
		t.Fatalf("hub alone: %d", code)
	}
	if code, _, _ = runCmd("hub", "frobnicate"); code != exitUsage {
		t.Fatalf("hub frobnicate: %d", code)
	}
}

func TestFormatBytesAndProgressLine(t *testing.T) {
	for in, want := range map[int64]string{0: "0 B", 1023: "1023 B", 1024: "1.0 KiB", 3 << 30: "3.0 GiB", 5 << 40: "5.0 TiB"} {
		if got := formatBytes(in); got != want {
			t.Errorf("%d = %q, want %q", in, got, want)
		}
	}
}
