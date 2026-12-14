package hub

import (
	"crypto/sha1" //nolint:gosec // git blob ids are SHA-1
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"sort"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

const testCommit = "0123456789abcdef0123456789abcdef01234567"

type fakeFile struct {
	data []byte
	lfs  bool
	// wrong serves different bytes of the same length than the listing's checksum describes.
	wrong bool
}

type fakeRepo struct {
	id        string
	commit    string
	pipeline  string
	library   string
	tags      []string
	gated     bool
	token     string
	downloads int64
	files     map[string]*fakeFile
}

// fakeHub is a stand-in for the Hugging Face Hub HTTP API.
type fakeHub struct {
	t   *testing.T
	srv *httptest.Server

	mu    sync.Mutex
	repos map[string]*fakeRepo
	// cutAfter makes the next resolve of a path send that many bytes and then drop the connection.
	cutAfter map[string]int
	// ignoreRange answers ranged resolves with the whole file (status 200).
	ignoreRange bool
	// failNext answers the next n resolve requests with this status.
	failStatus int
	failCount  int
	retryAfter string
	// gate, when set, blocks every resolve until it is closed.
	gate chan struct{}
	// requests records "METHOD path" and the Range / Authorization headers of resolve calls.
	requests []string
	ranges   []string
	auths    []string
	hits     map[string]int
	treePage int
	redirect string
}

func newFakeHub(t *testing.T) *fakeHub {
	t.Helper()
	h := &fakeHub{t: t, repos: map[string]*fakeRepo{}, cutAfter: map[string]int{}, hits: map[string]int{}}
	h.srv = httptest.NewServer(http.HandlerFunc(h.serve))
	t.Cleanup(h.srv.Close)
	return h
}

func (h *fakeHub) URL() string { return h.srv.URL }

func (h *fakeHub) add(r *fakeRepo) *fakeRepo {
	if r.commit == "" {
		r.commit = testCommit
	}
	if r.pipeline == "" {
		r.pipeline = "text-generation"
	}
	h.mu.Lock()
	h.repos[r.id] = r
	h.mu.Unlock()
	return r
}

func (h *fakeHub) hitCount(key string) int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.hits[key]
}

func (f *fakeFile) sha256() string {
	s := sha256.Sum256(f.data)
	return hex.EncodeToString(s[:])
}

func (f *fakeFile) gitOID() string {
	h := sha1.New() //nolint:gosec // see the import
	fmt.Fprintf(h, "blob %d\x00", len(f.data))
	h.Write(f.data)
	return hex.EncodeToString(h.Sum(nil))
}

func (h *fakeHub) serve(w http.ResponseWriter, r *http.Request) {
	segs := strings.Split(strings.Trim(r.URL.Path, "/"), "/")
	h.mu.Lock()
	h.hits[segsKey(segs)]++
	h.mu.Unlock()
	switch {
	case r.URL.Path == "/api/models":
		h.search(w, r)
	case len(segs) >= 6 && segs[0] == "api" && segs[1] == "models" && segs[4] == "revision":
		h.revision(w, r, segs[2]+"/"+segs[3], segs[5])
	case len(segs) >= 6 && segs[0] == "api" && segs[1] == "models" && segs[4] == "tree":
		h.tree(w, r, segs[2]+"/"+segs[3])
	case len(segs) >= 5 && segs[2] == "resolve":
		h.resolve(w, r, segs[0]+"/"+segs[1], segs[3], strings.Join(segs[4:], "/"))
	case len(segs) >= 3 && segs[0] == "cdn":
		h.cdn(w, r, strings.Join(segs[1:], "/"))
	default:
		http.NotFound(w, r)
	}
}

func segsKey(segs []string) string {
	switch {
	case len(segs) >= 5 && segs[0] == "api" && segs[1] == "models":
		return "api/" + segs[4] + "/" + segs[2] + "/" + segs[3]
	case len(segs) >= 3 && segs[2] == "resolve":
		return "resolve/" + segs[0] + "/" + segs[1] + "/" + strings.Join(segs[4:], "/")
	}
	return strings.Join(segs, "/")
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func (h *fakeHub) apiRepo(r *fakeRepo, sized bool) map[string]any {
	sib := make([]map[string]any, 0, len(r.files))
	for _, p := range sortedPaths(r.files) {
		f := r.files[p]
		s := map[string]any{"rfilename": p}
		if sized {
			s["size"] = len(f.data)
			s["blobId"] = f.gitOID()
			if f.lfs {
				s["lfs"] = map[string]any{"sha256": f.sha256(), "size": len(f.data), "pointerSize": 134}
			}
		}
		sib = append(sib, s)
	}
	tags := append([]string{"license:apache-2.0"}, r.tags...)
	owner, _, _ := strings.Cut(r.id, "/")
	var gated any = false
	if r.gated {
		gated = "manual"
	}
	return map[string]any{
		"id": r.id, "author": owner, "sha": r.commit, "private": false, "gated": gated, "disabled": false,
		"lastModified": "2026-01-02T03:04:05.000Z", "downloads": r.downloads, "likes": 7, "pipeline_tag": r.pipeline,
		"library_name": r.library, "tags": tags, "siblings": sib,
	}
}

func sortedPaths(m map[string]*fakeFile) []string {
	out := make([]string, 0, len(m))
	for p := range m {
		out = append(out, p)
	}
	sort.Strings(out)
	return out
}

func (h *fakeHub) search(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	h.mu.Lock()
	var hits []*fakeRepo
	for _, repo := range h.repos {
		switch {
		case q.Get("search") != "" && !strings.Contains(strings.ToLower(repo.id), strings.ToLower(q.Get("search"))):
		case q.Get("pipeline_tag") != "" && q.Get("pipeline_tag") != repo.pipeline:
		case q.Get("author") != "" && !strings.HasPrefix(repo.id, q.Get("author")+"/"):
		case !hasAllTags(repo, q["filter"]):
		default:
			hits = append(hits, repo)
		}
	}
	h.mu.Unlock()
	sort.Slice(hits, func(i, j int) bool {
		if hits[i].downloads != hits[j].downloads {
			return hits[i].downloads > hits[j].downloads
		}
		return hits[i].id < hits[j].id
	})
	limit, _ := strconv.Atoi(q.Get("limit"))
	if limit <= 0 {
		limit = 1000
	}
	start, _ := strconv.Atoi(q.Get("cursor"))
	end := min(start+limit, len(hits))
	out := make([]map[string]any, 0)
	if start < len(hits) {
		for _, repo := range hits[start:end] {
			out = append(out, h.apiRepo(repo, false))
		}
	}
	if end < len(hits) {
		next := url.Values(q)
		next.Set("cursor", strconv.Itoa(end))
		w.Header().Add("Link", fmt.Sprintf(`<%s/api/models?%s>; rel="next"`, h.srv.URL, next.Encode()))
	}
	writeJSON(w, out)
}

func hasAllTags(r *fakeRepo, want []string) bool {
	for _, t := range want {
		found := false
		for _, have := range r.tags {
			found = found || have == t
		}
		if !found {
			return false
		}
	}
	return true
}

func (h *fakeHub) repoOr404(w http.ResponseWriter, id string) *fakeRepo {
	h.mu.Lock()
	defer h.mu.Unlock()
	r, ok := h.repos[id]
	if !ok {
		w.Header().Set("X-Error-Code", "RepoNotFound")
		w.WriteHeader(http.StatusNotFound)
		_, _ = io.WriteString(w, `{"error":"Repository not found"}`)
		return nil
	}
	return r
}

func (h *fakeHub) revision(w http.ResponseWriter, _ *http.Request, id, rev string) {
	r := h.repoOr404(w, id)
	if r == nil {
		return
	}
	if rev != "main" && rev != r.commit {
		w.Header().Set("X-Error-Code", "RevisionNotFound")
		w.WriteHeader(http.StatusNotFound)
		return
	}
	writeJSON(w, h.apiRepo(r, true))
}

func (h *fakeHub) tree(w http.ResponseWriter, req *http.Request, id string) {
	r := h.repoOr404(w, id)
	if r == nil {
		return
	}
	paths := sortedPaths(r.files)
	limit := len(paths)
	if h.treePage > 0 {
		limit = h.treePage
	}
	start, _ := strconv.Atoi(req.URL.Query().Get("cursor"))
	end := min(start+limit, len(paths))
	entries := []map[string]any{}
	for _, p := range paths[start:end] {
		f := r.files[p]
		e := map[string]any{"type": "file", "oid": f.gitOID(), "size": len(f.data), "path": p}
		if f.lfs {
			e["lfs"] = map[string]any{"oid": f.sha256(), "size": len(f.data), "pointerSize": 134}
		}
		entries = append(entries, e)
	}
	if end < len(paths) {
		next := req.URL.Query()
		next.Set("cursor", strconv.Itoa(end))
		w.Header().Add("Link", fmt.Sprintf(`<%s%s?%s>; rel="next"`, h.srv.URL, req.URL.Path, next.Encode()))
	}
	writeJSON(w, entries)
}

func (h *fakeHub) resolve(w http.ResponseWriter, req *http.Request, id, rev, path string) {
	h.mu.Lock()
	h.requests = append(h.requests, req.Method+" "+req.URL.Path)
	h.ranges = append(h.ranges, req.Header.Get("Range"))
	h.auths = append(h.auths, req.Header.Get("Authorization"))
	gate, failStatus, retryAfter := h.gate, h.failStatus, h.retryAfter
	if h.failCount > 0 {
		h.failCount--
	} else {
		failStatus = 0
	}
	cut, doCut := h.cutAfter[path]
	if doCut {
		delete(h.cutAfter, path)
	}
	ignore, redirect := h.ignoreRange, h.redirect
	h.mu.Unlock()
	if gate != nil {
		select {
		case <-gate:
		case <-req.Context().Done():
			return
		}
	}
	r := h.repoOr404(w, id)
	if r == nil {
		return
	}
	if r.gated {
		auth := req.Header.Get("Authorization")
		switch {
		case auth == "":
			w.Header().Set("X-Error-Code", "GatedRepo")
			w.Header().Set("X-Error-Message", "Access to model "+id+" is restricted. echo:"+auth)
			w.WriteHeader(http.StatusUnauthorized)
			return
		case auth != "Bearer "+r.token:
			w.Header().Set("X-Error-Code", "GatedRepo")
			w.Header().Set("X-Error-Message", "you are not allowed, credentials were "+auth)
			w.WriteHeader(http.StatusForbidden)
			return
		}
	}
	if failStatus != 0 {
		if retryAfter != "" {
			w.Header().Set("Retry-After", retryAfter)
		}
		w.WriteHeader(failStatus)
		return
	}
	f, ok := r.files[path]
	if !ok || (rev != "main" && rev != r.commit) {
		w.Header().Set("X-Error-Code", "EntryNotFound")
		w.WriteHeader(http.StatusNotFound)
		return
	}
	if redirect != "" && req.URL.Query().Get("cdn") == "" {
		http.Redirect(w, req, redirect+"/cdn/"+id+"/"+path+"?cdn=1", http.StatusFound)
		return
	}
	h.send(w, req, f, ignore, cut, doCut)
}

func (h *fakeHub) cdn(w http.ResponseWriter, req *http.Request, rest string) {
	h.mu.Lock()
	h.auths = append(h.auths, "cdn:"+req.Header.Get("Authorization"))
	h.mu.Unlock()
	owner, name, path := splitRepoPath(rest)
	h.mu.Lock()
	r := h.repos[owner+"/"+name]
	h.mu.Unlock()
	if r == nil || r.files[path] == nil {
		http.NotFound(w, req)
		return
	}
	h.send(w, req, r.files[path], false, 0, false)
}

func splitRepoPath(rest string) (owner, name, path string) {
	parts := strings.SplitN(rest, "/", 3)
	if len(parts) < 3 {
		return "", "", ""
	}
	return parts[0], parts[1], parts[2]
}

func (h *fakeHub) send(w http.ResponseWriter, req *http.Request, f *fakeFile, ignore bool, cut int, doCut bool) {
	data := f.data
	if f.wrong {
		data = append([]byte(nil), data...)
		for i := range data {
			data[i] ^= 0xff
		}
	}
	start := 0
	fullLen := len(data)
	if rg := req.Header.Get("Range"); rg != "" && !ignore {
		first, last, _ := strings.Cut(strings.TrimPrefix(rg, "bytes="), "-")
		n, err := strconv.Atoi(first)
		end := len(data) - 1
		if m, merr := strconv.Atoi(last); merr == nil {
			end = min(m, end)
		}
		if err != nil {
			http.Error(w, "bad range", http.StatusBadRequest)
			return
		}
		if n >= len(data) {
			w.Header().Set("Content-Range", fmt.Sprintf("bytes */%d", len(data)))
			w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
			return
		}
		start = n
		data = data[:end+1]
		w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", n, end, fullLen))
		w.Header().Set("Content-Length", strconv.Itoa(len(data)-n))
		w.WriteHeader(http.StatusPartialContent)
	} else {
		w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	}
	body := data[start:]
	if doCut {
		_, _ = w.Write(body[:min(cut, len(body))])
		if fl, ok := w.(http.Flusher); ok {
			fl.Flush()
		}
		panic(http.ErrAbortHandler)
	}
	_, _ = w.Write(body)
}

// payload returns n deterministic bytes.
func payload(seed byte, n int) []byte {
	b := make([]byte, n)
	for i := range b {
		b[i] = seed + byte(i%251)
	}
	return b
}

func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}
