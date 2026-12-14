package hub

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func testClient(t *testing.T, url string, tok TokenSource) *Client {
	t.Helper()
	c, err := NewClient(ClientOptions{BaseURL: url, UserAgent: "silica/test", RequestTimeout: 2 * time.Second, Token: tok})
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestSearchMapsFieldsAndPaginates(t *testing.T) {
	h := newFakeHub(t)
	for i, id := range []string{"acme/a", "acme/b", "acme/c"} {
		r := h.smallRepo(id, 10)
		r.downloads = int64(100 - i)
	}
	h.add(&fakeRepo{id: "other/embed", pipeline: "feature-extraction", tags: []string{"gguf"}, downloads: 5, files: map[string]*fakeFile{"m.gguf": {data: []byte("x")}}})
	c := testClient(t, h.URL(), nil)

	page, err := c.Search(context.Background(), SearchQuery{Text: "acme", Sort: "downloads", Limit: 2, Filters: []string{"mlx"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(page.Items) != 2 || page.Items[0].ID != "acme/a" || page.NextCursor == "" {
		t.Fatalf("page 1: %+v", page)
	}
	first := page.Items[0]
	if first.Author != "acme" || first.Downloads != 100 || first.Likes != 7 || first.License != "apache-2.0" || first.Gated ||
		first.PipelineTag != "text-generation" || first.Library != "mlx" || first.LastModified.IsZero() || first.SHA != testCommit {
		t.Fatalf("mapped item %+v", first)
	}
	if first.Files[0].Size != -1 {
		t.Fatalf("search results must not claim file sizes: %+v", first.Files)
	}
	page2, err := c.Search(context.Background(), SearchQuery{Text: "acme", Sort: "downloads", Limit: 2, Filters: []string{"mlx"}, Cursor: page.NextCursor})
	if err != nil {
		t.Fatal(err)
	}
	if len(page2.Items) != 1 || page2.Items[0].ID != "acme/c" || page2.NextCursor != "" {
		t.Fatalf("page 2: %+v", page2)
	}
	byPipe, err := c.Search(context.Background(), SearchQuery{PipelineTag: "feature-extraction"})
	if err != nil || len(byPipe.Items) != 1 || byPipe.Items[0].ID != "other/embed" {
		t.Fatalf("pipeline filter: %+v %v", byPipe, err)
	}
}

func TestRepoAndTreeCarryChecksums(t *testing.T) {
	h := newFakeHub(t)
	repo := h.smallRepo("acme/x", 1000)
	h.treePage = 1
	c := testClient(t, h.URL(), nil)
	info, err := c.Repo(context.Background(), "acme/x", "main")
	if err != nil || info.SHA != testCommit {
		t.Fatalf("%+v %v", info, err)
	}
	got := map[string]RepoFile{}
	for _, f := range info.Files {
		got[f.Path] = f
	}
	w := got["model.safetensors"]
	if w.Size != 1000 || w.SHA256 != repo.files["model.safetensors"].sha256() || !w.LFS() {
		t.Fatalf("lfs file %+v", w)
	}
	if cfg := got["config.json"]; cfg.LFS() || cfg.GitOID != repo.files["config.json"].gitOID() {
		t.Fatalf("git file %+v", cfg)
	}
	files, err := c.Tree(context.Background(), "acme/x", testCommit)
	if err != nil || len(files) != 2 {
		t.Fatalf("tree over 2 pages: %+v %v", files, err)
	}
	if h.hitCount("api/tree/acme/x") != 2 {
		t.Fatalf("tree requests %d", h.hitCount("api/tree/acme/x"))
	}
}

func TestClientMapsHubErrors(t *testing.T) {
	h := newFakeHub(t)
	r := h.smallRepo("acme/gated", 10)
	r.gated, r.token = true, "hf_goodtoken1234567"
	c := testClient(t, h.URL(), nil)
	ctx := context.Background()

	if _, err := c.Repo(ctx, "acme/missing", "main"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("missing repo: %v", err)
	}
	if _, err := c.Repo(ctx, "acme/gated", "nope"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("missing revision: %v", err)
	}
	if err := c.probe(ctx, "acme/gated", testCommit, "config.json"); !errors.Is(err, ErrGated) {
		t.Fatalf("anonymous gated: %v", err)
	}
	c2 := testClient(t, h.URL(), staticToken("hf_wrongtoken1234567"))
	err := c2.probe(ctx, "acme/gated", testCommit, "config.json")
	var he *HubError
	if !errors.Is(err, ErrGated) || !errors.As(err, &he) || he.Status != http.StatusForbidden {
		t.Fatalf("wrong token: %v", err)
	}
	if strings.Contains(err.Error(), "hf_wrongtoken1234567") || !strings.Contains(err.Error(), MaskedToken) {
		t.Fatalf("token not masked in %q", err)
	}
	c3 := testClient(t, h.URL(), staticToken("hf_goodtoken1234567"))
	if err := c3.probe(ctx, "acme/gated", testCommit, "config.json"); err != nil {
		t.Fatalf("right token: %v", err)
	}
	if _, err := c.Repo(ctx, "bad id", "main"); err == nil {
		t.Fatal("invalid repository id accepted")
	}
}

type staticToken string

func (s staticToken) Token() string { return string(s) }

func TestClientAuthRequiredRateLimitAndServerErrors(t *testing.T) {
	var status int
	var headers http.Header
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		for k, v := range headers {
			w.Header()[k] = v
		}
		w.WriteHeader(status)
	}))
	t.Cleanup(srv.Close)
	c := testClient(t, srv.URL, nil)
	cases := []struct {
		status  int
		headers http.Header
		want    error
		retry   time.Duration
	}{
		{http.StatusUnauthorized, nil, ErrNotFoundOrPrivate, 0},
		{http.StatusUnauthorized, http.Header{headerErrorCode: {"RepoNotFound"}}, ErrNotFoundOrPrivate, 0},
		{http.StatusForbidden, nil, ErrAuthRequired, 0},
		{http.StatusUnauthorized, http.Header{headerErrorCode: {hubCodeGated}}, ErrGated, 0},
		{http.StatusTooManyRequests, http.Header{"Retry-After": {"7"}}, ErrRateLimited, 7 * time.Second},
		{http.StatusTooManyRequests, http.Header{"Ratelimit": {`"api";r=0;t=42`}}, ErrRateLimited, 42 * time.Second},
		{http.StatusBadGateway, nil, ErrUnavailable, 0},
		{http.StatusRequestTimeout, nil, ErrUnavailable, 0},
		{http.StatusTeapot, nil, ErrBadResponse, 0},
	}
	for _, tc := range cases {
		status, headers = tc.status, tc.headers
		_, err := c.Search(context.Background(), SearchQuery{})
		var he *HubError
		if !errors.Is(err, tc.want) || !errors.As(err, &he) || he.RetryAfter != tc.retry {
			t.Errorf("status %d: err=%v retryAfter=%v", tc.status, err, he)
		}
	}
}

func TestClientUnreachableHubIsUnavailable(t *testing.T) {
	srv := httptest.NewServer(http.NotFoundHandler())
	url := srv.URL
	srv.Close()
	c := testClient(t, url, staticToken("hf_secretsecretsecret"))
	_, err := c.Search(context.Background(), SearchQuery{})
	if !errors.Is(err, ErrUnavailable) || strings.Contains(err.Error(), "hf_secret") {
		t.Fatalf("err = %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := c.Search(ctx, SearchQuery{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled: %v", err)
	}
}

func TestClientSendsUserAgentAndNoCredentialsByDefault(t *testing.T) {
	var ua, auth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ua, auth = r.Header.Get("User-Agent"), r.Header.Get("Authorization")
		_, _ = w.Write([]byte("[]"))
	}))
	t.Cleanup(srv.Close)
	c := testClient(t, srv.URL, nil)
	if _, err := c.Search(context.Background(), SearchQuery{Text: "x y"}); err != nil {
		t.Fatal(err)
	}
	if ua != "silica/test" || auth != "" {
		t.Fatalf("user agent %q authorization %q", ua, auth)
	}
}

func TestClientRefusesRedirectToPlainHTTPOnHTTPSHub(t *testing.T) {
	c := testClient(t, "https://hub.example", nil)
	req, _ := http.NewRequest(http.MethodGet, "http://cdn.example/file", nil)
	if err := c.checkRedirect(req, []*http.Request{{}}); !errors.Is(err, ErrBadResponse) {
		t.Fatalf("err = %v", err)
	}
	loop, _ := http.NewRequest(http.MethodGet, "http://127.0.0.1:9/file", nil)
	if err := c.checkRedirect(loop, []*http.Request{{}}); !errors.Is(err, ErrBadResponse) {
		t.Fatalf("a public hub must not redirect into the machine it runs on: %v", err)
	}
	via := make([]*http.Request, maxRedirects)
	if err := c.checkRedirect(loop, via); !errors.Is(err, ErrBadResponse) {
		t.Fatalf("redirect loop: %v", err)
	}
}

func TestParseContentRangeAndNextCursor(t *testing.T) {
	if s, total, ok := parseContentRange("bytes 100-199/1000"); !ok || s != 100 || total != 1000 {
		t.Fatalf("%d %d %v", s, total, ok)
	}
	if _, total, ok := parseContentRange("bytes 0-0/*"); !ok || total != -1 {
		t.Fatalf("unknown total: %d %v", total, ok)
	}
	if _, _, ok := parseContentRange("items 1-2/3"); ok {
		t.Fatal("accepted a non-bytes range")
	}
	link := `<https://h/api/models?a=1>; rel="prev", <https://h/api/models?a=1&cursor=abc%3D%3D>; rel="next"`
	if got := nextCursor([]string{link}); got != "abc==" {
		t.Fatalf("cursor %q", got)
	}
	if nextCursor(nil) != "" || nextCursor([]string{`<x>; rel="prev"`}) != "" {
		t.Fatal("cursor without next link")
	}
}

func TestRetryAfterParsesDates(t *testing.T) {
	h := http.Header{"Retry-After": {time.Now().Add(30 * time.Second).UTC().Format(http.TimeFormat)}}
	if d := retryAfter(h); d < 20*time.Second || d > 31*time.Second {
		t.Fatalf("date form: %v", d)
	}
	if retryAfter(http.Header{}) != 0 {
		t.Fatal("no header must be zero")
	}
}

func TestScrubMasksSecretsAndTokenShapes(t *testing.T) {
	got := Scrub("bad token hf_abcdefghijklmnop and custom-secret-value", "custom-secret-value")
	if strings.Contains(got, "abcdefghij") || strings.Contains(got, "custom-secret-value") {
		t.Fatalf("scrub left a secret: %q", got)
	}
}

func TestUnauthorizedWithAStoredTokenIsAuthRequired(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusUnauthorized) }))
	t.Cleanup(srv.Close)
	c := testClient(t, srv.URL, staticToken("hf_secretsecretsecret"))
	_, err := c.Search(context.Background(), SearchQuery{})
	if !errors.Is(err, ErrAuthRequired) || errors.Is(err, ErrNotFoundOrPrivate) {
		t.Fatalf("a rejected token is an authentication problem: %v", err)
	}
	c = testClient(t, srv.URL, nil)
	_, err = c.Search(context.Background(), SearchQuery{})
	if !errors.Is(err, ErrNotFoundOrPrivate) || errors.Is(err, ErrNotFound) || !strings.Contains(err.Error(), "does not exist, or it is private") {
		t.Fatalf("without a token a 401 means missing or private: %v", err)
	}
}
