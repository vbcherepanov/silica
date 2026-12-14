package hub

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode"
)

func TestRedirectsStayOnPublicHTTPSHosts(t *testing.T) {
	for _, tc := range []struct {
		name, hub, target string
		refused           bool
	}{
		{"https hub to https cdn", "https://hub.example", "https://cdn.example/f", false},
		{"https hub to http cdn", "https://hub.example", "http://cdn.example/f", true},
		{"https hub to http loopback", "https://hub.example", "http://127.0.0.1:9/f", true},
		{"https hub to https loopback", "https://hub.example", "https://127.0.0.1/f", true},
		{"https hub to localhost", "https://hub.example", "https://localhost/f", true},
		{"https hub to ipv6 loopback", "https://hub.example", "https://[::1]/f", true},
		{"https hub to private address", "https://hub.example", "https://10.1.2.3/f", true},
		{"https hub to link-local address", "https://hub.example", "https://169.254.169.254/latest", true},
		{"https hub to unspecified address", "https://hub.example", "https://0.0.0.0/f", true},
		{"loopback test hub to loopback", "http://127.0.0.1:8080", "http://127.0.0.1:9/f", false},
		{"loopback test hub to public http", "http://127.0.0.1:8080", "http://cdn.example/f", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := testClient(t, tc.hub, nil)
			req, err := http.NewRequest(http.MethodGet, tc.target, http.NoBody)
			if err != nil {
				t.Fatal(err)
			}
			err = c.checkRedirect(req, []*http.Request{{}})
			if tc.refused != errors.Is(err, ErrBadResponse) || (!tc.refused && err != nil) {
				t.Fatalf("err = %v, refused want %v", err, tc.refused)
			}
		})
	}
}

func TestOversizedAPIAnswerIsRefused(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte("["))
		chunk := []byte(strings.Repeat(" ", 1<<20))
		for range maxAPIBody>>20 + 2 {
			if _, err := w.Write(chunk); err != nil {
				return
			}
		}
		_, _ = w.Write([]byte("]"))
	}))
	t.Cleanup(srv.Close)
	c := testClient(t, srv.URL, nil)
	c.timeout = 30e9
	_, err := c.Search(context.Background(), SearchQuery{})
	if !errors.Is(err, ErrBadResponse) || !strings.Contains(err.Error(), "larger than") {
		t.Fatalf("err = %v", err)
	}
	if maxAPIBody > 32<<20 {
		t.Fatalf("a JSON answer of %d bytes is accepted into memory", maxAPIBody)
	}
}

func TestHubErrorTextIsBoundedAndPlain(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set(headerErrorMessage, strings.Repeat("long ", 2000))
		w.WriteHeader(http.StatusBadGateway)
	}))
	t.Cleanup(srv.Close)
	body := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadGateway)
		_, _ = w.Write([]byte("bad\x1b[2Jgateway\r\nINJECTED"))
	}))
	t.Cleanup(body.Close)
	for name, url := range map[string]string{"header": srv.URL, "body": body.URL} {
		_, err := testClient(t, url, nil).Search(context.Background(), SearchQuery{})
		var he *HubError
		if !errors.As(err, &he) {
			t.Fatalf("%s: %v", name, err)
		}
		if len(he.Message) > maxErrorText {
			t.Errorf("%s: message of %d bytes", name, len(he.Message))
		}
		if strings.ContainsFunc(he.Message, unicode.IsControl) {
			t.Errorf("%s: control characters in %q", name, he.Message)
		}
	}
}

func TestCheckPlanIsIndependentOfListingOrder(t *testing.T) {
	oid := strings.Repeat("a", commitHexLength)
	file := func(p string, size int64) RepoFile { return RepoFile{Path: p, Size: size, GitOID: oid} }
	for name, files := range map[string][]RepoFile{
		"file after its directory":  {file("weights/part", 1), file("weights", 1)},
		"file before its directory": {file("weights", 1), file("weights/part", 1)},
		"nested":                    {file("a/b/c", 1), file("a/b", 1)},
		"case and directory":        {file("a/b", 1), file("A", 1)},
	} {
		if err := checkPlan(files); !errors.Is(err, ErrBadResponse) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if err := checkPlan([]RepoFile{file("a/b", 1), file("a/c", 1), file("ab", 1)}); err != nil {
		t.Fatalf("a sound plan: %v", err)
	}
}

func TestCheckPlanRefusesSizesThatCannotBeReal(t *testing.T) {
	oid := strings.Repeat("a", commitHexLength)
	huge := int64(maxFileBytes + 1)
	if err := checkPlan([]RepoFile{{Path: "a", Size: huge, GitOID: oid}}); !errors.Is(err, ErrBadResponse) {
		t.Fatalf("one file: %v", err)
	}
	half := int64(maxPlanBytes/2 + 1)
	if err := checkPlan([]RepoFile{{Path: "a", Size: half, GitOID: oid}, {Path: "b", Size: half, GitOID: oid}}); !errors.Is(err, ErrBadResponse) {
		t.Fatalf("total: %v", err)
	}
}

func TestOpenPartialRefusesSymlinksAndSpecialFiles(t *testing.T) {
	dir := t.TempDir()
	victim := filepath.Join(t.TempDir(), "victim")
	if err := os.WriteFile(victim, []byte("keep"), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "model.safetensors")
	if err := os.Symlink(victim, link); err != nil {
		t.Fatal(err)
	}
	if f, err := openPartial(link); err == nil {
		_ = f.Close()
		t.Fatal("a symlink was opened as a partial file")
	}
	if got, _ := os.ReadFile(victim); string(got) != "keep" {
		t.Fatalf("wrote through the link: %q", got)
	}
	f, err := openPartial(filepath.Join(dir, "fresh.bin"))
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestDownloadRefusesSymlinkedWorkArea(t *testing.T) {
	e := newTestEnv(t)
	e.hub.smallRepo("acme/work", 10)
	outside := t.TempDir()
	if err := os.Symlink(outside, filepath.Join(e.root, hiddenDir)); err != nil {
		t.Fatal(err)
	}
	v := e.start("acme/work")
	got := e.waitState(v.ID, StateFailed)
	if got.Error == nil {
		t.Fatalf("no error on %+v", got)
	}
	if entries, _ := os.ReadDir(outside); len(entries) != 0 {
		t.Fatalf("wrote through the work-area symlink: %v", entries)
	}
}

type fakeResolver map[string]string

func (r fakeResolver) LookupIPAddr(_ context.Context, host string) ([]net.IPAddr, error) {
	ip, ok := r[host]
	if !ok {
		return nil, errors.New("no such host")
	}
	return []net.IPAddr{{IP: net.ParseIP(ip)}}, nil
}

func TestDialRefusesNamesThatResolveInsideTheNetwork(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	_, port, _ := net.SplitHostPort(ln.Addr().String())
	names := fakeResolver{"loop.example": "127.0.0.1", "lan.example": "192.168.1.5", "meta.example": "169.254.169.254"}
	for _, tc := range []struct {
		name, hub, target string
		refused           bool
	}{
		{"public hub, name to loopback", "https://hub.example", "loop.example", true},
		{"public hub, name to private", "https://hub.example", "lan.example", true},
		{"public hub, name to link-local", "https://hub.example", "meta.example", true},
		{"loopback http hub, name to loopback", "http://127.0.0.1:1", "loop.example", false},
		{"loopback http hub, name to private", "http://127.0.0.1:1", "lan.example", true},
		{"unresolvable name", "https://hub.example", "nowhere.example", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := testClient(t, tc.hub, nil)
			c.resolver = names
			conn, err := c.dialContext(context.Background(), "tcp", net.JoinHostPort(tc.target, port))
			if conn != nil {
				_ = conn.Close()
			}
			if tc.refused == (err == nil) {
				t.Fatalf("err = %v, refused want %v", err, tc.refused)
			}
			if tc.refused && tc.target != "nowhere.example" && !errors.Is(err, ErrBadResponse) {
				t.Fatalf("not the domain error: %v", err)
			}
		})
	}
}

func TestDialToTheConfiguredHubHostIsNotChecked(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	c := testClient(t, "https://localhost", nil)
	c.resolver = fakeResolver{}
	_, port, _ := net.SplitHostPort(ln.Addr().String())
	conn, err := c.dialContext(context.Background(), "tcp", net.JoinHostPort("localhost", port))
	if err != nil {
		t.Fatalf("an explicitly configured hub host must be reachable: %v", err)
	}
	_ = conn.Close()
}
