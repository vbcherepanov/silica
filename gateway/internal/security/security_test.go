package security

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

type fakeObserver struct {
	mu       sync.Mutex
	failures map[string]int
	lockouts int
}

func (o *fakeObserver) AuthFailure(route string) {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.failures == nil {
		o.failures = map[string]int{}
	}
	o.failures[route]++
}

func (o *fakeObserver) AuthLockout() {
	o.mu.Lock()
	o.lockouts++
	o.mu.Unlock()
}

func reqFrom(remote string, hdr ...string) *http.Request {
	r := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	r.RemoteAddr = remote
	for i := 0; i+1 < len(hdr); i += 2 {
		r.Header.Add(hdr[i], hdr[i+1])
	}
	return r
}

func newTestLimiter(cfg LimiterConfig, obs AuthObserver) (*Limiter, *time.Time, *bytes.Buffer) {
	now := time.Unix(1_000_000, 0)
	buf := &bytes.Buffer{}
	l := NewLimiter(cfg, slog.New(slog.NewJSONHandler(buf, nil)), obs)
	l.now = func() time.Time { return now }
	return l, &now, buf
}

func TestLimiterLocksAfterNFailuresAndGrowsExponentially(t *testing.T) {
	obs := &fakeObserver{}
	l, now, _ := newTestLimiter(LimiterConfig{MaxFailures: 3, Window: time.Minute, Lockout: time.Minute, MaxLockout: 5 * time.Minute}, obs)
	r := reqFrom("203.0.113.5:1")
	for range 2 {
		l.Failed(r, "chat")
		if _, locked := l.Locked(r); locked {
			t.Fatal("locked before the limit")
		}
	}
	l.Failed(r, "chat")
	retry, locked := l.Locked(r)
	if !locked || retry != time.Minute {
		t.Fatalf("first lockout: %v %v", retry, locked)
	}
	if _, locked := l.Locked(reqFrom("203.0.113.6:1")); locked {
		t.Fatal("another client locked")
	}
	for _, want := range []time.Duration{2 * time.Minute, 4 * time.Minute, 5 * time.Minute, 5 * time.Minute} {
		*now = now.Add(retry + time.Second)
		if _, locked := l.Locked(r); locked {
			t.Fatal("still locked after the lockout elapsed")
		}
		for range 3 {
			l.Failed(r, "chat")
		}
		if retry, locked = l.Locked(r); !locked || retry != want {
			t.Fatalf("lockout = %v (%v), want %v", retry, locked, want)
		}
	}
	if obs.lockouts != 5 || obs.failures["chat"] != 15 {
		t.Fatalf("observer: lockouts=%d failures=%v", obs.lockouts, obs.failures)
	}
}

func TestLimiterKeepsHostNamesApart(t *testing.T) {
	l, _, _ := newTestLimiter(LimiterConfig{MaxFailures: 2}, nil)
	under := func(host string) *http.Request {
		r := reqFrom("127.0.0.1:1")
		r.Host = host
		return r
	}
	l.Failed(under("host.docker.internal:8082"), "x")
	l.Failed(under("Host.Docker.Internal"), "x")
	if _, locked := l.Locked(under("host.docker.internal.")); !locked {
		t.Fatal("one name with and without port, case or dot is one client")
	}
	for _, host := range []string{"localhost", "127.0.0.1:8082", "[::1]"} {
		if _, locked := l.Locked(under(host)); locked {
			t.Fatalf("Host %s was locked out by another name", host)
		}
	}
}

func TestLimiterWindowRestartsTheCounter(t *testing.T) {
	l, now, _ := newTestLimiter(LimiterConfig{MaxFailures: 3, Window: time.Minute, Lockout: time.Minute, MaxLockout: time.Hour}, nil)
	r := reqFrom("203.0.113.5:1")
	l.Failed(r, "x")
	l.Failed(r, "x")
	*now = now.Add(2 * time.Minute) // the window passed: the counter restarts
	l.Failed(r, "x")
	l.Failed(r, "x")
	if _, locked := l.Locked(r); locked {
		t.Fatal("failures outside the window were counted")
	}
	if l.Len() != 1 {
		t.Fatalf("len = %d", l.Len())
	}
}

func TestLimiterGroupsIPv6ByPrefixAndBoundsMemory(t *testing.T) {
	l, _, _ := newTestLimiter(LimiterConfig{MaxFailures: 2}, nil)
	l.Failed(reqFrom("[2001:db8:0:1::1]:1"), "x")
	l.Failed(reqFrom("[2001:db8:0:1:ffff::9]:1"), "x")
	if _, locked := l.Locked(reqFrom("[2001:db8:0:1::77]:1")); !locked {
		t.Fatal("hosts of one /64 must share a counter")
	}
	for i := range maxTrackedClients + 500 {
		ip := netip.AddrFrom4([4]byte{10, byte(i >> 16), byte(i >> 8), byte(i)})
		l.Failed(reqFrom(ip.String()+":1"), "x")
	}
	if l.Len() > maxTrackedClients {
		t.Fatalf("tracked clients %d exceed the bound", l.Len())
	}
}

func TestLimiterLogsRemoteAndRouteButNeverTheKey(t *testing.T) {
	l, _, buf := newTestLimiter(LimiterConfig{MaxFailures: 1}, nil)
	r := reqFrom("203.0.113.5:1", "Authorization", "Bearer super-secret-key-value")
	r.URL.RawQuery = "key=also-secret"
	l.Failed(r, "admin_models")
	out := buf.String()
	for _, secret := range []string{"super-secret-key-value", "also-secret"} {
		if strings.Contains(out, secret) {
			t.Fatalf("log leaks %q: %s", secret, out)
		}
	}
	for _, want := range []string{`"remote":"203.0.113.5"`, `"route":"admin_models"`, `"level":"WARN"`, "locked out"} {
		if !strings.Contains(out, want) {
			t.Fatalf("log lacks %s: %s", want, out)
		}
	}
}

func TestLimitListenerBlocksBeyondTheCap(t *testing.T) {
	inner, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ln := LimitListener(inner, 1)
	defer ln.Close()
	accepted := make(chan net.Conn, 2)
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			accepted <- c
		}
	}()
	dial := func() net.Conn {
		c, err := net.Dial("tcp", inner.Addr().String())
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	c1, c2 := dial(), dial()
	defer c1.Close()
	defer c2.Close()
	first := <-accepted
	select {
	case <-accepted:
		t.Fatal("second connection accepted above the cap")
	case <-time.After(150 * time.Millisecond):
	}
	if err := first.Close(); err != nil {
		t.Fatal(err)
	}
	select {
	case second := <-accepted:
		if err := second.Close(); err != nil {
			t.Fatal(err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("slot not released after Close")
	}
}

func newPerimeterServer(t *testing.T, cfg Config, next http.Handler) *httptest.Server {
	t.Helper()
	ts := httptest.NewServer(NewPerimeter(cfg).Wrap(next))
	t.Cleanup(ts.Close)
	return ts
}

var ok200 = http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusOK) })

func do(t *testing.T, ts *httptest.Server, method, path string, hdr map[string]string) *http.Response {
	t.Helper()
	req, err := http.NewRequestWithContext(context.Background(), method, ts.URL+path, nil)
	if err != nil {
		t.Fatal(err)
	}
	for k, v := range hdr {
		if k == "Host" {
			req.Host = v
			continue
		}
		req.Header.Set(k, v)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	return resp
}

func TestPerimeterHostCheck(t *testing.T) {
	for host, want := range map[string]int{
		"localhost:8000": 200, "LocalHost.": 200, "127.0.0.1:8000": 200, "[::1]:8000": 200, "::1": 200,
		"evil.example.com:8000": 403, "192.168.1.5:8000": 403, "127.0.0.1.evil.com": 403,
	} {
		ts := newPerimeterServer(t, Config{}, ok200)
		if r := do(t, ts, "GET", "/health", map[string]string{"Host": host}); r.StatusCode != want {
			t.Errorf("Host %q: %d want %d", host, r.StatusCode, want)
		}
	}
}

func TestBodyDeadlineEndsWithTheBody(t *testing.T) {
	cfg := Config{BodyTimeout: 300 * time.Millisecond}
	ts := newPerimeterServer(t, cfg, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n, err := readAll(r)
		if err != nil {
			http.Error(w, err.Error(), http.StatusRequestEntityTooLarge)
			return
		}
		// a response longer than the body timeout must not be cut by the read deadline
		time.Sleep(600 * time.Millisecond)
		if r.Context().Err() != nil {
			http.Error(w, "context cancelled", http.StatusInternalServerError)
			return
		}
		_, _ = w.Write([]byte(strings.Repeat("x", n%10+1)))
	}))
	post := func(path string, body []byte) int {
		resp, err := http.Post(ts.URL+path, "application/json", bytes.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()
		return resp.StatusCode
	}
	if code := post("/v1/chat/completions", []byte(`{}`)); code != 200 {
		t.Fatalf("long response after a quick body: %d", code)
	}
	// a client that stalls mid-body is cut off after BodyTimeout
	conn, err := net.Dial("tcp", strings.TrimPrefix(ts.URL, "http://"))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if _, err := conn.Write([]byte("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 100\r\n\r\n{")); err != nil {
		t.Fatal(err)
	}
	if err := conn.SetReadDeadline(time.Now().Add(5 * time.Second)); err != nil {
		t.Fatal(err)
	}
	started := time.Now()
	buf := make([]byte, 512)
	n, _ := conn.Read(buf) //nolint:errcheck // an EOF or a reset is the expected way to be cut off
	if elapsed := time.Since(started); elapsed > 3*time.Second {
		t.Fatalf("stalled body was not cut off by the deadline (%v, %q)", elapsed, buf[:n])
	}
}

func TestLargeDeclaredBodiesGetTheUploadDeadlineButChunkedOnesDoNot(t *testing.T) {
	cfg := Config{BodyTimeout: 300 * time.Millisecond, UploadTimeout: 5 * time.Second}
	ts := newPerimeterServer(t, cfg, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, err := readAll(r)
		if err != nil {
			http.Error(w, err.Error(), http.StatusRequestTimeout)
			return
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	stall := func(header string) (time.Duration, int) {
		conn, err := net.Dial("tcp", strings.TrimPrefix(ts.URL, "http://"))
		if err != nil {
			t.Fatal(err)
		}
		defer conn.Close()
		if _, err := conn.Write([]byte("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n" + header + "\r\n\r\n")); err != nil {
			t.Fatal(err)
		}
		if err := conn.SetReadDeadline(time.Now().Add(1200 * time.Millisecond)); err != nil {
			t.Fatal(err)
		}
		started := time.Now()
		n, _ := conn.Read(make([]byte, 512)) //nolint:errcheck // cut off or timed out: both are answers
		return time.Since(started), n
	}
	if d, _ := stall("Content-Length: 100"); d > time.Second {
		t.Fatalf("a small declared body must be cut at the body deadline: %v", d)
	}
	if d, _ := stall("Content-Length: 5000000"); d < 1100*time.Millisecond {
		t.Fatalf("a large upload got the short deadline: %v", d)
	}
	if d, _ := stall("Transfer-Encoding: chunked"); d > time.Second {
		t.Fatalf("a chunked body must keep the short deadline: %v", d)
	}
}

func readAll(r *http.Request) (int, error) {
	buf := make([]byte, 4096)
	total := 0
	for {
		n, err := r.Body.Read(buf)
		total += n
		if err != nil {
			if err.Error() == "EOF" {
				return total, nil
			}
			return total, err
		}
	}
}

func TestEnsurePrivateDirTightensExistingDirectories(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "cache")
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	tightened, err := EnsurePrivateDir(dir)
	if err != nil || !tightened {
		t.Fatalf("tightened=%v err=%v", tightened, err)
	}
	if info, _ := os.Stat(dir); info.Mode().Perm() != 0o700 {
		t.Fatalf("mode %v", info.Mode().Perm())
	}
	if tightened, err := EnsurePrivateDir(dir); err != nil || tightened {
		t.Fatalf("second call: %v %v", tightened, err)
	}
	fresh := filepath.Join(t.TempDir(), "a", "b")
	if _, err := EnsurePrivateDir(fresh); err != nil {
		t.Fatal(err)
	}
	if info, _ := os.Stat(fresh); info.Mode().Perm() != 0o700 {
		t.Fatalf("new directory mode %v", info.Mode().Perm())
	}
}

func TestForwardingHeadersAreNeverTrusted(t *testing.T) {
	var seen netip.Addr
	h := NewPerimeter(Config{}).Wrap(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) { seen = Peer(r) }))
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.RemoteAddr = "127.0.0.1:5"
	req.Host = "localhost"
	req.Header.Set("X-Forwarded-For", "203.0.113.9")
	req.Header.Set("Forwarded", "for=203.0.113.9")
	h.ServeHTTP(httptest.NewRecorder(), req)
	if seen.String() != "127.0.0.1" {
		t.Fatalf("client address = %s", seen)
	}
}

func TestListenLoopbackBindsLoopbackOnly(t *testing.T) {
	ln, err := ListenLoopback("127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ln.Close()
	ln, err = ListenLoopback("[::1]:0")
	if err == nil {
		ln.Close()
	}
	for _, addr := range []string{"0.0.0.0:0", ":0", "[::]:0"} {
		ln, err := ListenLoopback(addr)
		if err == nil {
			ln.Close()
			t.Fatalf("%s accepted", addr)
		}
		if !errors.Is(err, ErrNotLoopback) {
			t.Fatalf("%s: %v", addr, err)
		}
	}
}

func TestRequireLoopbackRejectsEveryOtherAddress(t *testing.T) {
	for addr, ok := range map[string]bool{"127.0.0.1": true, "::1": true, "::ffff:127.0.0.1": true, "192.168.1.5": false, "8.8.8.8": false, "::": false} {
		err := requireLoopback(&net.TCPAddr{IP: net.ParseIP(addr), Port: 1})
		if ok != (err == nil) {
			t.Errorf("%s: %v", addr, err)
		}
	}
	if err := requireLoopback(&net.UnixAddr{Name: "/x", Net: "unix"}); !errors.Is(err, ErrNotLoopback) {
		t.Errorf("non-TCP address: %v", err)
	}
}

func TestPerimeterSendsNoBrowserHeadersAndNoCORS(t *testing.T) {
	ts := newPerimeterServer(t, Config{}, ok200)
	r := do(t, ts, "GET", "/v1/models", map[string]string{"Origin": "https://app.example.com"})
	if r.Header.Get("X-Content-Type-Options") != "nosniff" || r.Header.Get("Cache-Control") != "no-store" {
		t.Fatalf("%v", r.Header)
	}
	for k := range r.Header {
		if strings.HasPrefix(k, "Access-Control-") || k == "Content-Security-Policy" || k == "X-Frame-Options" ||
			k == "Referrer-Policy" || k == "Strict-Transport-Security" || k == "Vary" {
			t.Errorf("unexpected header %s", k)
		}
	}
	pre := do(t, ts, "OPTIONS", "/v1/chat/completions", map[string]string{"Origin": "https://app.example.com", "Access-Control-Request-Method": "POST"})
	for k := range pre.Header {
		if strings.HasPrefix(k, "Access-Control-") {
			t.Errorf("preflight got %s", k)
		}
	}
}

func TestPerimeterAllowListHostOKAndHSTS(t *testing.T) {
	allow, err := ParsePrefixes([]string{"10.0.0.0/8"})
	if err != nil {
		t.Fatal(err)
	}
	p := NewPerimeter(Config{Allow: allow, HSTS: true, HostOK: func(n string) bool { return n == "silica.example" || n == "10.1.1.1" }})
	call := func(remote, host string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
		req.RemoteAddr, req.Host = remote, host
		rec := httptest.NewRecorder()
		p.Wrap(ok200).ServeHTTP(rec, req)
		return rec
	}
	for _, tc := range []struct {
		remote, host string
		want         int
	}{
		{"10.2.3.4:5", "silica.example:8000", 200}, {"10.2.3.4:5", "10.1.1.1:8000", 200}, {"10.2.3.4:5", "evil.example", 403},
		{"203.0.113.9:5", "silica.example", 403}, {"127.0.0.1:5", "silica.example", 200}, {"127.0.0.1:5", "localhost:8000", 200},
		{"[::1]:5", "[::1]:8000", 200},
	} {
		if got := call(tc.remote, tc.host); got.Code != tc.want {
			t.Errorf("%s -> %s: %d, want %d", tc.remote, tc.host, got.Code, tc.want)
		}
	}
	if h := call("10.2.3.4:5", "silica.example").Header().Get("Strict-Transport-Security"); h != "max-age=31536000" {
		t.Fatalf("HSTS = %q", h)
	}
	plain := NewPerimeter(Config{})
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodGet, "/", nil)
	req.RemoteAddr = "127.0.0.1:1"
	plain.Wrap(ok200).ServeHTTP(rec, req)
	if rec.Header().Get("Strict-Transport-Security") != "" {
		t.Fatal("HSTS without TLS")
	}
}

func TestParsePrefixes(t *testing.T) {
	s, err := ParsePrefixes([]string{"10.0.0.0/8", "192.168.1.7", "fd00::/8", "::ffff:172.16.0.1"})
	if err != nil {
		t.Fatal(err)
	}
	for addr, want := range map[string]bool{"10.9.9.9": true, "192.168.1.7": true, "192.168.1.8": false, "fd12::1": true, "172.16.0.1": true, "8.8.8.8": false} {
		if got := s.Contains(netip.MustParseAddr(addr)); got != want {
			t.Errorf("Contains(%s) = %v", addr, got)
		}
	}
	for _, bad := range []string{"", "nope", "10.0.0.0/33", "1.2.3"} {
		if _, err := ParsePrefixes([]string{bad}); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
}

func TestLimiterBoundsMemoryWhenEveryClientIsLockedOut(t *testing.T) {
	l, now, _ := newTestLimiter(LimiterConfig{MaxFailures: 1, Lockout: time.Hour, MaxLockout: time.Hour}, nil)
	ipAt := func(i int) string {
		return netip.AddrFrom4([4]byte{10, byte(i >> 16), byte(i >> 8), byte(i)}).String() + ":1"
	}
	total := maxTrackedClients + 500
	for i := range total {
		*now = now.Add(time.Millisecond)
		l.Failed(reqFrom(ipAt(i)), "x")
	}
	if l.Len() > maxTrackedClients {
		t.Fatalf("tracked clients %d exceed the bound while all are locked out", l.Len())
	}
	if _, locked := l.Locked(reqFrom(ipAt(0))); locked {
		t.Fatal("the lockout that ends first must be the one dropped")
	}
	if _, locked := l.Locked(reqFrom(ipAt(total - 1))); !locked {
		t.Fatal("the newest lockout must be kept")
	}
}

func TestHostNameAndLoopbackHost(t *testing.T) {
	tests := []struct {
		header   string
		name     string
		loopback bool
	}{
		{"localhost", "localhost", true},
		{"LOCALHOST:8000", "localhost", true},
		{"localhost.:8000", "localhost", true},
		{"127.0.0.1:1", "127.0.0.1", true},
		{"[::1]:8000", "::1", true},
		{"[0:0:0:0:0:0:0:1]", "::1", true},
		{"host.docker.internal:8082", "host.docker.internal", false},
		{"Host.Docker.Internal.", "host.docker.internal", false},
		{"192.168.1.9", "192.168.1.9", false},
		{"[::1]", "::1", true},
		{"[::1]:8082", "::1", true},
		{"::ffff:127.0.0.1", "::ffff:127.0.0.1", false},
		{"[::ffff:127.0.0.1]", "::ffff:127.0.0.1", false},
		{"127.0.0.2", "127.0.0.2", false},
		{"0.0.0.0", "0.0.0.0", false},
		{"[localhost]", "[localhost]", false},
		{"[localhost]:8082", "[localhost]:8082", false},
		{"[host.docker.internal]", "[host.docker.internal]", false},
		{"[::1", "[::1", false},
		{"[::1]x", "[::1]x", false},
		{"localhost.evil.com", "localhost.evil.com", false},
		{"", "", false},
	}
	for _, tc := range tests {
		t.Run(tc.header, func(t *testing.T) {
			if got := HostName(tc.header); got != tc.name {
				t.Errorf("HostName = %q, want %q", got, tc.name)
			}
			if got := LoopbackHost(tc.header); got != tc.loopback {
				t.Errorf("LoopbackHost = %v, want %v", got, tc.loopback)
			}
		})
	}
}

func TestParseAllowedHost(t *testing.T) {
	good := map[string]string{
		"host.docker.internal": "host.docker.internal", " Mac.Example. ": "mac.example", "10.0.0.5": "10.0.0.5",
		"::1": "::1", "FD00::0001": "fd00::1", "localhost": "localhost", "my_host": "my_host",
	}
	for in, want := range good {
		if got, err := ParseAllowedHost(in); err != nil || got != want {
			t.Errorf("%q -> %q, %v; want %q", in, got, err, want)
		}
	}
	for _, in := range []string{"", "  ", "http://a.example", "a.example:8082", "a.example/x", "*.example", "a b", "[::1]", "-a.example", "a..example", "fe80::1%en0", strings.Repeat("a", 64) + ".example"} {
		if got, err := ParseAllowedHost(in); err == nil {
			t.Errorf("%q accepted as %q", in, got)
		}
	}
}
