package security

import (
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

var names = Names{DNS: []string{"silica.test", "mac-studio.local"}, IPs: []string{"192.0.2.10"}}

func initCA(t *testing.T, now time.Time) (string, *CA) {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "state")
	ca, err := InitCA(dir, names, "", now)
	if err != nil {
		t.Fatal(err)
	}
	return dir, ca
}

func readLeaf(t *testing.T, dir string) *x509.Certificate {
	t.Helper()
	certFile, _ := LeafPaths(dir)
	raw, err := os.ReadFile(certFile)
	if err != nil {
		t.Fatal(err)
	}
	c, err := parseCertPEM(raw)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestInitCAIssuesAPrivateCAAndAServerCertificate(t *testing.T) {
	now := time.Now()
	dir, ca := initCA(t, now)
	for path, mode := range map[string]os.FileMode{
		dir: 0o700, TLSPath(dir): 0o700, CACertPath(dir): 0o600,
		filepath.Join(TLSPath(dir), CAKeyName): 0o600, filepath.Join(TLSPath(dir), LeafKeyName): 0o600,
		filepath.Join(TLSPath(dir), LeafCertName): 0o600, filepath.Join(TLSPath(dir), NamesName): 0o600,
	} {
		if fi, err := os.Stat(path); err != nil || fi.Mode().Perm() != mode {
			t.Errorf("%s: %v %v, want %v", path, fi, err, mode)
		}
	}
	if !ca.Cert.IsCA || ca.Cert.MaxPathLen != 0 || !ca.Cert.MaxPathLenZero || ca.Cert.KeyUsage&x509.KeyUsageCertSign == 0 {
		t.Fatalf("CA constraints: %+v", ca.Cert)
	}
	if pub, ok := ca.Cert.PublicKey.(*ecdsa.PublicKey); !ok || pub.Curve != elliptic.P256() {
		t.Fatal("the CA key is not ECDSA P-256")
	}
	if life := ca.Cert.NotAfter.Sub(now); life < 3649*24*time.Hour || life > 3651*24*time.Hour {
		t.Fatalf("CA lifetime %v", life)
	}
	leaf := readLeaf(t, dir)
	if life := leaf.NotAfter.Sub(leaf.NotBefore); life > LeafValidity+time.Hour || life < 396*24*time.Hour {
		t.Fatalf("server certificate lifetime %v", life)
	}
	if pub, ok := leaf.PublicKey.(*ecdsa.PublicKey); !ok || pub.Curve != elliptic.P256() || leaf.IsCA {
		t.Fatal("server certificate must be a P-256 leaf")
	}
	if len(leaf.ExtKeyUsage) != 1 || leaf.ExtKeyUsage[0] != x509.ExtKeyUsageServerAuth {
		t.Fatalf("%v", leaf.ExtKeyUsage)
	}
	for _, want := range []string{"silica.test", "mac-studio.local", "localhost", "192.0.2.10", "127.0.0.1", "::1"} {
		if leaf.VerifyHostname(want) != nil {
			t.Errorf("server certificate does not cover %s (DNS %v IP %v)", want, leaf.DNSNames, leaf.IPAddresses)
		}
	}
	if host, err := os.Hostname(); err == nil && host != "" {
		short, _, _ := strings.Cut(strings.ToLower(host), ".")
		if leaf.VerifyHostname(short+".local") != nil {
			t.Errorf("the machine's .local name %s.local is missing", short)
		}
	}
	pool := x509.NewCertPool()
	pool.AddCert(ca.Cert)
	if _, err := leaf.Verify(x509.VerifyOptions{Roots: pool, DNSName: "silica.test", CurrentTime: now.Add(time.Hour)}); err != nil {
		t.Fatalf("server certificate does not verify against the CA: %v", err)
	}
	if fp := Fingerprint(ca.Cert.Raw); len(fp) != 32*3-1 || strings.ToUpper(fp) != fp || strings.Count(fp, ":") != 31 {
		t.Fatalf("fingerprint format: %s", fp)
	}
}

func TestInitCATwiceKeepsTheCAAndMergesNames(t *testing.T) {
	now := time.Now()
	dir, ca := initCA(t, now)
	again, err := InitCA(dir, Names{DNS: []string{"second.test"}}, "", now.Add(time.Hour))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(again.Cert.Raw, ca.Cert.Raw) {
		t.Fatal("the CA was regenerated")
	}
	leaf := readLeaf(t, dir)
	for _, h := range []string{"silica.test", "second.test", "192.0.2.10"} {
		if leaf.VerifyHostname(h) != nil {
			t.Errorf("%s not covered after the second init", h)
		}
	}
	if _, err := InitCA(t.TempDir(), Names{IPs: []string{"nope"}}, "", now); err == nil {
		t.Fatal("a bad --ip was accepted")
	}
	if _, err := InitCA(t.TempDir(), Names{DNS: []string{"10.0.0.1"}}, "", now); err == nil {
		t.Fatal("an address given as --name was accepted")
	}
}

func TestEnsureLeafRenewsOnExpiryAndOnANewHostButNeverCreatesACA(t *testing.T) {
	now := time.Now()
	dir, ca := initCA(t, now)
	if renewed, err := EnsureLeaf(dir, "192.0.2.10", nil, now.Add(24*time.Hour)); err != nil || renewed {
		t.Fatalf("fresh certificate: %v %v", renewed, err)
	}
	first := readLeaf(t, dir)
	if renewed, err := EnsureLeaf(dir, "", nil, now.Add(LeafValidity-RenewBefore+time.Hour)); err != nil || !renewed {
		t.Fatalf("inside the renewal window: %v %v", renewed, err)
	}
	second := readLeaf(t, dir)
	if second.SerialNumber.Cmp(first.SerialNumber) == 0 || !second.NotAfter.After(first.NotAfter) || second.CheckSignatureFrom(ca.Cert) != nil {
		t.Fatal("the certificate was not re-issued from the CA")
	}
	if renewed, err := EnsureLeaf(dir, "new-host.example", nil, now.Add(LeafValidity-RenewBefore+2*time.Hour)); err != nil || !renewed {
		t.Fatalf("new host: %v %v", renewed, err)
	}
	if readLeaf(t, dir).VerifyHostname("new-host.example") != nil {
		t.Fatal("the new host is not covered")
	}
	if renewed, err := EnsureLeaf(dir, "0.0.0.0", []string{"extra.example"}, now.Add(LeafValidity-RenewBefore+3*time.Hour)); err != nil || !renewed {
		t.Fatalf("allowed host: %v %v", renewed, err)
	}
	certFile, _ := LeafPaths(dir)
	if err := os.Remove(certFile); err != nil {
		t.Fatal(err)
	}
	if renewed, err := EnsureLeaf(dir, "", nil, now.Add(LeafValidity-RenewBefore+4*time.Hour)); err != nil || !renewed {
		t.Fatalf("missing certificate: %v %v", renewed, err)
	}
	empty := t.TempDir()
	if _, err := EnsureLeaf(empty, "x", nil, now); !errors.Is(err, ErrNoCA) {
		t.Fatalf("%v", err)
	}
	if HasCA(empty) {
		t.Fatal("EnsureLeaf created a CA")
	}
}

func tlsServer(t *testing.T, p *CertProvider, minVersion uint16) *httptest.Server {
	t.Helper()
	ts := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { _, _ = io.WriteString(w, "ok") }))
	ts.TLS = TLSConfig(p, minVersion)
	ts.StartTLS()
	t.Cleanup(ts.Close)
	return ts
}

func clientFor(ts *httptest.Server, roots *x509.CertPool, maxVersion uint16) *http.Client {
	return &http.Client{Transport: &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return (&net.Dialer{}).DialContext(ctx, "tcp", ts.Listener.Addr().String())
		},
		TLSClientConfig: &tls.Config{RootCAs: roots, ServerName: "silica.test", MaxVersion: maxVersion},
	}}
}

func newLocalProvider(t *testing.T, dir string) *CertProvider {
	t.Helper()
	certFile, keyFile := LeafPaths(dir)
	p, err := NewCertProvider(certFile, keyFile, func(now time.Time) (bool, error) { return EnsureLeaf(dir, "", nil, now) }, nil)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestHandshakeSucceedsOnlyForAClientThatTrustsTheCA(t *testing.T) {
	dir, ca := initCA(t, time.Now())
	ts := tlsServer(t, newLocalProvider(t, dir), tls.VersionTLS13)
	pool := x509.NewCertPool()
	pool.AddCert(ca.Cert)
	resp, err := clientFor(ts, pool, 0).Get("https://silica.test/")
	if err != nil {
		t.Fatalf("a client trusting the CA must connect: %v", err)
	}
	_ = resp.Body.Close()
	if resp.TLS.Version != tls.VersionTLS13 {
		t.Fatalf("negotiated %x", resp.TLS.Version)
	}
	if _, err := clientFor(ts, x509.NewCertPool(), 0).Get("https://silica.test/"); err == nil {
		t.Fatal("a client without the CA connected")
	}
	otherDir, otherCA := initCA(t, time.Now())
	_ = otherDir
	other := x509.NewCertPool()
	other.AddCert(otherCA.Cert)
	if _, err := clientFor(ts, other, 0).Get("https://silica.test/"); err == nil {
		t.Fatal("a client trusting a different CA connected")
	}
	wrongName := clientFor(ts, pool, 0)
	wrongName.Transport.(*http.Transport).TLSClientConfig.ServerName = "other.example"
	if _, err := wrongName.Get("https://other.example/"); err == nil {
		t.Fatal("a name outside the certificate was accepted")
	}
}

func TestMinimumTLSVersion(t *testing.T) {
	dir, ca := initCA(t, time.Now())
	pool := x509.NewCertPool()
	pool.AddCert(ca.Cert)
	p := newLocalProvider(t, dir)
	if _, err := clientFor(tlsServer(t, p, tls.VersionTLS13), pool, tls.VersionTLS12).Get("https://silica.test/"); err == nil {
		t.Fatal("a TLS 1.2 client connected to the default (1.3) server")
	}
	resp, err := clientFor(tlsServer(t, p, tls.VersionTLS12), pool, tls.VersionTLS12).Get("https://silica.test/")
	if err != nil {
		t.Fatalf("min_version 1.2 must accept a 1.2 client: %v", err)
	}
	_ = resp.Body.Close()
	for in, want := range map[string]uint16{"": tls.VersionTLS13, "1.3": tls.VersionTLS13, "1.2": tls.VersionTLS12} {
		if got, err := MinVersion(in); err != nil || got != want {
			t.Errorf("MinVersion(%q) = %x %v", in, got, err)
		}
	}
	for _, bad := range []string{"1.1", "1.0", "tls1.3", "2"} {
		if _, err := MinVersion(bad); err == nil {
			t.Errorf("MinVersion(%q) accepted", bad)
		}
	}
}

type lockedBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (l *lockedBuffer) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.Write(p)
}

func (l *lockedBuffer) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.String()
}

func TestOperatorCertificateIsReloadedWithoutARestart(t *testing.T) {
	dirA, _ := initCA(t, time.Now())
	dirB, _ := initCA(t, time.Now())
	work := t.TempDir()
	certFile, keyFile := filepath.Join(work, "s.crt"), filepath.Join(work, "s.key")
	copyPair := func(dir string) {
		c, k := LeafPaths(dir)
		for src, dst := range map[string]string{c: certFile, k: keyFile} {
			raw, err := os.ReadFile(src)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(dst, raw, 0o600); err != nil {
				t.Fatal(err)
			}
		}
	}
	copyPair(dirA)
	logs := &lockedBuffer{}
	p, err := NewCertProvider(certFile, keyFile, nil, slog.New(slog.NewTextHandler(logs, nil)))
	if err != nil {
		t.Fatal(err)
	}
	p.interval = 0
	before := p.Leaf().SerialNumber
	if _, err := p.GetCertificate(nil); err != nil || p.Leaf().SerialNumber.Cmp(before) != 0 {
		t.Fatal("an unchanged pair must not be swapped")
	}
	copyPair(dirB)
	future := time.Now().Add(2 * time.Second)
	for _, f := range []string{certFile, keyFile} {
		if err := os.Chtimes(f, future, future); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := p.GetCertificate(nil); err != nil {
		t.Fatal(err)
	}
	if p.Leaf().SerialNumber.Cmp(before) == 0 || !strings.Contains(logs.String(), "certificate reloaded") {
		t.Fatalf("the new certificate was not picked up: %s", logs.String())
	}
	good := p.Leaf().SerialNumber
	if err := os.WriteFile(certFile, []byte("garbage"), 0o600); err != nil {
		t.Fatal(err)
	}
	later := time.Now().Add(4 * time.Second)
	if err := os.Chtimes(certFile, later, later); err != nil {
		t.Fatal(err)
	}
	cert, err := p.GetCertificate(nil)
	if err != nil || cert == nil || p.Leaf().SerialNumber.Cmp(good) != 0 || !strings.Contains(logs.String(), "keeping the current one") {
		t.Fatalf("a broken pair must keep the old certificate: %v %s", err, logs.String())
	}
	if _, err := NewCertProvider(certFile, keyFile, nil, nil); err == nil {
		t.Fatal("a provider started from a broken pair")
	}
	if _, err := NewCertProvider(filepath.Join(work, "missing.crt"), keyFile, nil, nil); err == nil {
		t.Fatal("a provider started from a missing file")
	}
}

func TestLocalCACertificateIsRenewedWhileRunning(t *testing.T) {
	now := time.Now()
	dir, _ := initCA(t, now)
	logs := &lockedBuffer{}
	certFile, keyFile := LeafPaths(dir)
	clock := now
	p, err := NewCertProvider(certFile, keyFile, func(at time.Time) (bool, error) { return EnsureLeaf(dir, "", nil, at) }, slog.New(slog.NewTextHandler(logs, nil)))
	if err != nil {
		t.Fatal(err)
	}
	p.now = func() time.Time { return clock }
	p.interval = time.Minute
	old := p.Leaf().SerialNumber
	clock = now.Add(30 * time.Second)
	if _, err := p.GetCertificate(nil); err != nil || p.Leaf().SerialNumber.Cmp(old) != 0 {
		t.Fatal("checked too early")
	}
	clock = now.Add(LeafValidity - RenewBefore + time.Hour)
	if _, err := p.GetCertificate(nil); err != nil {
		t.Fatal(err)
	}
	if p.Leaf().SerialNumber.Cmp(old) == 0 || !strings.Contains(logs.String(), "server certificate renewed") {
		t.Fatalf("not renewed: %s", logs.String())
	}
}

func TestHostAllowedUsesTheCertificateNames(t *testing.T) {
	dir, _ := initCA(t, time.Now())
	p := newLocalProvider(t, dir)
	for host, want := range map[string]bool{
		"silica.test": true, "SILICA.TEST": true, "silica.test.": true, "192.0.2.10": true, "127.0.0.1": true,
		"evil.example": false, "192.0.2.11": false, "": false,
	} {
		if got := p.HostAllowed(host); got != want {
			t.Errorf("HostAllowed(%q) = %v", host, got)
		}
	}
	if info := p.Info(); !slices.Contains(info.DNSNames, "silica.test") || !slices.Contains(info.IPAddresses, "192.0.2.10") {
		t.Fatalf("%+v", info)
	}
}

func TestReadStatus(t *testing.T) {
	dir, ca := initCA(t, time.Now())
	st, err := ReadStatus(dir)
	if err != nil || st.Server == nil || st.CA.FingerprintSHA256 != Fingerprint(ca.Cert.Raw) || !slices.Contains(st.Server.DNSNames, "silica.test") {
		t.Fatalf("%+v %v", st, err)
	}
	if _, err := ReadStatus(t.TempDir()); !errors.Is(err, ErrNoCA) {
		t.Fatalf("%v", err)
	}
}

func TestLoadCATightensLoosePermissionsOfARestoredStateDirectory(t *testing.T) {
	dir, _ := initCA(t, time.Now())
	tlsDir := TLSPath(dir)
	_, serverKey := LeafPaths(dir)
	for path, mode := range map[string]os.FileMode{tlsDir: 0o755, filepath.Join(tlsDir, CAKeyName): 0o644, serverKey: 0o644} {
		if err := os.Chmod(path, mode); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := LoadCA(dir); err != nil {
		t.Fatal(err)
	}
	for _, path := range []string{tlsDir, filepath.Join(tlsDir, CAKeyName), serverKey} {
		if fi, err := os.Stat(path); err != nil || fi.Mode().Perm()&0o077 != 0 {
			t.Errorf("%s is still accessible to others: %v %v", path, fi.Mode(), err)
		}
	}
}
