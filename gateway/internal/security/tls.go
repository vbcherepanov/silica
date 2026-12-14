package security

import (
	"crypto/tls"
	"crypto/x509"
	"fmt"
	"log/slog"
	"net"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	// CertCheckInterval is how often the certificate files are checked for changes.
	CertCheckInterval = 5 * time.Second
	// HSTSMaxAge is the Strict-Transport-Security lifetime in seconds.
	HSTSMaxAge = 365 * 24 * 60 * 60

	// TLS version names accepted by server.tls.min_version.
	TLS12 = "1.2"
	TLS13 = "1.3"
)

// MinVersion maps server.tls.min_version to a crypto/tls constant; "" means TLS 1.3.
func MinVersion(s string) (uint16, error) {
	switch s {
	case "", TLS13:
		return tls.VersionTLS13, nil
	case TLS12:
		return tls.VersionTLS12, nil
	}
	return 0, fmt.Errorf("%q is not a TLS version silica accepts (use %q or %q)", s, TLS13, TLS12)
}

type loadedCert struct {
	pair  tls.Certificate
	leaf  *x509.Certificate
	stamp fileStamp
}

type fileStamp struct {
	certMod, keyMod   time.Time
	certSize, keySize int64
}

// CertProvider serves the server certificate and swaps it atomically when the files change.
type CertProvider struct {
	certFile, keyFile string
	ensure            func(now time.Time) (renewed bool, err error)
	log               *slog.Logger
	now               func() time.Time
	interval          time.Duration

	cur  atomic.Pointer[loadedCert]
	mu   sync.Mutex
	last atomic.Int64 // unix nanoseconds of the last check
}

// NewCertProvider loads the pair. ensure, when not nil, runs before every check and may rewrite the
// files (the local CA renews the certificate there).
func NewCertProvider(certFile, keyFile string, ensure func(time.Time) (bool, error), log *slog.Logger) (*CertProvider, error) {
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	p := &CertProvider{certFile: certFile, keyFile: keyFile, ensure: ensure, log: log, now: time.Now, interval: CertCheckInterval}
	if err := p.runEnsure(p.now()); err != nil {
		return nil, err
	}
	lc, err := p.load()
	if err != nil {
		return nil, err
	}
	p.cur.Store(lc)
	p.last.Store(p.now().UnixNano())
	return p, nil
}

func (p *CertProvider) runEnsure(now time.Time) error {
	if p.ensure == nil {
		return nil
	}
	renewed, err := p.ensure(now)
	if err != nil {
		return fmt.Errorf("renew server certificate: %w", err)
	}
	if renewed {
		p.log.Info("server certificate renewed")
	}
	return nil
}

func (p *CertProvider) load() (*loadedCert, error) {
	stamp, err := p.stamp()
	if err != nil {
		return nil, err
	}
	pair, err := tls.LoadX509KeyPair(p.certFile, p.keyFile)
	if err != nil {
		return nil, fmt.Errorf("load certificate %s and key %s: %w", p.certFile, p.keyFile, err)
	}
	leaf, err := x509.ParseCertificate(pair.Certificate[0])
	if err != nil {
		return nil, fmt.Errorf("parse certificate %s: %w", p.certFile, err)
	}
	return &loadedCert{pair: pair, leaf: leaf, stamp: stamp}, nil
}

func (p *CertProvider) stamp() (fileStamp, error) {
	c, err := os.Stat(p.certFile)
	if err != nil {
		return fileStamp{}, fmt.Errorf("stat certificate: %w", err)
	}
	k, err := os.Stat(p.keyFile)
	if err != nil {
		return fileStamp{}, fmt.Errorf("stat key: %w", err)
	}
	return fileStamp{certMod: c.ModTime(), keyMod: k.ModTime(), certSize: c.Size(), keySize: k.Size()}, nil
}

// Refresh checks the files now (after renewing through ensure) and swaps in a changed pair. A pair
// that does not load is logged and the previous certificate keeps serving.
func (p *CertProvider) Refresh() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.refreshLocked()
}

func (p *CertProvider) refreshLocked() {
	now := p.now()
	p.last.Store(now.UnixNano())
	if err := p.runEnsure(now); err != nil {
		p.log.Error("certificate renewal failed, keeping the current certificate", slog.String("error", err.Error()))
	}
	stamp, err := p.stamp()
	cur := p.cur.Load()
	if err != nil {
		p.log.Error("certificate files are not readable, keeping the current certificate", slog.String("error", err.Error()))
		return
	}
	if stamp == cur.stamp {
		return
	}
	next, err := p.load()
	if err != nil {
		p.log.Error("new certificate does not load, keeping the current one", slog.String("error", err.Error()))
		cur.stamp = stamp // do not retry (and log) until the files change again
		return
	}
	p.cur.Store(next)
	p.log.Info("certificate reloaded", slog.Time("not_after", next.leaf.NotAfter))
}

// GetCertificate implements tls.Config.GetCertificate; it re-checks the files at most every interval.
func (p *CertProvider) GetCertificate(*tls.ClientHelloInfo) (*tls.Certificate, error) {
	if p.due() && p.mu.TryLock() {
		if p.due() {
			p.refreshLocked()
		}
		p.mu.Unlock()
	}
	return &p.cur.Load().pair, nil
}

func (p *CertProvider) due() bool {
	return p.now().Sub(time.Unix(0, p.last.Load())) >= p.interval
}

// Leaf is the certificate currently served.
func (p *CertProvider) Leaf() *x509.Certificate { return p.cur.Load().leaf }

// Info describes the certificate currently served.
func (p *CertProvider) Info() CertInfo { return InfoOf(p.Leaf(), p.certFile) }

// HostAllowed reports whether name is a DNS name or IP address of the current certificate.
func (p *CertProvider) HostAllowed(name string) bool {
	leaf := p.Leaf()
	name = strings.TrimSuffix(strings.ToLower(name), ".")
	if ip := net.ParseIP(name); ip != nil {
		return slices.ContainsFunc(leaf.IPAddresses, ip.Equal)
	}
	return leaf.VerifyHostname(name) == nil
}

// TLSConfig is the server configuration: the minimum version, the standard library's default cipher
// suites and curves, and the certificate from p.
func TLSConfig(p *CertProvider, minVersion uint16) *tls.Config {
	return &tls.Config{MinVersion: minVersion, GetCertificate: p.GetCertificate, NextProtos: []string{"http/1.1"}}
}
