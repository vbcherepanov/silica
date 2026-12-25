package security

import (
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/netip"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	// AdminBodyLimit caps request bodies of the admin API (they are tiny JSON objects).
	AdminBodyLimit int64 = 64 << 10
	// BodyReadTimeout is how long a client may take to deliver an ordinary request body.
	BodyReadTimeout = time.Minute
	// UploadReadTimeout is how long a client may take to deliver a large body (audio, images).
	UploadReadTimeout = 10 * time.Minute
	// UploadThreshold is the declared Content-Length above which a body counts as an upload; a body of
	// unknown length (chunked) never does, so a slow client cannot pick the longer deadline by omission.
	UploadThreshold int64 = 1 << 20

	maxDNSNameLen  = 253
	maxDNSLabelLen = 63
)

var loopbackNames = []string{"127.0.0.1", "localhost", "::1"}

// Config is the perimeter policy.
type Config struct {
	// Allow limits every route to these clients; empty means everybody. Loopback is always allowed.
	Allow NetSet
	// HostOK accepts extra Host names (the certificate names and server.allowed_hosts); nil accepts none.
	HostOK func(name string) bool
	// HSTS adds Strict-Transport-Security (TLS is on).
	HSTS bool
	// BodyTimeout is how long a client may take to deliver a request body; default BodyReadTimeout.
	BodyTimeout time.Duration
	// UploadTimeout is the same for a body whose declared length exceeds UploadThreshold; default UploadReadTimeout.
	UploadTimeout time.Duration
	Log           *slog.Logger
}

// Perimeter is the outermost middleware of the TCP listener: Host check,
// response headers and request body deadlines. The client address is always the TCP peer.
type Perimeter struct {
	cfg Config
}

// NewPerimeter builds the middleware from cfg.
func NewPerimeter(cfg Config) *Perimeter {
	if cfg.Log == nil {
		cfg.Log = slog.New(slog.DiscardHandler)
	}
	if cfg.BodyTimeout <= 0 {
		cfg.BodyTimeout = BodyReadTimeout
	}
	if cfg.UploadTimeout <= 0 {
		cfg.UploadTimeout = UploadReadTimeout
	}
	return &Perimeter{cfg: cfg}
}

func normalizeHost(h string) string {
	h = strings.ToLower(strings.TrimSpace(h))
	h = strings.TrimSuffix(h, ".")
	if a, err := netip.ParseAddr(h); err == nil && a.Zone() == "" {
		return a.String()
	}
	return h
}

// HostName is the normalised name of a Host header: no port, lower case, no trailing dot, IP literals in
// canonical form and without brackets. It is "" for an empty header. Brackets are valid only around an IP
// address; anything else in brackets keeps them, so it matches no host name.
func HostName(hostHeader string) string {
	h := strings.ToLower(strings.TrimSpace(hostHeader))
	if rest, ok := strings.CutPrefix(h, "["); ok {
		inner, tail, closed := strings.Cut(rest, "]")
		a, err := netip.ParseAddr(inner)
		if !closed || err != nil || a.Zone() != "" || (tail != "" && !strings.HasPrefix(tail, ":")) {
			return h
		}
		return a.String()
	}
	if host, _, err := net.SplitHostPort(h); err == nil {
		h = host
	}
	return normalizeHost(h)
}

// LoopbackHost reports whether the Host header names this machine itself (localhost, 127.0.0.1, ::1).
func LoopbackHost(hostHeader string) bool {
	return slices.Contains(loopbackNames, HostName(hostHeader))
}

// ParseAllowedHost normalises a configured extra Host name: a plain DNS name or an IP literal, with no
// scheme, port, path, wildcard or whitespace.
func ParseAllowedHost(v string) (string, error) {
	name := strings.TrimSuffix(strings.ToLower(strings.TrimSpace(v)), ".")
	if a, err := netip.ParseAddr(name); err == nil && a.Zone() == "" {
		return a.String(), nil
	}
	if !validDNSName(name) {
		return "", errors.New("must be a plain host name or an IP address (no scheme, port, path, wildcard or spaces)")
	}
	return name, nil
}

func validDNSName(name string) bool {
	if name == "" || len(name) > maxDNSNameLen {
		return false
	}
	for label := range strings.SplitSeq(name, ".") {
		if label == "" || len(label) > maxDNSLabelLen || label[0] == '-' || label[len(label)-1] == '-' {
			return false
		}
		for _, c := range []byte(label) {
			if (c < 'a' || c > 'z') && (c < '0' || c > '9') && c != '-' && c != '_' {
				return false
			}
		}
	}
	return true
}

// hostAllowed accepts the loopback names and the names HostOK vouches for; it stops a browser
// from reaching the gateway through DNS rebinding.
func (p *Perimeter) hostAllowed(hostHeader string) bool {
	name := HostName(hostHeader)
	if name == "" {
		return false
	}
	return slices.Contains(loopbackNames, name) || (p.cfg.HostOK != nil && p.cfg.HostOK(name))
}

func (p *Perimeter) permitted(client netip.Addr) bool {
	return len(p.cfg.Allow) == 0 || client.IsLoopback() || p.cfg.Allow.Contains(client)
}

// Wrap returns next behind the perimeter.
func (p *Perimeter) Wrap(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		client := Peer(r)
		if reason := p.reject(r, client); reason != "" {
			p.cfg.Log.LogAttrs(r.Context(), slog.LevelWarn, "request rejected",
				slog.String("reason", reason), slog.String("remote", client.String()), slog.String("path", r.URL.Path))
			http.Error(w, http.StatusText(http.StatusForbidden), http.StatusForbidden)
			return
		}
		h := w.Header()
		h.Set("X-Content-Type-Options", "nosniff")
		h.Set("Cache-Control", "no-store")
		if p.cfg.HSTS {
			h.Set("Strict-Transport-Security", "max-age="+strconv.Itoa(HSTSMaxAge))
		}
		p.armBodyDeadline(w, r)
		next.ServeHTTP(w, r)
	})
}

// reject names why a request must not be processed, or returns "".
func (p *Perimeter) reject(r *http.Request, client netip.Addr) string {
	switch {
	case !client.IsValid():
		return "unknown client address"
	case !p.permitted(client):
		return "client address not in allow_cidrs"
	case !p.hostAllowed(r.Host):
		return "Host header not allowed"
	}
	return ""
}

// armBodyDeadline gives a client BodyTimeout (UploadTimeout for a large declared body) to deliver the request body, then removes the
// deadline: a streaming response must never be cut by a read deadline.
func (p *Perimeter) armBodyDeadline(w http.ResponseWriter, r *http.Request) {
	if r.Body == nil || r.Body == http.NoBody {
		return
	}
	rc := http.NewResponseController(w)
	timeout := p.cfg.BodyTimeout
	if r.ContentLength > UploadThreshold {
		timeout = max(timeout, p.cfg.UploadTimeout)
	}
	if err := rc.SetReadDeadline(time.Now().Add(timeout)); err != nil {
		return
	}
	lift := func() {
		if err := rc.SetReadDeadline(time.Time{}); err != nil {
			p.cfg.Log.Debug("clear body read deadline", slog.String("error", err.Error()))
		}
	}
	r.Body = &deadlineBody{ReadCloser: r.Body, clear: lift}
}

type deadlineBody struct {
	io.ReadCloser
	clear func()
	once  sync.Once
}

// Read lifts the deadline once the whole body arrived. After any other error the deadline stays
// in force on purpose: the server then fails fast instead of waiting for the rest of a stalled body.
func (b *deadlineBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if errors.Is(err, io.EOF) {
		b.once.Do(b.clear)
	}
	return n, err
}
