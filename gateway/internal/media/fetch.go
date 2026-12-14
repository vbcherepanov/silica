package media

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"syscall"
	"time"
)

// Defaults of the remote image fetcher.
const (
	DefaultFetchMaxBytes  int64 = 20 << 20
	DefaultFetchTimeout         = 10 * time.Second
	DefaultMaxRedirects         = 3
	maxResponseHeaderSize       = 64 << 10
	dialKeepAlive               = -1
	userAgent                   = "silica-gateway"
)

// Fetch failures; the HTTP layer reports them as 400 without revealing which public host answered how.
var (
	ErrFetchBlocked  = errors.New("the address is not allowed")
	ErrFetchScheme   = errors.New("only http and https urls are allowed")
	ErrFetchTooLarge = errors.New("the image is too large")
	ErrFetchFailed   = errors.New("the image could not be fetched")
)

// FetchOptions configure a Fetcher; a zero MaxBytes or Timeout takes the default above, a zero MaxRedirects
// follows no redirect at all.
type FetchOptions struct {
	MaxBytes     int64
	Timeout      time.Duration
	MaxRedirects int
	// Allow decides which resolved addresses may be dialled; nil means public unicast addresses only.
	// It exists for tests that need a local server; the configuration cannot set it.
	Allow func(netip.Addr) bool
}

// Fetcher downloads remote images. Every connection, including the ones behind redirects, is checked
// after DNS resolution, at connect time, so a name that resolves to a private address (or is rebound to
// one) never gets a connection. Proxies, cookies and credentials in URLs are not used.
type Fetcher struct {
	client   *http.Client
	maxBytes int64
}

// NewFetcher builds a Fetcher.
func NewFetcher(o FetchOptions) *Fetcher {
	if o.MaxBytes <= 0 {
		o.MaxBytes = DefaultFetchMaxBytes
	}
	if o.Timeout <= 0 {
		o.Timeout = DefaultFetchTimeout
	}
	o.MaxRedirects = max(o.MaxRedirects, 0)
	allow := o.Allow
	if allow == nil {
		allow = PublicAddr
	}
	dialer := &net.Dialer{Timeout: o.Timeout, KeepAlive: dialKeepAlive, Control: func(_, address string, _ syscall.RawConn) error {
		host, _, err := net.SplitHostPort(address)
		if err != nil {
			return ErrFetchBlocked
		}
		ip, err := netip.ParseAddr(host)
		if err != nil || !allow(ip.Unmap()) {
			return ErrFetchBlocked
		}
		return nil
	}}
	transport := &http.Transport{
		Proxy: nil, DialContext: dialer.DialContext, DisableKeepAlives: true,
		TLSHandshakeTimeout: o.Timeout, ResponseHeaderTimeout: o.Timeout, MaxResponseHeaderBytes: maxResponseHeaderSize,
	}
	client := &http.Client{
		Transport: transport, Timeout: o.Timeout,
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) > o.MaxRedirects {
				return fmt.Errorf("%w: too many redirects", ErrFetchFailed)
			}
			return checkURL(req.URL)
		},
	}
	return &Fetcher{client: client, maxBytes: o.MaxBytes}
}

// MaxBytes is the size cap of one download.
func (f *Fetcher) MaxBytes() int64 { return f.maxBytes }

func checkURL(u *url.URL) error {
	if u.Scheme != "http" && u.Scheme != "https" {
		return ErrFetchScheme
	}
	if u.Host == "" || u.User != nil || u.Hostname() == "" {
		return ErrFetchFailed
	}
	return nil
}

// Fetch downloads rawURL, reading at most MaxBytes.
func (f *Fetcher) Fetch(ctx context.Context, rawURL string) ([]byte, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		return nil, fmt.Errorf("%w: unparsable url", ErrFetchFailed)
	}
	if err := checkURL(u); err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), http.NoBody)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrFetchFailed, err)
	}
	req.Header.Set("User-Agent", userAgent)
	resp, err := f.client.Do(req)
	if err != nil {
		if errors.Is(err, ErrFetchBlocked) {
			return nil, ErrFetchBlocked
		}
		return nil, fmt.Errorf("%w: %w", ErrFetchFailed, err)
	}
	defer func() { _ = resp.Body.Close() }() // a body close error after a bounded read carries no information
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%w: status %d", ErrFetchFailed, resp.StatusCode)
	}
	if resp.ContentLength > f.maxBytes {
		return nil, ErrFetchTooLarge
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, f.maxBytes+1))
	if err != nil {
		return nil, fmt.Errorf("%w: reading the body", ErrFetchFailed)
	}
	if int64(len(data)) > f.maxBytes {
		return nil, ErrFetchTooLarge
	}
	return data, nil
}

var blockedPrefixes = mustPrefixes(
	"0.0.0.0/8", "100.64.0.0/10", "192.0.0.0/24", "192.0.2.0/24", "198.18.0.0/15", "198.51.100.0/24",
	"203.0.113.0/24", "240.0.0.0/4", "64:ff9b::/96", "64:ff9b:1::/48", "100::/64", "2001::/32", "2001:db8::/32", "2002::/16",
)

func mustPrefixes(list ...string) []netip.Prefix {
	out := make([]netip.Prefix, len(list))
	for i, s := range list {
		out[i] = netip.MustParsePrefix(s)
	}
	return out
}

// PublicAddr reports whether a is a globally routable unicast address: not loopback, private (RFC 1918,
// ULA), link-local (including the cloud metadata address), multicast, unspecified, shared (CGNAT),
// documentation, benchmarking or reserved, and not a transition address that embeds one of those.
func PublicAddr(a netip.Addr) bool {
	a = a.Unmap()
	if !a.IsValid() || a.IsLoopback() || a.IsPrivate() || a.IsLinkLocalUnicast() || a.IsLinkLocalMulticast() ||
		a.IsInterfaceLocalMulticast() || a.IsMulticast() || a.IsUnspecified() {
		return false
	}
	for _, p := range blockedPrefixes {
		if p.Contains(a) {
			return false
		}
	}
	return a.IsGlobalUnicast()
}
