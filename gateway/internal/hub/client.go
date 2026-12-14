package hub

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"
)

const (
	// maxAPIBody bounds one JSON answer of the hub: a search page or a repository with thousands of files is a
	// few megabytes.
	maxAPIBody = 16 << 20
	// maxErrorText bounds the part of an error body kept for messages.
	maxErrorText = 256
	// maxRedirects bounds the redirect chain of a file resolve (hub, then the CDN).
	maxRedirects = 10
	// treePageLimit is the page size asked of the tree listing.
	treePageLimit = 1000
	// maxTreePages bounds the pagination of one tree listing.
	maxTreePages = 100

	dialTimeout         = 15 * time.Second
	keepAlive           = 30 * time.Second
	tlsHandshakeTimeout = 15 * time.Second
	idleConnTimeout     = 90 * time.Second

	headerAuthorization = "Authorization"
	headerErrorCode     = "X-Error-Code"
	headerErrorMessage  = "X-Error-Message"
	hubCodeGated        = "GatedRepo"
	hubCodeDisabled     = "DisabledRepo"
)

// TokenSource supplies the hub token; it returns "" when there is none.
type TokenSource interface {
	Token() string
}

// ClientOptions configure Client.
type ClientOptions struct {
	// BaseURL is the hub root, for example https://huggingface.co (validated by the caller).
	BaseURL   string
	UserAgent string
	// RequestTimeout bounds one API request and the wait for the headers of a file response.
	RequestTimeout time.Duration
	Token          TokenSource
	Observer       Observer
}

// Client speaks the Hugging Face Hub HTTP API: model search (GET /api/models), repository info
// (GET /api/models/{repo}/revision/{rev}), file listing (GET /api/models/{repo}/tree/{rev}) and
// file download (GET /{repo}/resolve/{rev}/{path}, Range supported).
type Client struct {
	base    *url.URL
	root    string
	http    *http.Client
	ua      string
	timeout time.Duration
	token   TokenSource
	obs     Observer
	// resolver and dialer connect every request; see dialContext.
	resolver ipResolver
	dialer   net.Dialer
}

// ipResolver is the part of net.Resolver the dial check needs; tests substitute a fake.
type ipResolver interface {
	LookupIPAddr(ctx context.Context, host string) ([]net.IPAddr, error)
}

// NewClient builds a client; it does not contact the hub.
func NewClient(o ClientOptions) (*Client, error) {
	u, err := url.Parse(strings.TrimRight(o.BaseURL, "/"))
	if err != nil || u.Host == "" {
		return nil, fmt.Errorf("hub base URL %q is not a valid URL", o.BaseURL)
	}
	c := &Client{base: u, root: u.String(), ua: o.UserAgent, timeout: o.RequestTimeout, token: o.Token, obs: o.Observer}
	if c.obs == nil {
		c.obs = nopObserver{}
	}
	if c.token == nil {
		c.token = noToken{}
	}
	c.resolver = net.DefaultResolver
	c.dialer = net.Dialer{Timeout: dialTimeout, KeepAlive: keepAlive}
	tr := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           c.dialContext,
		ForceAttemptHTTP2:     true,
		TLSHandshakeTimeout:   tlsHandshakeTimeout,
		IdleConnTimeout:       idleConnTimeout,
		ResponseHeaderTimeout: o.RequestTimeout,
	}
	c.http = &http.Client{Transport: tr, CheckRedirect: c.checkRedirect}
	return c, nil
}

type noToken struct{}

func (noToken) Token() string { return "" }

// checkRedirect keeps the token on the hub host only, refuses a downgrade from HTTPS and refuses a redirect
// into the gateway's own machine or network. A hub that is itself a plain-HTTP loopback address (a local
// mirror, a test) may redirect to loopback addresses only.
func (c *Client) checkRedirect(req *http.Request, via []*http.Request) error {
	if len(via) >= maxRedirects {
		return fmt.Errorf("%w: more than %d redirects", ErrBadResponse, maxRedirects)
	}
	host := req.URL.Hostname()
	local := c.base.Scheme != "https" && isLoopback(c.base.Hostname())
	switch {
	case req.URL.Scheme != "https" && (!local || !isLoopback(host)):
		return fmt.Errorf("%w: redirect to a non-HTTPS address", ErrBadResponse)
	case isInternalHost(host) && !local:
		return fmt.Errorf("%w: redirect to an address inside this machine or network", ErrBadResponse)
	}
	if req.URL.Host != c.base.Host {
		req.Header.Del(headerAuthorization)
	}
	return nil
}

// dialContext connects to a host after looking it up itself: a name that resolves to an address inside this
// machine or network is refused exactly like such a literal, which a redirect can otherwise reach through a
// hostname. The configured hub host is exempt (a mirror may live on a private network), and a plain-HTTP
// loopback hub may reach loopback addresses.
func (c *Client) dialContext(ctx context.Context, network, addr string) (net.Conn, error) {
	host, port, err := net.SplitHostPort(addr)
	if err != nil {
		return nil, fmt.Errorf("dial %q: %w", addr, err)
	}
	if strings.EqualFold(host, c.base.Hostname()) {
		return c.dialer.DialContext(ctx, network, addr)
	}
	ips, err := c.resolver.LookupIPAddr(ctx, host)
	if err != nil {
		return nil, fmt.Errorf("resolve %s: %w", host, err)
	}
	local := c.base.Scheme != "https" && isLoopback(c.base.Hostname())
	for _, ip := range ips {
		if isInternalIP(ip.IP) && (!local || !ip.IP.IsLoopback()) {
			return nil, fmt.Errorf("%w: %s resolves to an address inside this machine or network", ErrBadResponse, host)
		}
	}
	var last error
	for _, ip := range ips {
		conn, derr := c.dialer.DialContext(ctx, network, net.JoinHostPort(ip.IP.String(), port))
		if derr == nil {
			return conn, nil
		}
		last = derr
	}
	if last == nil {
		last = fmt.Errorf("%s has no addresses", host)
	}
	return nil, last
}

func isLoopback(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// isInternalHost is true for localhost and for an address literal that is not on the public internet.
func isInternalHost(host string) bool {
	if isLoopback(host) {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && isInternalIP(ip)
}

func isInternalIP(ip net.IP) bool {
	return ip.IsLoopback() || ip.IsPrivate() || ip.IsLinkLocalUnicast() || ip.IsLinkLocalMulticast() || ip.IsUnspecified() || ip.IsMulticast()
}

// BaseURL is the hub root this client talks to.
func (c *Client) BaseURL() string { return c.root }

func (c *Client) newRequest(ctx context.Context, rawURL string) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, http.NoBody)
	if err != nil {
		return nil, fmt.Errorf("build hub request: %w", err)
	}
	req.Header.Set("User-Agent", c.ua)
	if tok := c.token.Token(); tok != "" {
		req.Header.Set(headerAuthorization, "Bearer "+tok)
	}
	return req, nil
}

// scrub removes the token from text that may reach logs or API clients.
func (c *Client) scrub(s string) string { return Scrub(s, c.token.Token()) }

// SearchQuery is a model search.
type SearchQuery struct {
	Text        string
	Author      string
	PipelineTag string
	// Filters are hub tags that must all match (mlx, gguf, ...).
	Filters []string
	// Sort is a hub sort key: downloads, likes, lastModified, createdAt, trendingScore.
	Sort   string
	Limit  int
	Cursor string
}

// SearchPage is one page of search results.
type SearchPage struct {
	Items []RepoInfo
	// NextCursor is empty on the last page.
	NextCursor string
}

var searchExpand = []string{"author", "downloads", "likes", "lastModified", "createdAt", "trendingScore", "gated", "private", "disabled", "pipeline_tag", "library_name", "tags", "siblings", "sha"}

// Search lists models. The hub paginates with a Link header; its cursor is returned verbatim.
func (c *Client) Search(ctx context.Context, q SearchQuery) (SearchPage, error) {
	v := url.Values{}
	set := func(k, val string) {
		if val != "" {
			v.Set(k, val)
		}
	}
	set("search", q.Text)
	set("author", q.Author)
	set("pipeline_tag", q.PipelineTag)
	set("sort", q.Sort)
	set("cursor", q.Cursor)
	if q.Sort != "" {
		v.Set("direction", "-1")
	}
	if q.Limit > 0 {
		v.Set("limit", strconv.Itoa(q.Limit))
	}
	for _, f := range q.Filters {
		v.Add("filter", f)
	}
	for _, e := range searchExpand {
		v.Add("expand", e)
	}
	var raw []apiModel
	hdr, err := c.getJSON(ctx, "search", c.root+"/api/models?"+v.Encode(), &raw)
	if err != nil {
		return SearchPage{}, err
	}
	page := SearchPage{Items: make([]RepoInfo, 0, len(raw)), NextCursor: nextCursor(hdr.Values("Link"))}
	for _, m := range raw {
		page.Items = append(page.Items, m.info(false))
	}
	return page, nil
}

// Repo returns the metadata of a repository at a revision, with its files and their sizes.
func (c *Client) Repo(ctx context.Context, repo, revision string) (RepoInfo, error) {
	if err := ValidRepo(repo); err != nil {
		return RepoInfo{}, err
	}
	if err := validRevision(revision); err != nil {
		return RepoInfo{}, err
	}
	u := c.root + "/api/models/" + repo + "/revision/" + url.PathEscape(revision) + "?blobs=true"
	var m apiModel
	if _, err := c.getJSON(ctx, "info", u, &m); err != nil {
		return RepoInfo{}, err
	}
	info := m.info(true)
	if info.ID == "" {
		info.ID = repo
	}
	return info, nil
}

// Tree lists every file of a repository at a commit, with sizes and checksums, following the pagination.
func (c *Client) Tree(ctx context.Context, repo, commit string) ([]RepoFile, error) {
	if err := ValidRepo(repo); err != nil {
		return nil, err
	}
	if err := validRevision(commit); err != nil {
		return nil, err
	}
	var files []RepoFile
	cursor := ""
	for range maxTreePages {
		v := url.Values{"recursive": {"true"}, "limit": {strconv.Itoa(treePageLimit)}}
		if cursor != "" {
			v.Set("cursor", cursor)
		}
		var entries []apiTreeEntry
		hdr, err := c.getJSON(ctx, "tree", c.root+"/api/models/"+repo+"/tree/"+url.PathEscape(commit)+"?"+v.Encode(), &entries)
		if err != nil {
			return nil, err
		}
		for _, e := range entries {
			if e.Type == "file" {
				files = append(files, e.file())
			}
		}
		if cursor = nextCursor(hdr.Values("Link")); cursor == "" {
			return files, nil
		}
	}
	return nil, fmt.Errorf("%w: file listing of %s has more than %d pages", ErrBadResponse, repo, maxTreePages)
}

func (c *Client) getJSON(ctx context.Context, op, rawURL string, out any) (http.Header, error) {
	start := time.Now()
	hdr, err := c.doJSON(ctx, op, rawURL, out)
	c.obs.HubRequest(op, outcomeOf(err), time.Since(start))
	return hdr, err
}

func (c *Client) doJSON(ctx context.Context, op, rawURL string, out any) (http.Header, error) {
	ctx, cancel := context.WithTimeout(ctx, c.timeout)
	defer cancel()
	req, err := c.newRequest(ctx, rawURL)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, c.transportError(ctx, op, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, c.statusError(op, resp)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxAPIBody+1))
	if err != nil {
		return nil, c.transportError(ctx, op, err)
	}
	if len(body) > maxAPIBody {
		return nil, fmt.Errorf("%w: %s answer is larger than %d bytes", ErrBadResponse, op, maxAPIBody)
	}
	if err := json.Unmarshal(body, out); err != nil {
		return nil, fmt.Errorf("%w: %s answer is not the expected JSON: %w", ErrBadResponse, op, err)
	}
	return resp.Header, nil
}

func outcomeOf(err error) string {
	switch {
	case err == nil:
		return outcomeOK
	case errors.Is(err, ErrRateLimited):
		return outcomeRateLimited
	case errors.Is(err, ErrNotFound):
		return outcomeNotFound
	}
	return outcomeError
}

// transportError separates a caller cancelling from the hub being unreachable.
func (c *Client) transportError(ctx context.Context, op string, err error) error {
	if errors.Is(ctx.Err(), context.Canceled) {
		return context.Canceled
	}
	return &HubError{Op: op, Cause: errors.New(c.scrub(unwrapURLError(err))), kind: ErrUnavailable}
}

// unwrapURLError drops the request URL from a transport error: it can carry a signed CDN address.
func unwrapURLError(err error) string {
	var ue *url.Error
	if errors.As(err, &ue) {
		return ue.Op + ": " + ue.Err.Error()
	}
	return err.Error()
}

func (c *Client) statusError(op string, resp *http.Response) error {
	text := resp.Header.Get(headerErrorMessage)
	if text == "" {
		b, err := io.ReadAll(io.LimitReader(resp.Body, maxErrorText))
		if err == nil {
			text = string(b)
		}
	}
	e := &HubError{Op: op, Status: resp.StatusCode, Code: sanitizeText(resp.Header.Get(headerErrorCode)), Message: c.scrub(sanitizeText(text)), RetryAfter: retryAfter(resp.Header)}
	switch {
	case e.Code == hubCodeGated:
		e.kind = ErrGated
	case e.Code == hubCodeDisabled || resp.StatusCode == http.StatusNotFound:
		e.kind = ErrNotFound
	case resp.StatusCode == http.StatusUnauthorized && c.token.Token() == "":
		// The hub answers 401 for a missing repository and for a private one alike, and says GatedRepo
		// only for a gated one, so without a token the cause cannot be told apart.
		e.kind = ErrNotFoundOrPrivate
		e.Message = "the repository does not exist, or it is private (a hub token is needed to see it)"
	case resp.StatusCode == http.StatusUnauthorized, resp.StatusCode == http.StatusForbidden:
		e.kind = ErrAuthRequired
	case resp.StatusCode == http.StatusTooManyRequests:
		e.kind = ErrRateLimited
	case resp.StatusCode >= http.StatusInternalServerError, resp.StatusCode == http.StatusRequestTimeout:
		e.kind = ErrUnavailable
	default:
		e.kind = ErrBadResponse
	}
	return e
}

// sanitizeText makes text the hub sent fit for messages and logs: no control characters, at most maxErrorText bytes.
func sanitizeText(s string) string {
	s = strings.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return ' '
		}
		return r
	}, s)
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > maxErrorText {
		s = strings.ToValidUTF8(s[:maxErrorText], "")
	}
	return s
}

var rateLimitReset = regexp.MustCompile(`;\s*t=(\d+)`)

// retryAfter reads Retry-After (seconds or an HTTP date), else the reset time of the RateLimit header.
func retryAfter(h http.Header) time.Duration {
	if v := h.Get("Retry-After"); v != "" {
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil {
			return time.Duration(max(n, 0)) * time.Second
		}
		if t, err := http.ParseTime(v); err == nil {
			return max(time.Until(t), 0)
		}
	}
	if m := rateLimitReset.FindStringSubmatch(h.Get("RateLimit")); m != nil {
		if n, err := strconv.Atoi(m[1]); err == nil {
			return time.Duration(n) * time.Second
		}
	}
	return 0
}

// nextCursor extracts the cursor of the rel="next" link of a Link header.
func nextCursor(links []string) string {
	for _, l := range links {
		for part := range strings.SplitSeq(l, ",") {
			target, params, ok := strings.Cut(part, ";")
			if !ok || !strings.Contains(params, `rel="next"`) {
				continue
			}
			u, err := url.Parse(strings.Trim(strings.TrimSpace(target), "<>"))
			if err != nil {
				return ""
			}
			return u.Query().Get("cursor")
		}
	}
	return ""
}

// errRangeNotSatisfiable means the partial file is not a prefix the hub can continue from.
var errRangeNotSatisfiable = errors.New("range not satisfiable")

// Transfer is an open file response.
type Transfer struct {
	Body io.ReadCloser
	// Start is the offset the body begins at: the requested offset for a 206, 0 when the server ignored the range.
	Start int64
	// Total is the full size of the file when the server said, else -1.
	Total int64
}

// OpenFile starts downloading a file of a repository at a commit from offset on.
func (c *Client) OpenFile(ctx context.Context, repo, commit, file string, offset int64) (*Transfer, error) {
	start := time.Now()
	t, err := c.openFile(ctx, repo, commit, file, offset)
	if !errors.Is(err, errRangeNotSatisfiable) {
		c.obs.HubRequest("file", outcomeOf(err), time.Since(start))
	}
	return t, err
}

// maxConfigFile bounds a config.json read for the memory estimate.
const maxConfigFile = 1 << 20

// configFile is the model configuration a KV estimate is read from.
const configFile = "config.json"

// ReadSmallFile fetches a small file of a repository at a commit whole; a file above limit bytes is refused.
func (c *Client) ReadSmallFile(ctx context.Context, repo, commit, file string, limit int64) ([]byte, error) {
	t, err := c.OpenFile(ctx, repo, commit, file, 0)
	if err != nil {
		return nil, err
	}
	defer t.Body.Close()
	b, err := io.ReadAll(io.LimitReader(t.Body, limit+1))
	switch {
	case err != nil:
		return nil, c.transportError(ctx, "file", err)
	case int64(len(b)) > limit:
		return nil, fmt.Errorf("%w: %s is larger than %d bytes", ErrBadResponse, file, limit)
	}
	return b, nil
}

// resolveRequest builds the GET of a file at a commit.
func (c *Client) resolveRequest(ctx context.Context, repo, commit, file string) (*http.Request, error) {
	if err := ValidRepo(repo); err != nil {
		return nil, err
	}
	segs := strings.Split(file, "/")
	for i, s := range segs {
		segs[i] = url.PathEscape(s)
	}
	req, err := c.newRequest(ctx, c.root+"/"+repo+"/resolve/"+url.PathEscape(commit)+"/"+strings.Join(segs, "/"))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept-Encoding", "identity")
	return req, nil
}

func (c *Client) openFile(ctx context.Context, repo, commit, file string, offset int64) (*Transfer, error) {
	req, err := c.resolveRequest(ctx, repo, commit, file)
	if err != nil {
		return nil, err
	}
	if offset > 0 {
		req.Header.Set("Range", "bytes="+strconv.FormatInt(offset, 10)+"-")
	}
	resp, err := c.http.Do(req)
	if err != nil {
		return nil, c.transportError(ctx, "file", err)
	}
	switch resp.StatusCode {
	case http.StatusOK:
		return &Transfer{Body: resp.Body, Start: 0, Total: resp.ContentLength}, nil
	case http.StatusPartialContent:
		start, total, ok := parseContentRange(resp.Header.Get("Content-Range"))
		if !ok || start != offset {
			_ = resp.Body.Close() //nolint:errcheck // the answer is rejected anyway
			return nil, fmt.Errorf("%w: Content-Range %q does not continue at byte %d", ErrBadResponse, resp.Header.Get("Content-Range"), offset)
		}
		return &Transfer{Body: resp.Body, Start: start, Total: total}, nil
	case http.StatusRequestedRangeNotSatisfiable:
		_ = resp.Body.Close() //nolint:errcheck // nothing to read from a refusal
		return nil, errRangeNotSatisfiable
	}
	defer resp.Body.Close()
	return nil, c.statusError("file", resp)
}

// probe asks for the first byte of a file: it tells whether the token may download from a gated repository.
func (c *Client) probe(ctx context.Context, repo, commit, file string) error {
	ctx, cancel := context.WithTimeout(ctx, c.timeout)
	defer cancel()
	req, err := c.resolveRequest(ctx, repo, commit, file)
	if err != nil {
		return err
	}
	req.Header.Set("Range", "bytes=0-0")
	start := time.Now()
	resp, err := c.http.Do(req)
	if err != nil {
		err = c.transportError(ctx, "file", err)
		c.obs.HubRequest("file", outcomeOf(err), time.Since(start))
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusPartialContent {
		c.obs.HubRequest("file", outcomeOK, time.Since(start))
		return nil
	}
	err = c.statusError("file", resp)
	c.obs.HubRequest("file", outcomeOf(err), time.Since(start))
	return err
}

var contentRange = regexp.MustCompile(`^bytes (\d+)-(\d+)/(\d+|\*)$`)

func parseContentRange(v string) (start, total int64, ok bool) {
	m := contentRange.FindStringSubmatch(strings.TrimSpace(v))
	if m == nil {
		return 0, 0, false
	}
	start, err := strconv.ParseInt(m[1], 10, 64)
	if err != nil {
		return 0, 0, false
	}
	total = -1
	if m[3] != "*" {
		if total, err = strconv.ParseInt(m[3], 10, 64); err != nil {
			return 0, 0, false
		}
	}
	return start, total, true
}

// tokenShape matches hub access tokens in free text.
var tokenShape = regexp.MustCompile(`hf_[A-Za-z0-9]{8,}`)

// Scrub masks the given secret and anything shaped like a hub token in text.
func Scrub(s, secret string) string {
	if secret != "" {
		s = strings.ReplaceAll(s, secret, MaskedToken)
	}
	return tokenShape.ReplaceAllString(s, MaskedToken)
}

// MaskedToken replaces a token in messages.
const MaskedToken = "hf_***"
