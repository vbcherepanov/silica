package tokens

import (
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"net/netip"
	"sync"
	"time"
)

// Reason names why a request was refused; the values are the metric labels.
type Reason string

// Rejection reasons.
const (
	ReasonLockedOut       Reason = "locked_out"
	ReasonMissing         Reason = "missing"
	ReasonMalformed       Reason = "malformed"
	ReasonUnknown         Reason = "unknown"
	ReasonExpired         Reason = "expired"
	ReasonRevoked         Reason = "revoked"
	ReasonCIDR            Reason = "cidr"
	ReasonRateLimit       Reason = "rate_limit"
	ReasonMaxParallel     Reason = "max_parallel"
	ReasonModelNotAllowed Reason = "model_not_allowed"
)

const (
	configIDPrefix  = "cfg-"
	configIDHexLen  = 8
	secondsPerMin   = 60.0
	parallelRetry   = time.Second
	minRetryAfter   = time.Second
	sourceConfigTag = "config"
)

// Rejection is the error of a refused request.
type Rejection struct {
	Reason     Reason
	RetryAfter time.Duration
}

func (r *Rejection) Error() string { return "request refused: " + string(r.Reason) }

// Observer receives the per-token counters.
type Observer interface {
	TokenRequest(id string)
	TokenRejection(reason string)
}

type noObserver struct{}

func (noObserver) TokenRequest(string)   {}
func (noObserver) TokenRejection(string) {}

// ConfigInfo describes a config token for the admin API.
type ConfigInfo struct {
	ID     string `json:"id"`
	Label  string `json:"label"`
	Source string `json:"source"`
}

type configToken struct {
	id, label string
	digest    Digest
}

// Options are the inputs of NewAuth.
type Options struct {
	// Keys and Labels are the config tokens (server.api_keys).
	Keys   []string
	Labels map[string]string
	// Store holds the managed tokens; nil means none.
	Store    *Store
	Observer Observer
	// Now is the clock; nil means time.Now.
	Now func() time.Time
}

// Auth authenticates bearer tokens and enforces the per-token limits.
type Auth struct {
	cfg   []configToken
	store *Store
	obs   Observer
	now   func() time.Time

	mu      sync.Mutex
	buckets map[string]*bucket
	running map[string]int
}

type bucket struct {
	tokens float64
	last   time.Time
}

// NewAuth builds the authenticator.
func NewAuth(o Options) *Auth {
	a := &Auth{store: o.Store, obs: o.Observer, now: o.Now, buckets: map[string]*bucket{}, running: map[string]int{}}
	if a.obs == nil {
		a.obs = noObserver{}
	}
	if a.now == nil {
		a.now = time.Now
	}
	for _, k := range o.Keys {
		d := Hash(k)
		a.cfg = append(a.cfg, configToken{id: configIDPrefix + hex.EncodeToString(d[:])[:configIDHexLen], label: o.Labels[k], digest: d})
	}
	return a
}

// Open reports whether no token of any kind exists, so every request is accepted. A revoked or
// expired token still counts as existing: revoking the last token must not open the gateway.
func (a *Auth) Open() bool {
	if len(a.cfg) > 0 {
		return false
	}
	if a.store == nil {
		return true
	}
	total, _ := a.store.Counts()
	return total == 0
}

// Usable counts the tokens that can authenticate now.
func (a *Auth) Usable() int {
	n := len(a.cfg)
	if a.store != nil {
		_, usable := a.store.Counts()
		n += usable
	}
	return n
}

// ConfigTokens lists the config tokens for the admin API.
func (a *Auth) ConfigTokens() []ConfigInfo {
	out := make([]ConfigInfo, 0, len(a.cfg))
	for _, c := range a.cfg {
		out = append(out, ConfigInfo{ID: c.id, Label: c.label, Source: sourceConfigTag})
	}
	return out
}

// Rejected counts a refusal decided outside Authenticate (lockout, model scope).
func (a *Auth) Rejected(r Reason) { a.obs.TokenRejection(string(r)) }

// Grant is the identity and the limits of an authenticated request. A nil Grant is anonymous.
type Grant struct {
	ID    string
	Label string
	// MaxParallel is the token's limit of parallel requests; 0 means none.
	MaxParallel int
	models      []string
	release     func()
	auth        *Auth
}

// Release gives back the parallel slot; call it once when the request ends.
func (g *Grant) Release() {
	if g != nil && g.release != nil {
		g.release()
	}
}

// Scoped reports whether the token is limited to some models.
func (g *Grant) Scoped() bool { return g != nil && len(g.models) > 0 }

// Allows reports whether the token may use the model with this canonical id. canonical maps a
// scope entry (an id or an alias) to its model id; unknown entries map to themselves.
func (g *Grant) Allows(modelID string, canonical func(string) string) bool {
	if !g.Scoped() {
		return true
	}
	for _, m := range g.models {
		if m == modelID || (canonical != nil && canonical(m) == modelID) {
			return true
		}
	}
	return false
}

// RejectModel counts a model-scope refusal and returns it.
func (g *Grant) RejectModel() *Rejection {
	if g != nil && g.auth != nil {
		g.auth.Rejected(ReasonModelNotAllowed)
	}
	return &Rejection{Reason: ReasonModelNotAllowed}
}

// Authenticate checks a bearer token presented by peer. The error is a *Rejection.
func (a *Auth) Authenticate(bearer string, peer netip.Addr) (*Grant, error) {
	if a.Open() {
		return nil, nil
	}
	g, err := a.check(bearer, peer)
	if err != nil {
		var rj *Rejection
		if errors.As(err, &rj) {
			a.obs.TokenRejection(string(rj.Reason))
		}
		return nil, err
	}
	a.obs.TokenRequest(g.ID)
	return g, nil
}

func (a *Auth) check(bearer string, peer netip.Addr) (*Grant, error) {
	if bearer == "" {
		return nil, &Rejection{Reason: ReasonMissing}
	}
	d := Hash(bearer)
	if c, ok := a.matchConfig(d); ok {
		return &Grant{ID: c.id, Label: c.label, auth: a}, nil
	}
	if HasPrefix(bearer) && !WellFormed(bearer) {
		return nil, &Rejection{Reason: ReasonMalformed}
	}
	if a.store == nil {
		return nil, &Rejection{Reason: ReasonUnknown}
	}
	m, ok := a.store.Lookup(d)
	if !ok {
		return nil, &Rejection{Reason: ReasonUnknown}
	}
	now := a.now()
	switch {
	case m.Revoked:
		return nil, &Rejection{Reason: ReasonRevoked}
	case m.ExpiresAt != nil && !now.Before(*m.ExpiresAt):
		return nil, &Rejection{Reason: ReasonExpired}
	case len(m.Prefixes) > 0 && !containsAddr(m.Prefixes, peer):
		return nil, &Rejection{Reason: ReasonCIDR}
	}
	if wait, ok := a.takeRate(m, now); !ok {
		return nil, &Rejection{Reason: ReasonRateLimit, RetryAfter: wait}
	}
	release, ok := a.acquire(m)
	if !ok {
		a.refundRate(m) // a refused request must not spend the token's rate budget
		return nil, &Rejection{Reason: ReasonMaxParallel, RetryAfter: parallelRetry}
	}
	a.store.Touch(m.ID)
	return &Grant{ID: m.ID, Label: m.Label, MaxParallel: m.MaxParallel, models: m.Models, release: release, auth: a}, nil
}

// matchConfig compares against every config token without stopping at the first match.
func (a *Auth) matchConfig(d Digest) (configToken, bool) {
	var found configToken
	ok := false
	for _, c := range a.cfg {
		if subtle.ConstantTimeCompare(d[:], c.digest[:]) == 1 && !ok {
			found, ok = c, true
		}
	}
	return found, ok
}

func containsAddr(prefixes []netip.Prefix, a netip.Addr) bool {
	a = a.Unmap()
	for _, p := range prefixes {
		if p.Contains(a) {
			return true
		}
	}
	return false
}

// takeRate spends one request of the token bucket (capacity N, refill N per minute).
func (a *Auth) takeRate(m Match, now time.Time) (retry time.Duration, ok bool) {
	if m.RatePerMin <= 0 {
		return 0, true
	}
	capacity := float64(m.RatePerMin)
	a.mu.Lock()
	defer a.mu.Unlock()
	b, found := a.buckets[m.ID]
	if !found {
		b = &bucket{tokens: capacity, last: now}
		a.buckets[m.ID] = b
	}
	if elapsed := now.Sub(b.last).Seconds(); elapsed > 0 {
		b.tokens = math.Min(capacity, b.tokens+elapsed*capacity/secondsPerMin)
	}
	b.last = now
	if b.tokens >= 1 {
		b.tokens--
		return 0, true
	}
	wait := time.Duration((1 - b.tokens) * secondsPerMin / capacity * float64(time.Second))
	return max(wait, minRetryAfter), false
}

// refundRate gives back the request takeRate spent.
func (a *Auth) refundRate(m Match) {
	if m.RatePerMin <= 0 {
		return
	}
	capacity := float64(m.RatePerMin)
	a.mu.Lock()
	defer a.mu.Unlock()
	if b, found := a.buckets[m.ID]; found {
		b.tokens = math.Min(capacity, b.tokens+1)
	}
}

func (a *Auth) acquire(m Match) (release func(), ok bool) {
	if m.MaxParallel <= 0 {
		return nil, true
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.running[m.ID] >= m.MaxParallel {
		return nil, false
	}
	a.running[m.ID]++
	var once sync.Once
	return func() {
		once.Do(func() {
			a.mu.Lock()
			defer a.mu.Unlock()
			a.running[m.ID]--
			if a.running[m.ID] <= 0 {
				delete(a.running, m.ID)
			}
		})
	}, true
}

// String is for logs: the id and label, never a secret.
func (g *Grant) String() string {
	if g == nil {
		return "anonymous"
	}
	return fmt.Sprintf("%s(%s)", g.ID, g.Label)
}
