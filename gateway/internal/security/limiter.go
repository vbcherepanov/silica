package security

import (
	"log/slog"
	"net/http"
	"net/netip"
	"sync"
	"time"
)

const (
	// DefaultMaxFailures is the number of failed key checks per window that triggers a lockout.
	DefaultMaxFailures = 10
	// DefaultFailureWindow is the window in which failures are counted.
	DefaultFailureWindow = time.Minute
	// DefaultLockout is the first lockout; every further one doubles up to DefaultMaxLockout.
	DefaultLockout = time.Minute
	// DefaultMaxLockout caps the lockout growth.
	DefaultMaxLockout = time.Hour

	maxTrackedClients = 10000
	ipv6TrackedBits   = 64
	strikeMemoryRatio = 2
)

// LimiterConfig tunes the brute-force protection.
type LimiterConfig struct {
	MaxFailures int
	Window      time.Duration
	Lockout     time.Duration
	MaxLockout  time.Duration
}

// AuthObserver receives security counters (implemented by the metrics package).
type AuthObserver interface {
	AuthFailure(route string)
	AuthLockout()
}

type record struct {
	windowStart time.Time
	failures    int
	lockedUntil time.Time
	strikes     int
	last        time.Time
}

// clientKey identifies a client: its address (IPv6 by /64) and the Host name it used, so a misconfigured
// client under one name cannot lock out clients that arrive from the same address under another.
type clientKey struct {
	addr netip.Addr
	host string
}

// Limiter locks out clients that present wrong keys too often. Memory is bounded by
// maxTrackedClients; there is no background goroutine, expired records are swept on insertion.
type Limiter struct {
	cfg LimiterConfig
	log *slog.Logger
	obs AuthObserver
	now func() time.Time

	mu      sync.Mutex
	clients map[clientKey]*record
}

// NewLimiter builds a Limiter; zero config fields take the defaults.
func NewLimiter(cfg LimiterConfig, log *slog.Logger, obs AuthObserver) *Limiter {
	if cfg.MaxFailures <= 0 {
		cfg.MaxFailures = DefaultMaxFailures
	}
	if cfg.Window <= 0 {
		cfg.Window = DefaultFailureWindow
	}
	if cfg.Lockout <= 0 {
		cfg.Lockout = DefaultLockout
	}
	if cfg.MaxLockout < cfg.Lockout {
		cfg.MaxLockout = max(DefaultMaxLockout, cfg.Lockout)
	}
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	return &Limiter{cfg: cfg, log: log, obs: obs, now: time.Now, clients: make(map[clientKey]*record)}
}

// keyOf groups IPv6 clients by /64 so one host cannot dodge the limit by rotating addresses. The perimeter
// refuses every Host name that is not loopback or allowed before a request gets here, so the names are few.
func keyOf(r *http.Request) clientKey {
	a := Peer(r)
	if a.Is6() {
		a = netip.PrefixFrom(a, ipv6TrackedBits).Masked().Addr()
	}
	return clientKey{addr: a, host: HostName(r.Host)}
}

// Locked reports whether the client of r (address and Host name) is locked out and for how long.
func (l *Limiter) Locked(r *http.Request) (time.Duration, bool) {
	k := keyOf(r)
	l.mu.Lock()
	defer l.mu.Unlock()
	rec := l.clients[k]
	if rec == nil {
		return 0, false
	}
	if now := l.now(); now.Before(rec.lockedUntil) {
		return rec.lockedUntil.Sub(now), true
	}
	return 0, false
}

// Failed records one wrong key from the client of r on the given route.
func (l *Limiter) Failed(r *http.Request, route string) {
	ip := Peer(r)
	if l.obs != nil {
		l.obs.AuthFailure(route)
	}
	locked, retry := l.record(keyOf(r))
	l.log.LogAttrs(r.Context(), slog.LevelWarn, "authentication failed",
		slog.String("remote", ip.String()), slog.String("route", route), slog.Bool("locked_out", locked))
	if locked {
		if l.obs != nil {
			l.obs.AuthLockout()
		}
		l.log.LogAttrs(r.Context(), slog.LevelWarn, "client locked out after repeated authentication failures",
			slog.String("remote", ip.String()), slog.String("route", route), slog.Duration("lockout", retry))
	}
}

func (l *Limiter) record(k clientKey) (locked bool, lockout time.Duration) {
	l.mu.Lock()
	defer l.mu.Unlock()
	now := l.now()
	rec := l.clients[k]
	if rec == nil {
		l.makeRoomLocked(now)
		rec = &record{}
		l.clients[k] = rec
	}
	if now.Sub(rec.last) > l.strikeMemory() && !now.Before(rec.lockedUntil) {
		rec.strikes = 0
	}
	rec.last = now
	if rec.windowStart.IsZero() || now.Sub(rec.windowStart) > l.cfg.Window {
		rec.windowStart, rec.failures = now, 0
	}
	rec.failures++
	if rec.failures < l.cfg.MaxFailures {
		return false, 0
	}
	lockout = l.cfg.Lockout
	for i := 0; i < rec.strikes && lockout < l.cfg.MaxLockout; i++ {
		lockout *= 2
	}
	lockout = min(lockout, l.cfg.MaxLockout)
	rec.strikes++
	rec.failures, rec.windowStart = 0, time.Time{}
	rec.lockedUntil = now.Add(lockout)
	return true, lockout
}

func (l *Limiter) strikeMemory() time.Duration { return l.cfg.MaxLockout * strikeMemoryRatio }

// makeRoomLocked frees a slot: first expired records, then the least recently active unlocked one; when every
// tracked client is locked out, the lockout that ends first.
func (l *Limiter) makeRoomLocked(now time.Time) {
	if len(l.clients) < maxTrackedClients {
		return
	}
	var oldest, soonest clientKey
	var oldestAt, soonestAt time.Time
	for k, rec := range l.clients {
		if now.Before(rec.lockedUntil) {
			if soonestAt.IsZero() || rec.lockedUntil.Before(soonestAt) {
				soonest, soonestAt = k, rec.lockedUntil
			}
			continue
		}
		if now.Sub(rec.last) > max(l.cfg.Window, l.strikeMemory()) {
			delete(l.clients, k)
			continue
		}
		if oldestAt.IsZero() || rec.last.Before(oldestAt) {
			oldest, oldestAt = k, rec.last
		}
	}
	if len(l.clients) < maxTrackedClients {
		return
	}
	if !oldestAt.IsZero() {
		delete(l.clients, oldest)
		return
	}
	if !soonestAt.IsZero() {
		delete(l.clients, soonest)
	}
}

// Len is the number of tracked clients (for tests).
func (l *Limiter) Len() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.clients)
}
