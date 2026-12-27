package respcache

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
)

// sweepInterval is how often expired entries are dropped without anyone asking for them.
const sweepInterval = time.Minute

// Observer receives the measurements of the cache; *metrics.Metrics implements it.
type Observer interface {
	StoreObserver
	CacheRequest(kind Kind, result string)
	CacheLookup(d time.Duration)
}

type nopObserver struct{ nopStoreObserver }

func (nopObserver) CacheRequest(Kind, string) {}
func (nopObserver) CacheLookup(time.Duration) {}

// Options are the inputs of New.
type Options struct {
	// Dir is the directory of the entries; it is created when the cache is first used.
	Dir string
	// Settings are the settings of the configuration; the overrides in StatePath are applied over them.
	Settings Settings
	// StatePath is the file that keeps the settings changed at run time; "" keeps them in memory only.
	StatePath string
	Disk      func(dir string) (sysinfo.DiskSpace, error)
	Now       func() time.Time
	Log       *slog.Logger
	Observer  Observer
}

// RuleOptions are the settings a routing rule overrides for the requests it matched.
type RuleOptions struct {
	Enabled      *bool
	AllowSampled *bool
	// TTL replaces the global one when positive.
	TTL time.Duration
}

// Request is what the cache needs to decide whether a request may be cached.
type Request struct {
	Kind Kind
	// Deterministic is true when the same request always gives the same answer (non-text kinds, temperature 0, a seed).
	Deterministic bool
	// Never keeps the request out of the cache whatever the settings (an image without a seed).
	Never bool
	Mode  Mode
	Rule  RuleOptions
}

// Plan is the decision for one request.
type Plan struct {
	// Eligible is true when the cache is to be consulted and the answer stored.
	Eligible bool
	TTL      time.Duration
	// PerToken is true when the token id is part of the key.
	PerToken bool
	Mode     Mode
	// Bypass is true when the cache is on for the request but the request is kept out of it.
	Bypass bool
}

// Cache is the response cache service.
type Cache struct {
	dir   string
	state string
	disk  func(string) (sysinfo.DiskSpace, error)
	now   func() time.Time
	log   *slog.Logger
	obs   Observer

	mu       sync.Mutex
	base     Settings
	patch    Patch
	settings atomic.Pointer[Settings]
	store    *Store
	// openErr is why the store cannot be used (another process holds the directory, the directory cannot be
	// created); it is kept until the settings change so the failure is logged once, not on every request.
	openErr  error
	flights  map[Key]*flight
	counters map[Kind]*kindCounters
}

type kindCounters struct {
	hits, misses, stores, evictions, bypasses, shared atomic.Int64
}

type flight struct {
	done chan struct{}
	ok   bool
}

// New builds the cache. The directory is created only when the cache is first used, so a gateway that never
// enables it leaves nothing on the disk.
func New(o Options) (*Cache, error) {
	c := &Cache{
		dir: o.Dir, state: o.StatePath, disk: o.Disk, now: o.Now, log: o.Log, obs: o.Observer,
		base: o.Settings.clone(), flights: make(map[Key]*flight), counters: make(map[Kind]*kindCounters),
	}
	if c.now == nil {
		c.now = time.Now
	}
	if c.log == nil {
		c.log = slog.New(slog.DiscardHandler)
	}
	if c.obs == nil {
		c.obs = nopObserver{}
	}
	for _, k := range AllKinds {
		c.counters[k] = &kindCounters{}
	}
	if err := c.base.Validate(); err != nil {
		return nil, err
	}
	effective := c.base
	if c.state != "" {
		patch, err := loadPatch(c.state)
		if err != nil {
			c.log.Error("response cache settings file is unusable, starting with the configured settings", slog.String("file", c.state), slog.String("error", err.Error()))
		} else if effective, err = c.base.Apply(patch); err != nil {
			c.log.Error("response cache settings file does not fit, starting with the configured settings", slog.String("file", c.state), slog.String("error", err.Error()))
			effective = c.base
		} else {
			c.patch = patch
		}
	}
	c.settings.Store(&effective)
	if effective.Enabled {
		c.openOrLog()
	}
	return c, nil
}

// Settings returns the live settings.
func (c *Cache) Settings() Settings { return c.settings.Load().clone() }

// Enabled reports whether the cache is on globally.
func (c *Cache) Enabled() bool { return c.settings.Load().Enabled }

// Apply changes the settings, persists the change and returns the new settings; on an error nothing changes.
func (c *Cache) Apply(p Patch) (Settings, error) {
	next, reopen, err := c.applyLocked(p)
	if reopen { // opening takes the same lock, so it runs once the change is done
		c.openOrLog()
	}
	return next, err
}

// applyLocked applies the patch under the lock and reports whether the directory is to be tried again.
func (c *Cache) applyLocked(p Patch) (Settings, bool, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	merged := c.patch.merge(p)
	next, err := c.base.Apply(merged)
	if err != nil {
		return Settings{}, false, err
	}
	if c.state != "" {
		if err := savePatch(c.state, merged); err != nil {
			return Settings{}, false, err
		}
	}
	c.patch = merged
	c.settings.Store(&next)
	if c.openErr != nil && next.Enabled { // a changed setting is the moment to try the directory again
		c.openErr = nil
		return next.clone(), true, nil
	}
	return next.clone(), false, nil
}

// openOrLog opens the store and logs, once, why it cannot be used; the gateway keeps serving without the cache.
func (c *Cache) openOrLog() {
	if _, err := c.ensureStore(); err != nil {
		c.log.Error("response cache is unavailable, requests go to the models", slog.String("dir", c.dir), slog.String("error", err.Error()))
	}
}

func (c *Cache) limits() Limits {
	s := c.settings.Load()
	capBytes := s.MaxBytes
	if capBytes < 0 {
		capBytes = 0
	}
	return Limits{MaxBytes: capBytes, MaxEntryBytes: s.MaxEntryBytes, TTL: s.TTL}
}

// ensureStore opens the store on first use.
func (c *Cache) ensureStore() (*Store, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.store != nil {
		return c.store, nil
	}
	if c.openErr != nil {
		return nil, c.openErr
	}
	if c.dir == "" {
		c.openErr = errors.New("response cache: no directory")
		return nil, c.openErr
	}
	st, err := OpenStore(StoreOptions{Dir: c.dir, Limits: c.limits, Disk: c.disk, Now: c.now, Log: c.log, Observer: &storeObserver{c: c}})
	if err != nil {
		c.openErr = err
		return nil, err
	}
	c.store = st
	return st, nil
}

// openStore is the store when it exists already.
func (c *Cache) openStore() *Store {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.store
}

type storeObserver struct{ c *Cache }

func (o *storeObserver) CacheEvicted(kind Kind, reason string) {
	if n, ok := o.c.counters[kind]; ok {
		n.evictions.Add(1)
	}
	o.c.obs.CacheEvicted(kind, reason)
}

func (o *storeObserver) CacheSize(bytes int64, entries int) { o.c.obs.CacheSize(bytes, entries) }

func (c *Cache) count(kind Kind, result string) {
	if n, ok := c.counters[kind]; ok {
		switch result {
		case ResultHit:
			n.hits.Add(1)
		case ResultMiss:
			n.misses.Add(1)
		case ResultStored:
			n.stores.Add(1)
		case ResultBypass:
			n.bypasses.Add(1)
		case ResultInflightShared:
			n.shared.Add(1)
		}
	}
	c.obs.CacheRequest(kind, result)
}

// Count records the lookup outcome of one request (hit, miss, bypass or inflight_shared). The caller counts it once
// per request, when the request ends, so that asking the cache about several models for one request does not count
// the request several times.
func (c *Cache) Count(kind Kind, result string) { c.count(kind, result) }

// Plan decides whether the request goes through the cache, and counts nothing. The global switch always wins: a
// rule can switch the cache off for the requests it matched, never on.
func (c *Cache) Plan(r Request) Plan {
	s := c.settings.Load()
	enabled, sampled, ttl := s.Enabled, s.AllowSampled, s.TTL
	if r.Rule.Enabled != nil && !*r.Rule.Enabled {
		enabled = false
	}
	if r.Rule.AllowSampled != nil {
		sampled = *r.Rule.AllowSampled
	}
	if r.Rule.TTL > 0 {
		ttl = r.Rule.TTL
	}
	if !enabled {
		return Plan{}
	}
	if r.Never || r.Mode == ModeNoStore || !s.KindEnabled(r.Kind) || (!r.Deterministic && !sampled) {
		return Plan{Bypass: true}
	}
	return Plan{Eligible: true, TTL: ttl, PerToken: s.Scope == config.ResponseCacheScopeToken, Mode: r.Mode}
}

// Hit is an answer found in the cache.
type Hit struct {
	Meta Meta
	// Shared is true when the answer came from a request that was running while this one arrived.
	Shared bool
	entry  *Entry
	c      *Cache
	key    Key
}

// Payload reads the stored payload.
func (h *Hit) Payload() io.Reader { return h.entry.Payload() }

// Close releases the entry.
func (h *Hit) Close() error { return h.entry.Close() }

// Corrupt drops the entry: its payload could not be used. It is counted and the request runs normally.
func (h *Hit) Corrupt() {
	if err := h.entry.Close(); err != nil {
		h.c.log.Debug("response cache: close a corrupt entry", slog.String("error", err.Error()))
	}
	if st := h.c.openStore(); st != nil {
		st.Invalidate(h.key, EvictCorrupt)
	}
}

// Slot is the right to store the answer of a request that missed.
type Slot struct {
	c    *Cache
	key  Key
	kind Kind
	// ruleTTL is the lifetime a routing rule gave the answer; 0 when the global one applies.
	ruleTTL time.Duration
	fl      *flight
	stored  bool
	// counted is true once the outcome of the store was counted: a request stores at most one answer.
	counted bool
	closed  bool
}

// Lookup is the question to the cache.
type Lookup struct {
	Kind Kind
	Key  Key
	Plan Plan
}

// Find looks the answer up. It returns a hit, or a slot to store the answer in (the request is the leader of its
// key, and identical requests that arrive meanwhile wait for it). A waiter whose context ends returns the error
// and does not disturb the leader.
func (c *Cache) Find(ctx context.Context, q Lookup) (*Hit, *Slot, error) {
	store, err := c.ensureStore()
	if err != nil {
		return nil, nil, err
	}
	if q.Plan.Mode == ModeRefresh {
		return nil, c.newSlot(q, false), nil
	}
	waited := false
	for {
		start := c.now()
		entry, ok := store.Get(q.Key, q.Plan.TTL)
		c.obs.CacheLookup(c.now().Sub(start))
		if ok {
			return &Hit{Meta: entry.Meta, Shared: waited, entry: entry, c: c, key: q.Key}, nil, nil
		}
		c.mu.Lock()
		fl, running := c.flights[q.Key]
		if !running {
			fl = &flight{done: make(chan struct{})}
			c.flights[q.Key] = fl
		}
		c.mu.Unlock()
		if !running {
			s := c.newSlot(q, true)
			s.fl = fl
			return nil, s, nil
		}
		select {
		case <-fl.done:
		case <-ctx.Done():
			return nil, nil, context.Cause(ctx)
		}
		waited = true
		if !fl.ok { // the leader did not store an answer: run normally
			return nil, c.newSlot(q, false), nil
		}
	}
}

func (c *Cache) newSlot(q Lookup, _ bool) *Slot {
	s := &Slot{c: c, key: q.Key, kind: q.Kind}
	if q.Plan.TTL != c.settings.Load().TTL {
		s.ruleTTL = q.Plan.TTL
	}
	return s
}

// Pending is an answer being written.
type Pending struct {
	w *Writer
	s *Slot
}

// Write appends payload bytes.
func (p *Pending) Write(b []byte) (int, error) {
	n, err := p.w.Write(b)
	if err != nil {
		p.s.countStoreFailure(err)
	}
	return n, err
}

// Abort discards the answer.
func (p *Pending) Abort() { p.w.Abort() }

// Commit stores the answer with its small typed description.
func (p *Pending) Commit(info any) error { return p.s.finish(p.w.Commit(p.s.key, info, p.s.ruleTTL)) }

// Begin starts writing the answer; the payload may be large.
func (s *Slot) Begin(model string) (*Pending, error) {
	if s.closed {
		return nil, errors.New("response cache: the slot is closed")
	}
	st := s.c.openStore()
	if st == nil {
		return nil, errors.New("response cache: not open")
	}
	w, err := st.Begin(s.kind, model)
	if err != nil {
		return nil, err
	}
	return &Pending{w: w, s: s}, nil
}

// Put stores a small answer.
func (s *Slot) Put(model string, info any, payload []byte) error {
	p, err := s.Begin(model)
	if err != nil {
		return err
	}
	if _, err := p.Write(payload); err != nil {
		p.Abort()
		return s.finish(err)
	}
	return p.Commit(info)
}

// finish counts the outcome of a store.
func (s *Slot) finish(err error) error {
	if err == nil {
		s.stored = true
		if !s.counted {
			s.counted = true
			s.c.count(s.kind, ResultStored)
		}
		return nil
	}
	s.countStoreFailure(err)
	return err
}

// countStoreFailure counts, once per request, an answer that was not stored because of its size or the room on the
// volume: such a request skipped the cache for good.
func (s *Slot) countStoreFailure(err error) {
	if s.counted || (!errors.Is(err, ErrTooLarge) && !errors.Is(err, ErrNoSpace)) {
		return
	}
	s.counted = true
	s.c.count(s.kind, ResultBypass)
}

// Close ends the slot: waiters are released, and told whether an answer was stored. It is safe to call twice.
func (s *Slot) Close() {
	if s == nil || s.closed {
		return
	}
	s.closed = true
	if s.fl == nil {
		return
	}
	s.fl.ok = s.stored
	s.c.mu.Lock()
	delete(s.c.flights, s.key)
	s.c.mu.Unlock()
	close(s.fl.done)
}

// Stored reports whether an answer was stored through the slot.
func (s *Slot) Stored() bool { return s != nil && s.stored }

// KindStats are the counters of one kind since the gateway started.
type KindStats struct {
	Entries        int   `json:"entries"`
	Hits           int64 `json:"hits"`
	Misses         int64 `json:"misses"`
	Stores         int64 `json:"stores"`
	Evictions      int64 `json:"evictions"`
	Bypasses       int64 `json:"bypasses"`
	InflightShared int64 `json:"inflight_shared"`
}

// Stats is the state of the cache.
type Stats struct {
	Enabled bool
	Entries int
	Bytes   int64
	// MaxBytes is the cap in force (0 while the cache was never opened).
	MaxBytes int64
	// OldestAge is how long the oldest entry has been there.
	OldestAge time.Duration
	Corrupt   int64
	// Scanning is true while the entries left on disk by the last run are being indexed; lookups miss until then.
	Scanning bool
	// Unavailable says why the cache cannot be used although it is on (another process holds its directory); empty
	// when it works.
	Unavailable string
	ByKind      map[Kind]KindStats
}

// Stats reads the state of the cache.
func (c *Cache) Stats() Stats {
	out := Stats{Enabled: c.Enabled(), ByKind: make(map[Kind]KindStats, len(AllKinds))}
	var perKind map[Kind]int
	if st := c.openStore(); st != nil {
		ss := st.Stats()
		out.Entries, out.Bytes, out.Corrupt, out.Scanning, perKind = ss.Entries, ss.Bytes, ss.Corrupt, ss.Scanning, ss.ByKind
		if !ss.Oldest.IsZero() {
			out.OldestAge = c.now().Sub(ss.Oldest)
		}
		out.MaxBytes = c.capacity(st)
	}
	c.mu.Lock()
	if c.openErr != nil {
		out.Unavailable = c.openErr.Error()
	}
	c.mu.Unlock()
	for _, k := range AllKinds {
		n := c.counters[k]
		out.ByKind[k] = KindStats{
			Entries: perKind[k], Hits: n.hits.Load(), Misses: n.misses.Load(), Stores: n.stores.Load(), Evictions: n.evictions.Load(),
			Bypasses: n.bypasses.Load(), InflightShared: n.shared.Load(),
		}
	}
	return out
}

// capacity is the cap in force now: the configured one, or what the volume allows.
func (c *Cache) capacity(st *Store) int64 {
	if lim := c.limits(); lim.MaxBytes > 0 {
		return lim.MaxBytes
	}
	read := c.disk
	if read == nil {
		read = sysinfo.Disk
	}
	space, err := read(st.Dir())
	if err != nil {
		return 0
	}
	return models.CacheDiskBudget(space.TotalBytes, space.FreeBytes, st.Stats().Bytes)
}

// Clear drops the entries of a kind and/or a model ("" for any); both empty drops everything.
func (c *Cache) Clear(kind Kind, model string) (entries int, bytes int64) {
	st := c.openStore()
	if st == nil {
		return 0, 0
	}
	return st.Delete(func(m Meta) bool {
		return (kind == "" || m.Kind == kind) && (model == "" || m.Model == model)
	})
}

// Close releases the cache directory so that another process may use it.
func (c *Cache) Close() {
	st := c.openStore()
	if st == nil {
		return
	}
	if err := st.Close(); err != nil {
		c.log.Debug("response cache: close the directory lock", slog.String("error", err.Error()))
	}
}

// Run drops expired entries periodically until ctx ends.
func (c *Cache) Run(ctx context.Context) {
	t := time.NewTicker(sweepInterval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			if st := c.openStore(); st != nil {
				st.Sweep()
			}
		}
	}
}
