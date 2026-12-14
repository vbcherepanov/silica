package hub

import (
	"sync"
	"time"
)

// cache is a small TTL cache with a size bound and request coalescing: concurrent loads of one key
// run the loader once.
type cache[V any] struct {
	ttl time.Duration
	max int
	now func() time.Time

	mu      sync.Mutex
	entries map[string]cacheEntry[V]
	flights map[string]*flight[V]
}

type cacheEntry[V any] struct {
	value   V
	expires time.Time
}

type flight[V any] struct {
	done  chan struct{}
	value V
	err   error
}

func newCache[V any](ttl time.Duration, maxEntries int, now func() time.Time) *cache[V] {
	return &cache[V]{ttl: ttl, max: maxEntries, now: now, entries: make(map[string]cacheEntry[V]), flights: make(map[string]*flight[V])}
}

// get returns the cached value, or runs load once for all concurrent callers and caches a success.
func (c *cache[V]) get(key string, load func() (V, error)) (V, error) {
	c.mu.Lock()
	if e, ok := c.entries[key]; ok && c.now().Before(e.expires) {
		c.mu.Unlock()
		return e.value, nil
	}
	if f, ok := c.flights[key]; ok {
		c.mu.Unlock()
		<-f.done
		return f.value, f.err
	}
	f := &flight[V]{done: make(chan struct{})}
	c.flights[key] = f
	c.mu.Unlock()

	f.value, f.err = load()

	c.mu.Lock()
	delete(c.flights, key)
	if f.err == nil && c.ttl > 0 {
		c.storeLocked(key, f.value)
	}
	c.mu.Unlock()
	close(f.done)
	return f.value, f.err
}

// peek returns a cached value without loading, even an expired one when stale is true.
func (c *cache[V]) peek(key string, stale bool) (V, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	e, ok := c.entries[key]
	if !ok || (!stale && !c.now().Before(e.expires)) {
		var zero V
		return zero, false
	}
	return e.value, true
}

func (c *cache[V]) storeLocked(key string, v V) {
	if len(c.entries) >= c.max {
		now := c.now()
		for k, e := range c.entries {
			if !now.Before(e.expires) {
				delete(c.entries, k)
			}
		}
		for k := range c.entries {
			if len(c.entries) < c.max {
				break
			}
			delete(c.entries, k)
		}
	}
	c.entries[key] = cacheEntry[V]{value: v, expires: c.now().Add(c.ttl)}
}

// purge drops everything.
func (c *cache[V]) purge() {
	c.mu.Lock()
	clear(c.entries)
	c.mu.Unlock()
}
