package config

import (
	"flag"
	"path/filepath"
	"strings"
	"time"
)

// Defaults and names of the response cache.
const (
	// ResponseCacheScopeShared is one cache for every token; ResponseCacheScopeToken keeps one per token.
	ResponseCacheScopeShared = "shared"
	ResponseCacheScopeToken  = "token"
	// ResponseCacheDirName is the cache directory inside the state directory.
	ResponseCacheDirName = "response-cache"
	// DefaultResponseCacheTTL is how long a stored answer is served.
	DefaultResponseCacheTTL = 7 * 24 * time.Hour
	// DefaultResponseCacheMaxEntry is the largest single answer stored.
	DefaultResponseCacheMaxEntry Size = 64 * mib
)

// ResponseCacheKinds switches the cache per kind of answer; every kind is on by default.
type ResponseCacheKinds struct {
	Chat           bool `yaml:"chat"`
	Completions    bool `yaml:"completions"`
	Embeddings     bool `yaml:"embeddings"`
	Rerank         bool `yaml:"rerank"`
	Transcriptions bool `yaml:"transcriptions"`
	Speech         bool `yaml:"speech"`
	Images         bool `yaml:"images"`
	Separations    bool `yaml:"separations"`
}

// ResponseCacheKindNames are the names of the kinds, as written in the configuration and on the command line.
var ResponseCacheKindNames = []string{"chat", "completions", "embeddings", "rerank", "transcriptions", "speech", "images", "separations"}

// ResponseCache is the response cache: an exact repeat of a request is answered from disk without loading the model.
type ResponseCache struct {
	// Enabled switches the cache on; it is off by default because stored answers are user content on disk.
	Enabled bool `yaml:"enabled"`
	// Dir is the cache directory; empty is response-cache/ in the state directory.
	Dir string `yaml:"dir"`
	// MaxBytes caps the cache; SizeAuto (`auto`, the default) derives the cap from the free space of the volume.
	MaxBytes AutoSize `yaml:"max_bytes"`
	// TTL is how long a stored answer is served.
	TTL time.Duration `yaml:"ttl"`
	// MaxEntryBytes caps one answer; 0 means only the cache cap applies.
	MaxEntryBytes Size `yaml:"max_entry_bytes"`
	// Scope is shared (one cache for every token) or token (one cache per token).
	Scope string `yaml:"scope"`
	// AllowSampled also caches text requests that are not deterministic (a temperature above 0 and no seed).
	AllowSampled bool               `yaml:"allow_sampled"`
	Kinds        ResponseCacheKinds `yaml:"kinds"`
}

func defaultResponseCache() ResponseCache {
	return ResponseCache{
		MaxBytes: SizeAuto, TTL: DefaultResponseCacheTTL, MaxEntryBytes: DefaultResponseCacheMaxEntry, Scope: ResponseCacheScopeShared,
		Kinds: ResponseCacheKinds{Chat: true, Completions: true, Embeddings: true, Rerank: true, Transcriptions: true, Speech: true, Images: true, Separations: true},
	}
}

// ResponseCacheDir is the directory of the response cache.
func (c *Config) ResponseCacheDir() string {
	if c.ResponseCache.Dir != "" {
		return c.ResponseCache.Dir
	}
	if dir := c.StateDir(); dir != "" {
		return filepath.Join(dir, ResponseCacheDirName)
	}
	return ""
}

// ResponseCacheStatePath is the file of the settings changed through the admin API.
func (c *Config) ResponseCacheStatePath() string {
	if dir := c.StateDir(); dir != "" {
		return filepath.Join(dir, "response_cache.json")
	}
	return ""
}

// onlyKinds switches on the named kinds and off every other.
func (k *ResponseCacheKinds) onlyKinds(names []string) error {
	*k = ResponseCacheKinds{}
	for _, n := range names {
		switch strings.ToLower(strings.TrimSpace(n)) {
		case "chat":
			k.Chat = true
		case "completions":
			k.Completions = true
		case "embeddings":
			k.Embeddings = true
		case "rerank":
			k.Rerank = true
		case "transcriptions":
			k.Transcriptions = true
		case "speech":
			k.Speech = true
		case "images":
			k.Images = true
		case "separations":
			k.Separations = true
		default:
			return fieldErr("response_cache.kinds", "%q is not a kind of answer; use %s", n, strings.Join(ResponseCacheKindNames, ", "))
		}
	}
	return nil
}

func (c *Config) validateResponseCache() error {
	r := c.ResponseCache
	switch {
	case r.Scope != ResponseCacheScopeShared && r.Scope != ResponseCacheScopeToken:
		return fieldErr("response_cache.scope", "must be %s or %s, got %q", ResponseCacheScopeShared, ResponseCacheScopeToken, r.Scope)
	case r.TTL <= 0:
		return fieldErr("response_cache.ttl", "must be positive")
	case r.MaxEntryBytes < 0:
		return fieldErr("response_cache.max_entry_bytes", "must not be negative (0 means no limit beyond max_bytes)")
	case r.MaxBytes == 0 || (r.MaxBytes < 0 && r.MaxBytes != SizeAuto):
		return fieldErr("response_cache.max_bytes", "must be a positive size or auto (0 is not a size)")
	case r.Enabled && c.ResponseCacheDir() == "":
		return fieldErr("response_cache.dir", "must be set when response_cache is enabled without a state directory")
	}
	return nil
}

func (f *ServeFlags) registerResponseCacheFlags(fs *flag.FlagSet) {
	fs.BoolVar(&f.ResponseCache, "response-cache", false, "answer an exact repeat of a request from disk without loading the model; stored answers are user content on disk")
	fs.StringVar(&f.ResponseCacheDir, "response-cache-dir", "", "response cache directory (default: response-cache/ in the state directory)")
	f.ResponseCacheMaxBytes = SizeAuto
	fs.Var(&f.ResponseCacheMaxBytes, "response-cache-max-bytes", "size cap of the response cache, e.g. 10GiB (auto, the default: from the free space of the cache volume)")
	fs.DurationVar(&f.ResponseCacheTTL, "response-cache-ttl", DefaultResponseCacheTTL, "how long a stored answer is served")
	f.ResponseCacheMaxEntryBytes = DefaultResponseCacheMaxEntry
	fs.Var(&f.ResponseCacheMaxEntryBytes, "response-cache-max-entry-bytes", "largest single answer the response cache stores; 0 means only the cache cap applies")
	fs.StringVar(&f.ResponseCacheScope, "response-cache-scope", ResponseCacheScopeShared, "response cache scope: "+ResponseCacheScopeShared+" (one cache for every token) or "+ResponseCacheScopeToken+" (one per token)")
	fs.BoolVar(&f.ResponseCacheAllowSampled, "response-cache-allow-sampled", false, "also cache text requests that are not deterministic (a temperature above 0 and no seed)")
	fs.StringVar(&f.ResponseCacheKinds, "response-cache-kinds", "", "comma-separated kinds the response cache stores: "+strings.Join(ResponseCacheKindNames, ", ")+" (default: all)")
}

func (f *ServeFlags) applyResponseCache(set map[string]bool, cfg *Config) {
	r := &cfg.ResponseCache
	if set["response-cache"] {
		r.Enabled = f.ResponseCache
	}
	if set["response-cache-dir"] {
		r.Dir = f.ResponseCacheDir
	}
	if set["response-cache-max-bytes"] {
		r.MaxBytes = f.ResponseCacheMaxBytes
	}
	if set["response-cache-ttl"] {
		r.TTL = f.ResponseCacheTTL
	}
	if set["response-cache-max-entry-bytes"] {
		r.MaxEntryBytes = f.ResponseCacheMaxEntryBytes
	}
	if set["response-cache-scope"] {
		r.Scope = f.ResponseCacheScope
	}
	if set["response-cache-allow-sampled"] {
		r.AllowSampled = f.ResponseCacheAllowSampled
	}
	if set["response-cache-kinds"] {
		f.kindsErr = r.Kinds.onlyKinds(strings.Split(f.ResponseCacheKinds, ","))
	}
}
