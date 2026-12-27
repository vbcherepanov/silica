package config

import (
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestResponseCacheDefaultsAreOff(t *testing.T) {
	cfg := Default()
	r := cfg.ResponseCache
	if r.Enabled || r.AllowSampled || r.Scope != ResponseCacheScopeShared || r.TTL != DefaultResponseCacheTTL || r.MaxBytes != SizeAuto {
		t.Fatalf("%+v", r)
	}
	if !r.Kinds.Chat || !r.Kinds.Images || !r.Kinds.Speech || !r.Kinds.Separations {
		t.Fatalf("every kind is on once the cache is: %+v", r.Kinds)
	}
}

func TestResponseCacheFromFile(t *testing.T) {
	dir := t.TempDir()
	p := writeFile(t, dir, "c.yaml", "response_cache:\n  enabled: true\n  scope: token\n  ttl: 2h\n  max_bytes: 10GiB\n  max_entry_bytes: 1MiB\n  allow_sampled: true\n  kinds: {images: false}\n")
	cfg, err := Load(p)
	if err != nil {
		t.Fatal(err)
	}
	r := cfg.ResponseCache
	if !r.Enabled || r.Scope != ResponseCacheScopeToken || r.TTL != 2*time.Hour || r.MaxBytes != 10*gib || r.MaxEntryBytes != 1<<20 || !r.AllowSampled || r.Kinds.Images || !r.Kinds.Chat {
		t.Fatalf("%+v", r)
	}
	if _, err := Load(writeFile(t, dir, "bad.yaml", "response_cache: {nope: 1}\n")); err == nil {
		t.Fatal("an unknown key was accepted")
	}
}

func TestResponseCacheValidation(t *testing.T) {
	for name, yaml := range map[string]string{
		"scope": "response_cache: {scope: everyone}\n",
		"ttl":   "response_cache: {ttl: 0s}\n",
	} {
		t.Run(name, func(t *testing.T) {
			cfg, err := Load(writeFile(t, t.TempDir(), "c.yaml", yaml))
			if err == nil {
				if err = cfg.Normalize(); err == nil {
					err = cfg.Validate()
				}
			}
			if err == nil || !strings.Contains(err.Error(), "response_cache") {
				t.Fatalf("accepted: %v", err)
			}
		})
	}
}

func TestResponseCacheFlags(t *testing.T) {
	dir := t.TempDir()
	cfg, err := resolve(t, "--response-cache", "--response-cache-dir", filepath.Join(dir, "rc"), "--response-cache-scope", "token",
		"--response-cache-ttl", "30m", "--response-cache-max-bytes", "2GiB", "--response-cache-allow-sampled", "--response-cache-kinds", "chat, speech")
	if err != nil {
		t.Fatal(err)
	}
	r := cfg.ResponseCache
	if !r.Enabled || r.Scope != ResponseCacheScopeToken || r.TTL != 30*time.Minute || r.MaxBytes != 2*gib || !r.AllowSampled ||
		!r.Kinds.Chat || !r.Kinds.Speech || r.Kinds.Images || r.Kinds.Embeddings || cfg.ResponseCacheDir() != filepath.Join(dir, "rc") {
		t.Fatalf("%+v", r)
	}
	if _, err := resolve(t, "--response-cache-kinds", "chat,video"); err == nil || !strings.Contains(err.Error(), "video") {
		t.Fatalf("an unknown kind: %v", err)
	}
	if cfg, err := resolve(t); err != nil || cfg.ResponseCache.Enabled {
		t.Fatalf("flags unset must keep the cache off: %v", err)
	}
}
