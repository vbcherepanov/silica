package config

import (
	"net/url"
	"os"
	"strings"
	"time"
)

// Defaults of the model hub (catalog search and download manager).
const (
	// DefaultHubURL is the public Hugging Face Hub.
	DefaultHubURL = "https://huggingface.co"
	// HubURLEnv overrides the hub base URL when neither the config file nor --hub-url set it.
	HubURLEnv = "SILICA_HUB_URL"
	// HubTokenEnv is read as the hub token when no token was stored through the admin API.
	HubTokenEnv = "SILICA_HUB_TOKEN"

	DefaultHubCacheTTL       = 5 * time.Minute
	DefaultHubRequestTimeout = 30 * time.Second
	DefaultHubMaxDownloads   = 2
	DefaultHubMaxRetries     = 6
	DefaultHubRetryBackoff   = time.Second
	DefaultHubRetryMax       = 30 * time.Second
	DefaultHubRetryAfterCap  = 5 * time.Minute
	DefaultHubStallTimeout   = time.Minute
	// DefaultHubMinFree is hub.min_free under `memory.sizing: fixed` while it is not set.
	DefaultHubMinFree int64 = 1 * gib
	// HubMinFreePercent derives hub.min_free from the volume of the models directory under automatic sizing.
	HubMinFreePercent      = 1
	DefaultHubEnrich       = 4
	DefaultHubCacheEntries = 512
)

// Hub configures the model hub: where the catalog lives and how downloads behave.
type Hub struct {
	// URL is the hub base URL; HTTPS is required unless the host is loopback.
	URL string `yaml:"url"`
	// CacheTTL is how long hub answers (search pages, repository info) are reused.
	CacheTTL time.Duration `yaml:"cache_ttl"`
	// CacheEntries bounds each answer cache.
	CacheEntries int `yaml:"cache_entries"`
	// RequestTimeout bounds one catalog request to the hub.
	RequestTimeout time.Duration `yaml:"request_timeout"`
	// EnrichConcurrency is how many repositories of one search page are looked up in parallel for their sizes.
	EnrichConcurrency int `yaml:"enrich_concurrency"`
	// MaxDownloads is how many downloads run at once; the others wait queued.
	MaxDownloads int `yaml:"max_downloads"`
	// MaxRetries is how many consecutive failed attempts one file gets (an attempt that made progress resets the count).
	MaxRetries int `yaml:"max_retries"`
	// RetryBackoff and RetryMaxBackoff bound the exponential delay between attempts; RetryAfterCap bounds a delay the hub asks for.
	RetryBackoff    time.Duration `yaml:"retry_backoff"`
	RetryMaxBackoff time.Duration `yaml:"retry_max_backoff"`
	RetryAfterCap   time.Duration `yaml:"retry_after_cap"`
	// StallTimeout is how long a transfer may deliver no bytes before the attempt is abandoned and retried.
	StallTimeout time.Duration `yaml:"stall_timeout"`
	// MinFree is the free disk space that must remain after all active downloads finish.
	// SizeAuto (`auto`, the default) derives it: see Config.HubMinFreeBytes.
	MinFree AutoSize `yaml:"min_free"`
	// AutoResume restarts downloads that were running when the gateway stopped; otherwise they come back paused.
	AutoResume bool `yaml:"auto_resume"`
}

func defaultHub() Hub {
	return Hub{
		CacheTTL: DefaultHubCacheTTL, CacheEntries: DefaultHubCacheEntries, RequestTimeout: DefaultHubRequestTimeout,
		EnrichConcurrency: DefaultHubEnrich, MaxDownloads: DefaultHubMaxDownloads, MaxRetries: DefaultHubMaxRetries,
		RetryBackoff: DefaultHubRetryBackoff, RetryMaxBackoff: DefaultHubRetryMax, RetryAfterCap: DefaultHubRetryAfterCap,
		StallTimeout: DefaultHubStallTimeout, MinFree: SizeAuto,
	}
}

// resolveHubURL picks the base URL: config file or flag, else the environment, else the public hub.
func (c *Config) resolveHubURL() {
	if c.Hub.URL == "" {
		c.Hub.URL = os.Getenv(HubURLEnv)
	}
	if c.Hub.URL == "" {
		c.Hub.URL = DefaultHubURL
	}
	c.Hub.URL = strings.TrimRight(c.Hub.URL, "/")
}

// ModelsRoot is the directory downloads are installed into: the first models_dir; empty without one.
func (c *Config) ModelsRoot() string {
	if len(c.ModelsDir) == 0 {
		return ""
	}
	return c.ModelsDir[0]
}

func (c *Config) validateHub() error {
	h := c.Hub
	if h.URL != "" {
		if err := ValidateHubURL(h.URL); err != nil {
			return fieldErr("hub.url", "%v", err)
		}
	}
	switch {
	case h.CacheTTL < 0:
		return fieldErr("hub.cache_ttl", "must not be negative (0 disables the cache)")
	case h.CacheEntries < 1:
		return fieldErr("hub.cache_entries", "must be at least 1")
	case h.RequestTimeout <= 0:
		return fieldErr("hub.request_timeout", "must be positive")
	case h.EnrichConcurrency < 1:
		return fieldErr("hub.enrich_concurrency", "must be at least 1")
	case h.MaxDownloads < 1:
		return fieldErr("hub.max_downloads", "must be at least 1")
	case h.MaxRetries < 1:
		return fieldErr("hub.max_retries", "must be at least 1")
	case h.RetryBackoff <= 0 || h.RetryMaxBackoff < h.RetryBackoff:
		return fieldErr("hub.retry_backoff", "must be positive and not above hub.retry_max_backoff")
	case h.RetryAfterCap <= 0:
		return fieldErr("hub.retry_after_cap", "must be positive")
	case h.StallTimeout <= 0:
		return fieldErr("hub.stall_timeout", "must be positive")
	case h.MinFree < 0 && h.MinFree != SizeAuto:
		return fieldErr("hub.min_free", "must not be negative")
	}
	return nil
}

// ValidateHubURL checks a hub base URL: absolute, no credentials, no query, HTTPS unless the host is loopback.
func ValidateHubURL(raw string) error {
	u, err := url.Parse(raw)
	switch {
	case err != nil:
		return err
	case u.Host == "" || u.Hostname() == "":
		return errHubURL("must be an absolute URL such as " + DefaultHubURL)
	case u.User != nil:
		return errHubURL("must not contain credentials")
	case u.RawQuery != "" || u.Fragment != "":
		return errHubURL("must not contain a query or a fragment")
	case u.Scheme == "https":
		return nil
	case u.Scheme == "http" && IsLoopbackHost(u.Hostname()):
		return nil
	}
	return errHubURL("must use https (plain http is accepted only for a loopback host)")
}

type errHubURL string

func (e errHubURL) Error() string { return string(e) }
