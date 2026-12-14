package hub

import (
	"cmp"
	"context"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"

	"github.com/vbcherepanov/silica/gateway/internal/config"
)

// Deps are the constructor dependencies of Service.
type Deps struct {
	Config config.Hub
	// ModelsRoot is the models directory downloads install into; "" when the gateway has none.
	ModelsRoot string
	// StateDir holds downloads.json and hub-token.json; "" keeps both in memory only.
	StateDir string
	Version  string
	Host     Host
	Registry Registry
	Observer Observer
	Log      *slog.Logger
	// Getenv reads the token environment variable; nil means os.Getenv.
	Getenv func(string) string
}

// Service is the model hub: catalog, download manager and hub token.
type Service struct {
	Catalog   *Catalog
	Downloads *Downloads
	Token     *TokenStore
	BaseURL   string
}

// New builds the hub. It contacts nothing and starts no goroutine.
func New(d Deps) (*Service, error) {
	if d.Log == nil {
		d.Log = slog.New(slog.DiscardHandler)
	}
	if d.Getenv == nil {
		d.Getenv = os.Getenv
	}
	featured, err := LoadFeatured()
	if err != nil {
		return nil, err
	}
	c := d.Config
	var cat *Catalog
	tokenPath, jobsPath := "", ""
	if d.StateDir != "" {
		tokenPath, jobsPath = filepath.Join(d.StateDir, TokenFileName), filepath.Join(d.StateDir, DownloadsFileName)
	}
	token := OpenTokenStore(tokenPath, d.Getenv(config.HubTokenEnv), d.Log, func() {
		if cat != nil {
			cat.Purge()
		}
	})
	client, err := NewClient(ClientOptions{BaseURL: cmp.Or(c.URL, config.DefaultHubURL), UserAgent: "silica/" + d.Version, RequestTimeout: c.RequestTimeout, Token: token, Observer: d.Observer})
	if err != nil {
		return nil, fmt.Errorf("hub client: %w", err)
	}
	cat = NewCatalog(client, d.Host, CatalogOptions{
		CacheTTL: c.CacheTTL, CacheEntries: c.CacheEntries, EnrichConcurrency: c.EnrichConcurrency, ModelsRoot: d.ModelsRoot, Featured: featured, Log: d.Log,
	})
	dl := NewDownloads(client, DownloadOptions{
		Root: d.ModelsRoot, StatePath: jobsPath, MaxDownloads: c.MaxDownloads, MaxRetries: c.MaxRetries, Backoff: c.RetryBackoff,
		MaxBackoff: c.RetryMaxBackoff, RetryAfterCap: c.RetryAfterCap, StallTimeout: c.StallTimeout, MinFree: int64(c.MinFree),
		CuratedKind: curatedKind(featured), AutoResume: c.AutoResume, Registry: d.Registry, Observer: d.Observer, Log: d.Log,
	})
	return &Service{Catalog: cat, Downloads: dl, Token: token, BaseURL: client.BaseURL()}, nil
}

// Start lets queued and auto-resumed downloads run.
func (s *Service) Start() { s.Downloads.Start() }

// Close stops running downloads and saves their state.
func (s *Service) Close(ctx context.Context) error { return s.Downloads.Close(ctx) }
