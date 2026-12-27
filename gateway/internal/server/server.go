// Package server wires the gateway together: manager, metrics, API and the admin API.
package server

import (
	"cmp"
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"net"
	"net/http"
	"net/netip"
	"path/filepath"
	"slices"
	"strconv"
	"sync"

	"github.com/vbcherepanov/silica/gateway/internal/admin"
	"github.com/vbcherepanov/silica/gateway/internal/api"
	"github.com/vbcherepanov/silica/gateway/internal/config"
	modelhub "github.com/vbcherepanov/silica/gateway/internal/hub"
	"github.com/vbcherepanov/silica/gateway/internal/limits"
	"github.com/vbcherepanov/silica/gateway/internal/live"
	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/metrics"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/respcache"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/security"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
	"github.com/vbcherepanov/silica/gateway/internal/tokens"
	"github.com/vbcherepanov/silica/gateway/internal/voices"
)

// Options are the inputs of New.
type Options struct {
	Config      config.Config
	Version     string
	MemoryLimit int64
	Host        sysinfo.Host
	Launcher    models.Launcher
	// Prober describes model folders without loading them; nil keeps configured kinds and *.safetensors sizes.
	Prober models.Prober
	// System reads swap usage and available memory; nil disables the swap limit and the admission check.
	System sysinfo.System
	// Disk reads the size and free space of the volume holding a directory; nil reads the real disk.
	Disk func(dir string) (sysinfo.DiskSpace, error)
	// Transport describes how the TCP listener is secured; the zero value is plain loopback HTTP.
	Transport Transport
	Log       *slog.Logger
	// EngineIdentity names the engine installed for an interpreter, for the response cache keys; nil reads it from
	// the interpreter's environment (see respcache.InstalledEngine).
	EngineIdentity respcache.EngineIdentity
	// LiveClock and LiveTiming replace the time source and the timeouts of the live transcription sockets;
	// the zero values are the wall clock and the defaults.
	LiveClock  live.Clock
	LiveTiming live.Timing
}

// Transport modes reported by the network view.
const (
	ModeNone     = "none"
	ModeOperator = "operator"
	ModeLocalCA  = "local_ca"
)

// Transport is the TLS side of the TCP listener, built by the caller from the configuration.
type Transport struct {
	Mode string
	// Certs serves the server certificate; nil for plain HTTP.
	Certs *security.CertProvider
}

// Errors that refuse a start on a network bind.
var (
	ErrNoTLS    = errors.New("a non-loopback server.host needs TLS: run `silica tls init` or set server.tls.cert_file and key_file")
	ErrNoTokens = errors.New("a non-loopback server.host needs at least one usable token: run `silica token create --label NAME`")
)

// Server is the assembled gateway.
type Server struct {
	// Handler serves the TCP listener, AdminHandler the admin socket (trusted by peer uid, no keys).
	Handler      http.Handler
	AdminHandler http.Handler
	Manager      *models.Manager
	Metrics      *metrics.Metrics
	Journal      *admin.Journal

	cache    *respcache.Cache
	live     *live.Registry
	hub      *admin.Hub
	modelHub *modelhub.Service
	tokens   *tokens.Store
	stopping chan struct{}
	stopOnce sync.Once
	cancel   context.CancelFunc
	wg       sync.WaitGroup
}

// New builds every component; it does not start goroutines.
func New(o Options) (*Server, error) {
	cfg := o.Config
	mx := metrics.New()
	tokenStore := tokens.OpenStore(tokenStatePath(cfg), o.Log)
	auth := tokens.NewAuth(tokens.Options{Keys: cfg.Server.APIKeys, Labels: cfg.Server.APIKeyLabels, Store: tokenStore, Observer: mx})
	if cfg.NetworkBind() {
		switch {
		case o.Transport.Certs == nil:
			return nil, ErrNoTLS
		case auth.Usable() == 0:
			return nil, ErrNoTokens
		}
	}
	perimeter := newPerimeter(cfg, o.Transport, o.Log)
	guard := security.NewLimiter(security.LimiterConfig{
		MaxFailures: cfg.Server.Auth.MaxFailures, Window: cfg.Server.Auth.Window,
		Lockout: cfg.Server.Auth.Lockout, MaxLockout: cfg.Server.Auth.MaxLockout,
	}, o.Log, mx)
	specs, err := models.SpecsFromConfig(cfg, o.Prober != nil)
	if err != nil {
		return nil, fmt.Errorf("discover models: %w", err)
	}
	limitStore := limits.OpenStore(limitsStatePath(cfg), o.Log)
	baseCfg := models.ConfigFrom(cfg, o.MemoryLimit, o.Host.MemoryTotalBytes)
	base := limits.BaseOf(cfg, baseCfg)
	calibration := models.OpenCalibration(calibrationPath(cfg), o.Host.MemoryTotalBytes, o.Log)
	mgr, err := models.NewManager(limits.ApplyGlobal(baseCfg, limitStore.Snapshot().Global, o.Host.MemoryTotalBytes, o.Log), specs,
		models.Deps{Launcher: o.Launcher, Prober: o.Prober, Observer: mx, Log: o.Log, System: o.System, Disk: o.Disk, Calibration: calibration})
	if err != nil {
		return nil, fmt.Errorf("build model manager: %w", err)
	}
	limitSvc := limits.NewService(limits.Deps{Models: mgr, Store: limitStore, System: o.System, Physical: o.Host.MemoryTotalBytes, Base: base, Log: o.Log})
	limitSvc.Restore()
	mx.Attach(mgr)
	journal := admin.NewJournal()
	stopping := make(chan struct{})
	liveSessions := live.NewRegistry()
	svc := admin.NewService(admin.ServiceDeps{Models: mgr, Journal: journal, Host: o.Host, Version: o.Version, LiveSessions: liveSessions.Count})
	hub := admin.NewHub(svc, o.Log, admin.SnapshotInterval)
	host := hubHost{mgr: mgr, limits: limitSvc}
	hubCfg := cfg.Hub
	hubCfg.MinFree = config.AutoSize(hubMinFree(cfg, o))
	hubSvc, err := modelhub.New(modelhub.Deps{
		Config: hubCfg, ModelsRoot: cfg.ModelsRoot(), StateDir: cfg.StateDir(), Version: o.Version,
		Host: host, Registry: host, Observer: mx, Log: o.Log,
	})
	if err != nil {
		return nil, fmt.Errorf("model hub: %w", err)
	}
	hub.SetDownloads(hubSvc.Downloads)

	public := api.NewRouter(o.Log, mx, int64(cfg.Server.BodyLimits.Default)).WriteTimeout(cfg.Server.WriteTimeout)
	store, err := routing.OpenStore(cfg.Routing, o.Log)
	if err != nil {
		return nil, fmt.Errorf("routing: %w", err)
	}
	router := routing.NewService(routing.Deps{Models: mgr, Store: store, Memory: o.System, Observer: mx, Log: o.Log, Active: journal.Active})
	cache, err := respcache.New(respcache.Options{
		Dir: cfg.ResponseCacheDir(), Settings: respcache.FromConfig(cfg.ResponseCache), StatePath: cfg.ResponseCacheStatePath(),
		Disk: o.Disk, Log: o.Log, Observer: mx,
	})
	if err != nil {
		return nil, fmt.Errorf("response cache: %w", err)
	}
	gen := api.NewGenerator(api.GeneratorDeps{
		Models: mgr, Metrics: mx, Journal: journal, Router: router, Log: o.Log, Timeout: cfg.Server.RequestTimeout, Fetcher: imageFetcher(cfg),
		Cache: cache, Identity: respcache.NewIdentities(modelSource{mgr: mgr, defaultPython: cfg.Engine.Python}, o.Version, o.EngineIdentity),
	})
	voiceStore, err := openVoices(cfg, o.Log)
	if err != nil {
		return nil, err
	}
	api.NewHandlers(api.HandlersDeps{
		Voices: voiceStore, Generator: gen, Models: mgr, Auth: auth, Guard: guard, Version: o.Version, Timeout: cfg.Server.RequestTimeout, Limits: bodyLimits(cfg), MaxItems: cfg.Modalities.MaxItems,
		Live: api.LiveDeps{
			Registry: liveSessions, Metrics: mx.Live(), Clock: o.LiveClock, Timing: o.LiveTiming, Stop: stopping, AllowedHosts: cfg.Server.AllowedHosts,
		},
	}).Register(public)

	local := api.NewRouter(o.Log, mx, security.AdminBodyLimit).QuietReads().WriteTimeout(cfg.Server.WriteTimeout)
	known := func(name string) bool { _, ok := mgr.Names()[name]; return ok }
	admin.NewHandlers(admin.HandlersDeps{
		Service: svc, Hub: hub, Done: stopping, Routing: router, Limits: limitSvc,
		Tokens:  &admin.TokenService{Store: tokenStore, Auth: auth, KnownModel: known},
		Network: func() admin.NetworkView { return networkView(cfg, o.Transport, auth) },
		Voices:  &api.VoiceAPI{Store: voiceStore}, VoiceBodyLimit: int64(cfg.Server.BodyLimits.Voices),
		ResponseCache: cache,
		ModelHub:      &admin.HubDeps{Catalog: hubSvc.Catalog, Downloads: hubSvc.Downloads, Token: hubSvc.Token, BaseURL: hubSvc.BaseURL, ModelsDir: cfg.ModelsRoot()},
	}).Register(local)
	api.RegisterMetrics(local, mx.Handler())
	return &Server{
		Handler: perimeter.Wrap(public.Handler()), AdminHandler: local.Handler(),
		Manager: mgr, Metrics: mx, Journal: journal, cache: cache, live: liveSessions, hub: hub, modelHub: hubSvc, tokens: tokenStore, stopping: stopping,
	}, nil
}

// Start launches the background loops (idle TTL janitor, SSE hub).
func (s *Server) Start() {
	ctx, cancel := context.WithCancel(context.Background())
	s.cancel = cancel
	s.wg.Go(func() { s.Manager.Run(ctx) })
	s.wg.Go(func() { s.hub.Run(ctx) })
	s.wg.Go(func() { s.cache.Run(ctx) })
	s.modelHub.Start()
}

// BeginShutdown ends long-lived SSE connections so the HTTP server can drain.
func (s *Server) BeginShutdown() {
	s.stopOnce.Do(func() { close(s.stopping) })
}

// Close stops the engines (bounded by ctx) and the background loops.
func (s *Server) Close(ctx context.Context) error {
	s.BeginShutdown()
	liveErr := s.live.Wait(ctx)
	hubErr := s.modelHub.Close(ctx)
	err := s.Manager.Shutdown(ctx)
	if s.cancel != nil {
		s.cancel()
	}
	s.wg.Wait()
	s.cache.Close()
	return errors.Join(liveErr, hubErr, err, s.tokens.Close())
}

// imageFetcher is the remote image downloader; nil while server fetching is switched off.
func imageFetcher(cfg config.Config) *media.Fetcher {
	r := cfg.Modalities.RemoteImages
	if !r.Enabled {
		return nil
	}
	return media.NewFetcher(media.FetchOptions{MaxBytes: int64(r.MaxBytes), Timeout: r.Timeout, MaxRedirects: r.MaxRedirects})
}

// openVoices opens the voice store in the state directory; a gateway without one has no stored voices.
func openVoices(cfg config.Config, log *slog.Logger) (*voices.Store, error) {
	dir := cfg.VoicesDir()
	if dir == "" {
		return nil, nil
	}
	v := cfg.Modalities.Voices
	store, err := voices.Open(dir, voices.Limits{
		MaxPerOwner: v.MaxPerToken, MaxBytesPerOwner: int64(v.MaxBytesPerToken),
		MaxSampleBytes: int64(v.MaxSampleBytes), MaxSampleSeconds: v.MaxSampleSeconds,
	}, log)
	if err != nil {
		return nil, fmt.Errorf("voices: %w", err)
	}
	return store, nil
}

func bodyLimits(cfg config.Config) api.BodyLimits {
	l := cfg.Server.BodyLimits
	return api.BodyLimits{
		Chat: int64(l.Chat), Embeddings: int64(l.Embeddings), Rerank: int64(l.Rerank),
		Transcriptions: int64(l.Transcriptions), Speech: int64(l.Speech), Voices: int64(l.Voices), Images: int64(l.Images), Separations: int64(l.Separations),
	}
}

// calibrationPath is where the measurements of the engines are kept; "" (no state directory) keeps them in memory.
func calibrationPath(cfg config.Config) string {
	if dir := cfg.StateDir(); dir != "" {
		return filepath.Join(dir, models.CalibrationFileName)
	}
	return ""
}

// hubMinFree is the free space downloads leave on the volume of the models directory. A value that is not set
// follows the size of that volume, which is read from the nearest existing folder of the models root; when it
// cannot be read the fixed default applies.
func hubMinFree(cfg config.Config, o Options) int64 {
	if cfg.Hub.MinFree != config.SizeAuto || cfg.Memory.Sizing != config.SizingAuto {
		return cfg.HubMinFreeBytes(0)
	}
	read := o.Disk
	if read == nil {
		read = sysinfo.Disk
	}
	dir := cfg.ModelsRoot()
	for {
		space, err := read(dir)
		if err == nil {
			return cfg.HubMinFreeBytes(space.TotalBytes)
		}
		parent := filepath.Dir(dir)
		if !errors.Is(err, fs.ErrNotExist) || parent == dir {
			o.Log.Warn("cannot read the size of the models volume, using the fixed hub.min_free", slog.String("error", err.Error()))
			return cfg.HubMinFreeBytes(0)
		}
		dir = parent
	}
}

func limitsStatePath(cfg config.Config) string {
	if dir := cfg.StateDir(); dir != "" {
		return filepath.Join(dir, limits.FileName)
	}
	return ""
}

func tokenStatePath(cfg config.Config) string {
	if dir := cfg.StateDir(); dir != "" {
		return filepath.Join(dir, tokens.FileName)
	}
	return ""
}

// newPerimeter derives the network policy from the configuration.
func newPerimeter(cfg config.Config, tr Transport, log *slog.Logger) *security.Perimeter {
	allow, err := security.ParsePrefixes(cfg.Server.AllowCIDRs)
	if err != nil { // Validate rejected it already; fail closed if a caller skipped validation
		allow = security.NetSet{netip.MustParsePrefix("127.0.0.0/8"), netip.MustParsePrefix("::1/128")}
	}
	extra := cfg.Server.AllowedHosts
	return security.NewPerimeter(security.Config{
		Allow: allow, HSTS: tr.Certs != nil, Log: log,
		BodyTimeout: cfg.Server.BodyTimeout, UploadTimeout: cfg.Server.UploadTimeout,
		HostOK: func(name string) bool {
			return slices.Contains(extra, name) || (tr.Certs != nil && tr.Certs.HostAllowed(name))
		},
	})
}

// networkView is the answer of GET /admin/api/network.
func networkView(cfg config.Config, tr Transport, auth *tokens.Auth) admin.NetworkView {
	v := admin.NetworkView{
		Listen: admin.ListenView{Host: cfg.Server.Host, Port: cfg.Server.Port, Loopback: !cfg.NetworkBind(), AllowedHosts: append([]string{}, cfg.Server.AllowedHosts...)},
		TLS:    admin.TLSView{Mode: ModeNone},
		Tokens: admin.TokensView{
			Required:      cfg.NetworkBind() || !auth.Open(),
			HostsRequired: cfg.NetworkBind() || !auth.Open() || len(cfg.Server.AllowedHosts) > 0 || tr.Certs != nil,
			Usable:        auth.Usable(),
		},
	}
	port := strconv.Itoa(cfg.Server.Port)
	if tr.Certs == nil {
		v.BaseURLs = []string{"http://" + net.JoinHostPort(cfg.Server.Host, port)}
		return v
	}
	minVer, _ := security.MinVersion(cfg.Server.TLS.MinVersion)
	v.TLS = admin.TLSView{Mode: tr.Mode, MinVersion: versionName(minVer), HSTS: true}
	cert := tr.Certs.Info()
	v.TLS.Certificate = &cert
	if tr.Mode == ModeLocalCA {
		if st, err := security.ReadStatus(cfg.StateDir()); err == nil {
			v.TLS.CA = &st.CA
		}
	}
	for _, n := range cert.DNSNames {
		v.BaseURLs = append(v.BaseURLs, "https://"+net.JoinHostPort(n, port))
	}
	for _, ip := range cert.IPAddresses {
		if a, err := netip.ParseAddr(ip); err == nil && !a.IsLoopback() {
			v.BaseURLs = append(v.BaseURLs, "https://"+net.JoinHostPort(ip, port))
		}
	}
	return v
}

func versionName(v uint16) string {
	if v == tls.VersionTLS12 {
		return security.TLS12
	}
	return security.TLS13
}

// hubHost connects the model hub to the model manager: fit estimates, registered ids and the rescan
// that makes a finished download usable (restoring the persisted limits of models that appear).
type hubHost struct {
	mgr    *models.Manager
	limits *limits.Service
}

func (h hubHost) EstimateFit(kind string, weightsBytes int64, kv models.KVCost, modelLen int) models.FitEstimate {
	return h.mgr.EstimateFit(kind, weightsBytes, kv, modelLen)
}

func (h hubHost) ModelIDs() []string {
	infos := h.mgr.List()
	ids := make([]string, len(infos))
	for i, m := range infos {
		ids[i] = m.ID
	}
	return ids
}

func (h hubHost) Rescan() error {
	added, _, err := h.mgr.Rescan()
	if err != nil {
		return fmt.Errorf("rescan models: %w", err)
	}
	h.limits.RestoreFor(added)
	return nil
}

var _ modelhub.Observer = (*metrics.Metrics)(nil)

// modelSource tells the response cache what decides the output of a model.
type modelSource struct {
	mgr *models.Manager
	// defaultPython is the interpreter of a model that names none, the one the engine starter falls back to.
	defaultPython string
}

func (m modelSource) ModelState(id string) (respcache.ModelState, error) {
	oi, err := m.mgr.OutputIdentity(id)
	if err != nil {
		return respcache.ModelState{}, err
	}
	return respcache.ModelState{
		ID: oi.ID, Path: oi.Path, Options: oi.Options, Interpreter: cmp.Or(oi.Interpreter, m.defaultPython), Generation: oi.Generation,
	}, nil
}
