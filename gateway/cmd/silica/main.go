// Command silica is the gateway of the silica inference server.
package main

import (
	"cmp"
	"context"
	"crypto/tls"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"text/tabwriter"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/security"
	"github.com/vbcherepanov/silica/gateway/internal/server"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
)

// version is overridden at build time with -ldflags "-X main.version=...".
var version = "0.2.2-dev"

const (
	exitOK       = 0
	exitFailure  = 1
	exitUsage    = 2
	readHeaderTO = 10 * time.Second
	idleTO       = 2 * time.Minute
	maxHeaderB   = 64 << 10
	drainTimeout = 30 * time.Second
	engineStopTO = 60 * time.Second
	bytesPerGiB  = float64(1 << 30)
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		usage(stderr)
		return exitUsage
	}
	switch args[0] {
	case "serve":
		return serve(args[1:], stderr)
	case "admin":
		return adminCommand(args[1:], stdout, stderr)
	case "tls":
		return tlsCommand(args[1:], stdout, stderr)
	case "token":
		return tokenCommand(args[1:], stdout, stderr)
	case "search":
		return searchCommand(args[1:], stdout, stderr)
	case "pull":
		return pullCommand(args[1:], stdout, stderr)
	case "downloads":
		return downloadsCommand(args[1:], stdout, stderr)
	case "hub":
		return hubCommand(args[1:], stdout, stderr)
	case "keygen":
		return keygen(stdout, stderr)
	case "models":
		return listModels(args[1:], stdout, stderr)
	case "version":
		fmt.Fprintln(stdout, version)
		return exitOK
	case "-h", "--help", "help":
		usage(stdout)
		return exitOK
	default:
		fmt.Fprintf(stderr, "silica: unknown command %q\n", args[0])
		usage(stderr)
		return exitUsage
	}
}

func usage(w io.Writer) {
	fmt.Fprint(w, "usage:\n  silica serve [MODEL_PATH] [flags]\n  silica models [--config FILE]\n  silica admin [--socket PATH] [--method M] [--data JSON] ROUTE\n  silica tls init|ca|status [--state-dir DIR]\n  silica token create|list|revoke|rotate [flags]\n  silica search [--kind K] [--format mlx|gguf] [--limit N] QUERY\n  silica pull [--revision REV] [--variant V] REPO\n  silica downloads [list|pause|resume|cancel|remove|clear] [ID]\n  silica hub status|token set|delete|status\n  silica keygen\n  silica version\n")
}

func newLogger(w io.Writer, level string) (*slog.Logger, error) {
	var lvl slog.Level
	if err := lvl.UnmarshalText([]byte(level)); err != nil {
		return nil, fmt.Errorf("log level %q: %w", level, err)
	}
	return slog.New(slog.NewJSONHandler(w, &slog.HandlerOptions{Level: lvl})), nil
}

func serve(args []string, stderr io.Writer) int {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(stderr)
	flags := config.RegisterServeFlags(fs)
	if err := config.ParseServe(fs, flags, args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return exitOK
		}
		return exitUsage
	}
	cfg, err := flags.Resolve(fs)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return exitUsage
	}
	log, err := newLogger(stderr, cfg.LogLevel)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return exitUsage
	}
	selectEnginePython(&cfg, log)
	if err := runServer(cfg, log); err != nil {
		var cfgErr *config.FieldError
		if errors.As(err, &cfgErr) || errors.Is(err, errConfig) {
			fmt.Fprintln(stderr, err)
			return exitUsage
		}
		log.Error("gateway stopped with error", slog.String("error", err.Error()))
		return exitFailure
	}
	return exitOK
}

var errConfig = errors.New("invalid configuration")

// selectEnginePython settles the engine interpreter: the flag, the YAML file and the environment were applied
// already; the runtime next to the binary is the last resort. It logs the outcome once.
func selectEnginePython(cfg *config.Config, log *slog.Logger) {
	exe, err := os.Executable()
	if err != nil {
		log.Warn("cannot locate the silica binary, skipping the bundled engine runtime", slog.String("error", err.Error()))
	} else if _, err := cfg.UseBundledRuntime(exe); err != nil {
		log.Warn("bundled engine runtime is unusable", slog.String("error", err.Error()))
	}
	if cfg.Engine.Python == "" {
		log.Warn("no engine interpreter: set --engine-python, engine.python or " + config.EnginePythonEnv + "; no bundled runtime was found next to the binary")
		return
	}
	log.Info("engine interpreter", slog.String("python", cfg.Engine.Python), slog.String("source", cfg.Engine.PythonSource))
}

func detectMemory(cfg config.Config, log *slog.Logger) (sysinfo.Host, int64, error) {
	host, err := sysinfo.Detect()
	if err != nil {
		if cfg.Memory.Limit == 0 {
			return host, 0, fmt.Errorf("%w: cannot read physical memory (%w); set --memory-limit", errConfig, err)
		}
		log.Warn("host information unavailable", slog.String("error", err.Error()))
	}
	limit := cfg.MemoryLimit(host.MemoryTotalBytes)
	if limit <= 0 {
		return host, 0, fmt.Errorf("%w: memory limit resolved to %d bytes", errConfig, limit)
	}
	if host.MemoryTotalBytes > 0 && limit > host.MemoryTotalBytes {
		return host, 0, fmt.Errorf("%w: memory.limit %d bytes is above the physical memory of this Mac (%d bytes)", errConfig, limit, host.MemoryTotalBytes)
	}
	return host, limit, nil
}

func runServer(cfg config.Config, log *slog.Logger) error {
	host, limit, err := detectMemory(cfg, log)
	if err != nil {
		return err
	}
	store, err := openMediaStore(cfg, log)
	if err != nil {
		return err
	}
	var standbyRule engine.StandbyRule
	if cfg.AutoSizing(host.MemoryTotalBytes) {
		standbyRule.Physical = host.MemoryTotalBytes
	}
	sup := engine.NewSupervisor(engine.Options{
		StandbyRule: standbyRule,
		Standby:     cfg.Engine.Standby, StandbyIdle: cfg.Engine.StandbyIdle, StandbyLogLevel: cfg.LogLevel,
		Starter: engine.ExecStarter{Python: cfg.Engine.Python, Env: cfg.Engine.PythonEnv, Log: log}, Log: log, LoadTimeout: cfg.Engine.LoadTimeout, Media: store,
	})
	defer sup.Close()
	transport, err := buildTransport(cfg, log)
	if err != nil {
		return err
	}
	srv, err := server.New(server.Options{Config: cfg, Version: version, MemoryLimit: limit, Host: host, Launcher: sup, Prober: newProber(cfg, log), System: sysinfo.NewSystem(), Transport: transport, Log: log})
	if err != nil {
		return fmt.Errorf("%w: %w", errConfig, err)
	}
	ln, err := listen(cfg, transport, log)
	if err != nil {
		return err
	}
	log.Info("silica listening", slog.String("addr", ln.Addr().String()), slog.String("version", version), slog.String("tls", transport.Mode),
		slog.Int64("memory_limit_bytes", limit), slog.Int("models", len(srv.Manager.List())))
	adminLn, err := listenAdmin(cfg, log)
	if err != nil {
		if cerr := ln.Close(); cerr != nil {
			log.Warn("close listener", slog.String("error", cerr.Error()))
		}
		return err
	}
	return serveUntilSignal(srv, ln, adminLn, log)
}

// openMediaStore creates the media root in the state directory and sweeps what a previous run left there.
func openMediaStore(cfg config.Config, log *slog.Logger) (*media.Store, error) {
	root := cfg.MediaDir()
	if root == "" {
		return nil, fmt.Errorf("%w: no place for the media directory: set server.admin_socket or engine.cache_dir", errConfig)
	}
	store, err := media.NewStore(root, int64(cfg.Modalities.MediaMaxBytes), log)
	if err != nil {
		return nil, fmt.Errorf("media directory: %w", err)
	}
	return store, nil
}

// listenAdmin opens the admin socket; nil when it is disabled.
func listenAdmin(cfg config.Config, log *slog.Logger) (net.Listener, error) {
	if cfg.Server.AdminSocket == "" {
		log.Info("admin socket disabled")
		return nil, nil
	}
	ln, err := security.ListenAdminSocket(cfg.Server.AdminSocket, uint32(os.Geteuid()), security.PeerUID, log)
	if err != nil {
		return nil, err
	}
	log.Info("admin socket listening", slog.String("admin_socket", cfg.Server.AdminSocket))
	return ln, nil
}

// buildTransport chooses how the TCP listener is secured: an operator certificate, the local CA
// (network binds only), or plain HTTP on loopback. It creates nothing except the renewal of the
// server certificate issued by an existing local CA.
func buildTransport(cfg config.Config, log *slog.Logger) (server.Transport, error) {
	switch {
	case cfg.Server.TLS.Enabled():
		p, err := security.NewCertProvider(cfg.Server.TLS.CertFile, cfg.Server.TLS.KeyFile, nil, log)
		if err != nil {
			return server.Transport{}, fmt.Errorf("%w: server.tls: %w", errConfig, err)
		}
		return server.Transport{Mode: server.ModeOperator, Certs: p}, nil
	case cfg.NetworkBind():
		state := cfg.StateDir()
		if !security.HasCA(state) {
			return server.Transport{}, fmt.Errorf("%w: server.host %q is reachable from the network and needs TLS, but there is no local CA in %s. "+
				"Run `%s`, or set server.tls.cert_file and key_file", errConfig, cfg.Server.Host, security.TLSPath(state), tlsInitCommand(state))
		}
		certFile, keyFile := security.LeafPaths(state)
		ensure := func(now time.Time) (bool, error) {
			return security.EnsureLeaf(state, cfg.Server.Host, cfg.Server.AllowedHosts, now)
		}
		p, err := security.NewCertProvider(certFile, keyFile, ensure, log)
		if err != nil {
			return server.Transport{}, fmt.Errorf("%w: local CA in %s: %w", errConfig, security.TLSPath(state), err)
		}
		return server.Transport{Mode: server.ModeLocalCA, Certs: p}, nil
	}
	return server.Transport{Mode: server.ModeNone}, nil
}

func tlsInitCommand(state string) string {
	if def, err := defaultStateDir(); err == nil && def == state {
		return "silica tls init"
	}
	return "silica tls init --state-dir " + state
}

// listen opens the connection-capped listener after the private directories are ready. A loopback
// host is verified after binding; a network host is wrapped in TLS.
func listen(cfg config.Config, tr server.Transport, log *slog.Logger) (net.Listener, error) {
	if err := preparePrivateDirs(cfg, log); err != nil {
		return nil, err
	}
	addr := net.JoinHostPort(cfg.Server.Host, strconv.Itoa(cfg.Server.Port))
	var ln net.Listener
	var err error
	if cfg.NetworkBind() {
		if tr.Certs == nil {
			return nil, fmt.Errorf("%w: %w", errConfig, server.ErrNoTLS)
		}
		if ln, err = net.Listen("tcp", addr); err != nil {
			return nil, fmt.Errorf("listen on %s: %w", addr, err)
		}
	} else if ln, err = security.ListenLoopback(addr); err != nil {
		return nil, err
	}
	ln = security.LimitListener(ln, cfg.Server.MaxConnections)
	if tr.Certs != nil {
		minVer, err := security.MinVersion(cfg.Server.TLS.MinVersion)
		if err != nil {
			return nil, errors.Join(err, ln.Close())
		}
		ln = tls.NewListener(ln, security.TLSConfig(tr.Certs, minVer))
	}
	return ln, nil
}

func serveUntilSignal(srv *server.Server, ln, adminLn net.Listener, log *slog.Logger) error {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	// No ReadTimeout/WriteTimeout: they would cut long streaming responses. Request bodies get their
	// own deadline in the security perimeter.
	httpSrv := &http.Server{Handler: srv.Handler, ReadHeaderTimeout: readHeaderTO, IdleTimeout: idleTO, MaxHeaderBytes: maxHeaderB}
	var adminSrv *http.Server
	srv.Start()
	serveErr := make(chan error, 2)
	go func() { serveErr <- httpSrv.Serve(ln) }()
	if adminLn != nil {
		adminSrv = &http.Server{Handler: srv.AdminHandler, ReadHeaderTimeout: readHeaderTO, IdleTimeout: idleTO, MaxHeaderBytes: maxHeaderB}
		go func() { serveErr <- adminSrv.Serve(adminLn) }()
	}

	var runErr error
	select {
	case <-ctx.Done():
		log.Info("shutdown requested")
	case err := <-serveErr:
		runErr = fmt.Errorf("http server: %w", err)
	}
	srv.BeginShutdown()
	drainCtx, cancelDrain := context.WithTimeout(context.Background(), drainTimeout)
	defer cancelDrain()
	for name, hs := range map[string]*http.Server{"public": httpSrv, "admin": adminSrv} {
		if hs == nil {
			continue
		}
		if err := hs.Shutdown(drainCtx); err != nil {
			log.Warn("in-flight requests did not finish in time", slog.String("listener", name), slog.String("error", err.Error()))
			if cerr := hs.Close(); cerr != nil {
				log.Warn("close http server", slog.String("listener", name), slog.String("error", cerr.Error()))
			}
		}
	}
	stopCtx, cancelStop := context.WithTimeout(context.Background(), engineStopTO)
	defer cancelStop()
	if err := srv.Close(stopCtx); err != nil {
		log.Error("engines did not stop cleanly", slog.String("error", err.Error()))
		return errors.Join(runErr, err)
	}
	log.Info("shutdown complete")
	return runErr
}

func listModels(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("models", flag.ContinueOnError)
	fs.SetOutput(stderr)
	path := fs.String("config", "", "YAML config file")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return exitOK
		}
		return exitUsage
	}
	cfg, err := config.Load(*path)
	if err == nil {
		err = cfg.Normalize()
	}
	if err == nil {
		err = cfg.Validate()
	}
	if err != nil {
		fmt.Fprintln(stderr, err)
		return exitUsage
	}
	selectEnginePython(&cfg, slog.New(slog.NewJSONHandler(stderr, &slog.HandlerOptions{Level: slog.LevelWarn})))
	if err := printModels(cfg, stdout); err != nil {
		fmt.Fprintln(stderr, err)
		return exitFailure
	}
	return exitOK
}

// newProber probes model folders through the engine interpreter; without one the configured kinds apply.
func newProber(cfg config.Config, log *slog.Logger) models.Prober {
	if cfg.Engine.Python == "" {
		return nil
	}
	p := engine.NewProber(cfg.Engine.Python, cfg.Engine.ProbeTimeout, cfg.Engine.ProbeConcurrency, log)
	p.Env = cfg.Engine.PythonEnv
	return p
}

func printModels(cfg config.Config, w io.Writer) error {
	host, err := sysinfo.Detect()
	if err != nil && cfg.Memory.Limit == 0 {
		host = sysinfo.Host{}
	}
	specs, err := models.SpecsFromConfig(cfg, cfg.Engine.Python != "")
	if err != nil {
		return err
	}
	mgr, err := models.NewManager(models.ConfigFrom(cfg, cfg.MemoryLimit(host.MemoryTotalBytes), host.MemoryTotalBytes), specs, models.Deps{Prober: newProber(cfg, nil)})
	if err != nil {
		return err
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "ID\tKIND\tSTATE\tSOURCE\tWEIGHTS\tFOOTPRINT\tALIASES\tPATH")
	for _, m := range mgr.List() {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%.2f GiB\t%.2f GiB\t%v\t%s\n", m.ID, cmp.Or(m.Kind, models.KindUnknown), m.State, m.Source,
			float64(m.WeightsBytes)/bytesPerGiB, float64(m.FootprintBytes)/bytesPerGiB, m.Aliases, m.Path)
	}
	return tw.Flush()
}
