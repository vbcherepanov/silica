package config

import (
	"errors"
	"flag"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

type stringList []string

func (l *stringList) String() string     { return strings.Join(*l, ",") }
func (l *stringList) Set(v string) error { *l = append(*l, v); return nil }

// ServeFlags holds the values of `silica serve` flags.
type ServeFlags struct {
	ConfigFile       string
	Host             string
	Port             int
	APIKeys          stringList
	ServedNames      stringList
	ModelsDirs       stringList
	Utilization      float64
	MemoryLimit      Size
	SwapLimit        Size
	RequireAvailable bool
	AdminSocket      string
	TLSCert, TLSKey  string
	AllowCIDRs       stringList
	MaxModelLen      int
	MaxNumSeqs       int
	KVBudget         Size
	ComputeDtype     string
	VisionDtype      string
	MoeActiveExperts int
	MoeRescale       string
	Draft            string
	DraftSeeded      bool
	MaxQueue         int
	ReqTimeout       time.Duration
	IdleTTL          time.Duration
	CacheDir         string
	CacheDisk        Size
	Python           string
	LogLevel         string
	HubURL           string

	// ModelPath is the optional positional argument.
	ModelPath string
}

// RegisterServeFlags defines the serve flags on fs.
func RegisterServeFlags(fs *flag.FlagSet) *ServeFlags {
	f := &ServeFlags{}
	fs.StringVar(&f.ConfigFile, "config", "", "YAML config file")
	fs.StringVar(&f.Host, "host", DefaultHost, "listen host")
	fs.IntVar(&f.Port, "port", DefaultPort, "listen port")
	fs.Var(&f.APIKeys, "api-key", "bearer API key for /v1/* (repeatable)")
	fs.Var(&f.ServedNames, "served-model-name", "id/alias of the positional model (repeatable)")
	fs.Var(&f.ModelsDirs, "models-dir", "directory whose sub-directories are models (repeatable)")
	fs.Float64Var(&f.Utilization, "gpu-memory-utilization", DefaultUtilization, "fraction of physical RAM all engines may use")
	fs.Var(&f.MemoryLimit, "memory-limit", "absolute memory limit, e.g. 40GiB")
	f.SwapLimit = DefaultSwapLimit
	fs.Var(&f.SwapLimit, "swap-limit", "max growth of system swap usage since start, e.g. 1GiB; 0 disables")
	fs.BoolVar(&f.RequireAvailable, "require-available-memory", true, "refuse to load a model larger than the memory available right now")
	fs.StringVar(&f.AdminSocket, "admin-socket", DefaultAdminSocket, "Unix socket of the admin API; empty disables it")
	fs.StringVar(&f.TLSCert, "tls-cert", "", "PEM certificate file for a network bind; reloaded when it changes (use with --tls-key)")
	fs.StringVar(&f.TLSKey, "tls-key", "", "PEM private key file")
	fs.Var(&f.AllowCIDRs, "allow-cidr", "only accept clients from this CIDR block (repeatable; loopback is always allowed)")
	fs.IntVar(&f.MaxModelLen, "max-model-len", 0, "context limit (default: model default)")
	fs.IntVar(&f.MaxNumSeqs, "max-num-seqs", DefaultMaxNumSeqs, "sequences decoded concurrently per engine")
	fs.Var(&f.KVBudget, "kv-budget", "KV memory per engine, e.g. 8GiB")
	fs.StringVar(&f.ComputeDtype, "compute-dtype", "", "activation dtype of text models: "+strings.Join(wire.Dtypes, ", ")+" (default: engine default, "+wire.DefaultComputeDtype+")")
	fs.StringVar(&f.VisionDtype, "vision-dtype", "", "dtype of vision models: "+strings.Join(wire.Dtypes, ", ")+" (default: engine default, "+wire.DefaultVisionDtype+")")
	fs.IntVar(&f.MoeActiveExperts, "moe-active-experts", 0, "experimental, mixture-of-experts text models: experts per token (0 = the trained number)")
	fs.StringVar(&f.MoeRescale, "moe-rescale", "", "experimental, mixture-of-experts text models: "+strings.Join(wire.MoeRescaleModes, " or ")+" (default: engine default, "+wire.DefaultMoeRescale+")")
	fs.StringVar(&f.Draft, "draft", "", "prompt-lookup drafting of text models: "+strings.Join(wire.DraftModes, " or ")+" (default: engine default, "+wire.DefaultDraft+")")
	fs.BoolVar(&f.DraftSeeded, "draft-seeded", false, "also draft requests with a seed and temperature above 0")
	fs.IntVar(&f.MaxQueue, "max-queue", DefaultMaxQueue, "requests waiting in the gateway before 503")
	fs.DurationVar(&f.ReqTimeout, "request-timeout", DefaultRequestTimeout, "whole-request deadline")
	fs.DurationVar(&f.IdleTTL, "idle-ttl", 0, "unload a model idle this long (0 = never)")
	fs.StringVar(&f.CacheDir, "cache-dir", DefaultCacheDir, "prefix cache root")
	fs.Var(&f.CacheDisk, "cache-disk", "per-model disk cache limit; 0 disables the disk tier")
	fs.StringVar(&f.Python, "engine-python", "", "interpreter with silica_engine installed (env "+EnginePythonEnv+")")
	fs.StringVar(&f.LogLevel, "log-level", DefaultLogLevel, "log level: debug, info, warn, error")
	fs.StringVar(&f.HubURL, "hub-url", "", "model hub base URL (env "+HubURLEnv+"; default "+DefaultHubURL+")")
	registerRemovedFlags(fs)
	return f
}

// ParseServe parses args allowing the positional MODEL_PATH anywhere among the flags.
func ParseServe(fs *flag.FlagSet, f *ServeFlags, args []string) error {
	for {
		if err := fs.Parse(args); err != nil {
			return err
		}
		if fs.NArg() == 0 {
			return nil
		}
		if f.ModelPath != "" {
			return fmt.Errorf("unexpected extra argument %q", fs.Arg(0))
		}
		f.ModelPath = fs.Arg(0)
		args = fs.Args()[1:]
	}
}

// Resolve builds the final configuration: defaults, then the YAML file, then explicit flags.
func (f *ServeFlags) Resolve(fs *flag.FlagSet) (Config, error) {
	cfg, err := Load(f.ConfigFile)
	if err != nil {
		return cfg, err
	}
	set := make(map[string]bool)
	fs.Visit(func(fl *flag.Flag) { set[fl.Name] = true })
	if err := rejectRemovedFlags(set); err != nil {
		return cfg, err
	}
	f.apply(&cfg, set)
	if err := f.addPositional(&cfg); err != nil {
		return cfg, err
	}
	if err := cfg.Normalize(); err != nil {
		return cfg, err
	}
	if err := cfg.Validate(); err != nil {
		return cfg, err
	}
	return cfg, nil
}

func (f *ServeFlags) apply(cfg *Config, set map[string]bool) {
	if set["host"] {
		cfg.Server.Host = f.Host
	}
	if set["port"] {
		cfg.Server.Port = f.Port
	}
	if set["api-key"] {
		cfg.Server.APIKeys = f.APIKeys
	}
	if set["models-dir"] {
		cfg.ModelsDir = f.ModelsDirs
	}
	if set["gpu-memory-utilization"] {
		cfg.Memory.Utilization, cfg.Memory.Limit = f.Utilization, 0
	}
	if set["memory-limit"] {
		cfg.Memory.Limit = f.MemoryLimit
	}
	if set["swap-limit"] {
		cfg.Memory.SwapLimit = f.SwapLimit
	}
	if set["require-available-memory"] {
		cfg.Memory.RequireAvailable = f.RequireAvailable
	}
	if set["tls-cert"] {
		cfg.Server.TLS.CertFile = f.TLSCert
	}
	if set["tls-key"] {
		cfg.Server.TLS.KeyFile = f.TLSKey
	}
	if set["allow-cidr"] {
		cfg.Server.AllowCIDRs = f.AllowCIDRs
	}
	if set["admin-socket"] {
		cfg.Server.AdminSocket = f.AdminSocket
	}
	if set["max-model-len"] {
		cfg.Engine.Defaults.MaxModelLen = f.MaxModelLen
	}
	if set["max-num-seqs"] {
		cfg.Engine.Defaults.MaxNumSeqs = f.MaxNumSeqs
	}
	if set["kv-budget"] {
		cfg.Engine.Defaults.KVBudget = f.KVBudget
	}
	if set["compute-dtype"] {
		cfg.Engine.Defaults.ComputeDtype = f.ComputeDtype
	}
	if set["vision-dtype"] {
		cfg.Modalities.Engine.VisionDtype = f.VisionDtype
	}
	if set["moe-active-experts"] {
		cfg.Engine.Defaults.MoeActiveExperts = f.MoeActiveExperts
	}
	if set["moe-rescale"] {
		cfg.Engine.Defaults.MoeRescale = f.MoeRescale
	}
	if set["draft"] {
		cfg.Engine.Defaults.Draft = f.Draft
	}
	if set["draft-seeded"] {
		seeded := f.DraftSeeded
		cfg.Engine.Defaults.DraftSeeded = &seeded
	}
	if set["max-queue"] {
		cfg.Server.MaxQueue = f.MaxQueue
	}
	if set["request-timeout"] {
		cfg.Server.RequestTimeout = f.ReqTimeout
	}
	if set["idle-ttl"] {
		cfg.Swap.IdleTTL = f.IdleTTL
	}
	if set["cache-dir"] {
		cfg.Engine.CacheDir = f.CacheDir
	}
	if set["cache-disk"] {
		cfg.Engine.CacheDisk = f.CacheDisk
	}
	if set["engine-python"] {
		cfg.Engine.Python = f.Python
	}
	if set["log-level"] {
		cfg.LogLevel = f.LogLevel
	}
	if set["hub-url"] {
		cfg.Hub.URL = f.HubURL
	}
}

func (f *ServeFlags) addPositional(cfg *Config) error {
	if f.ModelPath == "" {
		if len(f.ServedNames) > 0 {
			return errors.New("--served-model-name requires a positional MODEL_PATH")
		}
		return nil
	}
	path, err := ExpandHome(f.ModelPath)
	if err != nil {
		return fieldErr("MODEL_PATH", "%v", err)
	}
	m := Model{Path: path, Source: SourceCLI}
	if len(f.ServedNames) > 0 {
		m.ID, m.Aliases = f.ServedNames[0], append([]string(nil), f.ServedNames[1:]...)
	} else {
		m.ID = filepath.Base(filepath.Clean(path))
	}
	cfg.Models = append([]Model{m}, cfg.Models...)
	if cfg.DefaultModel == "" {
		cfg.DefaultModel = m.ID
	}
	return nil
}
