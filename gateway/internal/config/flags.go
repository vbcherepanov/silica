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
	SwapLimit        AutoSize
	Sizing           string
	RequireAvailable bool
	AdminSocket      string
	TLSCert, TLSKey  string
	AllowCIDRs       stringList
	AllowedHosts     stringList
	MaxModelLen      int
	MaxNumSeqs       int
	KVBudget         Size
	ComputeDtype     string
	VisionDtype      string
	MoeActiveExperts int
	MoeRescale       string
	Draft            string
	Offload          string
	OffloadCache     Size
	DraftSeeded      bool
	ThinkingBudget   wire.ThinkingBudget
	FastPath         bool

	MtpSampling, MtpDraftVocab, MtpDepthCost                                                                                                                                                     string
	FastPathDecode, FastPathHyper, MtpWideVerify, QsaPreallocIndex, MtpHeadPrefill, MtpCostRecovery, MtpWarmup, NgramHostIds, MtpSeeded, VisionPrefillPlain, NgramReadahead, NgramResidentScales bool
	DecodeEvalStride, VisionPrefillTokens, VisionCheckpointTokens                                                                                                                                wire.TokenStep
	VisionPrefillRows                                                                                                                                                                            int
	MaxQueue                                                                                                                                                                                     int
	ReqTimeout                                                                                                                                                                                   time.Duration
	IdleTTL                                                                                                                                                                                      time.Duration
	CacheDir                                                                                                                                                                                     string
	CacheDisk                                                                                                                                                                                    CacheDiskSize
	Python                                                                                                                                                                                       string
	LogLevel                                                                                                                                                                                     string
	HubURL                                                                                                                                                                                       string
	ResponseCache                                                                                                                                                                                bool
	ResponseCacheDir                                                                                                                                                                             string
	ResponseCacheMaxBytes                                                                                                                                                                        AutoSize
	ResponseCacheTTL                                                                                                                                                                             time.Duration
	ResponseCacheMaxEntryBytes                                                                                                                                                                   Size
	ResponseCacheScope                                                                                                                                                                           string
	ResponseCacheAllowSampled                                                                                                                                                                    bool
	ResponseCacheKinds                                                                                                                                                                           string

	// kindsErr is the problem found in --response-cache-kinds, reported by Resolve.
	kindsErr error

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
	f.SwapLimit = SizeAuto
	fs.Var(&f.SwapLimit, "swap-limit", "max growth of system swap usage since start, e.g. 1GiB; 0 disables (auto, the default: physical memory / 64)")
	fs.StringVar(&f.Sizing, "sizing", SizingAuto, "engine memory figures: "+SizingAuto+" derives them from the machine, the model and measurements, "+SizingFixed+" keeps the fixed allowances")
	fs.BoolVar(&f.RequireAvailable, "require-available-memory", true, "refuse to load a model larger than the memory available right now")
	fs.StringVar(&f.AdminSocket, "admin-socket", DefaultAdminSocket, "Unix socket of the admin API; empty disables it")
	fs.StringVar(&f.TLSCert, "tls-cert", "", "PEM certificate file for a network bind; reloaded when it changes (use with --tls-key)")
	fs.StringVar(&f.TLSKey, "tls-key", "", "PEM private key file")
	fs.Var(&f.AllowedHosts, "allowed-hosts", "extra Host header name to accept, such as host.docker.internal (repeatable; added to server.allowed_hosts)")
	fs.Var(&f.AllowCIDRs, "allow-cidr", "only accept clients from this CIDR block (repeatable; loopback is always allowed)")
	fs.IntVar(&f.MaxModelLen, "max-model-len", 0, "context limit (default: model default)")
	fs.IntVar(&f.MaxNumSeqs, "max-num-seqs", DefaultMaxNumSeqs, "sequences decoded concurrently per engine")
	fs.Var(&f.KVBudget, "kv-budget", "KV memory per engine, e.g. 8GiB")
	fs.StringVar(&f.ComputeDtype, "compute-dtype", "", "activation dtype of text models: "+strings.Join(wire.Dtypes, ", ")+" (default: engine default, "+wire.DefaultComputeDtype+")")
	fs.StringVar(&f.VisionDtype, "vision-dtype", "", "dtype of vision models: "+strings.Join(wire.Dtypes, ", ")+" (default: engine default, "+wire.DefaultVisionDtype+")")
	fs.IntVar(&f.MoeActiveExperts, "moe-active-experts", 0, "experimental, mixture-of-experts text models: experts per token (0 = the trained number)")
	fs.StringVar(&f.MoeRescale, "moe-rescale", "", "experimental, mixture-of-experts text models: "+strings.Join(wire.MoeRescaleModes, " or ")+" (default: engine default, "+wire.DefaultMoeRescale+")")
	fs.StringVar(&f.Offload, "offload", "", "experts of mixture-of-experts models on disk behind a cache in memory: "+strings.Join(wire.OffloadModes, ", ")+" (default "+wire.DefaultOffload+": only for a model that does not fit the memory limit)")
	fs.Var(&f.OffloadCache, "offload-cache", "size of that expert cache, e.g. 8GiB (default: all the room the memory limit leaves next to the KV budget)")
	fs.StringVar(&f.Draft, "draft", "", "draft-and-verify decoding: prompt-lookup drafts of text models, the MTP head of vision models; "+strings.Join(wire.DraftModes, " or ")+" (default: engine default, "+wire.DefaultDraft+")")
	fs.BoolVar(&f.DraftSeeded, "draft-seeded", false, "also draft requests with a seed and temperature above 0")
	fs.Var(&f.ThinkingBudget, "thinking-budget", "reasoning budget of chat and vision models, "+wire.ThinkingBudgetAutoWord+", "+wire.ThinkingBudgetOffWord+" or a number of tokens; at the budget the engine closes the thinking block ("+wire.ThinkingBudgetAutoWord+", the default: half of what the request may generate; "+wire.ThinkingBudgetOffWord+": no limit; 0 allows no reasoning)")
	fs.BoolVar(&f.FastPath, "fast-path", wire.DefaultFastPath, "fused fast path of supported models (--fast-path=false turns it off)")
	fs.BoolVar(&f.FastPathHyper, "fast-path-hyper", wire.DefaultFastPathHyper, "vision, Qwen4 (needs --fast-path): run the hyper-connections of the decode step and the MTP verify pass as two Metal kernels, each checked against mlx-vlm's ops at start (--fast-path-hyper=false keeps mlx-vlm's ops there)")
	fs.BoolVar(&f.FastPathDecode, "fast-path-decode", wire.DefaultFastPathDecode, "vision, Qwen4 (needs --fast-path): run the decode step and the MTP verify pass on the merged weights of the fast path (--fast-path-decode=false keeps mlx-vlm's own forward there)")
	fs.Var(&f.DecodeEvalStride, "decode-eval-stride", fmt.Sprintf("vision, Qwen4: layers between hand-offs of queued work to the GPU in a decode or verify pass, %s or at least %d (%s, the default, is 1, as mlx-vlm does it, until a measurement picks a better one)", wire.TokenStepAutoWord, wire.MinDecodeEvalStride, wire.TokenStepAutoWord))
	fs.StringVar(&f.MtpSampling, "mtp-sampling", "", "vision, MTP head, temperature above 0: "+strings.Join(wire.MtpSamplingModes, " or ")+" (default: engine default, "+wire.DefaultMtpSampling+")")
	fs.StringVar(&f.MtpDraftVocab, "mtp-draft-vocab", "", "vision, MTP head, temperature 0: "+strings.Join(wire.MtpDraftVocabModes, " or ")+" (default: engine default, "+wire.DefaultMtpDraftVocab+")")
	fs.StringVar(&f.MtpDepthCost, "mtp-depth-cost", "", "vision, MTP head: how the draft policy prices a pass, "+strings.Join(wire.MtpDepthCostModes, " or ")+" (default: engine default, "+wire.DefaultMtpDepthCost+"; per_width measures each number of guesses and ignores samples taken under foreign load, legacy keeps one average extra cost)")
	fs.BoolVar(&f.MtpWarmup, "mtp-warmup", wire.DefaultMtpWarmup, "vision, MTP head: run a verify pass of every width and the head once on a dummy prompt when the engine is ready, so the first pass of a width does not compile its kernel (--mtp-warmup=false skips it)")
	fs.BoolVar(&f.NgramHostIds, "ngram-host-ids", wire.DefaultNgramHostIds, "vision, Qwen4 with an MTP head: compute the n-gram rows of a decode step on the host from the token history instead of reading them back from the GPU (--ngram-host-ids=false keeps mlx-vlm's ids; the host ids are compared with the model's on the first calls and dropped at the first difference)")
	fs.BoolVar(&f.MtpWideVerify, "mtp-wide-verify", wire.DefaultMtpWideVerify, "vision, Qwen4 with an MTP head: check a guessed block at long context in one pass")
	fs.BoolVar(&f.QsaPreallocIndex, "qsa-prealloc-index", wire.DefaultQsaPreallocIndex, "vision, Qwen4: keep the indexer keys in a buffer written in place")
	fs.BoolVar(&f.MtpHeadPrefill, "mtp-head-prefill", wire.DefaultMtpHeadPrefill, "vision, MTP head: let the head read the end of the prompt before its first guess")
	fs.BoolVar(&f.MtpCostRecovery, "mtp-cost-recovery", wire.DefaultMtpCostRecovery, "vision, MTP head: let the draft policy forget a cost estimate for deeper guesses it no longer measures, so one slow pass cannot hold the draft depth at one guess until the engine restarts (--mtp-cost-recovery=false keeps the estimate as measured, as in 0.2.1)")
	fs.BoolVar(&f.MtpSeeded, "mtp-seeded", wire.DefaultMtpSeeded, "vision, MTP head: keep MTP drafting for requests with a seed (--mtp-seeded=false restores plain decoding for them)")
	fs.BoolVar(&f.VisionPrefillPlain, "vision-prefill-plain", wire.DefaultVisionPrefillPlain, "vision, Qwen4: multiply the small gate projections of a long prompt chunk as a whole")
	fs.BoolVar(&f.NgramReadahead, "ngram-readahead", wire.DefaultNgramReadahead, "vision, Qwen4: read the n-gram rows of the next prompt chunk while the GPU runs the current one")
	fs.BoolVar(&f.NgramResidentScales, "ngram-resident-scales", wire.DefaultNgramResidentScales, "vision, Qwen4: keep the n-gram table's scales and biases in memory")
	fs.Var(&f.VisionPrefillTokens, "vision-prefill-tokens", fmt.Sprintf("vision: tokens of a prompt read per prefill step, %s or %d-%d (%s, the default: %d, lowered to what the working memory holds; a number is used as given)", wire.TokenStepAutoWord, wire.MinVisionPrefillTokens, wire.MaxVisionPrefillTokens, wire.TokenStepAutoWord, wire.DefaultVisionPrefillTokens))
	fs.Var(&f.VisionCheckpointTokens, "vision-checkpoint-tokens", fmt.Sprintf("vision: spacing of prefix-cache checkpoints inside a prompt; %s, 0 (only the end) or %d-%d (%s, the default: %d)", wire.TokenStepAutoWord, wire.MinVisionCheckpointTokens, wire.MaxVisionCheckpointTokens, wire.TokenStepAutoWord, wire.DefaultVisionCheckpointTokens))
	fs.IntVar(&f.VisionPrefillRows, "vision-prefill-rows", 0, fmt.Sprintf("vision: prompts prefilled together, at least %d (default: engine default, %d)", wire.MinVisionPrefillRows, wire.DefaultVisionPrefillRows))
	fs.IntVar(&f.MaxQueue, "max-queue", DefaultMaxQueue, "requests waiting in the gateway before 503")
	fs.DurationVar(&f.ReqTimeout, "request-timeout", DefaultRequestTimeout, "whole-request deadline")
	fs.DurationVar(&f.IdleTTL, "idle-ttl", 0, "unload a model idle this long (0 = never)")
	fs.StringVar(&f.CacheDir, "cache-dir", DefaultCacheDir, "prefix cache root")
	fs.Var(&f.CacheDisk, "cache-disk", "per-model disk cache limit; 0 disables the disk tier (auto, the default: sized from the free space of the cache volume)")
	fs.StringVar(&f.Python, "engine-python", "", "interpreter with silica_engine installed (env "+EnginePythonEnv+")")
	fs.StringVar(&f.LogLevel, "log-level", DefaultLogLevel, "log level: debug, info, warn, error")
	fs.StringVar(&f.HubURL, "hub-url", "", "model hub base URL (env "+HubURLEnv+"; default "+DefaultHubURL+")")
	f.registerResponseCacheFlags(fs)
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
	if f.kindsErr != nil {
		return cfg, f.kindsErr
	}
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
	if set["sizing"] {
		cfg.Memory.Sizing = f.Sizing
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
	if set["allowed-hosts"] {
		cfg.Server.AllowedHosts = append(cfg.Server.AllowedHosts, f.AllowedHosts...)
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
	if set["offload"] {
		cfg.Engine.Defaults.Offload = f.Offload
	}
	if set["offload-cache"] {
		cfg.Engine.Defaults.OffloadCache = f.OffloadCache
	}
	if set["draft-seeded"] {
		seeded := f.DraftSeeded
		cfg.Engine.Defaults.DraftSeeded = &seeded
	}
	if set["thinking-budget"] {
		budget := f.ThinkingBudget
		cfg.Engine.Defaults.ThinkingBudget = &budget
	}
	f.applyEngineTuning(set, cfg)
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
		cfg.Engine.Python, cfg.Engine.PythonSource = f.Python, PythonFromFlag
	}
	if set["log-level"] {
		cfg.LogLevel = f.LogLevel
	}
	if set["hub-url"] {
		cfg.Hub.URL = f.HubURL
	}
	f.applyResponseCache(set, cfg)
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

// applyEngineTuning copies the fast-path, MTP and vision flags that were given on the command line.
func (f *ServeFlags) applyEngineTuning(set map[string]bool, cfg *Config) {
	if set["fast-path"] {
		on := f.FastPath
		cfg.Engine.Defaults.FastPath = &on
	}
	t := &cfg.Modalities.Engine.VisionTuning
	if set["mtp-sampling"] {
		t.MtpSampling = f.MtpSampling
	}
	if set["mtp-draft-vocab"] {
		t.MtpDraftVocab = f.MtpDraftVocab
	}
	if set["mtp-depth-cost"] {
		t.MtpDepthCost = f.MtpDepthCost
	}
	for _, b := range []struct {
		name string
		val  bool
		dst  **bool
	}{
		{"fast-path-decode", f.FastPathDecode, &t.FastPathDecode},
		{"fast-path-hyper", f.FastPathHyper, &t.FastPathHyper},
		{"mtp-wide-verify", f.MtpWideVerify, &t.MtpWideVerify},
		{"qsa-prealloc-index", f.QsaPreallocIndex, &t.QsaPreallocIndex},
		{"mtp-head-prefill", f.MtpHeadPrefill, &t.MtpHeadPrefill},
		{"mtp-cost-recovery", f.MtpCostRecovery, &t.MtpCostRecovery},
		{"mtp-warmup", f.MtpWarmup, &t.MtpWarmup},
		{"ngram-host-ids", f.NgramHostIds, &t.NgramHostIds},
		{"mtp-seeded", f.MtpSeeded, &t.MtpSeeded},
		{"vision-prefill-plain", f.VisionPrefillPlain, &t.VisionPrefillPlain},
		{"ngram-readahead", f.NgramReadahead, &t.NgramReadahead},
		{"ngram-resident-scales", f.NgramResidentScales, &t.NgramResidentScales},
	} {
		if set[b.name] {
			on := b.val
			*b.dst = &on
		}
	}
	if set["vision-prefill-tokens"] {
		t.VisionPrefillTokens = f.VisionPrefillTokens
	}
	if set["vision-checkpoint-tokens"] {
		n := f.VisionCheckpointTokens
		t.VisionCheckpointTokens = &n
	}
	if set["vision-prefill-rows"] {
		t.VisionPrefillRows = f.VisionPrefillRows
	}
	if set["decode-eval-stride"] {
		t.DecodeEvalStride = f.DecodeEvalStride
	}
}
