// Package config loads, merges and validates the gateway configuration.
package config

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"gopkg.in/yaml.v3"

	"github.com/vbcherepanov/silica/gateway/internal/routing/spec"
	"github.com/vbcherepanov/silica/gateway/internal/security"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Defaults from the gateway spec.
const (
	DefaultHost           = "127.0.0.1"
	localhostName         = "localhost"
	DefaultPort           = 8000
	DefaultMaxQueue       = 512
	DefaultRequestTimeout = 10 * time.Minute
	// DefaultWriteTimeout bounds one response write; a client that stops reading is dropped after it.
	DefaultWriteTimeout = 30 * time.Second
	// DefaultBodyTimeout and DefaultUploadTimeout bound how long a request body may take to arrive.
	DefaultBodyTimeout      = time.Minute
	DefaultUploadTimeout    = 10 * time.Minute
	DefaultUtilization      = 0.70
	DefaultLoadTimeout      = 5 * time.Minute
	DefaultProbeTimeout     = 20 * time.Second
	DefaultProbeConcurrency = 4
	// DefaultStandby is the number of pre-started engines kept per interpreter.
	DefaultStandby = 1
	// DefaultStandbyTiers is the default cap of standby size classes per interpreter.
	DefaultStandbyTiers = 3
	// DefaultStandbyIdle is how long an unused standby size class stays warm.
	DefaultStandbyIdle = 10 * time.Minute
	DefaultMaxNumSeqs  = 32
	// CacheDiskAuto is engine.cache_disk while it is not set: the gateway sizes the disk tier of every model
	// from the free space of the cache volume when the engine starts. Any value of 0 or more is the user's own;
	// the literal `auto` in YAML or on the command line selects it again.
	CacheDiskAuto      CacheDiskSize = -1
	DefaultMinResident               = 30 * time.Second
	// DefaultSwapLimit is memory.swap_limit under `memory.sizing: fixed` while it is not set.
	DefaultSwapLimit Size = 1 * gib
	// SwapLimitDivisor derives memory.swap_limit from the machine under `memory.sizing: auto`: physical memory / 64.
	SwapLimitDivisor = 64
	// SizingAuto derives every engine memory figure from the machine, the model and what was measured;
	// SizingFixed keeps the fixed allowances of earlier versions.
	SizingAuto  = "auto"
	SizingFixed = "fixed"
	// DefaultMaxConnections caps simultaneously open client connections.
	DefaultMaxConnections = 1024
	// RoutingStateName is the file name of the routing rules created through the admin API.
	RoutingStateName = "routing.json"
	// MinLongKeyLength is the shortest config token accepted on a network bind.
	MinLongKeyLength = 32
	// MaxLabelLen is the longest API key label.
	MaxLabelLen = 64
	// DefaultAdminSocket is where the admin API listens unless configured otherwise.
	DefaultAdminSocket = "~/Library/Application Support/silica/admin.sock"
	DefaultLogLevel    = "info"
	DefaultCacheDir    = "~/.cache/silica"
	EnginePythonEnv    = "SILICA_ENGINE_PYTHON"
	maxPort            = 65535
)

// Model sources.
const (
	SourceConfig     = "config"
	SourceDiscovered = "discovered"
	SourceCLI        = "cli"
)

// FieldError names the offending configuration field.
type FieldError struct {
	Field string
	Msg   string
}

func (e *FieldError) Error() string { return fmt.Sprintf("config: %s: %s", e.Field, e.Msg) }

func fieldErr(field, format string, args ...any) error {
	return &FieldError{Field: field, Msg: fmt.Sprintf(format, args...)}
}

// JSONObject is a YAML mapping forwarded verbatim to the engine as a JSON object.
type JSONObject json.RawMessage

func (o *JSONObject) UnmarshalYAML(n *yaml.Node) error {
	if n.Kind != yaml.MappingNode {
		return fmt.Errorf("line %d: must be a mapping", n.Line)
	}
	var v any
	if err := n.Decode(&v); err != nil {
		return err
	}
	b, err := json.Marshal(v)
	if err != nil {
		return fmt.Errorf("line %d: %w", n.Line, err)
	}
	*o = b
	return nil
}

// Raw returns the JSON bytes, or nil when unset.
func (o JSONObject) Raw() json.RawMessage {
	if len(o) == 0 {
		return nil
	}
	return json.RawMessage(o)
}

// Auth tunes the brute-force protection of key checks.
type Auth struct {
	MaxFailures int           `yaml:"max_failures"`
	Window      time.Duration `yaml:"window"`
	Lockout     time.Duration `yaml:"lockout"`
	MaxLockout  time.Duration `yaml:"max_lockout"`
}

// TLS is the operator-supplied certificate (way a); the built-in local CA needs no settings.
type TLS struct {
	CertFile string `yaml:"cert_file"`
	KeyFile  string `yaml:"key_file"`
	// MinVersion is "1.3" (default) or "1.2".
	MinVersion string `yaml:"min_version"`
}

// Enabled reports whether an operator certificate is configured.
func (t TLS) Enabled() bool { return t.CertFile != "" }

type Server struct {
	Host string `yaml:"host"`
	Port int    `yaml:"port"`
	// APIKeys is every key accepted on /v1/*; keys from the file are read through APIKeyEntries.
	APIKeys []string `yaml:"-"`
	// APIKeyEntries is the YAML form of api_keys: a plain string or {key, label} per entry.
	APIKeyEntries []APIKeyEntry `yaml:"api_keys"`
	// APIKeyLabels maps a key to its label, for the routing rules' client condition.
	APIKeyLabels map[string]string `yaml:"-"`
	// AdminSocket is the Unix socket of the admin API; empty disables it.
	AdminSocket    string        `yaml:"admin_socket"`
	MaxQueue       int           `yaml:"max_queue"`
	RequestTimeout time.Duration `yaml:"request_timeout"`
	Auth           Auth          `yaml:"auth"`
	MaxConnections int           `yaml:"max_connections"`
	// WriteTimeout is the deadline of every single response write (and flush); 0 disables it.
	WriteTimeout time.Duration `yaml:"write_timeout"`
	// BodyTimeout is how long a client may take to deliver a request body; UploadTimeout replaces it for
	// bodies that declare more than 1 MiB (audio files, images). The deadline ends with the body, so
	// streaming answers are never cut by it.
	BodyTimeout   time.Duration `yaml:"body_timeout"`
	UploadTimeout time.Duration `yaml:"upload_timeout"`
	TLS           TLS           `yaml:"tls"`
	// AllowCIDRs limits every route to these clients (loopback always allowed); empty = everybody.
	AllowCIDRs []string `yaml:"allow_cidrs"`
	// AllowedHosts are extra Host header names accepted; a request under one of them always needs a token.
	AllowedHosts []string `yaml:"allowed_hosts"`
	// BodyLimits are the request body limits per route family.
	BodyLimits BodyLimits `yaml:"body_limits"`
}

type Memory struct {
	Utilization float64 `yaml:"utilization"`
	Limit       Size    `yaml:"limit"`
	// SwapLimit caps the growth of system swap usage since the gateway started; 0 disables it and SizeAuto
	// (`auto`, the default) derives it: see SwapLimitBytes.
	SwapLimit AutoSize `yaml:"swap_limit"`
	// Sizing is SizingAuto or SizingFixed.
	Sizing string `yaml:"sizing"`
	// RequireAvailable makes a model load fail unless the Mac has that much memory available right now.
	RequireAvailable bool `yaml:"require_available"`
}

type EngineDefaults struct {
	MaxNumSeqs       int  `yaml:"max_num_seqs"`
	KVBudget         Size `yaml:"kv_budget"`
	MaxLanes         int  `yaml:"max_lanes"`
	MaxModelLen      int  `yaml:"max_model_len"`
	PrefillBatchSize int  `yaml:"prefill_batch_size"`
	MaxDecodeStallMS int  `yaml:"max_decode_stall_ms"`
	CacheRAM         Size `yaml:"cache_ram"`
	// ComputeDtype (native, float16 or auto), MoeActiveExperts (0 = the trained number) and MoeRescale (none or
	// token-alpha) are the text-model options of the same engine flags; empty and 0 are not passed.
	ComputeDtype     string `yaml:"compute_dtype"`
	MoeActiveExperts int    `yaml:"moe_active_experts"`
	MoeRescale       string `yaml:"moe_rescale"`
	// Offload (auto, on or off) keeps the experts of a mixture-of-experts model on disk behind a cache in memory;
	// empty is auto: only for a model that does not fit the memory limit. OffloadCache is the size of that cache,
	// 0 for all the room the memory limit leaves next to the KV budget.
	Offload      string `yaml:"offload"`
	OffloadCache Size   `yaml:"offload_cache"`
	// Draft (off or lookup) and DraftSeeded are prompt-lookup drafting; empty and nil are not passed.
	Draft       string `yaml:"draft"`
	DraftSeeded *bool  `yaml:"draft_seeded"`
	// ThinkingBudget is the default reasoning budget: auto, off or a number of tokens (0 is a value). nil is not
	// passed, and the engine then uses auto.
	ThinkingBudget *wire.ThinkingBudget `yaml:"thinking_budget"`
	// FastPath is the default of --fast-path / --no-fast-path; nil is not passed.
	FastPath *bool `yaml:"fast_path"`
}

type Engine struct {
	Python string `yaml:"python"`
	// PythonSource names where Python came from (PythonFrom*); empty when there is none.
	PythonSource string `yaml:"-"`
	// PythonEnv is extra environment for processes that run Python; set only for the bundled runtime.
	PythonEnv []string `yaml:"-"`
	// PythonByKind names the interpreter of the models of one kind (for stacks that cannot share an environment,
	// e.g. image); a model's own `python` wins, engine.python is the default. Used for the probe and the engine.
	PythonByKind map[string]string `yaml:"python_by_kind"`
	CacheDir     string            `yaml:"cache_dir"`
	CacheDisk    CacheDiskSize     `yaml:"cache_disk"`
	LoadTimeout  time.Duration     `yaml:"load_timeout"`
	// Standby is how many engines per interpreter are kept started with their imports done, waiting for a model;
	// a load takes one and a replacement starts in the background. 0 starts every engine cold.
	Standby int `yaml:"standby"`
	// StandbyTiers caps how many standby size classes (kernel limits) are kept per interpreter; StandbyIdle is how
	// long a class nobody loaded a model from keeps its engines.
	StandbyTiers int           `yaml:"standby_tiers"`
	StandbyIdle  time.Duration `yaml:"standby_idle"`
	// ProbeTimeout bounds one model probe (`--probe`), which reads no weights; ProbeConcurrency is how
	// many run at once.
	ProbeTimeout     time.Duration  `yaml:"probe_timeout"`
	ProbeConcurrency int            `yaml:"probe_concurrency"`
	Defaults         EngineDefaults `yaml:"defaults"`
}

type Model struct {
	ID                 string        `yaml:"id"`
	Path               string        `yaml:"path"`
	Aliases            []string      `yaml:"aliases"`
	Pinned             bool          `yaml:"pinned"`
	IdleTTL            time.Duration `yaml:"idle_ttl"`
	MaxNumSeqs         int           `yaml:"max_num_seqs"`
	MaxModelLen        int           `yaml:"max_model_len"`
	KVBudget           Size          `yaml:"kv_budget"`
	ChatTemplateKwargs JSONObject    `yaml:"chat_template_kwargs"`
	// Kind is auto (default), chat, vision, embedding, rerank, asr, tts, image or separation; it is passed to the engine as --kind.
	Kind string `yaml:"kind"`
	// ComputeDtype, VisionDtype, MoeActiveExperts and MoeRescale override engine.defaults (and
	// modalities.engine.vision_dtype) for this model; empty and 0 take the default.
	ComputeDtype     string `yaml:"compute_dtype"`
	VisionDtype      string `yaml:"vision_dtype"`
	MoeActiveExperts int    `yaml:"moe_active_experts"`
	MoeRescale       string `yaml:"moe_rescale"`
	// Offload and OffloadCache override the engine.defaults of the same names for this model.
	Offload      string `yaml:"offload"`
	OffloadCache Size   `yaml:"offload_cache"`
	// Draft and DraftSeeded override the engine.defaults of the same names for this model.
	Draft       string `yaml:"draft"`
	DraftSeeded *bool  `yaml:"draft_seeded"`
	// ThinkingBudget overrides engine.defaults.thinking_budget for this model.
	ThinkingBudget *wire.ThinkingBudget `yaml:"thinking_budget"`
	// FastPath overrides engine.defaults.fast_path for this model.
	FastPath *bool `yaml:"fast_path"`
	// VisionTuning overrides modalities.engine for this model, field by field.
	VisionTuning `yaml:",inline"`
	// Python overrides the engine interpreter for this model (probe and engine process).
	Python string `yaml:"python"`
	Source string `yaml:"-"`
}

type Swap struct {
	MinResident       time.Duration `yaml:"min_resident"`
	IdleTTL           time.Duration `yaml:"idle_ttl"`
	FallbackToDefault bool          `yaml:"fallback_to_default"`
}

// Config is the validated gateway configuration.
type Config struct {
	Server       Server   `yaml:"server"`
	Memory       Memory   `yaml:"memory"`
	Engine       Engine   `yaml:"engine"`
	ModelsDir    []string `yaml:"models_dir"`
	Models       []Model  `yaml:"models"`
	DefaultModel string   `yaml:"default_model"`
	// DefaultModels names the default model of the kinds other than chat (embedding, rerank, asr, tts, image, separation).
	DefaultModels map[string]string `yaml:"default_models"`
	Swap          Swap              `yaml:"swap"`
	LogLevel      string            `yaml:"log_level"`
	Routing       spec.Settings     `yaml:"routing"`
	Modalities    Modalities        `yaml:"modalities"`
	Hub           Hub               `yaml:"hub"`
	ResponseCache ResponseCache     `yaml:"response_cache"`
}

// Default returns the configuration used when nothing is specified.
func Default() Config {
	return Config{
		Server: Server{
			Host: DefaultHost, Port: DefaultPort, MaxQueue: DefaultMaxQueue, RequestTimeout: DefaultRequestTimeout, WriteTimeout: DefaultWriteTimeout,
			BodyTimeout: DefaultBodyTimeout, UploadTimeout: DefaultUploadTimeout,
			MaxConnections: DefaultMaxConnections, AdminSocket: DefaultAdminSocket, BodyLimits: defaultBodyLimits(),
			Auth: Auth{MaxFailures: security.DefaultMaxFailures, Window: security.DefaultFailureWindow,
				Lockout: security.DefaultLockout, MaxLockout: security.DefaultMaxLockout},
		},
		Memory: Memory{Utilization: DefaultUtilization, SwapLimit: SizeAuto, Sizing: SizingAuto, RequireAvailable: true},
		Engine: Engine{
			CacheDir: DefaultCacheDir, CacheDisk: CacheDiskAuto, LoadTimeout: DefaultLoadTimeout, Standby: DefaultStandby, StandbyTiers: DefaultStandbyTiers, StandbyIdle: DefaultStandbyIdle, ProbeTimeout: DefaultProbeTimeout, ProbeConcurrency: DefaultProbeConcurrency,
			Defaults: EngineDefaults{MaxNumSeqs: DefaultMaxNumSeqs},
		},
		Swap:       Swap{MinResident: DefaultMinResident},
		Routing:    spec.DefaultSettings(),
		Modalities: defaultModalities(),
		Hub:        defaultHub(),
		LogLevel:   DefaultLogLevel,

		ResponseCache: defaultResponseCache(),
	}
}

// Load reads a YAML file over the defaults. An empty path yields the defaults.
func Load(path string) (Config, error) {
	cfg := Default()
	if path == "" {
		return cfg, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return cfg, fmt.Errorf("config: read %s: %w", path, err)
	}
	if err := rejectRemovedKeys(data); err != nil {
		return cfg, err
	}
	dec := yaml.NewDecoder(bytes.NewReader(data))
	dec.KnownFields(true)
	if err := dec.Decode(&cfg); err != nil && !errors.Is(err, io.EOF) {
		return cfg, fmt.Errorf("config: parse %s: %w", path, err)
	}
	for i := range cfg.Models {
		cfg.Models[i].Source = SourceConfig
	}
	cfg.Server.absorbKeyEntries()
	return cfg, nil
}

// MemoryLimit returns the global engine memory limit in bytes for the given physical RAM.
func (c *Config) MemoryLimit(physical int64) int64 {
	if c.Memory.Limit > 0 {
		return int64(c.Memory.Limit)
	}
	return int64(float64(physical) * c.Memory.Utilization)
}

// AutoSizing reports whether memory figures are derived for a machine with this much physical memory: the
// setting asks for it and the size of the machine is known.
func (c *Config) AutoSizing(physical int64) bool {
	return c.Memory.Sizing == SizingAuto && physical > 0
}

// SwapLimitBytes is the swap limit in force: the configured one, else physical memory / 64 under automatic
// sizing and DefaultSwapLimit under fixed sizing.
func (c *Config) SwapLimitBytes(physical int64) int64 {
	if c.AutoSizing(physical) {
		return c.Memory.SwapLimit.Or(physical / SwapLimitDivisor)
	}
	return c.Memory.SwapLimit.Or(int64(DefaultSwapLimit))
}

// HubMinFreeBytes is the free space downloads leave on a volume of volumeTotal bytes (0: unknown): the
// configured one, else 1% of the volume under automatic sizing and DefaultHubMinFree otherwise.
func (c *Config) HubMinFreeBytes(volumeTotal int64) int64 {
	if c.Memory.Sizing == SizingAuto && volumeTotal > 0 {
		return c.Hub.MinFree.Or(volumeTotal * HubMinFreePercent / 100)
	}
	return c.Hub.MinFree.Or(DefaultHubMinFree)
}

// Normalize expands "~" in paths and fills the engine interpreter from the environment.
func (c *Config) Normalize() error {
	var err error
	if c.Engine.CacheDir, err = ExpandHome(c.Engine.CacheDir); err != nil {
		return fieldErr("engine.cache_dir", "%v", err)
	}
	for i, d := range c.ModelsDir {
		if c.ModelsDir[i], err = ExpandHome(d); err != nil {
			return fieldErr(fmt.Sprintf("models_dir[%d]", i), "%v", err)
		}
	}
	for i := range c.Models {
		if c.Models[i].Path, err = ExpandHome(c.Models[i].Path); err != nil {
			return fieldErr(fmt.Sprintf("models[%d].path", i), "%v", err)
		}
		if c.Models[i].Python, err = ExpandHome(c.Models[i].Python); err != nil {
			return fieldErr(fmt.Sprintf("models[%d].python", i), "%v", err)
		}
	}
	for kind, py := range c.Engine.PythonByKind {
		if c.Engine.PythonByKind[kind], err = ExpandHome(py); err != nil {
			return fieldErr("engine.python_by_kind."+kind, "%v", err)
		}
	}
	if c.Server.AllowedHosts, err = normalizeAllowedHosts(c.Server.AllowedHosts); err != nil {
		return err
	}
	if c.Server.AdminSocket, err = ExpandHome(c.Server.AdminSocket); err != nil {
		return fieldErr("server.admin_socket", "%v", err)
	}
	if c.Server.TLS.CertFile, err = ExpandHome(c.Server.TLS.CertFile); err != nil {
		return fieldErr("server.tls.cert_file", "%v", err)
	}
	if c.Server.TLS.KeyFile, err = ExpandHome(c.Server.TLS.KeyFile); err != nil {
		return fieldErr("server.tls.key_file", "%v", err)
	}
	if c.ResponseCache.Dir, err = ExpandHome(c.ResponseCache.Dir); err != nil {
		return fieldErr("response_cache.dir", "%v", err)
	}
	if c.Routing.StateFile, err = ExpandHome(c.Routing.StateFile); err != nil {
		return fieldErr("routing.state_file", "%v", err)
	}
	if c.Routing.StateFile == "" {
		c.Routing.StateFile = c.defaultRoutingStateFile()
	}
	switch {
	case c.Engine.Python == "":
		c.Engine.Python, c.Engine.PythonSource = os.Getenv(EnginePythonEnv), ""
		if c.Engine.Python != "" {
			c.Engine.PythonSource = PythonFromEnv
		}
	case c.Engine.PythonSource == "":
		c.Engine.PythonSource = PythonFromConfig
	}
	c.resolveHubURL()
	return nil
}

// StateDir is the directory of the admin socket, or the cache directory when the socket is disabled. A path that
// still starts with "~" (a configuration that was not Normalize()d) is not a place to write: it would be a
// directory literally named "~" under the working directory, so there is no state directory then.
func (c *Config) StateDir() string {
	dir := c.Engine.CacheDir
	if c.Server.AdminSocket != "" {
		dir = filepath.Dir(c.Server.AdminSocket)
	}
	if strings.HasPrefix(dir, "~") {
		return ""
	}
	return dir
}

// defaultRoutingStateFile puts routing.json in the state directory.
func (c *Config) defaultRoutingStateFile() string {
	if dir := c.StateDir(); dir != "" {
		return filepath.Join(dir, RoutingStateName)
	}
	return ""
}

// NetworkBind reports whether the listen host can be reached by other machines.
func (c *Config) NetworkBind() bool { return !IsLoopbackHost(c.Server.Host) }

// absorbKeyEntries moves the keys read from YAML into APIKeys and APIKeyLabels.
func (s *Server) absorbKeyEntries() {
	for _, e := range s.APIKeyEntries {
		s.APIKeys = append(s.APIKeys, e.Key)
		if e.Label != "" {
			if s.APIKeyLabels == nil {
				s.APIKeyLabels = make(map[string]string)
			}
			s.APIKeyLabels[e.Key] = e.Label
		}
	}
	s.APIKeyEntries = nil
}

// ExpandHome replaces a leading "~" with the user's home directory.
func ExpandHome(p string) (string, error) {
	if p != "~" && !strings.HasPrefix(p, "~/") {
		return p, nil
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("resolve home directory: %w", err)
	}
	return filepath.Join(home, strings.TrimPrefix(p, "~")), nil
}

// Validate checks the static invariants; model directories are checked for existence.
func (c *Config) Validate() error {
	checks := []func() error{c.validateServer, c.validateMemory, c.validateEngine, c.validateSwap, c.validateModels, c.validateModalities, c.validateHub, c.validateResponseCache}
	for _, check := range checks {
		if err := check(); err != nil {
			return err
		}
	}
	return nil
}

func (c *Config) validateServer() error {
	s := c.Server
	switch {
	case s.Host == "":
		return fieldErr("server.host", "must not be empty")
	case s.Port < 0 || s.Port > maxPort:
		return fieldErr("server.port", "%d is not a valid port", s.Port)
	case s.MaxQueue < 1:
		return fieldErr("server.max_queue", "must be at least 1")
	case s.RequestTimeout <= 0:
		return fieldErr("server.request_timeout", "must be positive")
	case s.BodyTimeout <= 0:
		return fieldErr("server.body_timeout", "must be positive")
	case s.UploadTimeout < s.BodyTimeout:
		return fieldErr("server.upload_timeout", "must not be shorter than server.body_timeout")
	case s.WriteTimeout < 0:
		return fieldErr("server.write_timeout", "must not be negative (0 disables the deadline)")
	}
	for i, k := range s.APIKeys {
		if k == "" {
			return fieldErr(fmt.Sprintf("server.api_keys[%d]", i), "must not be empty")
		}
	}
	for _, label := range s.APIKeyLabels {
		if err := validateLabel(label); err != nil {
			return fieldErr("server.api_keys[].label", "%v", err)
		}
	}
	if c.Routing.MinDwell < 0 {
		return fieldErr("routing.min_dwell", "must not be negative")
	}
	if err := c.validateHost(); err != nil {
		return err
	}
	return c.validateNetwork()
}

// validateHost applies the rules of a listen host that other machines can reach. Whether a
// certificate source and a usable token exist is checked at start, where the files are read.
func (c *Config) validateHost() error {
	if !c.NetworkBind() {
		return nil
	}
	for i, k := range c.Server.APIKeys {
		if len(k) < MinLongKeyLength {
			return fieldErr(fmt.Sprintf("server.api_keys[%d]", i), "must be at least %d characters when server.host %q is reachable from the network; "+
				"generate one with `silica keygen`, or create a managed token with `silica token create`", MinLongKeyLength, c.Server.Host)
		}
	}
	return nil
}

func (c *Config) validateNetwork() error {
	s := c.Server
	switch {
	case (s.TLS.CertFile == "") != (s.TLS.KeyFile == ""):
		return fieldErr("server.tls", "cert_file and key_file must be set together")
	case s.MaxConnections < 1:
		return fieldErr("server.max_connections", "must be at least 1")
	case s.Auth.MaxFailures < 1:
		return fieldErr("server.auth.max_failures", "must be at least 1")
	case s.Auth.Window <= 0 || s.Auth.Lockout <= 0 || s.Auth.MaxLockout < s.Auth.Lockout:
		return fieldErr("server.auth", "window and lockout must be positive and max_lockout at least lockout")
	}
	if _, err := security.MinVersion(s.TLS.MinVersion); err != nil {
		return fieldErr("server.tls.min_version", "%v", err)
	}
	if _, err := security.ParsePrefixes(s.AllowCIDRs); err != nil {
		return fieldErr("server.allow_cidrs", "%v", err)
	}
	if _, err := normalizeAllowedHosts(s.AllowedHosts); err != nil {
		return err
	}
	return nil
}

// normalizeAllowedHosts returns the hosts in the form the perimeter matches, without duplicates.
func normalizeAllowedHosts(hosts []string) ([]string, error) {
	if len(hosts) == 0 {
		return hosts, nil
	}
	out := make([]string, 0, len(hosts))
	for i, h := range hosts {
		name, err := security.ParseAllowedHost(h)
		if err != nil {
			return nil, fieldErr(fmt.Sprintf("server.allowed_hosts[%d]", i), "%q: %v", h, err)
		}
		if !slices.Contains(out, name) {
			out = append(out, name)
		}
	}
	return out, nil
}

// IsLoopbackHost reports whether host is localhost or a loopback IP address.
func IsLoopbackHost(host string) bool {
	if strings.EqualFold(host, localhostName) {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func (c *Config) validateMemory() error {
	if c.Memory.SwapLimit < 0 && c.Memory.SwapLimit != SizeAuto {
		return fieldErr("memory.swap_limit", "must not be negative")
	}
	if c.Memory.Sizing != SizingAuto && c.Memory.Sizing != SizingFixed {
		return fieldErr("memory.sizing", "must be %s or %s, got %q", SizingAuto, SizingFixed, c.Memory.Sizing)
	}
	if c.Memory.Limit == 0 && (c.Memory.Utilization <= 0 || c.Memory.Utilization > 1) {
		return fieldErr("memory.utilization", "must be in (0, 1], got %v", c.Memory.Utilization)
	}
	return nil
}

func (c *Config) validateEngine() error {
	d := c.Engine.Defaults
	switch {
	case c.Engine.ProbeTimeout <= 0:
		return fieldErr("engine.probe_timeout", "must be positive")
	case c.Engine.ProbeConcurrency < 1:
		return fieldErr("engine.probe_concurrency", "must be at least 1")
	case c.Engine.LoadTimeout <= 0:
		return fieldErr("engine.load_timeout", "must be positive")
	case c.Engine.Standby < 0:
		return fieldErr("engine.standby", "must not be negative")
	case c.Engine.StandbyTiers < 1:
		return fieldErr("engine.standby_tiers", "must be at least 1")
	case c.Engine.StandbyIdle <= 0:
		return fieldErr("engine.standby_idle", "must be positive")
	}
	for kind, py := range c.Engine.PythonByKind {
		if !wire.ValidKind(kind) {
			return fieldErr("engine.python_by_kind."+kind, "unknown model kind")
		}
		if py == "" {
			return fieldErr("engine.python_by_kind."+kind, "must not be empty")
		}
	}
	switch {
	case c.Engine.CacheDir == "" && c.Engine.CacheDisk > 0:
		return fieldErr("engine.cache_dir", "must be set when engine.cache_disk is not 0")
	case d.MaxNumSeqs < 1:
		return fieldErr("engine.defaults.max_num_seqs", "must be at least 1")
	case d.MaxLanes < 0:
		return fieldErr("engine.defaults.max_lanes", "must not be negative")
	}
	if err := validateTextOptions("engine.defaults", d.ComputeDtype, d.MoeActiveExperts, d.MoeRescale); err != nil {
		return err
	}
	if err := validateDraft("engine.defaults", d.Draft); err != nil {
		return err
	}
	if err := validateOffload("engine.defaults", d.Offload); err != nil {
		return err
	}
	return validateThinkingBudget("engine.defaults", d.ThinkingBudget)
}

// validateVisionTuning checks the vision and MTP engine options at one place of the configuration.
func validateVisionTuning(p string, t VisionTuning) error {
	switch {
	case t.MtpSampling != "" && !wire.ValidMtpSampling(t.MtpSampling):
		return fieldErr(p+".mtp_sampling", "%q is not a sampling mode; use one of %v", t.MtpSampling, wire.MtpSamplingModes)
	case t.MtpDraftVocab != "" && !wire.ValidMtpDraftVocab(t.MtpDraftVocab):
		return fieldErr(p+".mtp_draft_vocab", "%q is not a draft vocabulary mode; use one of %v", t.MtpDraftVocab, wire.MtpDraftVocabModes)
	case t.MtpDepthCost != "" && !wire.ValidMtpDepthCost(t.MtpDepthCost):
		return fieldErr(p+".mtp_depth_cost", "%q is not a depth cost mode; use one of %v", t.MtpDepthCost, wire.MtpDepthCostModes)
	case t.VisionPrefillTokens.Explicit() && (t.VisionPrefillTokens < wire.MinVisionPrefillTokens || t.VisionPrefillTokens > wire.MaxVisionPrefillTokens):
		return fieldErr(p+".vision_prefill_tokens", "must be %s or %d..%d", wire.TokenStepAutoWord, wire.MinVisionPrefillTokens, wire.MaxVisionPrefillTokens)
	case t.DecodeEvalStride.Explicit() && t.DecodeEvalStride < wire.MinDecodeEvalStride:
		return fieldErr(p+".decode_eval_stride", "must be %s or at least %d", wire.TokenStepAutoWord, wire.MinDecodeEvalStride)
	case t.VisionPrefillRows < 0:
		return fieldErr(p+".vision_prefill_rows", "must not be negative (0 keeps the engine default)")
	}
	if c := t.VisionCheckpointTokens; c != nil && c.Explicit() && (*c < wire.MinVisionCheckpointTokens || *c > wire.MaxVisionCheckpointTokens) {
		return fieldErr(p+".vision_checkpoint_tokens", "must be %s, 0 or %d..%d", wire.TokenStepAutoWord, wire.MinVisionCheckpointTokens, wire.MaxVisionCheckpointTokens)
	}
	return nil
}

// validateTextOptions checks the engine options of text models at one place of the configuration.
func validateTextOptions(p, dtype string, experts int, rescale string) error {
	switch {
	case dtype != "" && !wire.ValidDtype(dtype):
		return fieldErr(p+".compute_dtype", "%q is not a dtype mode; use one of %v", dtype, wire.Dtypes)
	case experts < 0:
		return fieldErr(p+".moe_active_experts", "must not be negative (0 keeps the number the model was trained with)")
	case rescale != "" && !wire.ValidMoeRescale(rescale):
		return fieldErr(p+".moe_rescale", "%q is not a rescale mode; use one of %v", rescale, wire.MoeRescaleModes)
	}
	return nil
}

// validateOffload checks an offload mode.
func validateOffload(p, mode string) error {
	if mode != "" && !wire.ValidOffload(mode) {
		return fieldErr(p+".offload", "%q is not an offload mode; use one of %v", mode, wire.OffloadModes)
	}
	return nil
}

// validateDraft checks a draft mode.
func validateDraft(p, draft string) error {
	if draft != "" && !wire.ValidDraft(draft) {
		return fieldErr(p+".draft", "%q is not a draft mode; use one of %v", draft, wire.DraftModes)
	}
	return nil
}

// validateThinkingBudget checks a thinking budget.
func validateThinkingBudget(p string, budget *wire.ThinkingBudget) error {
	if budget != nil && !budget.Valid() {
		return fieldErr(p+".thinking_budget", "must be %s, %s or a number of tokens that is not negative", wire.ThinkingBudgetAutoWord, wire.ThinkingBudgetOffWord)
	}
	return nil
}

// validateVisionDtype checks a vision dtype setting.
func validateVisionDtype(field, dtype string) error {
	if dtype != "" && !wire.ValidDtype(dtype) {
		return fieldErr(field, "%q is not a dtype mode; use one of %v", dtype, wire.Dtypes)
	}
	return nil
}

func (c *Config) validateSwap() error {
	if c.Swap.MinResident < 0 {
		return fieldErr("swap.min_resident", "must not be negative")
	}
	if c.Swap.IdleTTL < 0 {
		return fieldErr("swap.idle_ttl", "must not be negative")
	}
	return nil
}

func (c *Config) validateModels() error {
	seen := make(map[string]string)
	claim := func(field, name string) error {
		if name == "" {
			return fieldErr(field, "must not be empty")
		}
		if prev, dup := seen[name]; dup {
			return fieldErr(field, "%q is already used by %s", name, prev)
		}
		seen[name] = field
		return nil
	}
	for i := range c.Models {
		m := &c.Models[i]
		p := fmt.Sprintf("models[%d]", i)
		if err := claim(p+".id", m.ID); err != nil {
			return err
		}
		for j, a := range m.Aliases {
			if err := claim(fmt.Sprintf("%s.aliases[%d]", p, j), a); err != nil {
				return err
			}
		}
		if err := validateModelFields(p, m); err != nil {
			return err
		}
	}
	for i, d := range c.ModelsDir {
		if st, err := os.Stat(d); err != nil || !st.IsDir() {
			return fieldErr(fmt.Sprintf("models_dir[%d]", i), "%q is not a readable directory", d)
		}
	}
	return nil
}

func validateModelFields(p string, m *Model) error {
	if st, err := os.Stat(m.Path); err != nil || !st.IsDir() {
		return fieldErr(p+".path", "%q is not a readable directory", m.Path)
	}
	if err := validateKind(p+".kind", m.Kind); err != nil {
		return err
	}
	switch {
	case m.IdleTTL < 0:
		return fieldErr(p+".idle_ttl", "must not be negative")
	case m.MaxNumSeqs < 0:
		return fieldErr(p+".max_num_seqs", "must not be negative")
	case m.MaxModelLen < 0:
		return fieldErr(p+".max_model_len", "must not be negative")
	}
	if err := validateTextOptions(p, m.ComputeDtype, m.MoeActiveExperts, m.MoeRescale); err != nil {
		return err
	}
	if err := validateVisionDtype(p+".vision_dtype", m.VisionDtype); err != nil {
		return err
	}
	if err := validateVisionTuning(p, m.VisionTuning); err != nil {
		return err
	}
	if err := validateDraft(p, m.Draft); err != nil {
		return err
	}
	if err := validateOffload(p, m.Offload); err != nil {
		return err
	}
	if err := validateThinkingBudget(p, m.ThinkingBudget); err != nil {
		return err
	}
	if (m.MoeActiveExperts > 0 || m.MoeRescale != "") && !textKind(m.Kind) {
		return fieldErr(p+".moe_active_experts", "moe options apply to chat models only, not to kind %q", m.Kind)
	}
	if (m.Offload == wire.OffloadOn || m.OffloadCache > 0) && !textKind(m.Kind) && m.Kind != wire.KindVisionModel {
		return fieldErr(p+".offload", "expert offload applies to chat and vision models only, not to kind %q", m.Kind)
	}
	if m.Draft != "" && !textKind(m.Kind) && m.Kind != wire.KindVisionModel {
		return fieldErr(p+".draft", "draft applies to chat and vision models only, not to kind %q", m.Kind)
	}
	if m.DraftSeeded != nil && !textKind(m.Kind) {
		return fieldErr(p+".draft_seeded", "draft_seeded applies to chat models only, not to kind %q", m.Kind)
	}
	if m.ThinkingBudget != nil && !textKind(m.Kind) && m.Kind != wire.KindVisionModel {
		return fieldErr(p+".thinking_budget", "thinking_budget applies to chat and vision models only, not to kind %q", m.Kind)
	}
	return nil
}

// textKind reports whether a configured kind can be a plain text model (auto lets the engine decide).
func textKind(kind string) bool { return kind == "" || kind == "auto" || kind == wire.KindChatModel }
