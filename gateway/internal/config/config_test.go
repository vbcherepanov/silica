package config

import (
	"errors"
	"flag"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestParseSize(t *testing.T) {
	tests := []struct {
		in   string
		want Size
		bad  bool
	}{
		{"1024", 1024, false},
		{"20GiB", 20 * gib, false},
		{"512 MiB", 512 * mib, false},
		{"1KB", 1000, false},
		{"2GB", 2e9, false},
		{"1.5GiB", Size(1.5 * gib), false},
		{"0", 0, false},
		{"", 0, true},
		{"abc", 0, true},
		{"-1GiB", 0, true},
		{"12XB", 0, true},
	}
	for _, tc := range tests {
		got, err := ParseSize(tc.in)
		if (err != nil) != tc.bad || (!tc.bad && got != tc.want) {
			t.Errorf("ParseSize(%q) = %d, %v", tc.in, got, err)
		}
	}
}

func writeFile(t *testing.T, dir, name, content string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestLoadFullConfig(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "m1")
	if err := os.Mkdir(model, 0o700); err != nil {
		t.Fatal(err)
	}
	p := writeFile(t, dir, "c.yaml", `
server: {host: 127.0.0.1, port: 9000, api_keys: [sk-1], max_queue: 10, request_timeout: 2m}
memory: {limit: 40GiB}
engine:
  python: /py
  cache_disk: 0
  load_timeout: 1m
  defaults: {max_num_seqs: 8, kv_budget: 4GiB, max_lanes: 3}
models_dir: [`+dir+`]
models:
  - id: m1
    path: `+model+`
    aliases: [a1]
    pinned: true
    idle_ttl: 15m
    kv_budget: 6GiB
    chat_template_kwargs: {enable_thinking: false}
default_model: m1
swap: {min_resident: 5s, fallback_to_default: true}
`)
	cfg, err := Load(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	m := cfg.Models[0]
	if cfg.Server.Port != 9000 || cfg.Memory.Limit != 40*gib || cfg.Engine.CacheDisk != 0 || m.KVBudget != 6*gib ||
		m.IdleTTL != 15*time.Minute || string(m.ChatTemplateKwargs) != `{"enable_thinking":false}` ||
		!cfg.Swap.FallbackToDefault || m.Source != SourceConfig || cfg.Engine.Defaults.MaxLanes != 3 {
		t.Fatalf("unexpected config: %+v", cfg)
	}
	if got := cfg.MemoryLimit(1 << 40); got != 40*gib {
		t.Fatalf("limit = %d", got)
	}
}

func TestMemoryLimitFromUtilizationAndAdminSocketDefault(t *testing.T) {
	cfg := Default()
	cfg.Server.APIKeys = []string{"k1", "k2"}
	if got := cfg.MemoryLimit(100 * gib); got != int64(float64(100*gib)*0.70) {
		t.Fatalf("limit = %d", got)
	}
	if cfg.Server.AdminSocket != DefaultAdminSocket {
		t.Fatalf("admin socket default = %q", cfg.Server.AdminSocket)
	}
}

func TestValidationNamesField(t *testing.T) {
	dir := t.TempDir()
	tests := []struct {
		name  string
		yaml  string
		field string
	}{
		{"port", "server: {port: 70000}", "server.port"},
		{"queue", "server: {max_queue: 0}", "server.max_queue"},
		{"util", "memory: {utilization: 1.5}", "memory.utilization"},
		{"model path", "models: [{id: x, path: /definitely/missing}]", "models[0].path"},
		{"dup", "models: [{id: x, path: " + dir + "}, {id: y, aliases: [x], path: " + dir + "}]", "models[1].aliases[0]"},
		{"models_dir", "models_dir: [/definitely/missing]", "models_dir[0]"},
		{"timeout", "server: {request_timeout: 0s}", "server.request_timeout"},
		{"kind", "models: [{id: x, kind: banana, path: " + dir + "}]", "models[0].kind"},
		{"python kind", "engine: {python_by_kind: {banana: /bin/true}}", "engine.python_by_kind.banana"},
		{"python empty", "engine: {python_by_kind: {image: \"\"}}", "engine.python_by_kind.image"},
		{"body limit", "server: {body_limits: {speech: 0}}", "server.body_limits.speech"},
		{"redirects", "modalities: {remote_images: {enabled: true, max_redirects: -1}}", "modalities.remote_images.max_redirects"},
		{"engine limit", "modalities: {engine: {max_batch: -2}}", "modalities.engine.max_batch"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := Load(writeFile(t, dir, "v.yaml", tc.yaml))
			if err == nil {
				err = cfg.Validate()
			}
			var fe *FieldError
			if !errors.As(err, &fe) || fe.Field != tc.field {
				t.Fatalf("got %v, want field %s", err, tc.field)
			}
		})
	}
}

func TestLoadRejectsUnknownKeysAndBadSizes(t *testing.T) {
	dir := t.TempDir()
	if _, err := Load(writeFile(t, dir, "a.yaml", "bogus: 1")); err == nil {
		t.Fatal("unknown key accepted")
	}
	if _, err := Load(writeFile(t, dir, "b.yaml", "engine: {cache_disk: lots}")); err == nil {
		t.Fatal("bad size accepted")
	}
	if _, err := Load(filepath.Join(dir, "missing.yaml")); err == nil {
		t.Fatal("missing file accepted")
	}
}

func resolve(t *testing.T, args ...string) (Config, error) {
	t.Helper()
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(os.Stderr)
	f := RegisterServeFlags(fs)
	if err := ParseServe(fs, f, args); err != nil {
		return Config{}, err
	}
	return f.Resolve(fs)
}

func TestFlagsOverrideConfigAndPositionalModel(t *testing.T) {
	dir := t.TempDir()
	model := filepath.Join(dir, "Qwen3-4bit")
	if err := os.Mkdir(model, 0o700); err != nil {
		t.Fatal(err)
	}
	p := writeFile(t, dir, "c.yaml", "server: {port: 9000, api_keys: [from-file]}\nmemory: {utilization: 0.5}\n")
	cfg, err := resolve(t, model, "--config", p, "--port", "7000", "--api-key", "a", "--api-key", "b",
		"--served-model-name", "qwen", "--served-model-name", "gpt", "--memory-limit", "10GiB", "--cache-disk", "0", "--idle-ttl", "3m")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Server.Port != 7000 || len(cfg.Server.APIKeys) != 2 || cfg.Memory.Limit != 10*gib || cfg.Engine.CacheDisk != 0 || cfg.Swap.IdleTTL != 3*time.Minute {
		t.Fatalf("flags not applied: %+v", cfg)
	}
	m := cfg.Models[0]
	if m.ID != "qwen" || len(m.Aliases) != 1 || m.Aliases[0] != "gpt" || m.Source != SourceCLI || cfg.DefaultModel != "qwen" {
		t.Fatalf("positional model: %+v default=%s", m, cfg.DefaultModel)
	}
}

func TestFlagsKeepFileValuesWhenUnset(t *testing.T) {
	dir := t.TempDir()
	p := writeFile(t, dir, "c.yaml", "server: {port: 9000}\nmemory: {limit: 8GiB}\n")
	cfg, err := resolve(t, "--config", p)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Server.Port != 9000 || cfg.Memory.Limit != 8*gib {
		t.Fatalf("file values overridden by flag defaults: %+v", cfg)
	}
	cfg, err = resolve(t, "--config", p, "--gpu-memory-utilization", "0.4")
	if err != nil || cfg.Memory.Limit != 0 || cfg.Memory.Utilization != 0.4 {
		t.Fatalf("utilization flag must replace file limit: %+v %v", cfg.Memory, err)
	}
}

func TestPositionalErrors(t *testing.T) {
	if _, err := resolve(t, "--served-model-name", "x"); err == nil || !strings.Contains(err.Error(), "MODEL_PATH") {
		t.Fatalf("got %v", err)
	}
	dir := t.TempDir()
	if _, err := resolve(t, dir, dir); err == nil {
		t.Fatal("two positional args accepted")
	}
	if _, err := resolve(t, "/definitely/missing"); err == nil {
		t.Fatal("missing model path accepted")
	}
}

func TestExpandHome(t *testing.T) {
	t.Setenv("HOME", "/home/u")
	got, err := ExpandHome("~/x")
	if err != nil || got != "/home/u/x" {
		t.Fatalf("%q %v", got, err)
	}
	if got, _ := ExpandHome("/abs"); got != "/abs" {
		t.Fatal(got)
	}
}

func TestSwapLimitDefaultFileAndFlag(t *testing.T) {
	dir := t.TempDir()
	if got := Default().Memory.SwapLimit; got != SizeAuto {
		t.Fatalf("default swap limit = %d", got)
	}
	cfg, err := resolve(t)
	if err != nil || cfg.Memory.SwapLimit != SizeAuto || cfg.Memory.Sizing != SizingAuto {
		t.Fatalf("default via flags: %d %q %v", cfg.Memory.SwapLimit, cfg.Memory.Sizing, err)
	}
	// Not set, the limit follows the machine: physical memory / 64. Fixed sizing, or a machine of unknown
	// size, keeps the fixed default.
	for physical, want := range map[int64]int64{64 * gib: gib, 8 * gib: 128 * mib, 0: int64(DefaultSwapLimit)} {
		if got := cfg.SwapLimitBytes(physical); got != want {
			t.Errorf("derived swap limit for %d bytes = %d, want %d", physical, got, want)
		}
	}
	fixed, err := resolve(t, "--sizing", "fixed")
	if err != nil || fixed.Memory.Sizing != SizingFixed || fixed.SwapLimitBytes(8*gib) != int64(DefaultSwapLimit) || fixed.AutoSizing(8*gib) {
		t.Fatalf("fixed sizing: %+v %v", fixed.Memory, err)
	}
	if again, err := resolve(t, "--swap-limit", "auto"); err != nil || again.Memory.SwapLimit != SizeAuto {
		t.Fatalf("auto on the command line: %d %v", again.Memory.SwapLimit, err)
	}
	p := writeFile(t, dir, "c.yaml", "memory: {swap_limit: 2GiB}\nswap: {min_resident: 5s}\n")
	cfg, err = resolve(t, "--config", p)
	if err != nil || cfg.Memory.SwapLimit != 2*gib || cfg.SwapLimitBytes(8*gib) != 2*gib || cfg.Swap.MinResident != 5*time.Second {
		t.Fatalf("file value: %+v %v", cfg, err)
	}
	cfg, err = resolve(t, "--config", p, "--swap-limit", "512MiB")
	if err != nil || cfg.Memory.SwapLimit != 512*mib {
		t.Fatalf("flag must override file: %d %v", cfg.Memory.SwapLimit, err)
	}
	cfg, err = resolve(t, "--config", p, "--swap-limit", "0")
	if err != nil || cfg.Memory.SwapLimit != 0 || cfg.SwapLimitBytes(64*gib) != 0 {
		t.Fatalf("0 must disable: %d %v", cfg.Memory.SwapLimit, err)
	}
}

func TestSizingSettingFileFlagAndValidation(t *testing.T) {
	p := writeFile(t, t.TempDir(), "c.yaml", "memory: {sizing: fixed, swap_limit: auto}\nhub: {min_free: auto}\n")
	cfg, err := resolve(t, "--config", p)
	if err != nil || cfg.Memory.Sizing != SizingFixed || cfg.Memory.SwapLimit != SizeAuto || cfg.Hub.MinFree != SizeAuto {
		t.Fatalf("file value: %+v %v", cfg.Memory, err)
	}
	if cfg, err = resolve(t, "--config", p, "--sizing", "auto"); err != nil || !cfg.AutoSizing(8*gib) || cfg.AutoSizing(0) {
		t.Fatalf("flag must override the file: %+v %v", cfg.Memory, err)
	}
	bad := Default()
	bad.Memory.Sizing = "elastic"
	var fe *FieldError
	if err := bad.Validate(); !errors.As(err, &fe) || fe.Field != "memory.sizing" {
		t.Fatalf("got %v", err)
	}
}

func TestHubMinFreeFollowsTheVolume(t *testing.T) {
	cfg := Default()
	// 1% of the volume under automatic sizing; the fixed default when the volume is unknown or sizing is fixed.
	for total, want := range map[int64]int64{500 * gib: 5 * gib, 64 * gib: 64 * gib / 100, 0: DefaultHubMinFree} {
		if got := cfg.HubMinFreeBytes(total); got != want {
			t.Errorf("min free of a %d byte volume = %d, want %d", total, got, want)
		}
	}
	cfg.Memory.Sizing = SizingFixed
	if got := cfg.HubMinFreeBytes(500 * gib); got != DefaultHubMinFree {
		t.Fatalf("fixed sizing = %d", got)
	}
	cfg.Memory.Sizing, cfg.Hub.MinFree = SizingAuto, 3*gib
	if got := cfg.HubMinFreeBytes(500 * gib); got != 3*gib {
		t.Fatalf("an explicit size must win, got %d", got)
	}
	cfg.Hub.MinFree = -2
	var fe *FieldError
	if err := cfg.Validate(); !errors.As(err, &fe) || fe.Field != "hub.min_free" {
		t.Fatalf("got %v", err)
	}
}

func TestSwapLimitRejectsNegative(t *testing.T) {
	cfg := Default()
	cfg.Memory.SwapLimit = -2
	var fe *FieldError
	if err := cfg.Validate(); !errors.As(err, &fe) || fe.Field != "memory.swap_limit" {
		t.Fatalf("got %v", err)
	}
	if _, err := Load(writeFile(t, t.TempDir(), "n.yaml", "memory: {swap_limit: -1GiB}")); err == nil {
		t.Fatal("negative size accepted from YAML")
	}
	if _, err := resolve(t, "--swap-limit", "-1"); err == nil {
		t.Fatal("negative size accepted from flag")
	}
}

func TestRequireAvailableMemoryDefaultFileAndFlag(t *testing.T) {
	dir := t.TempDir()
	cfg, err := resolve(t)
	if err != nil || !cfg.Memory.RequireAvailable {
		t.Fatalf("default must be true: %+v %v", cfg.Memory, err)
	}
	p := writeFile(t, dir, "c.yaml", "memory: {require_available: false}\n")
	cfg, err = resolve(t, "--config", p)
	if err != nil || cfg.Memory.RequireAvailable {
		t.Fatalf("file value lost: %+v %v", cfg.Memory, err)
	}
	cfg, err = resolve(t, "--config", p, "--require-available-memory=true")
	if err != nil || !cfg.Memory.RequireAvailable {
		t.Fatalf("flag must override file: %+v %v", cfg.Memory, err)
	}
	cfg, err = resolve(t, "--require-available-memory=false")
	if err != nil || cfg.Memory.RequireAvailable {
		t.Fatalf("flag false: %+v %v", cfg.Memory, err)
	}
}

func TestAdminSocketDefaultExpandsHomeAndFlagsOverride(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := t.TempDir()
	model := filepath.Join(dir, "m")
	if err := os.Mkdir(model, 0o700); err != nil {
		t.Fatal(err)
	}
	cfg, err := resolve(t, model)
	if err != nil {
		t.Fatal(err)
	}
	if want := filepath.Join(home, "Library", "Application Support", "silica", "admin.sock"); cfg.Server.AdminSocket != want {
		t.Fatalf("admin socket = %q, want %q", cfg.Server.AdminSocket, want)
	}
	cfg, err = resolve(t, model, "--admin-socket", "")
	if err != nil || cfg.Server.AdminSocket != "" {
		t.Fatalf("empty flag must disable the socket: %q %v", cfg.Server.AdminSocket, err)
	}
	cfg, err = resolve(t, model, "--admin-socket", "/tmp/x.sock")
	if err != nil || cfg.Server.AdminSocket != "/tmp/x.sock" {
		t.Fatalf("flag override: %+v %v", cfg.Server, err)
	}
}

func TestAPIKeysAcceptPlainStringsAndLabelledEntries(t *testing.T) {
	dir := t.TempDir()
	p := writeFile(t, dir, "c.yaml", "server:\n  api_keys:\n    - sk-plain\n    - {key: sk-ide, label: ide}\n    - key: sk-ci\n")
	cfg, err := Load(p)
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(cfg.Server.APIKeys, ","); got != "sk-plain,sk-ide,sk-ci" {
		t.Fatalf("keys = %s", got)
	}
	if len(cfg.Server.APIKeyLabels) != 1 || cfg.Server.APIKeyLabels["sk-ide"] != "ide" {
		t.Fatalf("labels = %v", cfg.Server.APIKeyLabels)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestAPIKeyEntryErrors(t *testing.T) {
	dir := t.TempDir()
	for name, yml := range map[string]string{
		"unknown field": "server:\n  api_keys:\n    - {key: k, colour: red}\n",
		"a list":        "server:\n  api_keys:\n    - [a, b]\n",
	} {
		if _, err := Load(writeFile(t, dir, name+".yaml", yml)); err == nil {
			t.Fatalf("%s: accepted", name)
		}
	}
	cfg := Default()
	cfg.Server.APIKeys = []string{"k"}
	cfg.Server.APIKeyLabels = map[string]string{"k": strings.Repeat("x", MaxLabelLen+1)}
	if err := cfg.Validate(); err == nil || !strings.Contains(err.Error(), "label") {
		t.Fatalf("long label: %v", err)
	}
	cfg.Server.APIKeyLabels = map[string]string{"k": "bad\nlabel"}
	if err := cfg.Validate(); err == nil {
		t.Fatal("control characters in a label accepted")
	}
}

func TestRoutingSectionAndStateFileDefaults(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	dir := t.TempDir()
	model := filepath.Join(dir, "m")
	if err := os.Mkdir(model, 0o700); err != nil {
		t.Fatal(err)
	}
	cfg, err := resolve(t, model)
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.Routing.Enabled || cfg.Routing.MinDwell != time.Minute {
		t.Fatalf("defaults: %+v", cfg.Routing)
	}
	if want := filepath.Join(home, "Library", "Application Support", "silica", "routing.json"); cfg.Routing.StateFile != want {
		t.Fatalf("state file = %q, want %q", cfg.Routing.StateFile, want)
	}
	cfg, err = resolve(t, model, "--admin-socket", "")
	if err != nil || cfg.Routing.StateFile != filepath.Join(cfg.Engine.CacheDir, "routing.json") {
		t.Fatalf("without a socket the cache dir is used: %q %v", cfg.Routing.StateFile, err)
	}
	p := writeFile(t, dir, "r.yaml", "routing:\n  enabled: false\n  min_dwell: 0s\n  state_file: ~/r.json\n  rules:\n    - name: x\n      when: {requested_model: [auto], prompt_chars: {max: 100}}\n      use: [m]\n      if_not_loaded: prefer_loaded\n")
	cfg, err = resolve(t, model, "--config", p)
	if err != nil {
		t.Fatal(err)
	}
	r := cfg.Routing
	if r.Enabled || r.MinDwell != 0 || r.StateFile != filepath.Join(home, "r.json") || len(r.Rules) != 1 ||
		r.Rules[0].When.PromptChars == nil || *r.Rules[0].When.PromptChars.Max != 100 || r.Rules[0].IfNotLoaded != "prefer_loaded" {
		t.Fatalf("%+v", r)
	}
	bad := writeFile(t, dir, "bad.yaml", "routing:\n  rules:\n    - name: x\n      use: [m]\n      when: {colour: red}\n")
	if _, err := Load(bad); err == nil {
		t.Fatal("unknown condition accepted")
	}
	neg := writeFile(t, dir, "neg.yaml", "routing: {min_dwell: -1s}\n")
	if _, err := resolve(t, model, "--config", neg); err == nil || !strings.Contains(err.Error(), "routing.min_dwell") {
		t.Fatalf("negative dwell: %v", err)
	}
}

func TestRemovedServerKeysFailWithAClearMessage(t *testing.T) {
	for key, want := range map[string]string{
		"tls: {self_signed: true}":         "server.tls.self_signed: removed",
		"admin_remote: true":               "server.admin_remote: removed",
		"admin_key: sk-admin":              "server.admin_key: removed",
		"admin_allow_cidrs: [10.0.0.0/8]":  "server.admin_allow_cidrs: removed",
		"metrics_key: sk-metrics":          "server.metrics_key: removed",
		"cors_origins: [http://a.example]": "server.cors_origins: removed",
		"trusted_proxies: [10.0.0.1]":      "server.trusted_proxies: removed",
		"insecure_http: true":              "server.insecure_http: removed",
	} {
		p := writeFile(t, t.TempDir(), "c.yaml", "server:\n  "+key+"\n")
		_, err := Load(p)
		if err == nil || !strings.Contains(err.Error(), want) || !strings.Contains(err.Error(), "removed:") {
			t.Errorf("%s: got %v, want %q", key, err, want)
		}
	}
}

func TestRemovedFlagsFailWithAClearMessage(t *testing.T) {
	for _, args := range [][]string{
		{"--tls-self-signed"}, {"--admin-remote"}, {"--admin-key", "x"}, {"--insecure-http"},
	} {
		_, err := resolve(t, args...)
		if err == nil || !strings.Contains(err.Error(), "was removed") {
			t.Errorf("%v: got %v", args, err)
		}
	}
}

func TestTLSAndNetworkFlagsAndYAML(t *testing.T) {
	cfg, err := resolve(t, "--tls-cert", "/c.pem", "--tls-key", "/k.pem", "--allow-cidr", "10.0.0.0/8", "--host", "0.0.0.0")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Server.TLS.CertFile != "/c.pem" || cfg.Server.TLS.KeyFile != "/k.pem" || len(cfg.Server.AllowCIDRs) != 1 || !cfg.NetworkBind() {
		t.Fatalf("%+v", cfg.Server)
	}
	p := writeFile(t, t.TempDir(), "c.yaml", "server:\n  host: 0.0.0.0\n  tls: {cert_file: ~/a.crt, key_file: ~/a.key, min_version: \"1.2\"}\n  allowed_hosts: [mac.example]\n")
	loaded, err := Load(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := loaded.Normalize(); err != nil {
		t.Fatal(err)
	}
	if strings.HasPrefix(loaded.Server.TLS.CertFile, "~") || loaded.Server.TLS.MinVersion != "1.2" || loaded.Server.AllowedHosts[0] != "mac.example" {
		t.Fatalf("%+v", loaded.Server)
	}
}

func TestStateDirFollowsTheAdminSocket(t *testing.T) {
	cfg := Default()
	cfg.Server.AdminSocket = "/x/state/admin.sock"
	if cfg.StateDir() != "/x/state" {
		t.Fatalf("%s", cfg.StateDir())
	}
	cfg.Server.AdminSocket = ""
	cfg.Engine.CacheDir = "/x/cache"
	if cfg.StateDir() != "/x/cache" {
		t.Fatalf("%s", cfg.StateDir())
	}
}

func TestHubURLFlagEnvAndValidation(t *testing.T) {
	t.Setenv(HubURLEnv, "")
	cfg, err := resolve(t, t.TempDir())
	if err != nil || cfg.Hub.URL != DefaultHubURL || cfg.Hub.MaxDownloads != DefaultHubMaxDownloads || cfg.Hub.MinFree != SizeAuto {
		t.Fatalf("defaults: %+v %v", cfg.Hub, err)
	}
	t.Setenv(HubURLEnv, "http://127.0.0.1:9999/")
	if cfg, err = resolve(t, t.TempDir()); err != nil || cfg.Hub.URL != "http://127.0.0.1:9999" {
		t.Fatalf("env: %q %v", cfg.Hub.URL, err)
	}
	if cfg, err = resolve(t, t.TempDir(), "--hub-url", "https://hub.example.com"); err != nil || cfg.Hub.URL != "https://hub.example.com" {
		t.Fatalf("flag beats env: %q %v", cfg.Hub.URL, err)
	}
	p := writeFile(t, t.TempDir(), "c.yaml", "hub: {url: 'https://mirror.example', max_downloads: 5, min_free: 2GiB, auto_resume: true}\n")
	if cfg, err = resolve(t, "--config", p, t.TempDir()); err != nil || cfg.Hub.URL != "https://mirror.example" || cfg.Hub.MaxDownloads != 5 || cfg.Hub.MinFree != 2*gib || !cfg.Hub.AutoResume {
		t.Fatalf("file: %+v %v", cfg.Hub, err)
	}
	for name, arg := range map[string]string{
		"plain http":  "http://hub.example.com",
		"ftp":         "ftp://hub.example.com",
		"credentials": "https://u:p@hub.example.com",
		"query":       "https://hub.example.com/?a=1",
		"relative":    "hub.example.com",
	} {
		if _, err := resolve(t, t.TempDir(), "--hub-url", arg); err == nil || !strings.Contains(err.Error(), "hub.url") {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := resolve(t, t.TempDir(), "--hub-url", "http://localhost:18500"); err != nil {
		t.Errorf("loopback http refused: %v", err)
	}
	bad := writeFile(t, t.TempDir(), "b.yaml", "hub: {max_downloads: 0}\n")
	if _, err := resolve(t, "--config", bad, t.TempDir()); err == nil || !strings.Contains(err.Error(), "hub.max_downloads") {
		t.Fatalf("zero downloads: %v", err)
	}
	unknown := writeFile(t, t.TempDir(), "u.yaml", "hub: {nope: 1}\n")
	if _, err := resolve(t, "--config", unknown, t.TempDir()); err == nil {
		t.Fatal("unknown hub key accepted")
	}
}

func TestModelsRootIsTheFirstModelsDir(t *testing.T) {
	if (&Config{}).ModelsRoot() != "" {
		t.Fatal("no models dir must give an empty root")
	}
	if got := (&Config{ModelsDir: []string{"/a", "/b"}}).ModelsRoot(); got != "/a" {
		t.Fatal(got)
	}
}
