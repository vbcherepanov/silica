package config

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestNetworkBindClassification(t *testing.T) {
	for host, network := range map[string]bool{
		"127.0.0.1": false, "127.0.0.2": false, "::1": false, "localhost": false, "LocalHost": false,
		"0.0.0.0": true, "::": true, "192.168.1.20": true, "mac-studio.local": true,
	} {
		cfg := Default()
		cfg.Server.Host = host
		if cfg.NetworkBind() != network {
			t.Errorf("%s: NetworkBind = %v", host, cfg.NetworkBind())
		}
	}
}

func TestConfigTokensOnANetworkBindNeedAtLeast32Characters(t *testing.T) {
	cfg := Default()
	cfg.Server.Host = "0.0.0.0"
	cfg.Server.APIKeys = []string{strings.Repeat("a", 32), "short"}
	err := cfg.validateServer()
	var fe *FieldError
	if !errors.As(err, &fe) || fe.Field != "server.api_keys[1]" || !strings.Contains(err.Error(), "silica keygen") {
		t.Fatalf("%v", err)
	}
	cfg.Server.APIKeys = []string{strings.Repeat("a", 32)}
	if err := cfg.validateServer(); err != nil {
		t.Fatal(err)
	}
	cfg.Server.APIKeys = nil
	if err := cfg.validateServer(); err != nil {
		t.Fatalf("managed tokens may be the only credentials: %v", err)
	}
}

func TestTLSSettingsValidation(t *testing.T) {
	for name, tc := range map[string]struct {
		mod   func(*Config)
		field string
	}{
		"cert without key": {func(c *Config) { c.Server.TLS.CertFile = "c" }, "server.tls"},
		"key without cert": {func(c *Config) { c.Server.TLS.KeyFile = "k" }, "server.tls"},
		"bad min version":  {func(c *Config) { c.Server.TLS.MinVersion = "1.1" }, "server.tls.min_version"},
		"bad allow cidr":   {func(c *Config) { c.Server.AllowCIDRs = []string{"10.0.0.0/33"} }, "server.allow_cidrs"},
	} {
		t.Run(name, func(t *testing.T) {
			cfg := Default()
			tc.mod(&cfg)
			var fe *FieldError
			if err := cfg.Validate(); !errors.As(err, &fe) || fe.Field != tc.field {
				t.Fatalf("got %v, want field %s", err, tc.field)
			}
		})
	}
	ok := Default()
	ok.Server.TLS = TLS{CertFile: "c", KeyFile: "k", MinVersion: "1.2"}
	ok.Server.AllowCIDRs = []string{"10.0.0.0/8", "192.168.1.5", "fd00::/8"}
	if err := ok.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestShortKeysAreFineOnLoopbackButEmptyOnesAreNot(t *testing.T) {
	cfg := Default()
	cfg.Server.APIKeys = []string{"k"}
	if err := cfg.validateServer(); err != nil {
		t.Fatal(err)
	}
	cfg.Server.APIKeys = []string{""}
	if err := cfg.validateServer(); err == nil {
		t.Fatal("empty key accepted")
	}
}

func TestNetworkSettingsValidation(t *testing.T) {
	tests := []struct {
		name  string
		mod   func(*Config)
		field string
	}{
		{"no connections", func(c *Config) { c.Server.MaxConnections = 0 }, "server.max_connections"},
		{"no failures allowed", func(c *Config) { c.Server.Auth.MaxFailures = 0 }, "server.auth.max_failures"},
		{"lockout cap below lockout", func(c *Config) { c.Server.Auth.MaxLockout = c.Server.Auth.Lockout - 1 }, "server.auth"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := Default()
			tc.mod(&cfg)
			var fe *FieldError
			ok := errors.As(cfg.Validate(), &fe)
			if !ok || fe.Field != tc.field {
				t.Fatalf("got %v, want field %s", cfg.Validate(), tc.field)
			}
		})
	}
	good := Default()
	if err := good.Validate(); err != nil {
		t.Fatal(err)
	}
	if def := Default(); def.Server.MaxConnections != DefaultMaxConnections || def.Server.Auth.MaxFailures != 10 {
		t.Fatalf("defaults: %+v", def.Server)
	}
}

func TestAllowedHostsFlagMergesWithTheFileAndIsValidated(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "silica.yaml")
	if err := os.WriteFile(file, []byte("server:\n  allowed_hosts: [Mac.Example., a.example]\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg, err := resolve(t, "--config", file, "--allowed-hosts", "host.docker.internal", "--allowed-hosts", "A.example", "--allowed-hosts", "localhost")
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"mac.example", "a.example", "host.docker.internal", "localhost"}
	if !slices.Equal(cfg.Server.AllowedHosts, want) {
		t.Fatalf("allowed hosts %v, want %v", cfg.Server.AllowedHosts, want)
	}
	for _, bad := range []string{"http://x.example", "x.example:80", "*.x.example", "", "a b"} {
		if _, err := resolve(t, "--allowed-hosts", bad); err == nil || !strings.Contains(err.Error(), "server.allowed_hosts") {
			t.Errorf("flag %q: %v", bad, err)
		}
	}
	bad := Default()
	bad.Server.AllowedHosts = []string{"x.example/path"}
	if err := bad.Validate(); err == nil || !strings.Contains(err.Error(), "x.example/path") {
		t.Fatalf("a bad value from the file must name itself: %v", err)
	}
}
