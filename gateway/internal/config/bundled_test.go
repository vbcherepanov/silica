package config

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// bundleTree builds Resources/silica next to Resources/engine/python with the given manifest, and an executable
// interpreter at bin/python3.13 unless noInterpreter is set. It returns the binary path.
func bundleTree(t *testing.T, manifest string, noInterpreter bool) string {
	t.Helper()
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	res := filepath.Join(root, "Resources")
	py := filepath.Join(res, "engine", "python")
	if err := os.MkdirAll(filepath.Join(py, "bin"), 0o700); err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(res, "silica")
	writeFile(t, res, "silica", "#!/bin/sh\n")
	if manifest != "" {
		writeFile(t, py, "runtime.json", manifest)
	}
	if !noInterpreter {
		if err := os.WriteFile(filepath.Join(py, "bin", "python3.13"), []byte("#!/bin/sh\n"), 0o700); err != nil { //nolint:gosec // a fake interpreter must be executable
			t.Fatal(err)
		}
	}
	return bin
}

const goodManifest = `{"python":"3.13.5","engine":"0.2.1","interpreter":"bin/python3.13"}`

func TestFindBundledRuntime(t *testing.T) {
	t.Run("found", func(t *testing.T) {
		bin := bundleTree(t, goodManifest, false)
		got, err := FindBundledRuntime(bin)
		want := filepath.Join(filepath.Dir(bin), "engine", "python", "bin", "python3.13")
		if err != nil || got != want {
			t.Fatalf("got %q, %v; want %q", got, err, want)
		}
	})
	t.Run("through a symlink to the binary", func(t *testing.T) {
		bin := bundleTree(t, goodManifest, false)
		link := filepath.Join(t.TempDir(), "silica")
		if err := os.Symlink(bin, link); err != nil {
			t.Fatal(err)
		}
		got, err := FindBundledRuntime(link)
		if err != nil || !strings.HasSuffix(got, filepath.Join("engine", "python", "bin", "python3.13")) {
			t.Fatalf("got %q, %v", got, err)
		}
	})
	t.Run("manifest missing", func(t *testing.T) {
		if _, err := FindBundledRuntime(bundleTree(t, "", false)); !errors.Is(err, ErrNoBundledRuntime) {
			t.Fatalf("got %v", err)
		}
	})
	t.Run("no executable path", func(t *testing.T) {
		if _, err := FindBundledRuntime(""); !errors.Is(err, ErrNoBundledRuntime) {
			t.Fatalf("got %v", err)
		}
	})
	t.Run("interpreter missing", func(t *testing.T) {
		_, err := FindBundledRuntime(bundleTree(t, goodManifest, true))
		if err == nil || errors.Is(err, ErrNoBundledRuntime) {
			t.Fatalf("a broken runtime must be an error, got %v", err)
		}
	})
	t.Run("interpreter not executable", func(t *testing.T) {
		bin := bundleTree(t, goodManifest, false)
		py := filepath.Join(filepath.Dir(bin), "engine", "python", "bin", "python3.13")
		if err := os.Chmod(py, 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := FindBundledRuntime(bin); err == nil || !strings.Contains(err.Error(), "not an executable") {
			t.Fatalf("got %v", err)
		}
	})
	for name, manifest := range map[string]string{
		"unreadable manifest": `{`,
		"empty interpreter":   `{"interpreter":""}`,
		"absolute path":       `{"interpreter":"/usr/bin/python3"}`,
		"escaping path":       `{"interpreter":"../../silica"}`,
	} {
		t.Run(name, func(t *testing.T) {
			_, err := FindBundledRuntime(bundleTree(t, manifest, false))
			if err == nil || errors.Is(err, ErrNoBundledRuntime) {
				t.Fatalf("got %v", err)
			}
		})
	}
}

func TestBundledRuntimeIsTheLastResort(t *testing.T) {
	bin := bundleTree(t, goodManifest, false)
	bundled := filepath.Join(filepath.Dir(bin), "engine", "python", "bin", "python3.13")
	dir := t.TempDir()
	yaml := writeFile(t, dir, "c.yaml", "engine: {python: /from/yaml}\n")

	tests := []struct {
		name       string
		env        string
		args       []string
		wantPython string
		wantSource string
	}{
		{"nothing set", "", nil, bundled, PythonFromBundled},
		{"env beats bundled", "/from/env", nil, "/from/env", PythonFromEnv},
		{"yaml beats env", "/from/env", []string{"--config", yaml}, "/from/yaml", PythonFromConfig},
		{"flag beats yaml and env", "/from/env", []string{"--config", yaml, "--engine-python", "/from/flag"}, "/from/flag", PythonFromFlag},
		{"empty flag falls through to env", "/from/env", []string{"--engine-python", ""}, "/from/env", PythonFromEnv},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(EnginePythonEnv, tc.env)
			cfg, err := resolve(t, tc.args...)
			if err != nil {
				t.Fatal(err)
			}
			used, err := cfg.UseBundledRuntime(bin)
			if err != nil {
				t.Fatal(err)
			}
			if cfg.Engine.Python != tc.wantPython || cfg.Engine.PythonSource != tc.wantSource || used != (tc.wantSource == PythonFromBundled) {
				t.Fatalf("python %q source %q used %v", cfg.Engine.Python, cfg.Engine.PythonSource, used)
			}
			if bundledEnv := slices.Equal(cfg.Engine.PythonEnv, BundledEnv()); bundledEnv != used {
				t.Fatalf("PythonEnv = %v, bundled runtime used = %v", cfg.Engine.PythonEnv, used)
			}
		})
	}
}

func TestBundledEnvSealsTheBundle(t *testing.T) {
	want := []string{"PYTHONDONTWRITEBYTECODE=1", "PYTHONNOUSERSITE=1"}
	if got := BundledEnv(); !slices.Equal(got, want) {
		t.Fatalf("got %v", got)
	}
}

func TestUseBundledRuntimeWithoutRuntimeOrWithBrokenOne(t *testing.T) {
	t.Setenv(EnginePythonEnv, "")
	cfg := Config{}
	if used, err := cfg.UseBundledRuntime(bundleTree(t, "", false)); used || err != nil || cfg.Engine.Python != "" {
		t.Fatalf("no runtime: used=%v err=%v python=%q", used, err, cfg.Engine.Python)
	}
	if used, err := cfg.UseBundledRuntime(bundleTree(t, goodManifest, true)); used || err == nil || cfg.Engine.Python != "" {
		t.Fatalf("broken runtime: used=%v err=%v python=%q", used, err, cfg.Engine.Python)
	}
}
