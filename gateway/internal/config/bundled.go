package config

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// Where the engine interpreter came from (Engine.PythonSource).
const (
	PythonFromFlag    = "flag"
	PythonFromConfig  = "config"
	PythonFromEnv     = "env"
	PythonFromBundled = "bundled"
)

const (
	// bundledRuntimeDir is the runtime directory next to the binary (Silica.app/Contents/Resources/engine/python).
	bundledRuntimeDir = "engine/python"
	// bundledManifestName describes the runtime; the app writes it (see BundledRuntime.swift).
	bundledManifestName = "runtime.json"
)

// ErrNoBundledRuntime means there is no engine runtime next to the binary; it is the normal case outside the app.
var ErrNoBundledRuntime = errors.New("no bundled engine runtime")

// BundledEnv is the environment of processes that run the bundled interpreter. The app bundle is code-signed, so
// Python must not write bytecode caches into it, and a user site-packages directory must not change its imports.
func BundledEnv() []string {
	return []string{"PYTHONDONTWRITEBYTECODE=1", "PYTHONNOUSERSITE=1"}
}

// bundledManifest is runtime.json; interpreter is relative to the runtime directory.
type bundledManifest struct {
	Python      string `json:"python"`
	Engine      string `json:"engine"`
	Interpreter string `json:"interpreter"`
}

// FindBundledRuntime looks for the runtime shipped beside the binary at executable (symlinks are resolved first, so
// a link in /usr/local/bin finds the app). It returns the absolute interpreter path, ErrNoBundledRuntime when the
// build has no runtime, and another error when a runtime is there but unusable.
func FindBundledRuntime(executable string) (string, error) {
	if executable == "" {
		return "", ErrNoBundledRuntime
	}
	resolved, err := filepath.EvalSymlinks(executable)
	if err != nil {
		return "", fmt.Errorf("resolve executable %q: %w", executable, err)
	}
	root := filepath.Join(filepath.Dir(resolved), filepath.FromSlash(bundledRuntimeDir))
	manifestPath := filepath.Join(root, bundledManifestName)
	data, err := os.ReadFile(manifestPath)
	if errors.Is(err, fs.ErrNotExist) {
		return "", ErrNoBundledRuntime
	}
	if err != nil {
		return "", fmt.Errorf("read bundled runtime manifest: %w", err)
	}
	var m bundledManifest
	if err := json.Unmarshal(data, &m); err != nil {
		return "", fmt.Errorf("bundled runtime manifest %s: %w", manifestPath, err)
	}
	if m.Interpreter == "" || filepath.IsAbs(m.Interpreter) || strings.Contains(m.Interpreter, "..") {
		return "", fmt.Errorf("bundled runtime manifest %s: interpreter %q is not a path inside the runtime", manifestPath, m.Interpreter)
	}
	python := filepath.Join(root, filepath.FromSlash(m.Interpreter))
	st, err := os.Stat(python)
	if err != nil {
		return "", fmt.Errorf("bundled runtime interpreter: %w", err)
	}
	if !st.Mode().IsRegular() || st.Mode().Perm()&0o111 == 0 {
		return "", fmt.Errorf("bundled runtime interpreter %s is not an executable file", python)
	}
	return python, nil
}

// UseBundledRuntime is the last resort for the engine interpreter: when none was configured through the flag, the
// YAML file or the environment, it takes the runtime beside the binary at executable. It reports whether it did.
// A runtime that is there but broken is an error; no runtime at all is not.
func (c *Config) UseBundledRuntime(executable string) (bool, error) {
	if c.Engine.Python != "" {
		return false, nil
	}
	python, err := FindBundledRuntime(executable)
	if errors.Is(err, ErrNoBundledRuntime) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	c.Engine.Python, c.Engine.PythonSource, c.Engine.PythonEnv = python, PythonFromBundled, BundledEnv()
	return true, nil
}
