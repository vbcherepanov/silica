package respcache

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
)

// Limits of the engine identity.
const (
	// engineDistName is the distribution that holds the engine, in the normalised spelling of a dist-info folder.
	engineDistName = "silica_engine"
	// maxEngineSourceFiles bounds the source files hashed for an editable install.
	maxEngineSourceFiles = 20000
)

// InstalledEngine is an identity of the engine that the interpreter will run, read from the files on disk before
// any engine is started: the interpreter itself, every installed distribution of its environment (the engine, MLX
// and the rest, by name and version), and the content of the engine's own record of installed files. An upgrade of
// the engine or of a library it computes with changes it. An error means the identity cannot be established, and
// the cache is then bypassed.
func InstalledEngine(interpreter string) (string, error) {
	if interpreter == "" {
		return "", errors.New("no interpreter is configured for the model")
	}
	exe, err := exec.LookPath(interpreter)
	if err != nil {
		return "", fmt.Errorf("find the interpreter: %w", err)
	}
	resolved, err := filepath.EvalSymlinks(exe)
	if err != nil {
		return "", fmt.Errorf("resolve the interpreter: %w", err)
	}
	h := sha256.New()
	field := func(parts ...string) {
		for _, p := range parts {
			h.Write([]byte(strconv.Itoa(len(p)) + ":" + p))
		}
	}
	field("interpreter", resolved)
	found := false
	seen := map[string]bool{}
	for _, prefix := range []string{filepath.Dir(filepath.Dir(exe)), filepath.Dir(filepath.Dir(resolved))} {
		sites, err := filepath.Glob(filepath.Join(prefix, "lib", "python3*", "site-packages"))
		if err != nil {
			return "", fmt.Errorf("look for site-packages: %w", err)
		}
		slices.Sort(sites)
		for _, site := range sites {
			resolved, err := filepath.EvalSymlinks(site)
			if err != nil || seen[resolved] {
				continue
			}
			seen[resolved] = true
			ok, err := hashSite(field, resolved)
			if err != nil {
				return "", err
			}
			found = found || ok
		}
	}
	if !found {
		return "", fmt.Errorf("the engine is not installed for %s", resolved)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// hashSite adds one site-packages folder: its distributions, and the engine's own files when it is installed here.
func hashSite(field func(...string), site string) (bool, error) {
	dists, err := filepath.Glob(filepath.Join(site, "*.dist-info"))
	if err != nil {
		return false, fmt.Errorf("list the installed distributions: %w", err)
	}
	slices.Sort(dists)
	engine := false
	for _, d := range dists {
		name := filepath.Base(d)
		field("dist", name)
		if !strings.HasPrefix(strings.ToLower(strings.ReplaceAll(name, "-", "_")), engineDistName+"_") {
			continue
		}
		engine = true
		for _, f := range []string{"METADATA", "RECORD", "direct_url.json"} {
			raw, err := os.ReadFile(filepath.Join(d, f))
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			if err != nil {
				return false, fmt.Errorf("read %s of the engine: %w", f, err)
			}
			field(f, string(raw))
			if f == "direct_url.json" {
				if err := hashEditable(field, raw); err != nil {
					return false, err
				}
			}
		}
	}
	return engine, nil
}

// hashEditable adds the source files of an editable install, whose RECORD lists no sources at all.
func hashEditable(field func(...string), directURL []byte) error {
	var du struct {
		URL     string `json:"url"`
		DirInfo struct {
			Editable bool `json:"editable"`
		} `json:"dir_info"`
	}
	if err := json.Unmarshal(directURL, &du); err != nil || !du.DirInfo.Editable {
		return nil // not an editable install, or not one we can follow: the record above stands
	}
	u, err := url.Parse(du.URL)
	if err != nil || u.Scheme != "file" {
		return nil
	}
	files := 0
	err = filepath.WalkDir(u.Path, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if n := d.Name(); n == "__pycache__" || n == ".git" || n == ".venv" || n == "tests" {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(p, ".py") {
			return nil
		}
		files++
		if files > maxEngineSourceFiles {
			return errors.New("too many source files")
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		field("src", p, strconv.FormatInt(info.Size(), 10), strconv.FormatInt(info.ModTime().UnixNano(), 10))
		return nil
	})
	if err != nil {
		return fmt.Errorf("read the sources of the editable engine: %w", err)
	}
	return nil
}
