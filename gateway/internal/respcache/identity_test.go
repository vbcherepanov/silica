package respcache

import (
	"errors"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type fakeSource struct{ st ModelState }

func (f *fakeSource) ModelState(string) (ModelState, error) { return f.st, nil }

func fixedEngine(id string) EngineIdentity { return func(string) (string, error) { return id, nil } }

func TestIdentityTracksFilesEngineAndRegistration(t *testing.T) {
	models := t.TempDir()
	writeFiles(t, models, map[string]string{"config.json": "{}", "w.safetensors": "1"})
	src := &fakeSource{st: ModelState{ID: "m", Path: models, Options: []byte(`{"a":1}`), Interpreter: "py", Generation: 1}}
	ids := NewIdentities(src, "gw-1", fixedEngine("engine-1"))
	base, err := ids.Resolve("m")
	if err != nil {
		t.Fatal(err)
	}
	if again, _ := ids.Resolve("m"); again != base {
		t.Fatal("identity is not stable")
	}
	if base.Options != `{"a":1}` || base.ID != "m" {
		t.Fatalf("%+v", base)
	}
	if other, _ := NewIdentities(src, "gw-2", fixedEngine("engine-1")).Resolve("m"); other.Fingerprint == base.Fingerprint {
		t.Fatal("the gateway version is not covered")
	}
	// The installed engine is read before anything runs, so a fresh process with a changed engine misses at once.
	if other, _ := NewIdentities(src, "gw-1", fixedEngine("engine-2")).Resolve("m"); other.Fingerprint == base.Fingerprint {
		t.Fatal("the installed engine is not covered")
	}
	if same, _ := NewIdentities(src, "gw-1", fixedEngine("engine-1")).Resolve("m"); same.Fingerprint != base.Fingerprint {
		t.Fatal("a fresh process with the same engine must resolve to the same identity")
	}

	// The fingerprint is cached per model until the model table changes.
	writeFiles(t, models, map[string]string{"config.json": `{"changed":true}`})
	if cached, _ := ids.Resolve("m"); cached.Fingerprint != base.Fingerprint {
		t.Fatal("the fingerprint was recomputed without a registration change")
	}
	src.st.Generation++
	fresh, _ := ids.Resolve("m")
	if fresh.Fingerprint == base.Fingerprint {
		t.Fatal("a rescan must recompute the fingerprint")
	}
	src.st.Path = filepath.Join(models, "missing")
	if _, err := ids.Resolve("m"); err == nil {
		t.Fatal("a model that cannot be fingerprinted must bypass the cache")
	}
}

func TestIdentityBypassesWhenTheEngineCannotBeRead(t *testing.T) {
	models := t.TempDir()
	writeFiles(t, models, map[string]string{"config.json": "{}"})
	src := &fakeSource{st: ModelState{ID: "m", Path: models, Interpreter: "py", Generation: 1}}
	broken := func(string) (string, error) { return "", errors.New("no engine") }
	if _, err := NewIdentities(src, "gw", broken).Resolve("m"); err == nil {
		t.Fatal("an unknown engine must bypass the cache")
	}
}

func TestFingerprintComputationIsShared(t *testing.T) {
	models := t.TempDir()
	writeFiles(t, models, map[string]string{"config.json": "{}"})
	src := &fakeSource{st: ModelState{ID: "m", Path: models, Interpreter: "py", Generation: 1}}
	var calls atomic.Int32
	release := make(chan struct{})
	ids := NewIdentities(src, "gw", func(string) (string, error) {
		calls.Add(1)
		<-release
		return "e", nil
	})
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			if _, err := ids.Resolve("m"); err != nil {
				t.Error(err)
			}
		})
	}
	time.Sleep(50 * time.Millisecond)
	close(release)
	wg.Wait()
	if n := calls.Load(); n != 1 {
		t.Fatalf("the fingerprint was computed %d times for concurrent requests", n)
	}
}

func fakeEnvironment(t *testing.T, record string) (python string, site string) {
	t.Helper()
	root := t.TempDir()
	if err := os.MkdirAll(filepath.Join(root, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	python = filepath.Join(root, "bin", "python3")
	if err := os.WriteFile(python, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	site = filepath.Join(root, "lib", "python3.12", "site-packages")
	writeFiles(t, site, map[string]string{
		"silica_engine-0.2.3.dist-info/METADATA": "Name: silica-engine\nVersion: 0.2.3\n",
		"silica_engine-0.2.3.dist-info/RECORD":   record,
		"mlx-0.30.0.dist-info/METADATA":          "Name: mlx\n",
	})
	return python, site
}

func TestInstalledEngineChangesWithTheInstallation(t *testing.T) {
	python, site := fakeEnvironment(t, "silica_engine/a.py,sha256=aaa,10\n")
	base, err := InstalledEngine(python)
	if err != nil {
		t.Fatal(err)
	}
	if again, _ := InstalledEngine(python); again != base {
		t.Fatal("the engine identity is not stable")
	}
	t.Run("engine files", func(t *testing.T) {
		writeFiles(t, site, map[string]string{"silica_engine-0.2.3.dist-info/RECORD": "silica_engine/a.py,sha256=bbb,10\n"})
		if got, _ := InstalledEngine(python); got == base {
			t.Fatal("a changed engine record is not covered")
		}
	})
	t.Run("a library of the environment", func(t *testing.T) {
		python2, site2 := fakeEnvironment(t, "silica_engine/a.py,sha256=aaa,10\n")
		a, _ := InstalledEngine(python2)
		if err := os.Rename(filepath.Join(site2, "mlx-0.30.0.dist-info"), filepath.Join(site2, "mlx-0.31.0.dist-info")); err != nil {
			t.Fatal(err)
		}
		if b, _ := InstalledEngine(python2); b == a {
			t.Fatal("an upgraded library is not covered")
		}
	})
	t.Run("an editable install follows its sources", func(t *testing.T) {
		python3, site3 := fakeEnvironment(t, "__editable__.pth,sha256=x,1\n")
		src := t.TempDir()
		writeFiles(t, src, map[string]string{"silica_engine/a.py": "x = 1\n"})
		writeFiles(t, site3, map[string]string{"silica_engine-0.2.3.dist-info/direct_url.json": `{"url":"file://` + src + `","dir_info":{"editable":true}}`})
		a, err := InstalledEngine(python3)
		if err != nil {
			t.Fatal(err)
		}
		writeFiles(t, src, map[string]string{"silica_engine/a.py": "x = 22222\n"})
		if b, _ := InstalledEngine(python3); b == a {
			t.Fatal("an edited source of an editable engine is not covered")
		}
	})
	t.Run("not installed", func(t *testing.T) {
		python4, site4 := fakeEnvironment(t, "")
		if err := os.RemoveAll(filepath.Join(site4, "silica_engine-0.2.3.dist-info")); err != nil {
			t.Fatal(err)
		}
		if _, err := InstalledEngine(python4); err == nil {
			t.Fatal("an interpreter without the engine must bypass the cache")
		}
		if _, err := InstalledEngine(""); err == nil {
			t.Fatal("no interpreter must bypass the cache")
		}
	})
}
