package respcache

import (
	"bytes"
	"context"
	"errors"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
)

const testGiB = int64(1) << 30

func roomyDisk(string) (sysinfo.DiskSpace, error) {
	return sysinfo.DiskSpace{TotalBytes: 100 * testGiB, FreeBytes: 90 * testGiB}, nil
}

func digestOf(t *testing.T, build func(*Builder)) Digest {
	t.Helper()
	b := NewBuilder(KindChat)
	build(b)
	d, err := b.Sum()
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestDigestIsStableAndSensitive(t *testing.T) {
	base := func(b *Builder) {
		b.Str("prompt", "hi").Int("n", 1).Bool("logprobs", false).OptFloat("temperature", ptr(0.0)).Content("image", []byte("png"))
		b.JSON("tools", []byte(`{"b":1,"a":[1,2]}`))
	}
	d := digestOf(t, base)
	if d != digestOf(t, base) {
		t.Fatal("digest is not stable")
	}
	if d != digestOf(t, func(b *Builder) {
		b.Str("prompt", "hi").Int("n", 1).Bool("logprobs", false).OptFloat("temperature", ptr(0.0)).Content("image", []byte("png"))
		b.JSON("tools", []byte(`{ "a": [1, 2], "b": 1 }`))
	}) {
		t.Fatal("JSON key order and spaces must not change the digest")
	}
	variants := map[string]func(*Builder){
		"prompt": func(b *Builder) {
			b.Str("prompt", "hi!").Int("n", 1).Bool("logprobs", false).OptFloat("temperature", ptr(0.0)).Content("image", []byte("png")).JSON("tools", []byte(`{"b":1,"a":[1,2]}`))
		},
		"n": func(b *Builder) {
			b.Str("prompt", "hi").Int("n", 2).Bool("logprobs", false).OptFloat("temperature", ptr(0.0)).Content("image", []byte("png")).JSON("tools", []byte(`{"b":1,"a":[1,2]}`))
		},
		"unset": func(b *Builder) {
			b.Str("prompt", "hi").Int("n", 1).Bool("logprobs", false).OptFloat("temperature", nil).Content("image", []byte("png")).JSON("tools", []byte(`{"b":1,"a":[1,2]}`))
		},
		"media": func(b *Builder) {
			b.Str("prompt", "hi").Int("n", 1).Bool("logprobs", false).OptFloat("temperature", ptr(0.0)).Content("image", []byte("png2")).JSON("tools", []byte(`{"b":1,"a":[1,2]}`))
		},
		"tools": func(b *Builder) {
			b.Str("prompt", "hi").Int("n", 1).Bool("logprobs", false).OptFloat("temperature", ptr(0.0)).Content("image", []byte("png")).JSON("tools", []byte(`{"b":2,"a":[1,2]}`))
		},
		"field": func(b *Builder) {
			b.Str("prompt", "hi").Int("n", 1).Bool("logprobs", false).OptFloat("temperature", ptr(0.0)).Content("img", []byte("png")).JSON("tools", []byte(`{"b":1,"a":[1,2]}`))
		},
		"boolean": func(b *Builder) {
			b.Str("prompt", "hi").Int("n", 1).Bool("logprobs", true).OptFloat("temperature", ptr(0.0)).Content("image", []byte("png")).JSON("tools", []byte(`{"b":1,"a":[1,2]}`))
		},
	}
	for name, v := range variants {
		if digestOf(t, v) == d {
			t.Errorf("%s did not change the digest", name)
		}
	}
	// Fields that run together must not collide.
	if digestOf(t, func(b *Builder) { b.Str("a", "xy").Str("b", "z") }) == digestOf(t, func(b *Builder) { b.Str("a", "x").Str("b", "yz") }) {
		t.Fatal("length prefixes are missing")
	}
	if NewBuilder(KindChat).Str("a", "x"); digestOf(t, func(b *Builder) { b.Str("a", "x") }) == func() Digest {
		b := NewBuilder(KindCompletions)
		b.Str("a", "x")
		d, _ := b.Sum()
		return d
	}() {
		t.Fatal("the kind is part of the digest")
	}
}

func ptr[T any](v T) *T { return &v }

func TestComposeSeparatesModelsTokensAndFingerprints(t *testing.T) {
	d := digestOf(t, func(b *Builder) { b.Str("p", "x") })
	m := ModelIdentity{ID: "m", Fingerprint: "f1", Options: "{}"}
	k := Compose(KindChat, d, m, "")
	same := Compose(KindChat, d, m, "")
	if k != same {
		t.Fatal("key is not stable")
	}
	for name, other := range map[string]Key{
		"kind":        Compose(KindCompletions, d, m, ""),
		"model":       Compose(KindChat, d, ModelIdentity{ID: "n", Fingerprint: "f1", Options: "{}"}, ""),
		"fingerprint": Compose(KindChat, d, ModelIdentity{ID: "m", Fingerprint: "f2", Options: "{}"}, ""),
		"options":     Compose(KindChat, d, ModelIdentity{ID: "m", Fingerprint: "f1", Options: `{"x":1}`}, ""),
		"token":       Compose(KindChat, d, m, "tk_1"),
	} {
		if other == k {
			t.Errorf("%s did not change the key", name)
		}
	}
	if parsed, ok := ParseKey(k.String()); !ok || parsed != k {
		t.Fatal("key does not round-trip")
	}
}

func writeFiles(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	for name, data := range files {
		p := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func TestFingerprintCoversTheFilesThatDecideTheOutput(t *testing.T) {
	dir := t.TempDir()
	writeFiles(t, dir, map[string]string{
		"config.json": "{}", "tokenizer.json": "t", "tokenizer_config.json": "tc", "chat_template.jinja": "tpl",
		"generation_config.json": "g", "model.safetensors": "weights", "sub/shard.safetensors": "more", "README.md": "docs",
	})
	base, err := Fingerprint(dir)
	if err != nil {
		t.Fatal(err)
	}
	if again, _ := Fingerprint(dir); again != base {
		t.Fatal("fingerprint is not stable")
	}
	writeFiles(t, dir, map[string]string{"README.md": "other docs"})
	if got, _ := Fingerprint(dir); got != base {
		t.Fatal("a file that does not decide the output changed the fingerprint")
	}
	for _, name := range []string{"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"} {
		t.Run(name, func(t *testing.T) {
			p := filepath.Join(dir, name)
			old, _ := os.ReadFile(p)
			t.Cleanup(func() { _ = os.WriteFile(p, old, 0o644) })
			writeFiles(t, dir, map[string]string{name: "changed content"})
			if got, _ := Fingerprint(dir); got == base {
				t.Fatalf("%s is not covered", name)
			}
		})
	}
	t.Run("weights by size", func(t *testing.T) {
		p := filepath.Join(dir, "sub/shard.safetensors")
		t.Cleanup(func() { _ = os.WriteFile(p, []byte("more"), 0o644) })
		writeFiles(t, dir, map[string]string{"sub/shard.safetensors": "much more"})
		if got, _ := Fingerprint(dir); got == base {
			t.Fatal("a changed weight file is not covered")
		}
	})
	t.Run("weights by mtime", func(t *testing.T) {
		p := filepath.Join(dir, "model.safetensors")
		if err := os.Chtimes(p, time.Unix(1, 0), time.Unix(1, 0)); err != nil {
			t.Fatal(err)
		}
		if got, _ := Fingerprint(dir); got == base {
			t.Fatal("mtime of a weight file is not covered")
		}
	})
	t.Run("a new weight file", func(t *testing.T) {
		writeFiles(t, dir, map[string]string{"extra.gguf": "x"})
		if got, _ := Fingerprint(dir); got == base {
			t.Fatal("a new weight file is not covered")
		}
	})
	t.Run("a symlinked weight directory is followed", func(t *testing.T) {
		source := t.TempDir()
		writeFiles(t, source, map[string]string{"w.safetensors": "1", "config.json": "{}"})
		link := t.TempDir()
		if err := os.Symlink(source, filepath.Join(link, "m")); err != nil {
			t.Fatal(err)
		}
		a, err := Fingerprint(link)
		if err != nil {
			t.Fatal(err)
		}
		writeFiles(t, source, map[string]string{"w.safetensors": "22"})
		if b, _ := Fingerprint(link); b == a {
			t.Fatal("the symlink was not followed")
		}
	})
	t.Run("no directory", func(t *testing.T) {
		if _, err := Fingerprint(filepath.Join(dir, "missing")); err == nil {
			t.Fatal("expected an error")
		}
	})
}

type clock struct {
	mu sync.Mutex
	t  time.Time
}

func (c *clock) now() time.Time { c.mu.Lock(); defer c.mu.Unlock(); return c.t }
func (c *clock) advance(d time.Duration) {
	c.mu.Lock()
	c.t = c.t.Add(d)
	c.mu.Unlock()
}

type recorder struct {
	mu        sync.Mutex
	evictions map[string]int
	results   map[string]int
}

func newRecorder() *recorder {
	return &recorder{evictions: map[string]int{}, results: map[string]int{}}
}

func (r *recorder) CacheEvicted(_ Kind, reason string) {
	r.mu.Lock()
	r.evictions[reason]++
	r.mu.Unlock()
}
func (r *recorder) CacheSize(int64, int) {}
func (r *recorder) CacheRequest(_ Kind, result string) {
	r.mu.Lock()
	r.results[result]++
	r.mu.Unlock()
}
func (r *recorder) CacheLookup(time.Duration) {}
func (r *recorder) count(reason string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.evictions[reason]
}
func (r *recorder) result(res string) int { r.mu.Lock(); defer r.mu.Unlock(); return r.results[res] }

func keyN(n byte) Key { return Compose(KindChat, Digest{n}, ModelIdentity{ID: "m"}, "") }

func openTestStore(t *testing.T, dir string, lim Limits, clk *clock, rec StoreObserver) *Store {
	t.Helper()
	if lim.TTL == 0 {
		lim.TTL = time.Hour
	}
	s, err := OpenStore(StoreOptions{Dir: dir, Limits: func() Limits { return lim }, Disk: roomyDisk, Now: clk.now, Log: slog.New(slog.DiscardHandler), Observer: rec})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	waitScanned(t, s)
	return s
}

func waitScanned(t *testing.T, s *Store) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for s.Scanning() {
		if time.Now().After(deadline) {
			t.Fatal("the scan did not finish")
		}
		time.Sleep(time.Millisecond)
	}
}

func put(t *testing.T, s *Store, k Key, model string, payload []byte, _ time.Duration) error {
	t.Helper()
	w, err := s.Begin(KindChat, model)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write(payload); err != nil {
		w.Abort()
		return err
	}
	return w.Commit(k, map[string]int{"n": len(payload)}, 0)
}

func readAll(t *testing.T, s *Store, k Key) ([]byte, bool) {
	t.Helper()
	e, ok := s.Get(k, 0)
	if !ok {
		return nil, false
	}
	defer e.Close()
	b, err := io.ReadAll(e.Payload())
	if err != nil {
		t.Fatal(err)
	}
	return b, true
}

func TestStoreRoundTripPermissionsAndRestart(t *testing.T) {
	dir := t.TempDir()
	clk := &clock{t: time.Unix(1_000_000, 0)}
	s := openTestStore(t, dir, Limits{MaxBytes: 1 << 20}, clk, nil)
	if err := put(t, s, keyN(1), "m", []byte("answer"), time.Hour); err != nil {
		t.Fatal(err)
	}
	if got, ok := readAll(t, s, keyN(1)); !ok || string(got) != "answer" {
		t.Fatalf("%q %v", got, ok)
	}
	st, err := os.Stat(s.Dir())
	if err != nil || st.Mode().Perm() != 0o700 {
		t.Fatalf("dir mode: %v %v", st, err)
	}
	var files []string
	_ = filepath.Walk(s.Dir(), func(p string, info os.FileInfo, err error) error {
		if err == nil && !info.IsDir() && filepath.Base(p) != lockFileName {
			files = append(files, p)
			if info.Mode().Perm() != 0o600 {
				t.Errorf("%s mode %v", p, info.Mode())
			}
		}
		return nil
	})
	if len(files) != 1 || filepath.Base(files[0]) != keyN(1).String()+".rce" {
		t.Fatalf("files %v: names must be the hash only", files)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	again := openTestStore(t, dir, Limits{MaxBytes: 1 << 20}, clk, nil)
	if got, ok := readAll(t, again, keyN(1)); !ok || string(got) != "answer" {
		t.Fatalf("after restart: %q %v", got, ok)
	}
	if again.Stats().Entries != 1 {
		t.Fatalf("%+v", again.Stats())
	}
}

func TestStoreTTL(t *testing.T) {
	clk := &clock{t: time.Unix(1_000_000, 0)}
	rec := newRecorder()
	s := openTestStore(t, t.TempDir(), Limits{MaxBytes: 1 << 20, TTL: time.Minute}, clk, rec)
	if err := put(t, s, keyN(1), "m", []byte("x"), 0); err != nil {
		t.Fatal(err)
	}
	clk.advance(2 * time.Minute)
	if _, ok := readAll(t, s, keyN(1)); ok {
		t.Fatal("an expired entry was served")
	}
	if rec.count(EvictTTL) != 1 || s.Stats().Entries != 0 {
		t.Fatalf("ttl evictions=%d stats=%+v", rec.count(EvictTTL), s.Stats())
	}
	if err := put(t, s, keyN(2), "m", []byte("y"), time.Minute); err != nil {
		t.Fatal(err)
	}
	clk.advance(2 * time.Minute)
	if n := s.Sweep(); n != 1 || s.Stats().Entries != 0 {
		t.Fatalf("sweep removed %d", n)
	}
}

func TestStoreCapsAndLRUEviction(t *testing.T) {
	clk := &clock{t: time.Unix(1_000_000, 0)}
	rec := newRecorder()
	s := openTestStore(t, t.TempDir(), Limits{MaxBytes: 1 << 10, MaxEntryBytes: 400}, clk, rec)
	blob := bytes.Repeat([]byte("a"), 300)
	for i := byte(1); i <= 2; i++ {
		clk.advance(time.Second)
		if err := put(t, s, keyN(i), "m", blob, time.Hour); err != nil {
			t.Fatal(err)
		}
	}
	clk.advance(time.Second)
	if _, ok := readAll(t, s, keyN(1)); !ok { // 1 is now more recent than 2
		t.Fatal("entry 1 missing")
	}
	clk.advance(time.Second)
	if err := put(t, s, keyN(3), "m", blob, time.Hour); err != nil {
		t.Fatal(err)
	}
	clk.advance(time.Second)
	if err := put(t, s, keyN(4), "m", blob, time.Hour); err != nil {
		t.Fatal(err)
	}
	if _, ok := readAll(t, s, keyN(2)); ok {
		t.Fatal("the least recently used entry survived")
	}
	if _, ok := readAll(t, s, keyN(4)); !ok {
		t.Fatal("the newest entry is missing")
	}
	if rec.count(EvictSize) == 0 {
		t.Fatal("no size eviction was counted")
	}
	if st := s.Stats(); st.Bytes > 1<<10 {
		t.Fatalf("over the cap: %+v", st)
	}
	if err := put(t, s, keyN(5), "m", bytes.Repeat([]byte("b"), 500), time.Hour); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("an entry over max_entry_bytes: %v", err)
	}
	if _, ok := readAll(t, s, keyN(5)); ok {
		t.Fatal("a refused entry is visible")
	}
}

func openWithDisk(t *testing.T, dir string, lim Limits, disk func(string) (sysinfo.DiskSpace, error)) *Store {
	t.Helper()
	if lim.TTL == 0 {
		lim.TTL = time.Hour
	}
	s, err := OpenStore(StoreOptions{Dir: dir, Limits: func() Limits { return lim }, Disk: disk, Now: (&clock{t: time.Unix(1_000_000, 0)}).now, Log: slog.New(slog.DiscardHandler)})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	waitScanned(t, s)
	return s
}

func TestStoreKeepsTheFreeSpaceReserveWithoutEmptyingTheCache(t *testing.T) {
	var free atomic.Int64
	free.Store(900_000)
	disk := func(string) (sysinfo.DiskSpace, error) {
		return sysinfo.DiskSpace{TotalBytes: 1_000_000, FreeBytes: free.Load()}, nil
	}
	s := openWithDisk(t, t.TempDir(), Limits{MaxBytes: 1 << 20}, disk)
	for i := byte(1); i <= 3; i++ {
		if err := put(t, s, keyN(i), "m", bytes.Repeat([]byte("a"), 100), 0); err != nil {
			t.Fatal(err)
		}
	}
	// Other files fill the volume: even with the whole cache gone it would stay under the 10% reserve.
	free.Store(1000)
	if err := put(t, s, keyN(4), "m", bytes.Repeat([]byte("a"), 50), 0); !errors.Is(err, ErrNoSpace) {
		t.Fatalf("the reserve was not kept: %v", err)
	}
	if st := s.Stats(); st.Entries != 3 {
		t.Fatalf("a refused commit must not wipe the cache: %+v", st)
	}
	// When evicting helps, only as much as needed goes: the volume is 100 bytes under its reserve.
	free.Store(99_900)
	if err := put(t, s, keyN(5), "m", []byte("b"), 0); err != nil {
		t.Fatal(err)
	}
	if st := s.Stats(); st.Entries != 3 { // one of the three went, the new one came
		t.Fatalf("only as much as needed may be evicted: %+v", st)
	}
	if _, ok := readAll(t, s, keyN(1)); ok {
		t.Fatal("the least recently used entry should have gone")
	}
}

func TestStoreFailsClosedWhenTheVolumeCannotBeRead(t *testing.T) {
	unreadable := func(string) (sysinfo.DiskSpace, error) { return sysinfo.DiskSpace{}, errors.New("no volume") }
	s := openWithDisk(t, t.TempDir(), Limits{MaxBytes: 1 << 20}, unreadable)
	if err := put(t, s, keyN(1), "m", []byte("x"), 0); err == nil {
		t.Fatal("an unreadable volume must fail closed")
	}
}

func TestStoreRefusedReplacementKeepsTheOldAnswer(t *testing.T) {
	clk := &clock{t: time.Unix(1_000_000, 0)}
	s := openTestStore(t, t.TempDir(), Limits{MaxBytes: 1 << 10, MaxEntryBytes: 600}, clk, nil)
	if err := put(t, s, keyN(1), "m", []byte("old answer"), 0); err != nil {
		t.Fatal(err)
	}
	if err := put(t, s, keyN(1), "m", bytes.Repeat([]byte("n"), 700), 0); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("%v", err)
	}
	if got, ok := readAll(t, s, keyN(1)); !ok || string(got) != "old answer" {
		t.Fatalf("a failed refresh deleted the previous entry: %q %v", got, ok)
	}
	if err := put(t, s, keyN(1), "m", []byte("new answer"), 0); err != nil {
		t.Fatal(err)
	}
	if got, _ := readAll(t, s, keyN(1)); string(got) != "new answer" || s.Stats().Entries != 1 {
		t.Fatalf("%q %+v", got, s.Stats())
	}
}

func TestStoreAppliesTheTTLInForceAtLookup(t *testing.T) {
	clk := &clock{t: time.Unix(1_000_000, 0)}
	var ttl atomic.Int64
	ttl.Store(int64(time.Hour))
	s, err := OpenStore(StoreOptions{Dir: t.TempDir(), Limits: func() Limits { return Limits{MaxBytes: 1 << 20, TTL: time.Duration(ttl.Load())} }, Disk: roomyDisk, Now: clk.now})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	waitScanned(t, s)
	if err := put(t, s, keyN(1), "m", []byte("x"), 0); err != nil {
		t.Fatal(err)
	}
	clk.advance(10 * time.Minute)
	if _, ok := readAll(t, s, keyN(1)); !ok {
		t.Fatal("entry should still be served")
	}
	ttl.Store(int64(time.Minute)) // lowered through the admin API
	if _, ok := readAll(t, s, keyN(1)); ok {
		t.Fatal("an entry older than the lowered ttl was served")
	}
	if _, ok := func() (*Entry, bool) { return s.Get(keyN(1), time.Hour) }(); ok {
		t.Fatal("the entry was dropped and must not come back")
	}
}

func TestStoreKeepsWhatARuleGaveALongerLifeInTheSweep(t *testing.T) {
	clk := &clock{t: time.Unix(1_000_000, 0)}
	s := openTestStore(t, t.TempDir(), Limits{MaxBytes: 1 << 20, TTL: time.Minute}, clk, nil)
	w, err := s.Begin(KindChat, "m")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := w.Write([]byte("x")); err != nil {
		t.Fatal(err)
	}
	if err := w.Commit(keyN(1), nil, time.Hour); err != nil {
		t.Fatal(err)
	}
	if err := put(t, s, keyN(2), "m", []byte("y"), 0); err != nil {
		t.Fatal(err)
	}
	clk.advance(10 * time.Minute)
	if n := s.Sweep(); n != 1 {
		t.Fatalf("sweep removed %d, want only the entry without a longer rule ttl", n)
	}
	if _, ok := s.Get(keyN(1), time.Hour); !ok {
		t.Fatal("the entry a rule gave an hour was swept after ten minutes")
	}
}

func TestStoreDoesNotTouchADirectoryItDoesNotOwnAndExcludesASecondProcess(t *testing.T) {
	root := t.TempDir()
	if err := os.Chmod(root, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "user-file.txt"), []byte("mine"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "tmp"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "tmp", "x.part"), []byte("not ours"), 0o644); err != nil {
		t.Fatal(err)
	}
	s := openTestStore(t, root, Limits{MaxBytes: 1 << 20}, &clock{t: time.Unix(1, 0)}, nil)
	if st, _ := os.Stat(root); st.Mode().Perm() != 0o755 {
		t.Fatalf("the mode of a directory the user gave was changed: %v", st.Mode())
	}
	if _, err := os.Stat(filepath.Join(root, "user-file.txt")); err != nil {
		t.Fatal("a user file was touched")
	}
	if _, err := os.Stat(filepath.Join(root, "tmp", "x.part")); err != nil {
		t.Fatal("a file outside the cache's own directory was deleted")
	}
	if _, err := OpenStore(StoreOptions{Dir: root, Disk: roomyDisk}); !errors.Is(err, ErrLocked) {
		t.Fatalf("a second opener must be refused: %v", err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	second, err := OpenStore(StoreOptions{Dir: root, Disk: roomyDisk})
	if err != nil {
		t.Fatalf("the lock must be released on close: %v", err)
	}
	if err := second.Close(); err != nil {
		t.Fatal(err)
	}
}

func TestStoreLookupsMissWhileScanning(t *testing.T) {
	dir := t.TempDir()
	s := openTestStore(t, dir, Limits{MaxBytes: 1 << 20}, &clock{t: time.Unix(1_000_000, 0)}, nil)
	if err := put(t, s, keyN(1), "m", []byte("x"), 0); err != nil {
		t.Fatal(err)
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	again, err := OpenStore(StoreOptions{Dir: dir, Limits: func() Limits { return Limits{MaxBytes: 1 << 20, TTL: time.Hour} }, Disk: roomyDisk, Now: (&clock{t: time.Unix(1_000_000, 0)}).now})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = again.Close() })
	again.scanning.Store(true) // as if the scan were still running
	if _, ok := again.Get(keyN(1), 0); ok {
		t.Fatal("a lookup must miss while the directory is being indexed")
	}
	if _, err := again.Begin(KindChat, "m"); !errors.Is(err, ErrScanning) {
		t.Fatalf("nothing is stored while scanning: %v", err)
	}
	if !again.Stats().Scanning {
		t.Fatal("stats must say scanning")
	}
	again.scanning.Store(false)
	waitScanned(t, again)
}

func TestStoreRejectsAPayloadThatDoesNotMatchItsChecksum(t *testing.T) {
	clk := &clock{t: time.Unix(1_000_000, 0)}
	rec := newRecorder()
	s := openTestStore(t, t.TempDir(), Limits{MaxBytes: 1 << 20}, clk, rec)
	if err := put(t, s, keyN(1), "m", []byte("0123456789"), 0); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(s.Dir(), keyN(1).String()[:2], keyN(1).String()+".rce")
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	raw[3] ^= 0xff // one payload byte flipped under an intact header and trailer
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, ok := readAll(t, s, keyN(1)); ok {
		t.Fatal("a damaged payload was served")
	}
	if st := s.Stats(); st.Entries != 0 || st.Corrupt != 1 || rec.count(EvictCorrupt) != 1 {
		t.Fatalf("a damaged entry must be dropped and counted: %+v %d", st, rec.count(EvictCorrupt))
	}
	if _, err := os.Stat(path); !os.IsNotExist(err) {
		t.Fatal("the damaged file was not removed")
	}
}

func TestStoreDropsCorruptEntriesAtStartAndOnRead(t *testing.T) {
	dir := t.TempDir()
	clk := &clock{t: time.Unix(1_000_000, 0)}
	s := openTestStore(t, dir, Limits{MaxBytes: 1 << 20}, clk, nil)
	for i := byte(1); i <= 3; i++ {
		if err := put(t, s, keyN(i), "m", []byte("payload-payload"), time.Hour); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.Close(); err != nil {
		t.Fatal(err)
	}
	path := func(k Key) string { return filepath.Join(s.Dir(), k.String()[:2], k.String()+".rce") }
	if err := os.WriteFile(path(keyN(1)), []byte("garbage"), 0o600); err != nil { // bad trailer
		t.Fatal(err)
	}
	raw, err := os.ReadFile(path(keyN(2)))
	if err != nil {
		t.Fatal(err)
	}
	raw[0] ^= 0xff // flipped payload byte under a valid trailer is caught by the checksum
	if err := os.WriteFile(path(keyN(2)), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(s.Dir(), "tmp", "x.part"), []byte("half"), 0o600); err != nil {
		t.Fatal(err)
	}
	again := openTestStore(t, dir, Limits{MaxBytes: 1 << 20}, clk, nil)
	if _, ok := readAll(t, again, keyN(1)); ok {
		t.Fatal("a corrupt entry was served")
	}
	if _, ok := readAll(t, again, keyN(2)); ok {
		t.Fatal("an entry with a damaged payload was served")
	}
	if _, ok := readAll(t, again, keyN(3)); !ok {
		t.Fatal("a good entry was lost")
	}
	if _, err := os.Stat(path(keyN(1))); !os.IsNotExist(err) {
		t.Fatal("the corrupt file was not removed")
	}
	if _, err := os.Stat(filepath.Join(s.Dir(), "tmp", "x.part")); !os.IsNotExist(err) {
		t.Fatal("an unfinished write survived the restart")
	}
	if again.Stats().Corrupt == 0 {
		t.Fatalf("corrupt entries were not counted: %+v", again.Stats())
	}
}

func TestStoreAbortLeavesNothing(t *testing.T) {
	dir := t.TempDir()
	s := openTestStore(t, dir, Limits{MaxBytes: 1 << 20}, &clock{t: time.Unix(1, 0)}, nil)
	w, err := s.Begin(KindChat, "m")
	if err != nil {
		t.Fatal(err)
	}
	_, _ = w.Write([]byte("half"))
	w.Abort()
	if s.Stats().Entries != 0 {
		t.Fatal("an aborted write is visible")
	}
	if left, _ := filepath.Glob(filepath.Join(dir, "tmp", "*")); len(left) != 0 {
		t.Fatalf("leftovers: %v", left)
	}
}

func newTestCache(t *testing.T, mod func(*Settings), rec *recorder) *Cache {
	t.Helper()
	if rec == nil {
		rec = newRecorder()
	}
	s := FromConfig(config.ResponseCache{Enabled: true, Scope: config.ResponseCacheScopeShared, TTL: time.Hour, MaxEntryBytes: 1 << 20, MaxBytes: 1 << 24, Kinds: allKinds()})
	if mod != nil {
		mod(&s)
	}
	c, err := New(Options{Dir: filepath.Join(t.TempDir(), "rc"), Settings: s, Disk: roomyDisk, Log: slog.New(slog.DiscardHandler), Observer: rec})
	if err != nil {
		t.Fatal(err)
	}
	waitReady(t, c)
	t.Cleanup(c.Close)
	return c
}

func waitReady(t *testing.T, c *Cache) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for c.Stats().Scanning {
		if time.Now().After(deadline) {
			t.Fatal("the scan did not finish")
		}
		time.Sleep(time.Millisecond)
	}
}

func allKinds() config.ResponseCacheKinds {
	return config.ResponseCacheKinds{Chat: true, Completions: true, Embeddings: true, Rerank: true, Transcriptions: true, Speech: true, Images: true}
}

func TestPlan(t *testing.T) {
	yes, no := true, false
	cases := []struct {
		name     string
		mod      func(*Settings)
		req      Request
		eligible bool
		bypass   bool
		zero     bool
	}{
		{"deterministic", nil, Request{Kind: KindChat, Deterministic: true}, true, false, false},
		{"sampled", nil, Request{Kind: KindChat}, false, true, false},
		{"sampled, global", func(s *Settings) { s.AllowSampled = true }, Request{Kind: KindChat}, true, false, false},
		{"sampled, rule", nil, Request{Kind: KindChat, Rule: RuleOptions{AllowSampled: &yes}}, true, false, false},
		{"sampled, rule forbids", func(s *Settings) { s.AllowSampled = true }, Request{Kind: KindChat, Rule: RuleOptions{AllowSampled: &no}}, false, true, false},
		{"never wins", func(s *Settings) { s.AllowSampled = true }, Request{Kind: KindImages, Never: true}, false, true, false},
		{"no-store", nil, Request{Kind: KindChat, Deterministic: true, Mode: ModeNoStore}, false, true, false},
		{"kind off", func(s *Settings) { s.Kinds[KindChat] = false }, Request{Kind: KindChat, Deterministic: true}, false, true, false},
		{"rule disables", nil, Request{Kind: KindChat, Deterministic: true, Rule: RuleOptions{Enabled: &no}}, false, false, true},
		{"rule cannot switch a cache that is off on", func(s *Settings) { s.Enabled = false }, Request{Kind: KindChat, Deterministic: true, Rule: RuleOptions{Enabled: &yes}}, false, false, true},
		{"cache off", func(s *Settings) { s.Enabled = false }, Request{Kind: KindChat, Deterministic: true}, false, false, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			p := newTestCache(t, c.mod, nil).Plan(c.req)
			if p.Eligible != c.eligible || p.Bypass != c.bypass || (p == Plan{}) != c.zero {
				t.Fatalf("%+v", p)
			}
		})
	}
	t.Run("rule ttl", func(t *testing.T) {
		p := newTestCache(t, nil, nil).Plan(Request{Kind: KindChat, Deterministic: true, Rule: RuleOptions{TTL: time.Minute}})
		if p.TTL != time.Minute {
			t.Fatalf("%+v", p)
		}
	})
}

func lookup(_ *Cache, k Key, mode Mode) Lookup {
	return Lookup{Kind: KindChat, Key: k, Plan: Plan{Eligible: true, TTL: time.Hour, Mode: mode}}
}

func TestFindStoresAndHits(t *testing.T) {
	rec := newRecorder()
	c := newTestCache(t, nil, rec)
	hit, slot, err := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault))
	if err != nil || hit != nil || slot == nil {
		t.Fatalf("%v %v %v", hit, slot, err)
	}
	if err := slot.Put("m", map[string]int{"a": 1}, []byte("body")); err != nil {
		t.Fatal(err)
	}
	slot.Close()
	hit, slot, err = c.Find(context.Background(), lookup(c, keyN(1), ModeDefault))
	if err != nil || hit == nil || slot != nil {
		t.Fatalf("%v %v %v", hit, slot, err)
	}
	defer hit.Close()
	if b, _ := io.ReadAll(hit.Payload()); string(b) != "body" {
		t.Fatalf("%q", b)
	}
	if rec.result(ResultStored) != 1 || rec.result(ResultHit) != 0 || rec.result(ResultMiss) != 0 {
		t.Fatalf("the lookup outcome is counted by the caller, once per request: %+v", rec.results)
	}
	// refresh ignores the stored answer but may replace it.
	hit2, slot2, err := c.Find(context.Background(), lookup(c, keyN(1), ModeRefresh))
	if err != nil || hit2 != nil || slot2 == nil {
		t.Fatalf("refresh: %v %v %v", hit2, slot2, err)
	}
	slot2.Close()
}

func TestSingleflightSharesTheLeadersAnswer(t *testing.T) {
	rec := newRecorder()
	c := newTestCache(t, nil, rec)
	_, leader, err := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault))
	if err != nil || leader == nil {
		t.Fatal(err)
	}
	type result struct {
		hit *Hit
		err error
	}
	out := make(chan result, 1)
	go func() {
		hit, slot, err := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault))
		if slot != nil {
			slot.Close()
		}
		out <- result{hit, err}
	}()
	select {
	case <-out:
		t.Fatal("the waiter did not wait for the leader")
	case <-time.After(50 * time.Millisecond):
	}
	if err := leader.Put("m", nil, []byte("shared")); err != nil {
		t.Fatal(err)
	}
	leader.Close()
	r := <-out
	if r.err != nil || r.hit == nil || !r.hit.Shared {
		t.Fatalf("%+v", r)
	}
	r.hit.Close()
}

func TestSingleflightWaiterCancelDoesNotTouchTheLeader(t *testing.T) {
	c := newTestCache(t, nil, nil)
	_, leader, _ := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault))
	ctx, cancel := context.WithCancel(context.Background())
	errc := make(chan error, 1)
	go func() {
		_, _, err := c.Find(ctx, lookup(c, keyN(1), ModeDefault))
		errc <- err
	}()
	time.Sleep(30 * time.Millisecond)
	cancel()
	if err := <-errc; !errors.Is(err, context.Canceled) {
		t.Fatalf("waiter: %v", err)
	}
	if err := leader.Put("m", nil, []byte("still stored")); err != nil {
		t.Fatalf("the leader was disturbed: %v", err)
	}
	leader.Close()
	hit, _, err := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault))
	if err != nil || hit == nil {
		t.Fatalf("%v %v", hit, err)
	}
	hit.Close()
}

func TestSingleflightLeaderFailureReleasesWaiters(t *testing.T) {
	c := newTestCache(t, nil, nil)
	_, leader, _ := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault))
	type result struct {
		hit  *Hit
		slot *Slot
		err  error
	}
	out := make(chan result, 1)
	go func() {
		hit, slot, err := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault))
		out <- result{hit, slot, err}
	}()
	time.Sleep(30 * time.Millisecond)
	leader.Close() // the leader failed: nothing was stored
	r := <-out
	if r.err != nil || r.hit != nil || r.slot == nil {
		t.Fatalf("a waiter must run normally: %+v", r)
	}
	if r.slot.Stored() {
		t.Fatal("nothing was stored")
	}
	r.slot.Close()
}

func TestClearByKindAndModel(t *testing.T) {
	c := newTestCache(t, nil, nil)
	store := func(kind Kind, n byte, model string) {
		_, slot, err := c.Find(context.Background(), Lookup{Kind: kind, Key: keyN(n), Plan: Plan{Eligible: true, TTL: time.Hour}})
		if err != nil || slot == nil {
			t.Fatal(err)
		}
		if err := slot.Put(model, nil, []byte("x")); err != nil {
			t.Fatal(err)
		}
		slot.Close()
	}
	store(KindChat, 1, "a")
	store(KindChat, 2, "b")
	store(KindRerank, 3, "a")
	if n, _ := c.Clear(KindRerank, ""); n != 1 {
		t.Fatalf("by kind: %d", n)
	}
	if n, _ := c.Clear("", "a"); n != 1 {
		t.Fatalf("by model: %d", n)
	}
	if st := c.Stats(); st.Entries != 1 || st.ByKind[KindChat].Entries != 1 {
		t.Fatalf("%+v", st)
	}
	if n, _ := c.Clear("", ""); n != 1 || c.Stats().Entries != 0 {
		t.Fatalf("all: %d", n)
	}
}

func TestSettingsPatchValidationAndPersistence(t *testing.T) {
	statePath := filepath.Join(t.TempDir(), "response_cache.json")
	s := FromConfig(config.ResponseCache{Scope: config.ResponseCacheScopeShared, TTL: time.Hour, MaxEntryBytes: 1 << 20, MaxBytes: 1 << 24, Kinds: allKinds()})
	open := func() *Cache {
		c, err := New(Options{Dir: filepath.Join(t.TempDir(), "rc"), Settings: s, StatePath: statePath, Disk: roomyDisk, Log: slog.New(slog.DiscardHandler)})
		if err != nil {
			t.Fatal(err)
		}
		return c
	}
	c := open()
	if c.Enabled() {
		t.Fatal("the cache must be off by default")
	}
	patch, err := ParsePatch([]byte(`{"enabled":true,"scope":"token","ttl":"2h","max_bytes":"auto","kinds":{"images":false}}`))
	if err != nil {
		t.Fatal(err)
	}
	got, err := c.Apply(patch)
	if err != nil || !got.Enabled || got.Scope != config.ResponseCacheScopeToken || got.TTL != 2*time.Hour || got.MaxBytes != AutoBytes || got.Kinds[KindImages] || !got.Kinds[KindChat] {
		t.Fatalf("%+v %v", got, err)
	}
	reopened := open()
	if g := reopened.Settings(); !g.Enabled || g.Scope != config.ResponseCacheScopeToken || g.Kinds[KindImages] {
		t.Fatalf("settings were not persisted: %+v", g)
	}
	for name, raw := range map[string]string{
		"empty": `{}`, "unknown field": `{"nope":1}`, "bad scope": `{"scope":"all"}`, "bad ttl": `{"ttl":"-1h"}`,
		"bad kind": `{"kinds":{"video":true}}`, "bad size": `{"max_bytes":"lots"}`, "not json": `{`,
	} {
		p, err := ParsePatch([]byte(raw))
		if err == nil {
			_, err = c.Apply(p)
		}
		if err == nil {
			t.Errorf("%s was accepted", name)
		}
	}
	if g := c.Settings(); g.Scope != config.ResponseCacheScopeToken {
		t.Fatalf("a rejected patch changed the settings: %+v", g)
	}
}

func TestClearDuringAReplayLetsTheReplayFinish(t *testing.T) {
	c := newTestCache(t, nil, nil)
	_, slot, err := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault))
	if err != nil || slot == nil {
		t.Fatal(err)
	}
	if err := slot.Put("m", nil, []byte("the whole answer")); err != nil {
		t.Fatal(err)
	}
	slot.Close()
	hit, _, err := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault))
	if err != nil || hit == nil {
		t.Fatalf("%v %v", hit, err)
	}
	defer hit.Close()
	head := make([]byte, 3)
	if _, err := io.ReadFull(hit.Payload(), head); err != nil {
		t.Fatal(err)
	}
	if n, _ := c.Clear("", ""); n != 1 {
		t.Fatalf("cleared %d", n)
	}
	rest, err := io.ReadAll(hit.Payload())
	if err != nil || string(rest) != "the whole answer" {
		t.Fatalf("the open replay must not be cut short: %q %v", rest, err)
	}
	if again, _, _ := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault)); again != nil {
		t.Fatal("the cleared answer must miss")
	}
}
