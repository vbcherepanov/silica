package respcache

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"path/filepath"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
)

func TestStoreFailuresAreCountedOncePerRequest(t *testing.T) {
	rec := newRecorder()
	c := newTestCache(t, func(s *Settings) { s.MaxEntryBytes = 100 }, rec)
	big := bytes.Repeat([]byte("x"), 500)

	t.Run("Put over the entry cap", func(t *testing.T) {
		_, slot, err := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault))
		if err != nil || slot == nil {
			t.Fatal(err)
		}
		if err := slot.Put("m", nil, big); !errors.Is(err, ErrTooLarge) {
			t.Fatalf("%v", err)
		}
		slot.Close()
		if rec.result(ResultBypass) != 1 {
			t.Fatalf("one request, one bypass: %+v", rec.results)
		}
	})
	t.Run("overflow while streaming through Pending", func(t *testing.T) {
		_, slot, _ := c.Find(context.Background(), lookup(c, keyN(2), ModeDefault))
		p, err := slot.Begin("m")
		if err != nil {
			t.Fatal(err)
		}
		for range 10 {
			if _, err := p.Write(big[:60]); err != nil {
				break
			}
		}
		if err := p.Commit(nil); !errors.Is(err, ErrTooLarge) {
			t.Fatalf("%v", err)
		}
		slot.Close()
		if rec.result(ResultBypass) != 2 {
			t.Fatalf("the overflow of a streamed answer is counted once: %+v", rec.results)
		}
	})
	t.Run("a stored answer", func(t *testing.T) {
		_, slot, _ := c.Find(context.Background(), lookup(c, keyN(3), ModeDefault))
		if err := slot.Put("m", nil, []byte("ok")); err != nil {
			t.Fatal(err)
		}
		slot.Close()
		if rec.result(ResultStored) != 1 || rec.result(ResultBypass) != 2 {
			t.Fatalf("%+v", rec.results)
		}
	})
}

func TestCountIsTheCallersOutcome(t *testing.T) {
	rec := newRecorder()
	c := newTestCache(t, nil, rec)
	c.Count(KindChat, ResultMiss)
	c.Count(KindChat, ResultHit)
	st := c.Stats().ByKind[KindChat]
	if st.Misses != 1 || st.Hits != 1 || rec.result(ResultHit) != 1 {
		t.Fatalf("%+v", st)
	}
}

func TestCacheStaysUpWhenAnotherProcessHoldsTheDirectory(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "rc")
	holder, err := OpenStore(StoreOptions{Dir: dir, Disk: roomyDisk})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = holder.Close() })
	s := FromConfig(config.ResponseCache{Enabled: true, Scope: config.ResponseCacheScopeShared, TTL: time.Hour, MaxEntryBytes: 1 << 20, MaxBytes: 1 << 24, Kinds: allKinds()})
	c, err := New(Options{Dir: dir, Settings: s, Disk: roomyDisk, Log: slog.New(slog.DiscardHandler)})
	if err != nil {
		t.Fatalf("the server must still start: %v", err)
	}
	st := c.Stats()
	if !st.Enabled || st.Unavailable == "" {
		t.Fatalf("stats must say why the cache is not working: %+v", st)
	}
	if _, _, err := c.Find(context.Background(), lookup(c, keyN(1), ModeDefault)); err == nil {
		t.Fatal("lookups must fail (the caller bypasses) while the directory is held")
	}
	if err := holder.Close(); err != nil {
		t.Fatal(err)
	}
	enabled := true
	if _, err := c.Apply(Patch{Enabled: &enabled}); err != nil {
		t.Fatal(err)
	}
	waitReady(t, c)
	t.Cleanup(c.Close)
	if c.Stats().Unavailable != "" {
		t.Fatalf("a changed setting retries the directory: %+v", c.Stats())
	}
}

func TestMaxBytesZeroIsRejected(t *testing.T) {
	c := newTestCache(t, nil, nil)
	p, err := ParsePatch([]byte(`{"max_bytes":0}`))
	if err == nil {
		_, err = c.Apply(p)
	}
	if err == nil {
		t.Fatal("max_bytes 0 must be rejected, not read as auto")
	}
}
