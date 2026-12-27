package api

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"path/filepath"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/respcache"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
)

const (
	panicTestGiB     = 1 << 30
	panicTestTimeout = 5 * time.Second
)

func roomyDisk(string) (sysinfo.DiskSpace, error) {
	return sysinfo.DiskSpace{TotalBytes: 100 * panicTestGiB, FreeBytes: 90 * panicTestGiB}, nil
}

func TestReleaseOnPanicFreesTheFlightForWaiters(t *testing.T) {
	settings := respcache.FromConfig(config.ResponseCache{
		Enabled: true, Scope: config.ResponseCacheScopeShared, TTL: time.Hour, MaxEntryBytes: 1 << 20, MaxBytes: 1 << 24,
		Kinds: config.ResponseCacheKinds{Chat: true},
	})
	c, err := respcache.New(respcache.Options{
		Dir: filepath.Join(t.TempDir(), "rc"), Settings: settings, Disk: roomyDisk, Log: slog.New(slog.DiscardHandler),
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(c.Close)
	deadline := time.Now().Add(panicTestTimeout)
	for c.Stats().Scanning && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}

	key := respcache.Compose(respcache.KindChat, respcache.Digest{1}, respcache.ModelIdentity{ID: "m"}, "")
	lookup := respcache.Lookup{Kind: respcache.KindChat, Key: key, Plan: respcache.Plan{Eligible: true, TTL: time.Hour}}
	_, slot, err := c.Find(context.Background(), lookup)
	if err != nil || slot == nil {
		t.Fatalf("leader: %v", err)
	}
	rc := &runCache{g: &Generator{cache: c}, spec: &CacheSpec{Kind: respcache.KindChat}, slot: slot}

	type result struct {
		hit  *respcache.Hit
		slot *respcache.Slot
		err  error
	}
	waiter := make(chan result, 1)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), panicTestTimeout)
		defer cancel()
		hit, s, err := c.Find(ctx, lookup)
		waiter <- result{hit, s, err}
	}()

	func() {
		defer func() {
			if recover() == nil {
				t.Error("the panic must go on")
			}
		}()
		defer rc.releaseOnPanic()
		panic("boom")
	}()

	r := <-waiter
	if r.err != nil || r.hit != nil || r.slot == nil {
		t.Fatalf("a waiter must proceed on its own after a panicking leader: %+v", r)
	}
	r.slot.Close()
}

func TestAReplayToAGoneClientIsCancelledNotCached(t *testing.T) {
	gone := clientGone(io.ErrClosedPipe)
	if !errors.Is(gone, context.Canceled) || !errors.Is(gone, io.ErrClosedPipe) {
		t.Fatalf("the failure must say cancelled and keep its cause: %v", gone)
	}
	out := (&ModalRun{failure: gone}).cacheOutcome(Outcome{State: StateCached, Cache: CacheHit})
	if out.State != StateCancelled || out.FinishReason != "abort" {
		t.Fatalf("%+v", out)
	}
}
