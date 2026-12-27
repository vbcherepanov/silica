package live

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func caps() *wire.ASRCaps {
	return &wire.ASRCaps{Languages: []string{"en", "de"}, Live: &wire.LiveCaps{
		SampleRate: 16000, DelaysMS: []int{320, 1120}, DefaultDelayMS: 1120, MaxSessions: 2, MaxPendingSeconds: 60,
	}}
}

func TestNormalizeLanguage(t *testing.T) {
	for in, want := range map[string]string{"": "", "auto": "", "AUTO": "", "en": "en", "en-US": "en", "de_DE": "de", " ru ": "ru"} {
		got, ok := NormalizeLanguage(in)
		if !ok || got != want {
			t.Errorf("%q -> %q %v, want %q", in, got, ok, want)
		}
	}
	for _, bad := range []string{"e", "english", "../x", "1a"} {
		if _, ok := NormalizeLanguage(bad); ok {
			t.Errorf("%q was accepted", bad)
		}
	}
}

func TestCheckOptions(t *testing.T) {
	d := func(v int) *int { return &v }
	c := caps()
	noDelay := caps()
	noDelay.Live.DelaysMS = nil
	for name, tc := range map[string]struct {
		caps  *wire.ASRCaps
		lang  string
		delay *int
		code  string
	}{
		"fine":                  {c, "en-GB", d(320), ""},
		"auto":                  {c, "auto", nil, ""},
		"language not offered":  {c, "ja", nil, wire.CodeUnsupportedLanguage},
		"not a language":        {c, "x/y", nil, wire.CodeInvalidRequest},
		"delay not offered":     {c, "", d(500), wire.CodeUnsupportedFeature},
		"model without a delay": {noDelay, "", d(320), wire.CodeUnsupportedFeature},
	} {
		oe := CheckOptions(tc.caps, tc.lang, tc.delay)
		switch {
		case tc.code == "" && oe != nil:
			t.Errorf("%s: %v", name, oe)
		case tc.code != "" && (oe == nil || oe.Code != tc.code):
			t.Errorf("%s: %v, want %s", name, oe, tc.code)
		}
	}
}

func TestReadLimit(t *testing.T) {
	got := ReadLimit(&wire.LiveCaps{SampleRate: 16000, MaxPendingSeconds: 60})
	if want := int64(60*16000*2*4/3 + jsonOverhead); got != want {
		t.Fatalf("%d, want %d", got, want)
	}
	if got := ReadLimit(&wire.LiveCaps{SampleRate: 16000, MaxPendingSeconds: 0.1}); got != MinReadLimit {
		t.Fatalf("small limits are raised to %d, got %d", MinReadLimit, got)
	}
}

func TestRegistryLimits(t *testing.T) {
	r := NewRegistry()
	leaveA, err := r.Enter("m", 2, "tok", 2)
	if err != nil {
		t.Fatal(err)
	}
	leaveB, err := r.Enter("m", 2, "tok", 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Enter("m", 2, "other", 0); !errors.Is(err, ErrModelFull) {
		t.Fatalf("model limit: %v", err)
	}
	if _, err := r.Enter("n", 0, "tok", 2); !errors.Is(err, ErrTokenFull) {
		t.Fatalf("token limit: %v", err)
	}
	if _, err := r.Enter("n", 0, "", 2); err != nil {
		t.Fatalf("an anonymous session has no token limit: %v", err)
	}
	if r.Count("m") != 2 {
		t.Fatalf("count %d", r.Count("m"))
	}
	leaveA()
	leaveA() // idempotent
	if r.Count("m") != 1 {
		t.Fatalf("count after leave %d", r.Count("m"))
	}
	leaveB()
}

func TestRegistryWait(t *testing.T) {
	r := NewRegistry()
	leave, err := r.Enter("m", 0, "", 0)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if err := r.Wait(ctx); err == nil {
		t.Fatal("Wait returned with a session open")
	}
	var wg sync.WaitGroup
	wg.Go(func() { time.Sleep(10 * time.Millisecond); leave() })
	if err := r.Wait(context.Background()); err != nil {
		t.Fatal(err)
	}
	wg.Wait()
}
