package models_test

import (
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
)

func TestEstimateFitUsesTheFootprintRule(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: 64 << 30, cfg: func(c *models.Config) { c.Defaults.KVBudget = 2 << 30 }})
	const w = 4 << 30
	chat := h.m.EstimateFit("chat", w, models.KVCost{}, 0)
	if chat.FootprintBytes != models.Footprint(w, 2<<30) || chat.LimitBytes != 64<<30 || chat.Verdict() != models.FitNow {
		t.Fatalf("chat: %+v", chat)
	}
	if empty := h.m.EstimateFit("", w, models.KVCost{}, 0); empty != chat {
		t.Fatalf("an empty kind is chat: %+v vs %+v", empty, chat)
	}
	if vision := h.m.EstimateFit("vision", w, models.KVCost{}, 0); vision != chat {
		t.Fatalf("vision: %+v", vision)
	}
	asr := h.m.EstimateFit("asr", w, models.KVCost{}, 0)
	if asr.FootprintBytes != models.Footprint(w, models.NonChatScratchBytes) {
		t.Fatalf("non-chat must use the scratch default: %+v", asr)
	}
	if huge := h.m.EstimateFit("chat", 80<<30, models.KVCost{}, 0); huge.Verdict() != models.FitExceedsLimit {
		t.Fatalf("a model above the limit fits: %+v", huge)
	}
}

func TestEstimateFitDerivesTheKVBudgetWhenNoneIsConfigured(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: 32 << 30, cfg: func(c *models.Config) { c.Defaults.KVBudget = 0 }})
	got := h.m.EstimateFit("chat", 1<<30, models.KVCost{}, 0)
	if want := models.Footprint(1<<30, models.DefaultKVBudget(32<<30)); got.FootprintBytes != want {
		t.Fatalf("%d, want %d", got.FootprintBytes, want)
	}
}

func TestEstimateFitSeparatesFitsNowFromFitsAfterUnloading(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: 8 * gib, config: denseConfig, cfg: func(c *models.Config) { c.Defaults.KVBudget = gib }})
	h.loadIdle("a")
	reserved := h.m.Memory().ReservedBytes
	if reserved <= 0 {
		t.Fatal("a loaded model must reserve memory")
	}
	small := h.m.EstimateFit("chat", gib, models.KVCost{}, 0)
	if small.FreeBytes != 8*gib-reserved {
		t.Fatalf("free %d, want %d", small.FreeBytes, 8*gib-reserved)
	}
	if small.Verdict() != models.FitNow {
		t.Fatalf("small model: %s (%+v)", small.Verdict(), small)
	}
	// Within the limit but not within what is free: it fits once other models are unloaded.
	mid := h.m.EstimateFit("chat", 3*gib, models.KVCost{}, 0)
	if mid.FootprintBytes > mid.LimitBytes || mid.FootprintBytes <= mid.FreeBytes || mid.Verdict() != models.FitAfterUnloading {
		t.Fatalf("mid model: %s (%+v)", mid.Verdict(), mid)
	}
	if huge := h.m.EstimateFit("chat", 20*gib, models.KVCost{}, 0); huge.Verdict() != models.FitExceedsLimit {
		t.Fatalf("huge model: %s (%+v)", huge.Verdict(), huge)
	}
}

func TestEstimateFitFreeMemoryFollowsTheAvailableMemoryCheck(t *testing.T) {
	sys := enginetest.NewSystem(swapBase)
	sys.SetAvailable(gib)
	h := newHarness(t, options{ids: []string{"a"}, limit: 32 * gib, sys: sys, cfg: func(c *models.Config) { c.RequireAvailable = true; c.Defaults.KVBudget = gib }})
	got := h.m.EstimateFit("chat", gib, models.KVCost{}, 0)
	if got.FreeBytes != gib || got.Verdict() != models.FitAfterUnloading {
		t.Fatalf("the Mac has %d available, which is what load admission would allow: %+v %s", gib, got, got.Verdict())
	}
}
