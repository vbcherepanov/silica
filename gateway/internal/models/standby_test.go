package models_test

import (
	"slices"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/models"
)

func (h *harness) waitReserved(want int64) {
	h.t.Helper()
	deadline := time.Now().Add(waitTimeout)
	for h.m.Memory().ReservedBytes != want {
		if time.Now().After(deadline) {
			h.t.Fatalf("reserved %d want %d", h.m.Memory().ReservedBytes, want)
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func TestStandbyEnginesAreReservedAndServeLoads(t *testing.T) {
	h := newHarness(t, options{
		ids: []string{"a", "b"}, limit: 2*elastic + models.StandbyOverheadBytes + 1,
		supervise: func(o *engine.Options) { o.Standby = 1 },
	})
	if got := h.m.Memory().ReservedBytes; got != 0 {
		t.Fatalf("the only tier is the largest one and is not prewarmed: reserved %d", got)
	}
	h.loadIdle("a")
	h.waitReserved(elastic + models.StandbyOverheadBytes)
	h.loadIdle("b")
	h.waitReserved(2*elastic + models.StandbyOverheadBytes)
	if h.fake.Starts("a") != 1 || h.fake.Starts("b") != 1 {
		t.Fatalf("starts: a=%d b=%d", h.fake.Starts("a"), h.fake.Starts("b"))
	}
}

func TestStandbyTiersAreListedWithTheirModels(t *testing.T) {
	h := newHarness(t, options{
		ids: []string{"a", "b"}, limit: 4 * footprint,
		supervise: func(o *engine.Options) { o.Standby = 1 },
	})
	h.loadIdle("a")
	h.waitReserved(elastic + models.StandbyOverheadBytes)
	tiers := h.m.StandbyTiers()
	if len(tiers) != 1 {
		t.Fatalf("tiers: %+v", tiers)
	}
	got := tiers[0]
	slices.Sort(got.Models)
	if !got.Warm || got.CeilingBytes < footprint || got.CeilingBytes > engine.StandbyBound(footprint) || !slices.Equal(got.Models, []string{"a", "b"}) {
		t.Fatalf("tier: %+v", got)
	}
	deadline := time.Now().Add(waitTimeout)
	for h.m.StandbyTiers()[0].Ready != 1 {
		if time.Now().After(deadline) {
			t.Fatal("the standby did not become ready")
		}
		time.Sleep(2 * time.Millisecond)
	}
	h.loadIdle("b")
	info, err := h.m.Get("b")
	if err != nil {
		t.Fatal(err)
	}
	if info.HardLimitBytes != got.CeilingBytes || info.FootprintBytes != footprint {
		t.Fatalf("the process of a standby runs under its tier's ceiling %d, the model's own limit is %d: %+v", got.CeilingBytes, footprint, info)
	}
}
