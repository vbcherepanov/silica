package models_test

import (
	"context"
	"errors"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const fitUtilizationPercent = 70

// fitHarness builds a manager of one model "m" whose probe reports the given weights and n-gram scales and
// whose KV budget is derived (nothing configured).
func fitHarness(t *testing.T, physical int64, weightsBytes, scales int64, mod func(*models.Config)) *harness {
	t.Helper()
	prober := &fakeProber{byName: map[string]wire.ProbeResult{
		"m": {Kind: wire.KindVisionModel, KindSource: wire.KindSourceDetected, WeightsBytes: weightsBytes, NgramScalesBytes: scales, Supported: true},
	}}
	return newHarness(t, options{
		ids: []string{"m"}, limit: physical * fitUtilizationPercent / 100, prober: prober,
		specs: func(s *models.Spec) { s.KVBudget = 0 },
		cfg: func(c *models.Config) {
			c.Defaults.KVBudget = 0
			if mod != nil {
				mod(c)
			}
		},
	})
}

func TestDerivedKVShrinksToFitTheMemoryLimit(t *testing.T) {
	gb := func(v float64) int64 { return int64(v * float64(gib)) }
	for _, physical := range []int64{8 * gib, 16 * gib, 24 * gib, 32 * gib, 64 * gib, 128 * gib} {
		for _, w := range []int64{gb(2), gb(6.6), gb(12), gb(20.6), gb(60)} {
			limit := physical * fitUtilizationPercent / 100
			h := fitHarness(t, physical, w, 0, nil)
			l := limitsOf(h, "m")
			derived := models.DefaultKVBudget(limit)
			var wantKV int64
			var wantShrunk bool
			switch room := limit - models.Footprint(w, 0); {
			case room >= derived:
				wantKV = derived
			default:
				wantKV, wantShrunk = max(room, models.MinKVBudget), true
			}
			fits := models.Footprint(w, wantKV) <= limit
			if l.KVBudget != wantKV || l.KVShrunkToFit != wantShrunk || (l.HardLimit <= limit) != fits {
				t.Errorf("physical %d GiB weights %d: kv %d shrunk %v hard %d, want kv %d shrunk %v fits %v",
					physical/gib, w, l.KVBudget, l.KVShrunkToFit, l.HardLimit, wantKV, wantShrunk, fits)
			}
			if l.KVSource != models.SourceDefault {
				t.Errorf("source %s", l.KVSource)
			}
		}
	}
}

func TestFitSpotChecks(t *testing.T) {
	cases := []struct {
		name     string
		physical int64
		weights  int64
		wantKV   int64
		shrunk   bool
		refused  bool
	}{
		// 64 GiB, 20.6 GiB: fits with the derived 25% of the limit, nothing changes.
		{"64G weights 20.6G unchanged", 64 * gib, 20*gib + 6*gib/10, 64 * gib * 70 / 100 / 4, false, false},
		{"8G weights 3G shrinks", 8 * gib, 3 * gib, 8*gib*70/100 - models.Footprint(3*gib, 0), true, false},
		{"16G weights 12G refused at the floor", 16 * gib, 12 * gib, models.MinKVBudget, true, true},
		{"64G weights 60G refused", 64 * gib, 60 * gib, models.MinKVBudget, true, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := fitHarness(t, c.physical, c.weights, 0, nil)
			l := limitsOf(h, "m")
			if l.KVBudget != c.wantKV || l.KVShrunkToFit != c.shrunk {
				t.Fatalf("kv %d shrunk %v, want %d %v", l.KVBudget, l.KVShrunkToFit, c.wantKV, c.shrunk)
			}
			ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
			defer cancel()
			_, err := h.m.Acquire(ctx, "m")
			if c.refused != errors.Is(err, models.ErrModelTooLarge) {
				t.Fatalf("refused = %v, want %v (%v)", errors.Is(err, models.ErrModelTooLarge), c.refused, err)
			}
		})
	}
}

func TestExplicitKVIsNeverShrunk(t *testing.T) {
	physical := 16 * gib
	prober := &fakeProber{byName: map[string]wire.ProbeResult{"m": {Kind: wire.KindChatModel, WeightsBytes: 6 * gib, Supported: true}}}
	h := newHarness(t, options{ids: []string{"m"}, limit: physical * fitUtilizationPercent / 100, prober: prober,
		specs: func(s *models.Spec) { s.KVBudget = 9 * gib }})
	l := limitsOf(h, "m")
	if l.KVBudget != 9*gib || l.KVShrunkToFit || l.KVSource != models.SourceConfig {
		t.Fatalf("%+v", l)
	}
	if _, err := h.m.SetModelOverride("m", models.ModelOverride{KVBudget: ptr(10 * gib)}); err != nil {
		t.Fatal(err)
	}
	if l := limitsOf(h, "m"); l.KVBudget != 10*gib || l.KVShrunkToFit {
		t.Fatalf("override: %+v", l)
	}
}

func ptr[T any](v T) *T { return &v }

func TestNgramScalesResolvedByTheGateway(t *testing.T) {
	const scales = 2560 << 20
	weights := 20*gib + 6*gib/10
	t.Run("64 GiB keeps them resident", func(t *testing.T) {
		h := fitHarness(t, 64*gib, weights, scales, nil)
		o := optionsOf(h, "m")
		if o.Vision.NgramResidentScales == nil || !*o.Vision.NgramResidentScales || !o.NgramScales.Auto || o.NgramScales.Bytes != scales {
			t.Fatalf("%+v", o)
		}
		if l := limitsOf(h, "m"); l.HardLimit != models.Footprint(weights, l.KVBudget) || l.KVShrunkToFit {
			t.Fatalf("%+v", l)
		}
	})
	t.Run("32 GiB drops them and the footprint shrinks", func(t *testing.T) {
		h := fitHarness(t, 32*gib, weights, scales, nil)
		o := optionsOf(h, "m")
		if o.Vision.NgramResidentScales == nil || *o.Vision.NgramResidentScales || !o.NgramScales.Auto {
			t.Fatalf("%+v", o)
		}
		l := limitsOf(h, "m")
		if want := models.Footprint(weights-scales, l.KVBudget); l.HardLimit != want {
			t.Fatalf("hard limit %d, want %d", l.HardLimit, want)
		}
		if l.MinimumBytes != models.MinimumBytes(weights-scales) {
			t.Fatalf("minimum %d", l.MinimumBytes)
		}
	})
	t.Run("explicit true on 32 GiB is honoured, then the fit applies and refuses", func(t *testing.T) {
		h := fitHarness(t, 32*gib, weights, scales, func(c *models.Config) {
			on := true
			c.Defaults.Vision.NgramResidentScales = &on
		})
		o := optionsOf(h, "m")
		if o.Vision.NgramResidentScales == nil || !*o.Vision.NgramResidentScales || o.NgramScales.Auto {
			t.Fatalf("%+v", o)
		}
		l := limitsOf(h, "m")
		if want := models.Footprint(weights, l.KVBudget); l.HardLimit != want {
			t.Fatalf("hard limit %d, want %d", l.HardLimit, want)
		}
		if !l.KVShrunkToFit || l.KVBudget != models.MinKVBudget {
			t.Fatalf("the fit logic applies with scales resident: %+v", l)
		}
		ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
		defer cancel()
		if _, err := h.m.Acquire(ctx, "m"); !errors.Is(err, models.ErrModelTooLarge) {
			t.Fatalf("still too large at the floor: %v", err)
		}
	})
	t.Run("explicit true on 16 GiB is refused", func(t *testing.T) {
		h := fitHarness(t, 16*gib, weights, scales, func(c *models.Config) {
			on := true
			c.Defaults.Vision.NgramResidentScales = &on
		})
		ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
		defer cancel()
		if _, err := h.m.Acquire(ctx, "m"); !errors.Is(err, models.ErrModelTooLarge) {
			t.Fatalf("%v", err)
		}
	})
	t.Run("explicit false on 64 GiB drops them", func(t *testing.T) {
		h := fitHarness(t, 64*gib, weights, scales, func(c *models.Config) {
			off := false
			c.Defaults.Vision.NgramResidentScales = &off
		})
		if l := limitsOf(h, "m"); l.HardLimit != models.Footprint(weights-scales, l.KVBudget) {
			t.Fatalf("%+v", l)
		}
	})
	t.Run("probe without the field leaves the option alone", func(t *testing.T) {
		h := fitHarness(t, 64*gib, weights, 0, nil)
		o := optionsOf(h, "m")
		if o.Vision.NgramResidentScales != nil || o.NgramScales.Bytes != 0 {
			t.Fatalf("%+v", o)
		}
	})
}

func optionsOf(h *harness, id string) models.EngineOptions {
	h.t.Helper()
	for _, i := range h.m.List() {
		if i.ID == id {
			return i.Options
		}
	}
	h.t.Fatalf("no model %s", id)
	return models.EngineOptions{}
}

func TestDecodeProbeNgramScales(t *testing.T) {
	r, err := wire.DecodeProbe([]byte(`{"kind":"vision","supported":true,"weights_bytes":100,"ngram_scales_bytes":7}`))
	if err != nil || r.NgramScalesBytes != 7 {
		t.Fatalf("%+v %v", r, err)
	}
	r, err = wire.DecodeProbe([]byte(`{"kind":"vision","supported":true,"weights_bytes":100}`))
	if err != nil || r.NgramScalesBytes != 0 {
		t.Fatalf("%+v %v", r, err)
	}
	if _, err := wire.DecodeProbe([]byte(`{"kind":"vision","supported":true,"ngram_scales_bytes":-1}`)); err == nil {
		t.Fatal("negative scales accepted")
	}
}

func TestNgramScalesRespectTheMemoryCap(t *testing.T) {
	const scales = 2560 << 20
	w := 20*gib + 6*gib/10
	physical := 64 * gib
	limit := physical * fitUtilizationPercent / 100
	full := models.DefaultKVBudget(limit)
	withScales := models.Footprint(w, full)
	cases := []struct {
		name         string
		cap          int64
		explicitTrue bool
		wantResident bool
		wantLimited  bool
	}{
		{"cap above the with-scales footprint", withScales + gib, false, true, false},
		{"cap below it, met without scales", withScales - gib, false, false, false},
		{"cap needs KV shrink even without scales", models.Footprint(w-scales, full) - gib, false, false, true},
		{"explicit true honoured under a tight cap", withScales - gib, true, true, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			h := fitHarness(t, physical, w, scales, func(cfg *models.Config) {
				if c.explicitTrue {
					cfg.Defaults.Vision.NgramResidentScales = ptr(true)
				}
			})
			if _, err := h.m.SetModelOverride("m", models.ModelOverride{MemoryCap: ptr(c.cap)}); err != nil {
				t.Fatal(err)
			}
			o := optionsOf(h, "m")
			if got := o.Vision.NgramResidentScales; got == nil || *got != c.wantResident {
				t.Fatalf("resident %v, want %v", got, c.wantResident)
			}
			l := limitsOf(h, "m")
			weights := w
			if !c.wantResident {
				weights -= scales
			}
			if l.HardLimit != models.Footprint(weights, l.KVBudget) || l.HardLimit > c.cap {
				t.Fatalf("hard limit %d cap %d: %+v", l.HardLimit, c.cap, l)
			}
			if l.KVLimitedByCap != c.wantLimited || (l.KVBudget < full) != c.wantLimited {
				t.Fatalf("kv %d full %d: %+v", l.KVBudget, full, l)
			}
		})
	}
}
