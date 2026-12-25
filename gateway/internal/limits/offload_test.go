package limits

import (
	"encoding/json"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

func TestModelViewShowsTheOffloadOfAMixtureOfExperts(t *testing.T) {
	hit := 0.93
	perToken := 42.0
	v := modelView(models.ModelLimits{ID: "m", Offload: &models.OffloadLimits{
		Setting: "auto", On: true, Auto: true, CacheBytes: 800, MinimumCacheBytes: 100, ResidentBytes: 200, ExpertsBytes: 1600, MinimumBytes: 900,
		MaxNumSeqs: 2, SlotsPerLayer: 128, ExpertsPerLayer: 256, FullLayers: 4, PagedLayers: 36, Active: true, ActiveCacheBytes: 790,
		HitRate: &hit, BytesReadPerToken: &perToken, ReadBytesPerS: 3e9,
		Speed: models.OffloadSpeed{ColdTokensPerS: 5, TokensPerS: 31, Basis: models.OffloadSpeedLive},
	}})
	raw, err := json.Marshal(v.Offload)
	if err != nil {
		t.Fatal(err)
	}
	want := `{"setting":"auto","mode":"on","auto":true,"reason":"","cache_bytes":800,"minimum_cache_bytes":100,"resident_bytes":200,` +
		`"experts_bytes":1600,"minimum_bytes":900,"max_num_seqs":2,"slots_per_layer":128,"experts_per_layer":256,"full_layers":4,"paged_layers":36,` +
		`"active":true,"active_cache_bytes":790,"hit_rate":0.93,"bytes_read_per_token":42,"read_bytes_per_s":3000000000,` +
		`"tokens_per_second_cold":5,"tokens_per_second":31,"speed_basis":"live"}`
	if string(raw) != want {
		t.Fatalf("offload view\n got %s\nwant %s", raw, want)
	}
}

func TestModelViewLeavesUnmeasuredOffloadFiguresNull(t *testing.T) {
	v := modelView(models.ModelLimits{ID: "m", Offload: &models.OffloadLimits{Setting: "off", ExpertsBytes: 1600, Speed: models.OffloadSpeed{Basis: models.OffloadSpeedNone}}})
	o := v.Offload
	if o.Mode != "off" || o.HitRate != nil || o.BytesReadPerToken != nil || o.ReadBytesPerS != nil || o.TokensPerSecondCold != nil || o.TokensPerSecond != nil || o.SpeedBasis != "none" {
		t.Fatalf("offload view %+v", o)
	}
	if plain := modelView(models.ModelLimits{ID: "p"}); plain.Offload != nil {
		t.Fatalf("a model without experts shows %+v", plain.Offload)
	}
	raw, err := json.Marshal(modelView(models.ModelLimits{ID: "p"}))
	if err != nil || !json.Valid(raw) {
		t.Fatal(err)
	}
	var keys map[string]json.RawMessage
	if err := json.Unmarshal(raw, &keys); err != nil || string(keys["offload"]) != "null" {
		t.Fatalf("offload key %s (%v)", keys["offload"], err)
	}
}
