package wire

import (
	"encoding/json"
	"errors"
	"testing"
)

func TestDecodeProbeReadsTheOffloadObject(t *testing.T) {
	res, err := DecodeProbe([]byte(`{"kind":"vision","supported":true,"weights_bytes":1000,"features":["sizing","activation","offload"],
		"offload":{"experts_bytes":800,"expert_bytes":10,"layers":4,"experts":20,"experts_per_token":2}}`))
	if err != nil {
		t.Fatal(err)
	}
	want := ExpertLayout{ExpertsBytes: 800, ExpertBytes: 10, Layers: 4, Experts: 20, ExpertsPerToken: 2}
	if !res.HasFeature(FeatureOffload) || res.Offload == nil || *res.Offload != want {
		t.Fatalf("probe %+v", res)
	}
	old, err := DecodeProbe([]byte(`{"kind":"chat","supported":true,"weights_bytes":1000,"features":["sizing"]}`))
	if err != nil || old.Offload != nil || old.HasFeature(FeatureOffload) {
		t.Fatalf("an engine without the feature: %+v (%v)", old, err)
	}
}

func TestDecodeProbeRefusesExpertsOutsideTheWeights(t *testing.T) {
	for _, offload := range []string{
		`{"experts_bytes":2000,"expert_bytes":10,"layers":4,"experts":20,"experts_per_token":2}`,
		`{"experts_bytes":800,"expert_bytes":0,"layers":4,"experts":20,"experts_per_token":2}`,
		`{"experts_bytes":800,"expert_bytes":10,"layers":0,"experts":20,"experts_per_token":2}`,
		`{"experts_bytes":800,"expert_bytes":10,"layers":4,"experts":20,"experts_per_token":21}`,
		`{"experts_bytes":800,"expert_bytes":10,"layers":4,"experts":20,"experts_per_token":0}`,
	} {
		if _, err := DecodeProbe([]byte(`{"kind":"chat","supported":true,"weights_bytes":1000,"offload":` + offload + `}`)); !errors.Is(err, ErrBadProbe) {
			t.Errorf("%s: got %v", offload, err)
		}
	}
}

func TestReadyAndStatsCarryTheOffloadObjects(t *testing.T) {
	var ready Ready
	raw := `{"protocol":1,"memory":{"sizing":"auto","baseline_bytes":900,"offload":{"mode":"on","auto":true,"cache_bytes":500,
		"slots_per_layer":12,"resident_bytes":300,"read_bytes_per_s":3.1e9,"self_check":true,"full_layers":1,"paged_layers":3}}}`
	if err := json.Unmarshal([]byte(raw), &ready); err != nil {
		t.Fatal(err)
	}
	off := ready.Memory.Offload
	if !off.On() || !off.Auto || off.CacheBytes != 500 || off.SlotsPerLayer != 12 || off.ResidentBytes != 300 || off.ReadBytesPerS != 3.1e9 ||
		!off.SelfCheck || off.FullLayers == nil || *off.FullLayers != 1 || off.PagedLayers == nil || *off.PagedLayers != 3 {
		t.Fatalf("offload report %+v", off)
	}
	var plain Ready
	if err := json.Unmarshal([]byte(`{"memory":{"sizing":"auto","offload":null}}`), &plain); err != nil || plain.Memory.Offload.On() {
		t.Fatalf("a model without experts: %+v (%v)", plain.Memory, err)
	}
	var stats Stats
	raw = `{"running":1,"offload":{"hits":9,"misses":1,"evictions":1,"bytes_read":64,"read_s":0.5,"sync_s":0.25,"tokens":4,"step_s":2,
		"prefetch_reads":3,"prefetch_used":2,"cache_bytes":500,"slots_per_layer":12}}`
	if err := json.Unmarshal([]byte(raw), &stats); err != nil {
		t.Fatal(err)
	}
	want := OffloadStats{Hits: 9, Misses: 1, Evictions: 1, BytesRead: 64, ReadS: 0.5, SyncS: 0.25, Tokens: 4, StepS: 2, PrefetchReads: 3, PrefetchUsed: 2, CacheBytes: 500, SlotsPerLayer: 12}
	if stats.Offload == nil || *stats.Offload != want {
		t.Fatalf("offload stats %+v", stats.Offload)
	}
}
