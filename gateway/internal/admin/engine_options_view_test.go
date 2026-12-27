package admin

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestEngineOptionsViewTuning(t *testing.T) {
	on, off, zero := true, false, wire.TokenStep(0)
	v := newEngineOptionsView(models.EngineOptions{
		FastPath: &off,
		Vision: engine.VisionTuning{
			MtpSampling: "match", MtpWideVerify: &off, NgramReadahead: &on, VisionPrefillTokens: 4096, VisionCheckpointTokens: &zero,
		},
	})
	if v.FastPath || v.MtpSampling != "match" || v.MtpDraftVocab != "full" || v.MtpWideVerify || !v.QsaPreallocIndex || !v.NgramReadahead ||
		v.VisionPrefillTokens != 4096 || v.VisionCheckpointTokens != 0 || v.VisionPrefillRows != 2 {
		t.Fatalf("view: %+v", v)
	}
	want := []string{"fast-path", "mtp-sampling", "mtp-wide-verify", "ngram-readahead", "vision-prefill-tokens", "vision-checkpoint-tokens"}
	if !slices.Equal(v.Set, want) {
		t.Fatalf("set = %v, want %v", v.Set, want)
	}
}

func TestEngineOptionsViewUnsetShowsEngineDefaults(t *testing.T) {
	raw, err := json.Marshal(newEngineOptionsView(models.EngineOptions{}))
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"fast_path": true, "mtp_sampling": "speculative", "mtp_draft_vocab": "full", "mtp_wide_verify": true, "qsa_prealloc_index": true,
		"mtp_head_prefill": true, "mtp_cost_recovery": true, "mtp_warmup": true, "ngram_host_ids": true, "mtp_depth_cost": "per_width", "mtp_seeded": true, "vision_prefill_plain": true, "ngram_readahead": true, "ngram_resident_scales": true,
		"vision_prefill_tokens": float64(2048), "vision_checkpoint_tokens": float64(2048), "vision_prefill_rows": float64(2),
	}
	for k, w := range want {
		if got[k] != w {
			t.Errorf("%s = %v, want %v", k, got[k], w)
		}
	}
	if set, _ := got["set"].([]any); len(set) != 0 {
		t.Errorf("set = %v, want empty", got["set"])
	}
}

func TestEngineOptionsViewShowsResolvedNgramScales(t *testing.T) {
	resident := false
	v := newEngineOptionsView(models.EngineOptions{
		Vision:      engine.VisionTuning{NgramResidentScales: &resident},
		NgramScales: models.NgramScales{Bytes: 2560 << 20, Auto: true},
	})
	if v.NgramResidentScales || !v.NgramResidentScalesAuto || v.NgramScalesBytes != 2560<<20 {
		t.Fatalf("%+v", v)
	}
	if !slices.Contains(v.Set, "ngram-resident-scales") {
		t.Fatalf("set = %v", v.Set)
	}
}

func TestEngineOptionsViewTellsAutoTokenStepsFromNumbers(t *testing.T) {
	auto, zero := wire.TokenStepAuto, wire.TokenStep(0)
	for _, tc := range []struct {
		name                        string
		tuning                      engine.VisionTuning
		prefill, checkpoint         int
		prefillAuto, checkpointAuto bool
		set                         []string
	}{
		{"unset", engine.VisionTuning{}, wire.DefaultVisionPrefillTokens, wire.DefaultVisionCheckpointTokens, true, true, []string{}},
		{"auto", engine.VisionTuning{VisionPrefillTokens: auto, VisionCheckpointTokens: &auto}, wire.DefaultVisionPrefillTokens, wire.DefaultVisionCheckpointTokens, true, true, []string{}},
		{"numbers", engine.VisionTuning{VisionPrefillTokens: 2048, VisionCheckpointTokens: &zero}, 2048, 0, false, false, []string{"vision-prefill-tokens", "vision-checkpoint-tokens"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			v := newEngineOptionsView(models.EngineOptions{Vision: tc.tuning})
			if v.VisionPrefillTokens != tc.prefill || v.VisionPrefillTokensAuto != tc.prefillAuto ||
				v.VisionCheckpointTokens != tc.checkpoint || v.VisionCheckpointTokensAuto != tc.checkpointAuto || !slices.Equal(v.Set, tc.set) {
				t.Fatalf("view: %+v", v)
			}
		})
	}
}
