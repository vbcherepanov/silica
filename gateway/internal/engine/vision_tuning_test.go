package engine_test

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestVisionTuningOptions(t *testing.T) {
	on, off, zero := true, false, wire.TokenStep(0)
	base := engine.Spec{ModelPath: "/m", Socket: "/s"}
	full := base
	full.FastPath = &off
	full.Vision = engine.VisionTuning{
		MtpSampling: "match", MtpDraftVocab: "short", MtpDepthCost: "legacy", MtpWarmup: &off, NgramHostIds: &off, MtpWideVerify: &off, QsaPreallocIndex: &on, MtpHeadPrefill: &off, MtpCostRecovery: &off, MtpSeeded: &off,
		VisionPrefillPlain: &on, NgramReadahead: &off, NgramResidentScales: &on,
		VisionPrefillTokens: 4096, VisionCheckpointTokens: &zero, VisionPrefillRows: 3,
	}
	args := full.Args()
	for _, pair := range [][2]string{{"--mtp-sampling", "match"}, {"--mtp-draft-vocab", "short"}, {"--mtp-depth-cost", "legacy"}, {"--vision-prefill-tokens", "4096"}, {"--vision-checkpoint-tokens", "0"}, {"--vision-prefill-rows", "3"}} {
		if at := slices.Index(args, pair[0]); at < 0 || args[at+1] != pair[1] {
			t.Errorf("args %v lack %v", args, pair)
		}
	}
	for _, flag := range []string{"--no-fast-path", "--no-mtp-wide-verify", "--qsa-prealloc-index", "--no-mtp-head-prefill", "--no-mtp-cost-recovery", "--no-mtp-warmup", "--no-ngram-host-ids", "--no-mtp-seeded", "--vision-prefill-plain", "--no-ngram-readahead", "--ngram-resident-scales"} {
		if !slices.Contains(args, flag) {
			t.Errorf("args %v lack %s", args, flag)
		}
	}
	frame, err := full.LoadFrame()
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(frame, &got); err != nil {
		t.Fatal(err)
	}
	want := map[string]any{
		"fast_path": false, "mtp_sampling": "match", "mtp_draft_vocab": "short", "mtp_wide_verify": false, "qsa_prealloc_index": true,
		"mtp_head_prefill": false, "mtp_cost_recovery": false, "mtp_warmup": false, "ngram_host_ids": false, "mtp_depth_cost": "legacy", "mtp_seeded": false, "vision_prefill_plain": true, "ngram_readahead": false, "ngram_resident_scales": true,
		"vision_prefill_tokens": float64(4096), "vision_checkpoint_tokens": float64(0), "vision_prefill_rows": float64(3),
	}
	for k, v := range want {
		if got[k] != v {
			t.Errorf("load frame %s = %v (%T), want %v", k, got[k], got[k], v)
		}
	}

	unset := base.Args()
	for _, a := range unset {
		if len(a) > 2 && (a[:5] == "--mtp" || a[:5] == "--qsa" || a[:5] == "--vis" || a[:5] == "--ngr" || a[:5] == "--fas" || a == "--no-fast-path") {
			t.Errorf("unset spec passes %s", a)
		}
	}
}

func TestVisionTuningOver(t *testing.T) {
	on, off, d512, d0 := true, false, wire.TokenStep(512), wire.TokenStep(0)
	def := engine.VisionTuning{MtpSampling: "match", MtpWideVerify: &on, VisionPrefillTokens: 1024, VisionCheckpointTokens: &d512}
	own := engine.VisionTuning{MtpWideVerify: &off, VisionCheckpointTokens: &d0}
	got := own.Over(def)
	if got.MtpSampling != "match" || got.MtpWideVerify == nil || *got.MtpWideVerify || got.VisionPrefillTokens != 1024 ||
		got.VisionCheckpointTokens == nil || *got.VisionCheckpointTokens != 0 {
		t.Fatalf("merged: %+v", got)
	}
}

func TestAutoTokenStepsAndActivationOnTheWire(t *testing.T) {
	auto, number := wire.TokenStepAuto, wire.TokenStep(1024)
	// auto set for one model overrides the number of the defaults, and nothing is passed for it: an engine
	// reads the missing option as auto, and one that predates the word keeps its own default.
	merged := engine.VisionTuning{VisionPrefillTokens: auto, VisionCheckpointTokens: &auto}.Over(engine.VisionTuning{VisionPrefillTokens: 4096, VisionCheckpointTokens: &number})
	spec := engine.Spec{ModelPath: "/m", Socket: "/s", Vision: merged}
	frame, err := spec.LoadFrame()
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(frame, &got); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"vision_prefill_tokens", "vision_checkpoint_tokens", "activation_bytes_per_token"} {
		if _, ok := got[key]; ok {
			t.Errorf("load frame passes %s = %v", key, got[key])
		}
	}
	for _, a := range spec.Args() {
		if a == "--vision-prefill-tokens" || a == "--vision-checkpoint-tokens" || a == "--activation-bytes-per-token" || a == wire.TokenStepAutoWord {
			t.Errorf("args pass %s", a)
		}
	}
	// A number of the defaults still reaches a model that sets nothing.
	inherited := engine.VisionTuning{}.Over(engine.VisionTuning{VisionPrefillTokens: 4096, VisionCheckpointTokens: &number})
	if inherited.VisionPrefillTokens != 4096 || inherited.VisionCheckpointTokens == nil || *inherited.VisionCheckpointTokens != 1024 {
		t.Fatalf("inherited: %+v", inherited)
	}

	spec.ActivationBytesPerToken = 310000
	args := spec.Args()
	if at := slices.Index(args, "--activation-bytes-per-token"); at < 0 || args[at+1] != "310000" {
		t.Fatalf("args %v lack the activation option", args)
	}
	frame, err = spec.LoadFrame()
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(frame, &got); err != nil {
		t.Fatal(err)
	}
	if got["activation_bytes_per_token"] != float64(310000) {
		t.Fatalf("load frame activation = %v", got["activation_bytes_per_token"])
	}
}
