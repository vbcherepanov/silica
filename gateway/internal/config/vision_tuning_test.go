package config

import (
	"errors"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestVisionTuningConfigParses(t *testing.T) {
	dir := t.TempDir()
	yaml := `
engine:
  defaults: {fast_path: false}
modalities:
  engine: {mtp_sampling: match, mtp_draft_vocab: short, mtp_depth_cost: legacy, mtp_wide_verify: false, vision_prefill_tokens: 64, vision_checkpoint_tokens: 0, vision_prefill_rows: 4}
models:
  - {id: a, path: ` + dir + `, kind: vision, qsa_prealloc_index: false, mtp_head_prefill: true, mtp_cost_recovery: false, mtp_warmup: false, ngram_host_ids: false, mtp_seeded: false, vision_prefill_plain: false, ngram_readahead: false, ngram_resident_scales: true, vision_checkpoint_tokens: 1048576, fast_path: true}
`
	cfg, err := Load(writeFile(t, dir, "ok.yaml", yaml))
	if err != nil {
		t.Fatal(err)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	e := cfg.Modalities.Engine
	if e.MtpSampling != "match" || e.MtpDraftVocab != "short" || e.MtpDepthCost != "legacy" || e.MtpWideVerify == nil || *e.MtpWideVerify ||
		e.VisionPrefillTokens != 64 || e.VisionCheckpointTokens == nil || *e.VisionCheckpointTokens != 0 || e.VisionPrefillRows != 4 {
		t.Fatalf("modalities.engine: %+v", e.VisionTuning)
	}
	if f := cfg.Engine.Defaults.FastPath; f == nil || *f {
		t.Fatalf("default fast_path: %v", f)
	}
	m := cfg.Models[0]
	if m.QsaPreallocIndex == nil || *m.QsaPreallocIndex || m.MtpHeadPrefill == nil || !*m.MtpHeadPrefill || m.MtpCostRecovery == nil || *m.MtpCostRecovery || m.MtpWarmup == nil || *m.MtpWarmup || m.NgramHostIds == nil || *m.NgramHostIds || m.MtpSeeded == nil || *m.MtpSeeded ||
		m.VisionPrefillPlain == nil || *m.VisionPrefillPlain || m.NgramReadahead == nil || *m.NgramReadahead ||
		m.NgramResidentScales == nil || !*m.NgramResidentScales || m.VisionCheckpointTokens == nil || *m.VisionCheckpointTokens != 1048576 ||
		m.FastPath == nil || !*m.FastPath {
		t.Fatalf("model: %+v", m)
	}
}

func TestVisionTuningUnsetByDefault(t *testing.T) {
	cfg, err := Load("")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Modalities.Engine.VisionTuning != (VisionTuning{}) || cfg.Engine.Defaults.FastPath != nil {
		t.Fatalf("an option is set without being asked: %+v", cfg.Modalities.Engine.VisionTuning)
	}
}

func TestVisionTuningValidationNamesField(t *testing.T) {
	dir := t.TempDir()
	tests := []struct{ name, yaml, field string }{
		{"default sampling", "modalities: {engine: {mtp_sampling: greedy}}", "modalities.engine.mtp_sampling"},
		{"default vocab", "modalities: {engine: {mtp_draft_vocab: tiny}}", "modalities.engine.mtp_draft_vocab"},
		{"default tokens low", "modalities: {engine: {vision_prefill_tokens: 63}}", "modalities.engine.vision_prefill_tokens"},
		{"default tokens high", "modalities: {engine: {vision_prefill_tokens: 32769}}", "modalities.engine.vision_prefill_tokens"},
		{"default checkpoint low", "modalities: {engine: {vision_checkpoint_tokens: 7}}", "modalities.engine.vision_checkpoint_tokens"},
		{"default checkpoint negative", "modalities: {engine: {vision_checkpoint_tokens: -1}}", "modalities.engine.vision_checkpoint_tokens"},
		{"default checkpoint high", "modalities: {engine: {vision_checkpoint_tokens: 1048577}}", "modalities.engine.vision_checkpoint_tokens"},
		{"default rows", "modalities: {engine: {vision_prefill_rows: -1}}", "modalities.engine.vision_prefill_rows"},
		{"model sampling", "models: [{id: x, path: " + dir + ", mtp_sampling: greedy}]", "models[0].mtp_sampling"},
		{"model vocab", "models: [{id: x, path: " + dir + ", mtp_draft_vocab: tiny}]", "models[0].mtp_draft_vocab"},
		{"model tokens", "models: [{id: x, path: " + dir + ", vision_prefill_tokens: 10}]", "models[0].vision_prefill_tokens"},
		{"model checkpoint", "models: [{id: x, path: " + dir + ", vision_checkpoint_tokens: 9999999}]", "models[0].vision_checkpoint_tokens"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := Load(writeFile(t, dir, "v.yaml", tc.yaml))
			if err == nil {
				err = cfg.Validate()
			}
			var fe *FieldError
			if !errors.As(err, &fe) || fe.Field != tc.field {
				t.Fatalf("got %v, want field %s", err, tc.field)
			}
		})
	}
}

func TestVisionTuningFlags(t *testing.T) {
	dir := t.TempDir()
	p := writeFile(t, dir, "c.yaml", "modalities: {engine: {mtp_sampling: match, vision_checkpoint_tokens: 512}}\nengine: {defaults: {fast_path: true}}\n")
	cfg, err := resolve(t, "--config", p)
	if err != nil {
		t.Fatal(err)
	}
	if e := cfg.Modalities.Engine; e.MtpSampling != "match" || e.VisionCheckpointTokens == nil || *e.VisionCheckpointTokens != 512 || e.MtpWideVerify != nil {
		t.Fatalf("file values: %+v", e.VisionTuning)
	}
	cfg, err = resolve(t, "--config", p, "--mtp-sampling", "speculative", "--mtp-draft-vocab", "short", "--mtp-wide-verify=false", "--mtp-depth-cost", "legacy", "--mtp-warmup=false", "--ngram-host-ids=false",
		"--qsa-prealloc-index", "--mtp-head-prefill=false", "--mtp-cost-recovery=false", "--mtp-seeded=false", "--vision-prefill-plain=false", "--ngram-readahead=false", "--ngram-resident-scales",
		"--vision-prefill-tokens", "8192", "--vision-checkpoint-tokens", "0", "--vision-prefill-rows", "3", "--fast-path=false")
	if err != nil {
		t.Fatal(err)
	}
	e := cfg.Modalities.Engine
	if e.MtpSampling != "speculative" || e.MtpDraftVocab != "short" || e.MtpDepthCost != "legacy" || e.VisionPrefillTokens != 8192 || e.VisionPrefillRows != 3 ||
		e.VisionCheckpointTokens == nil || *e.VisionCheckpointTokens != 0 {
		t.Fatalf("flags: %+v", e.VisionTuning)
	}
	for name, got := range map[string]*bool{
		"mtp_wide_verify": e.MtpWideVerify, "qsa_prealloc_index": e.QsaPreallocIndex, "mtp_head_prefill": e.MtpHeadPrefill, "mtp_cost_recovery": e.MtpCostRecovery, "mtp_warmup": e.MtpWarmup, "ngram_host_ids": e.NgramHostIds, "mtp_seeded": e.MtpSeeded,
		"vision_prefill_plain": e.VisionPrefillPlain, "ngram_readahead": e.NgramReadahead, "ngram_resident_scales": e.NgramResidentScales,
		"fast_path": cfg.Engine.Defaults.FastPath,
	} {
		want := map[string]bool{"qsa_prealloc_index": true, "ngram_resident_scales": true}[name]
		if got == nil || *got != want {
			t.Errorf("%s = %v, want %v", name, got, want)
		}
	}
}

func TestVisionTuningFlagValidation(t *testing.T) {
	for _, tc := range []struct {
		args  []string
		field string
	}{
		{[]string{"--mtp-sampling", "greedy"}, "modalities.engine.mtp_sampling"},
		{[]string{"--mtp-draft-vocab", "tiny"}, "modalities.engine.mtp_draft_vocab"},
		{[]string{"--mtp-depth-cost", "average"}, "modalities.engine.mtp_depth_cost"},
		{[]string{"--vision-prefill-tokens", "5"}, "modalities.engine.vision_prefill_tokens"},
		{[]string{"--vision-checkpoint-tokens", "3"}, "modalities.engine.vision_checkpoint_tokens"},
		{[]string{"--vision-prefill-rows", "-2"}, "modalities.engine.vision_prefill_rows"},
	} {
		_, err := resolve(t, tc.args...)
		var fe *FieldError
		if !errors.As(err, &fe) || fe.Field != tc.field {
			t.Errorf("%v: got %v, want field %s", tc.args, err, tc.field)
		}
	}
}

func TestVisionTuningFlagsUnsetNotApplied(t *testing.T) {
	cfg, err := resolve(t)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Modalities.Engine.VisionTuning != (VisionTuning{}) || cfg.Engine.Defaults.FastPath != nil {
		t.Fatalf("flag defaults leaked into the config: %+v", cfg.Modalities.Engine.VisionTuning)
	}
}

func TestCacheDiskIsAutoUntilSet(t *testing.T) {
	cfg, err := Load("")
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Engine.CacheDisk != CacheDiskAuto {
		t.Fatalf("default cache_disk = %d, want auto", cfg.Engine.CacheDisk)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	for in, want := range map[string]CacheDiskSize{"0": 0, "5GiB": 5 * gib, "auto": CacheDiskAuto} {
		cfg, err := resolve(t, "--cache-disk", in)
		if err != nil || cfg.Engine.CacheDisk != want {
			t.Fatalf("--cache-disk %s: %d %v", in, cfg.Engine.CacheDisk, err)
		}
	}
}

func TestCacheDiskAutoSpelling(t *testing.T) {
	dir := t.TempDir()
	cfg, err := Load(writeFile(t, dir, "auto.yaml", "engine: {cache_disk: auto}"))
	if err != nil || cfg.Engine.CacheDisk != CacheDiskAuto {
		t.Fatalf("%d %v", cfg.Engine.CacheDisk, err)
	}
	cfg, err = Load(writeFile(t, dir, "explicit.yaml", "engine: {cache_disk: 0}"))
	if err != nil || cfg.Engine.CacheDisk != 0 {
		t.Fatalf("%d %v", cfg.Engine.CacheDisk, err)
	}
	for _, bad := range []string{"engine: {cache_disk: lots}", "engine: {cache_disk: -1}", "engine: {cache_disk: [auto]}"} {
		if _, err := Load(writeFile(t, dir, "bad.yaml", bad)); err == nil {
			t.Errorf("%s accepted", bad)
		}
	}
	if _, err := resolve(t, "--cache-disk", "sometimes"); err == nil {
		t.Error("--cache-disk sometimes accepted")
	}
}

func TestVisionTokenOptionsTakeAuto(t *testing.T) {
	dir := t.TempDir()
	yaml := `
modalities:
  engine: {vision_prefill_tokens: 4096, vision_checkpoint_tokens: 512}
models:
  - {id: a, path: ` + dir + `, kind: vision, vision_prefill_tokens: auto, vision_checkpoint_tokens: AUTO}
`
	p := writeFile(t, dir, "auto.yaml", yaml)
	cfg, err := Load(p)
	if err != nil {
		t.Fatal(err)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	if m := cfg.Models[0]; m.VisionPrefillTokens != wire.TokenStepAuto || m.VisionCheckpointTokens == nil || *m.VisionCheckpointTokens != wire.TokenStepAuto {
		t.Fatalf("model: %+v", m.VisionTuning)
	}
	if e := cfg.Modalities.Engine; e.VisionPrefillTokens != 4096 || e.VisionCheckpointTokens == nil || *e.VisionCheckpointTokens != 512 {
		t.Fatalf("modalities.engine: %+v", e.VisionTuning)
	}
	// The flags take the word too and replace the numbers of the file.
	cfg, err = resolve(t, "--config", p, "--vision-prefill-tokens", "auto", "--vision-checkpoint-tokens=auto")
	if err != nil {
		t.Fatal(err)
	}
	if e := cfg.Modalities.Engine; e.VisionPrefillTokens != wire.TokenStepAuto || e.VisionCheckpointTokens == nil || *e.VisionCheckpointTokens != wire.TokenStepAuto {
		t.Fatalf("flags: %+v", e.VisionTuning)
	}
	if _, err := resolve(t, "--vision-prefill-tokens", "many"); err == nil {
		t.Fatal("a word that is not auto was accepted")
	}
	if _, err := Load(writeFile(t, dir, "bad.yaml", "modalities: {engine: {vision_prefill_tokens: many}}")); err == nil {
		t.Fatal("a word that is not auto was accepted in the file")
	}
}
