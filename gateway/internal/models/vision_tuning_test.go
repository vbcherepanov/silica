package models_test

import (
	"reflect"
	"slices"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestVisionTuningMergeAndKind(t *testing.T) {
	on, off, zero := true, false, wire.TokenStep(0)
	defaults := models.EngineDefaults{
		FastPath: &on,
		Vision:   engine.VisionTuning{MtpSampling: "match", MtpWideVerify: &on, VisionPrefillTokens: 4096, VisionCheckpointTokens: &zero},
	}
	own := engine.VisionTuning{MtpWideVerify: &off, MtpDraftVocab: "short"}
	merged := engine.VisionTuning{MtpSampling: "match", MtpDraftVocab: "short", MtpWideVerify: &off, VisionPrefillTokens: 4096, VisionCheckpointTokens: &zero}
	tests := []struct {
		name   string
		kind   string
		want   models.EngineOptions
		args   []string
		absent []string
	}{
		{
			name: "vision model merges and gets everything", kind: "vision",
			want: models.EngineOptions{FastPath: &on, Vision: merged},
			args: []string{"--fast-path", "--mtp-sampling", "match", "--mtp-draft-vocab", "short", "--no-mtp-wide-verify", "--vision-prefill-tokens", "4096", "--vision-checkpoint-tokens", "0"},
		},
		{
			name: "chat model keeps only the fast path", kind: "chat",
			want:   models.EngineOptions{FastPath: &on},
			args:   []string{"--fast-path"},
			absent: []string{"--mtp-sampling", "--mtp-draft-vocab", "--no-mtp-wide-verify", "--mtp-wide-verify", "--vision-prefill-tokens", "--vision-checkpoint-tokens"},
		},
		{
			name: "embedding takes none", kind: "embedding",
			want:   models.EngineOptions{},
			absent: []string{"--fast-path", "--mtp-sampling", "--no-mtp-wide-verify", "--vision-prefill-tokens", "--vision-checkpoint-tokens"},
		},
		{
			name: "unknown kind takes what is set", kind: "",
			want: models.EngineOptions{FastPath: &on, Vision: merged},
			args: []string{"--fast-path", "--mtp-sampling", "match", "--no-mtp-wide-verify", "--vision-checkpoint-tokens", "0"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, options{
				ids:   []string{"a"},
				limit: twoFit(),
				cfg:   func(c *models.Config) { c.Defaults = defaults },
				specs: func(s *models.Spec) { s.Kind, s.Vision = tc.kind, own },
			})
			info, err := h.m.Get("a")
			if err != nil || !reflect.DeepEqual(info.Options, tc.want) {
				t.Fatalf("effective options %+v, want %+v", info.Options, tc.want)
			}
			h.loadIdle("a")
			args := h.fake.Last("a").Spec.Args()
			for i := 0; i < len(tc.args); i++ {
				if !slices.Contains(args, tc.args[i]) {
					t.Errorf("args %v lack %s", args, tc.args[i])
				}
			}
			for _, flag := range tc.absent {
				if slices.Contains(args, flag) {
					t.Errorf("args %v carry %s", args, flag)
				}
			}
		})
	}
}

func TestVisionTuningUnsetPassesNothing(t *testing.T) {
	h := newHarness(t, options{ids: []string{"a"}, limit: twoFit(), specs: func(s *models.Spec) { s.Kind = "vision" }})
	h.loadIdle("a")
	for _, a := range h.fake.Last("a").Spec.Args() {
		switch a {
		case "--fast-path", "--no-fast-path", "--mtp-sampling", "--mtp-draft-vocab", "--vision-prefill-tokens", "--vision-checkpoint-tokens", "--vision-prefill-rows":
			t.Errorf("unset option passed: %s", a)
		}
	}
}
