package models_test

import (
	"reflect"
	"slices"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

var seededOn, seededOff = true, false

func TestEngineOptionsMergeAndKind(t *testing.T) {
	defaults := models.EngineDefaults{
		ComputeDtype: "auto", VisionDtype: "float16", MoeActiveExperts: 4, MoeRescale: "token-alpha",
		Draft: "lookup", DraftSeeded: &seededOff,
	}
	tests := []struct {
		name     string
		defaults models.EngineDefaults
		spec     models.Spec
		want     models.EngineOptions
		args     []string
		absent   []string
	}{
		{
			name:   "nothing set passes nothing",
			want:   models.EngineOptions{},
			absent: []string{"--compute-dtype", "--vision-dtype", "--moe-active-experts", "--moe-rescale", "--draft", "--draft-seeded", "--no-draft-seeded"},
		},
		{
			name: "defaults reach a chat model without the vision dtype", defaults: defaults, spec: models.Spec{Kind: "chat"},
			want: models.EngineOptions{ComputeDtype: "auto", MoeActiveExperts: 4, MoeRescale: "token-alpha", Draft: "lookup", DraftSeeded: &seededOff},
			args: []string{"--compute-dtype", "auto", "--moe-active-experts", "4", "--moe-rescale", "token-alpha", "--draft", "lookup"}, absent: []string{"--vision-dtype"},
		},
		{
			name: "model values win", defaults: defaults,
			spec: models.Spec{Kind: "chat", ComputeDtype: "float16", MoeActiveExperts: 2, MoeRescale: "none", Draft: "off", DraftSeeded: &seededOn},
			want: models.EngineOptions{ComputeDtype: "float16", MoeActiveExperts: 2, MoeRescale: "none", Draft: "off", DraftSeeded: &seededOn},
			args: []string{"--compute-dtype", "float16", "--moe-active-experts", "2", "--moe-rescale", "none", "--draft", "off", "--draft-seeded"},
		},
		{
			name: "vision model takes the vision dtype and draft", defaults: defaults, spec: models.Spec{Kind: "vision", VisionDtype: "native"},
			want: models.EngineOptions{VisionDtype: "native", Draft: "lookup"}, args: []string{"--vision-dtype", "native", "--draft", "lookup"},
			absent: []string{"--compute-dtype", "--moe-active-experts", "--moe-rescale", "--draft-seeded", "--no-draft-seeded"},
		},
		{
			name: "draft off reaches a vision model, where it switches the MTP head off", defaults: defaults, spec: models.Spec{Kind: "vision", Draft: "off"},
			want: models.EngineOptions{VisionDtype: "float16", Draft: "off"}, args: []string{"--vision-dtype", "float16", "--draft", "off"},
			absent: []string{"--draft-seeded", "--no-draft-seeded"},
		},
		{
			name: "embedding model takes none", defaults: defaults, spec: models.Spec{Kind: "embedding"},
			want:   models.EngineOptions{},
			absent: []string{"--compute-dtype", "--vision-dtype", "--moe-active-experts", "--moe-rescale", "--draft", "--draft-seeded", "--no-draft-seeded"},
		},
		{
			name: "unknown kind takes what is set", defaults: defaults, spec: models.Spec{},
			want: models.EngineOptions{ComputeDtype: "auto", VisionDtype: "float16", MoeActiveExperts: 4, MoeRescale: "token-alpha", Draft: "lookup", DraftSeeded: &seededOff},
			args: []string{"--compute-dtype", "auto", "--vision-dtype", "float16", "--moe-active-experts", "4", "--moe-rescale", "token-alpha", "--draft", "lookup", "--no-draft-seeded"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, options{
				ids:   []string{"a"},
				limit: twoFit(),
				cfg:   func(c *models.Config) { c.Defaults = tc.defaults },
				specs: func(s *models.Spec) {
					s.Kind, s.ComputeDtype, s.VisionDtype = tc.spec.Kind, tc.spec.ComputeDtype, tc.spec.VisionDtype
					s.MoeActiveExperts, s.MoeRescale = tc.spec.MoeActiveExperts, tc.spec.MoeRescale
					s.Draft, s.DraftSeeded = tc.spec.Draft, tc.spec.DraftSeeded
				},
			})
			info, err := h.m.Get("a")
			if err != nil || !reflect.DeepEqual(info.Options, tc.want) {
				t.Fatalf("effective options %+v, want %+v", info.Options, tc.want)
			}
			h.loadIdle("a")
			args := h.fake.Last("a").Spec.Args()
			for i := 0; i+1 < len(tc.args); i += 2 {
				at := slices.Index(args, tc.args[i])
				if at < 0 || args[at+1] != tc.args[i+1] {
					t.Errorf("args %v lack %s %s", args, tc.args[i], tc.args[i+1])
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
