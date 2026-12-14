package engine_test

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
)

func TestSpecDtypeAndMoeOptions(t *testing.T) {
	tests := []struct {
		name     string
		spec     engine.Spec
		wantArgs []string
		// wantFlags are flags without a value.
		wantFlags []string
		wantKeys  map[string]any
		absent    []string
	}{
		{
			name:   "unset passes nothing",
			spec:   engine.Spec{ModelPath: "/m", Socket: "/s"},
			absent: []string{"compute_dtype", "vision_dtype", "moe_active_experts", "moe_rescale", "draft", "draft_seeded"},
		},
		{
			name:     "compute dtype",
			spec:     engine.Spec{ModelPath: "/m", Socket: "/s", ComputeDtype: "float16"},
			wantArgs: []string{"--compute-dtype", "float16"},
			wantKeys: map[string]any{"compute_dtype": "float16"},
			absent:   []string{"vision_dtype", "moe_active_experts", "moe_rescale", "draft", "draft_seeded"},
		},
		{
			name:     "vision dtype",
			spec:     engine.Spec{ModelPath: "/m", Socket: "/s", VisionDtype: "native"},
			wantArgs: []string{"--vision-dtype", "native"},
			wantKeys: map[string]any{"vision_dtype": "native"},
			absent:   []string{"compute_dtype", "moe_active_experts", "moe_rescale", "draft", "draft_seeded"},
		},
		{
			name:     "moe",
			spec:     engine.Spec{ModelPath: "/m", Socket: "/s", MoeActiveExperts: 6, MoeRescale: "token-alpha"},
			wantArgs: []string{"--moe-active-experts", "6", "--moe-rescale", "token-alpha"},
			wantKeys: map[string]any{"moe_active_experts": float64(6), "moe_rescale": "token-alpha"},
			absent:   []string{"compute_dtype", "vision_dtype"},
		},
		{
			name:      "draft lookup seeded",
			spec:      engine.Spec{ModelPath: "/m", Socket: "/s", Draft: "lookup", DraftSeeded: boolPtr(true)},
			wantArgs:  []string{"--draft", "lookup"},
			wantFlags: []string{"--draft-seeded"},
			wantKeys:  map[string]any{"draft": "lookup", "draft_seeded": true},
		},
		{
			name:      "draft seeded off is explicit",
			spec:      engine.Spec{ModelPath: "/m", Socket: "/s", DraftSeeded: boolPtr(false)},
			wantFlags: []string{"--no-draft-seeded"},
			wantKeys:  map[string]any{"draft_seeded": false},
			absent:    []string{"draft"},
		},
		{
			name:     "rescale alone",
			spec:     engine.Spec{ModelPath: "/m", Socket: "/s", MoeRescale: "none"},
			wantArgs: []string{"--moe-rescale", "none"},
			wantKeys: map[string]any{"moe_rescale": "none"},
			absent:   []string{"moe_active_experts"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			args := tc.spec.Args()
			for i := 0; i+1 < len(tc.wantArgs); i += 2 {
				at := slices.Index(args, tc.wantArgs[i])
				if at < 0 || at+1 >= len(args) || args[at+1] != tc.wantArgs[i+1] {
					t.Errorf("args %v lack %s %s", args, tc.wantArgs[i], tc.wantArgs[i+1])
				}
			}
			for _, flag := range tc.wantFlags {
				if !slices.Contains(args, flag) {
					t.Errorf("args %v lack %s", args, flag)
				}
			}
			frame, err := tc.spec.LoadFrame()
			if err != nil {
				t.Fatal(err)
			}
			var got map[string]any
			if err := json.Unmarshal(frame, &got); err != nil {
				t.Fatal(err)
			}
			for key, want := range tc.wantKeys {
				if got[key] != want {
					t.Errorf("load frame %s = %v, want %v", key, got[key], want)
				}
			}
			for _, key := range tc.absent {
				if _, ok := got[key]; ok {
					t.Errorf("load frame carries unset %s", key)
				}
				if slices.Contains(args, flagOf(key)) {
					t.Errorf("args carry unset %s: %v", key, args)
				}
			}
		})
	}
}

func boolPtr(v bool) *bool { return &v }

func flagOf(key string) string {
	return "--" + strings.ReplaceAll(key, "_", "-")
}
