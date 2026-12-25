package config

import (
	"errors"
	"flag"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestEngineOptionsValidationNamesField(t *testing.T) {
	dir := t.TempDir()
	tests := []struct {
		name  string
		yaml  string
		field string
	}{
		{"default compute dtype", "engine: {defaults: {compute_dtype: half}}", "engine.defaults.compute_dtype"},
		{"default experts", "engine: {defaults: {moe_active_experts: -1}}", "engine.defaults.moe_active_experts"},
		{"default rescale", "engine: {defaults: {moe_rescale: alpha}}", "engine.defaults.moe_rescale"},
		{"default vision dtype", "modalities: {engine: {vision_dtype: bf16}}", "modalities.engine.vision_dtype"},
		{"model compute dtype", "models: [{id: x, path: " + dir + ", compute_dtype: fp8}]", "models[0].compute_dtype"},
		{"model vision dtype", "models: [{id: x, path: " + dir + ", vision_dtype: fp8}]", "models[0].vision_dtype"},
		{"model experts", "models: [{id: x, path: " + dir + ", moe_active_experts: -3}]", "models[0].moe_active_experts"},
		{"model rescale", "models: [{id: x, path: " + dir + ", moe_rescale: beta}]", "models[0].moe_rescale"},
		{"moe on embedding", "models: [{id: x, path: " + dir + ", kind: embedding, moe_active_experts: 4}]", "models[0].moe_active_experts"},
		{"default draft", "engine: {defaults: {draft: fast}}", "engine.defaults.draft"},
		{"model draft", "models: [{id: x, path: " + dir + ", draft: fast}]", "models[0].draft"},
		{"draft on rerank", "models: [{id: x, path: " + dir + ", kind: rerank, draft: lookup}]", "models[0].draft"},
		{"draft seeded on tts", "models: [{id: x, path: " + dir + ", kind: tts, draft_seeded: true}]", "models[0].draft_seeded"},
		{"draft seeded on vision", "models: [{id: x, path: " + dir + ", kind: vision, draft_seeded: true}]", "models[0].draft_seeded"},
		{"moe on vision", "models: [{id: x, path: " + dir + ", kind: vision, moe_rescale: token-alpha}]", "models[0].moe_active_experts"},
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

func TestEngineOptionsAccepted(t *testing.T) {
	dir := t.TempDir()
	yaml := `
engine:
  defaults: {compute_dtype: auto, moe_active_experts: 4, moe_rescale: token-alpha, draft: lookup, draft_seeded: false}
modalities:
  engine: {vision_dtype: float16}
models:
  - {id: a, path: ` + dir + `, compute_dtype: float16, moe_active_experts: 2, moe_rescale: none, vision_dtype: native, draft: "off", draft_seeded: true}
  - {id: b, path: ` + dir + `, kind: chat, moe_active_experts: 8}
  - {id: c, path: ` + dir + `, kind: embedding}
`
	cfg, err := Load(writeFile(t, dir, "ok.yaml", yaml))
	if err != nil {
		t.Fatal(err)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	d := cfg.Engine.Defaults
	if d.ComputeDtype != "auto" || d.MoeActiveExperts != 4 || d.MoeRescale != "token-alpha" || cfg.Modalities.Engine.VisionDtype != "float16" {
		t.Fatalf("defaults: %+v vision=%q", d, cfg.Modalities.Engine.VisionDtype)
	}
	if d.Draft != "lookup" || d.DraftSeeded == nil || *d.DraftSeeded {
		t.Fatalf("draft defaults: %q %v", d.Draft, d.DraftSeeded)
	}
	a := cfg.Models[0]
	if a.Draft != "off" || a.DraftSeeded == nil || !*a.DraftSeeded {
		t.Fatalf("model draft: %q %v", a.Draft, a.DraftSeeded)
	}
	if a.ComputeDtype != "float16" || a.MoeActiveExperts != 2 || a.MoeRescale != "none" || a.VisionDtype != "native" {
		t.Fatalf("model a: %+v", a)
	}
}

func TestEngineOptionsUnsetByDefault(t *testing.T) {
	cfg, err := Load("")
	if err != nil {
		t.Fatal(err)
	}
	d := cfg.Engine.Defaults
	if d.ComputeDtype != "" || d.MoeActiveExperts != 0 || d.MoeRescale != "" || d.Draft != "" || d.DraftSeeded != nil || cfg.Modalities.Engine.VisionDtype != "" {
		t.Fatalf("an option is set without being asked: %+v", cfg)
	}
}

func TestEngineOptionFlags(t *testing.T) {
	dir := t.TempDir()
	p := writeFile(t, dir, "c.yaml", "engine: {defaults: {compute_dtype: native, moe_rescale: none}}\n")
	tests := []struct {
		name    string
		args    []string
		compute string
		vision  string
		experts int
		rescale string
		draft   string
		seeded  *bool
		wantErr string
	}{
		{name: "file values stay", args: []string{"--config", p}, compute: "native", rescale: "none"},
		{name: "flags override", args: []string{"--config", p, "--compute-dtype", "auto", "--vision-dtype", "float16", "--moe-active-experts", "6", "--moe-rescale", "token-alpha", "--draft", "lookup", "--draft-seeded"},
			compute: "auto", vision: "float16", experts: 6, rescale: "token-alpha", draft: "lookup", seeded: boolPtr(true)},
		{name: "seeded off", args: []string{"--draft-seeded=false"}, seeded: boolPtr(false)},
		{name: "bad draft", args: []string{"--draft", "fast"}, wantErr: "engine.defaults.draft"},
		{name: "bad dtype", args: []string{"--compute-dtype", "half"}, wantErr: "engine.defaults.compute_dtype"},
		{name: "bad vision dtype", args: []string{"--vision-dtype", "half"}, wantErr: "modalities.engine.vision_dtype"},
		{name: "negative experts", args: []string{"--moe-active-experts", "-1"}, wantErr: "engine.defaults.moe_active_experts"},
		{name: "bad rescale", args: []string{"--moe-rescale", "x"}, wantErr: "engine.defaults.moe_rescale"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := resolve(t, tc.args...)
			if tc.wantErr != "" {
				var fe *FieldError
				if !errors.As(err, &fe) || fe.Field != tc.wantErr {
					t.Fatalf("got %v, want field %s", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			d := cfg.Engine.Defaults
			if d.ComputeDtype != tc.compute || cfg.Modalities.Engine.VisionDtype != tc.vision || d.MoeActiveExperts != tc.experts || d.MoeRescale != tc.rescale || d.Draft != tc.draft || !sameBool(d.DraftSeeded, tc.seeded) {
				t.Fatalf("got %+v vision=%q", d, cfg.Modalities.Engine.VisionDtype)
			}
		})
	}
}

func boolPtr(v bool) *bool { return &v }

func sameBool(a, b *bool) bool { return a == nil && b == nil || a != nil && b != nil && *a == *b }

func TestStateDirRefusesAnUnexpandedHome(t *testing.T) {
	cfg := Default()
	if dir := cfg.StateDir(); dir != "" {
		t.Fatalf("an unexpanded default gave the state dir %q", dir)
	}
	if cfg.VoicesDir() != "" || cfg.MediaDir() != "" {
		t.Fatalf("derived dirs of an unexpanded default: %q %q", cfg.VoicesDir(), cfg.MediaDir())
	}
	t.Setenv("HOME", t.TempDir())
	if err := cfg.Normalize(); err != nil {
		t.Fatal(err)
	}
	if dir := cfg.StateDir(); dir == "" || dir[0] != '/' {
		t.Fatalf("a normalized config must have an absolute state dir: %q", dir)
	}
}

func TestFlagHelpFollowsTheEngineDefaults(t *testing.T) {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	RegisterServeFlags(fs)
	for name, def := range map[string]string{
		"compute-dtype": wire.DefaultComputeDtype, "vision-dtype": wire.DefaultVisionDtype,
		"moe-rescale": wire.DefaultMoeRescale, "draft": wire.DefaultDraft,
	} {
		if usage := fs.Lookup(name).Usage; !strings.Contains(usage, "engine default, "+def+")") {
			t.Errorf("--%s help %q does not name the engine default %q", name, usage, def)
		}
	}
}
