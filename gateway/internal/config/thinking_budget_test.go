package config

import (
	"errors"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestThinkingBudgetConfig(t *testing.T) {
	dir := t.TempDir()
	cfg, err := Load(writeFile(t, dir, "ok.yaml", "engine: {defaults: {thinking_budget: 2048}}\nmodels:\n  - {id: a, path: "+dir+", thinking_budget: 0}\n  - {id: b, path: "+dir+"}\n"))
	if err != nil {
		t.Fatal(err)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	if d := cfg.Engine.Defaults.ThinkingBudget; d == nil || *d != 2048 {
		t.Fatalf("default: %v", d)
	}
	if a := cfg.Models[0].ThinkingBudget; a == nil || *a != 0 {
		t.Fatalf("model a: %v", a)
	}
	if b := cfg.Models[1].ThinkingBudget; b != nil {
		t.Fatalf("model b: %v", b)
	}
	if def, err := Load(""); err != nil || def.Engine.Defaults.ThinkingBudget != nil {
		t.Fatalf("unset by default: %v %v", err, def.Engine.Defaults.ThinkingBudget)
	}
}

func TestThinkingBudgetWordsInConfig(t *testing.T) {
	dir := t.TempDir()
	cfg, err := Load(writeFile(t, dir, "w.yaml", "engine: {defaults: {thinking_budget: off}}\nmodels:\n  - {id: a, path: "+dir+", kind: vision, thinking_budget: auto}\n  - {id: b, path: "+dir+", kind: vision, thinking_budget: 4096}\n"))
	if err != nil {
		t.Fatal(err)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatalf("a vision model takes a thinking budget: %v", err)
	}
	if d := cfg.Engine.Defaults.ThinkingBudget; d == nil || *d != wire.ThinkingBudgetOff {
		t.Fatalf("default: %v", d)
	}
	if a := cfg.Models[0].ThinkingBudget; a == nil || *a != wire.ThinkingBudgetAuto {
		t.Fatalf("model a: %v", a)
	}
	if b := cfg.Models[1].ThinkingBudget; b == nil || *b != 4096 {
		t.Fatalf("model b: %v", b)
	}
	if _, err := Load(writeFile(t, dir, "bad.yaml", "engine: {defaults: {thinking_budget: forever}}\n")); err == nil {
		t.Fatal("an unknown word must not load")
	}
}

func TestThinkingBudgetValidationNamesField(t *testing.T) {
	dir := t.TempDir()
	tests := []struct{ name, yaml, field string }{
		{"default negative", "engine: {defaults: {thinking_budget: -1}}", "engine.defaults.thinking_budget"},
		{"model negative", "models: [{id: x, path: " + dir + ", thinking_budget: -4}]", "models[0].thinking_budget"},
		{"on asr", "models: [{id: x, path: " + dir + ", kind: asr, thinking_budget: off}]", "models[0].thinking_budget"},
		{"on embedding", "models: [{id: x, path: " + dir + ", kind: embedding, thinking_budget: 8}]", "models[0].thinking_budget"},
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

func TestThinkingBudgetFlag(t *testing.T) {
	dir := t.TempDir()
	p := writeFile(t, dir, "c.yaml", "engine: {defaults: {thinking_budget: 100}}\n")
	tests := []struct {
		name    string
		args    []string
		want    *wire.ThinkingBudget
		wantErr string
	}{
		{name: "unset", want: nil},
		{name: "file stays", args: []string{"--config", p}, want: budgetPtr(100)},
		{name: "flag overrides", args: []string{"--config", p, "--thinking-budget", "512"}, want: budgetPtr(512)},
		{name: "zero flag", args: []string{"--thinking-budget", "0"}, want: budgetPtr(0)},
		{name: "auto flag over a number", args: []string{"--config", p, "--thinking-budget", "auto"}, want: budgetPtr(wire.ThinkingBudgetAuto)},
		{name: "off flag", args: []string{"--thinking-budget", "off"}, want: budgetPtr(wire.ThinkingBudgetOff)},
		{name: "negative", args: []string{"--thinking-budget", "-1"}, wantErr: "engine.defaults.thinking_budget"},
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
			got := cfg.Engine.Defaults.ThinkingBudget
			if (got == nil) != (tc.want == nil) || (got != nil && *got != *tc.want) {
				t.Fatalf("got %v, want %v", got, tc.want)
			}
		})
	}
}

func budgetPtr(v wire.ThinkingBudget) *wire.ThinkingBudget { return &v }
