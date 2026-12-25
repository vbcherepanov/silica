package models_test

import (
	"slices"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestThinkingBudgetMergeAndKind(t *testing.T) {
	def, own, zero, off := wire.ThinkingBudget(2048), wire.ThinkingBudget(256), wire.ThinkingBudget(0), wire.ThinkingBudgetOff
	tests := []struct {
		name     string
		defaults *wire.ThinkingBudget
		spec     models.Spec
		want     *wire.ThinkingBudget
		arg      string
	}{
		{name: "unset passes nothing", spec: models.Spec{Kind: "chat"}},
		{name: "default reaches chat model", defaults: &def, spec: models.Spec{Kind: "chat"}, want: &def, arg: "2048"},
		{name: "model wins", defaults: &def, spec: models.Spec{Kind: "chat", ThinkingBudget: &own}, want: &own, arg: "256"},
		{name: "model zero wins over default", defaults: &def, spec: models.Spec{Kind: "chat", ThinkingBudget: &zero}, want: &zero, arg: "0"},
		{name: "off wins over a default number", defaults: &def, spec: models.Spec{Kind: "chat", ThinkingBudget: &off}, want: &off, arg: "off"},
		{name: "default reaches vision model", defaults: &def, spec: models.Spec{Kind: "vision"}, want: &def, arg: "2048"},
		{name: "vision model's own wins", defaults: &def, spec: models.Spec{Kind: "vision", ThinkingBudget: &off}, want: &off, arg: "off"},
		{name: "embedding takes none", defaults: &def, spec: models.Spec{Kind: "embedding"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, options{
				ids:   []string{"a"},
				limit: twoFit(),
				cfg:   func(c *models.Config) { c.Defaults.ThinkingBudget = tc.defaults },
				specs: func(s *models.Spec) { s.Kind, s.ThinkingBudget = tc.spec.Kind, tc.spec.ThinkingBudget },
			})
			info, err := h.m.Get("a")
			if err != nil {
				t.Fatal(err)
			}
			got := info.Options.ThinkingBudget
			if (got == nil) != (tc.want == nil) || (got != nil && *got != *tc.want) {
				t.Fatalf("effective budget %v, want %v", got, tc.want)
			}
			h.loadIdle("a")
			args := h.fake.Last("a").Spec.Args()
			at := slices.Index(args, "--thinking-budget")
			switch {
			case tc.arg == "" && at >= 0:
				t.Errorf("args %v carry --thinking-budget", args)
			case tc.arg != "" && (at < 0 || args[at+1] != tc.arg):
				t.Errorf("args %v lack --thinking-budget %s", args, tc.arg)
			}
		})
	}
}
