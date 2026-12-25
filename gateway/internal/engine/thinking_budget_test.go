package engine_test

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestThinkingBudgetOption(t *testing.T) {
	zero, budget, auto, off := wire.ThinkingBudget(0), wire.ThinkingBudget(1024), wire.ThinkingBudgetAuto, wire.ThinkingBudgetOff
	tests := []struct {
		name   string
		spec   engine.Spec
		arg    string
		wantKV any
	}{
		{name: "unset is not passed", spec: engine.Spec{ModelPath: "/m", Socket: "/s"}},
		{name: "value", spec: engine.Spec{ModelPath: "/m", Socket: "/s", ThinkingBudget: &budget}, arg: "1024", wantKV: float64(1024)},
		{name: "auto is passed as a word", spec: engine.Spec{ModelPath: "/m", Socket: "/s", ThinkingBudget: &auto}, arg: "auto", wantKV: "auto"},
		{name: "off is passed as a word", spec: engine.Spec{ModelPath: "/m", Socket: "/s", ThinkingBudget: &off}, arg: "off", wantKV: "off"},
		{name: "zero is passed", spec: engine.Spec{ModelPath: "/m", Socket: "/s", ThinkingBudget: &zero}, arg: "0", wantKV: float64(0)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			args := tc.spec.Args()
			at := slices.Index(args, "--thinking-budget")
			frame, err := tc.spec.LoadFrame()
			if err != nil {
				t.Fatal(err)
			}
			var got map[string]any
			if err := json.Unmarshal(frame, &got); err != nil {
				t.Fatal(err)
			}
			if tc.arg == "" {
				if at >= 0 {
					t.Errorf("args carry unset --thinking-budget: %v", args)
				}
				if _, ok := got["thinking_budget"]; ok {
					t.Errorf("load frame carries unset thinking_budget")
				}
				return
			}
			if at < 0 || args[at+1] != tc.arg {
				t.Errorf("args %v lack --thinking-budget %s", args, tc.arg)
			}
			if got["thinking_budget"] != tc.wantKV {
				t.Errorf("load frame thinking_budget = %v, want %v", got["thinking_budget"], tc.wantKV)
			}
		})
	}
}
