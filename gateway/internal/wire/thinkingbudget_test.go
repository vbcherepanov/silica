package wire

import (
	"encoding/json"
	"testing"
)

func TestThinkingBudgetJSON(t *testing.T) {
	for _, tc := range []struct {
		budget ThinkingBudget
		wire   string
	}{
		{0, `0`}, {2048, `2048`}, {ThinkingBudgetAuto, `"auto"`}, {ThinkingBudgetOff, `"off"`},
	} {
		raw, err := json.Marshal(Generate{ThinkingBudget: &tc.budget})
		if err != nil {
			t.Fatal(err)
		}
		var sent struct {
			Budget json.RawMessage `json:"thinking_budget"`
		}
		if err := json.Unmarshal(raw, &sent); err != nil || string(sent.Budget) != tc.wire {
			t.Fatalf("%s: sent %s (%v), want %s", tc.budget, sent.Budget, err, tc.wire)
		}
		var back ThinkingBudget
		if err := json.Unmarshal(sent.Budget, &back); err != nil || back != tc.budget {
			t.Fatalf("%s: read back %s (%v)", tc.budget, back, err)
		}
	}
	raw, err := json.Marshal(Generate{})
	if err != nil {
		t.Fatal(err)
	}
	var unset map[string]json.RawMessage
	if err := json.Unmarshal(raw, &unset); err != nil {
		t.Fatal(err)
	}
	if _, ok := unset["thinking_budget"]; ok {
		t.Fatalf("an unset budget must not be sent: %s", raw)
	}
}

func TestThinkingBudgetRefusesWhatIsNotABudget(t *testing.T) {
	for _, raw := range []string{`"8"`, `"forever"`, `1.5`, `1e3`, `true`, `+4`, `99999999999999999999`, `-9223372036854775808`, `-9223372036854775807`} {
		var b ThinkingBudget
		if err := json.Unmarshal([]byte(raw), &b); err == nil {
			t.Errorf("%s was read as %s", raw, b)
		}
	}
	for _, text := range []string{"", "forever", "1.5", "-9223372036854775808"} {
		if b, err := ParseThinkingBudget(text); err == nil {
			t.Errorf("%q was parsed as %s", text, b)
		}
	}
	for text, want := range map[string]ThinkingBudget{" AUTO ": ThinkingBudgetAuto, "Off": ThinkingBudgetOff, "12": 12, "-3": -3} {
		if b, err := ParseThinkingBudget(text); err != nil || b != want {
			t.Errorf("%q: %s, %v", text, b, err)
		}
	}
	if ThinkingBudget(-3).Valid() || !ThinkingBudget(0).Valid() || !ThinkingBudgetOff.Valid() {
		t.Error("Valid: a negative number is not a budget; 0 and the words are")
	}
}
