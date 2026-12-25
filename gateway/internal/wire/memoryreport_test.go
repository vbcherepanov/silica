package wire

import (
	"encoding/json"
	"testing"
)

func TestReadyMemoryCarriesTheLoadPeakAndThePass(t *testing.T) {
	var ready Ready
	raw := `{"protocol":1,"memory":{"sizing":"auto","baseline_bytes":680,"load_peak_bytes":1090,"pass_bytes":1000}}`
	if err := json.Unmarshal([]byte(raw), &ready); err != nil {
		t.Fatal(err)
	}
	if m := ready.Memory; m.BaselineBytes != 680 || m.LoadPeakBytes != 1090 || m.PassBytes != 1000 {
		t.Fatalf("memory %+v", m)
	}
	var older Ready
	if err := json.Unmarshal([]byte(`{"memory":{"sizing":"auto","baseline_bytes":680}}`), &older); err != nil || older.Memory.LoadPeakBytes != 0 || older.Memory.PassBytes != 0 {
		t.Fatalf("an engine that reports neither: %+v (%v)", older.Memory, err)
	}
}
