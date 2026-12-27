package models_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func calibrationKey(t *testing.T, dir string) models.VariantKey {
	t.Helper()
	key, err := models.ModelKey(dir)
	if err != nil {
		t.Fatal(err)
	}
	on := true
	return models.VariantKey{Model: key, ID: "m", EngineVersion: "1.0", MLXVersion: "0.30", Options: models.OptionsHash("chat", "float16", "", &on, nil, 0, "", false)}
}

func TestCalibrationKeepsMaximaAcrossRestarts(t *testing.T) {
	dir := mkModel(t, t.TempDir(), "m")
	path := filepath.Join(t.TempDir(), "state", models.CalibrationFileName)
	c := models.OpenCalibration(path, 64*gib, nil)
	k := calibrationKey(t, dir)
	c.ObserveReady(k, wire.MemoryReport{BaselineBytes: 5 * gib, KVLayers: 36})
	c.ObserveReady(k, wire.MemoryReport{BaselineBytes: 4 * gib, KVLayers: 36})
	c.ObserveActivation(k, 4096, 0)
	c.ObserveActivation(k, 8192, 0)
	c.ObserveStats(k, wire.Stats{WorkingPeakBytes: 700 * mib})
	c.ObserveStats(k, wire.Stats{WorkingPeakBytes: 300 * mib})
	if fi, err := os.Stat(path); err != nil || fi.Mode().Perm() != 0o600 {
		t.Fatalf("file: %v %v", fi, err)
	}
	if left, _ := filepath.Glob(path + ".*"); len(left) != 0 {
		t.Fatalf("temporary files left behind: %v", left)
	}

	reopened := models.OpenCalibration(path, 64*gib, nil)
	v, ok := reopened.Lookup(k)
	if !ok || v.BaselineBytes != 5*gib || v.ActivationBytesPerToken != 8192 || v.WorkingPeakBytes != 700*mib || v.KVLayers != 36 || v.Loads != 2 {
		t.Fatalf("variant after a restart: %+v %v", v, ok)
	}
	// Before the first ready of a run the gateway does not know the MLX version: any version matches.
	unversioned := k
	unversioned.MLXVersion = ""
	if v, ok := reopened.Lookup(unversioned); !ok || v.BaselineBytes != 5*gib {
		t.Fatalf("lookup without an MLX version: %+v %v", v, ok)
	}
}

func TestCalibrationMissesWhenAKeyPartChanges(t *testing.T) {
	dir := mkModel(t, t.TempDir(), "m")
	c := models.OpenCalibration("", 64*gib, nil)
	k := calibrationKey(t, dir)
	c.ObserveReady(k, wire.MemoryReport{BaselineBytes: 5 * gib})

	engine := k
	engine.EngineVersion = "1.1"
	mlx := k
	mlx.MLXVersion = "0.31"
	off := false
	option := k
	option.Options = models.OptionsHash("chat", "float16", "", &off, nil, 0, "", false)
	for name, changed := range map[string]models.VariantKey{"engine version": engine, "mlx version": mlx, "option": option} {
		if v, ok := c.Lookup(changed); ok {
			t.Errorf("a changed %s still finds %+v", name, v)
		}
	}
	// Rewriting a weights file changes its modification time, and with it the key of the folder.
	later := time.Now().Add(time.Hour)
	if err := os.Chtimes(filepath.Join(dir, "model.safetensors"), later, later); err != nil {
		t.Fatal(err)
	}
	touched := calibrationKey(t, dir)
	if touched.Model == k.Model {
		t.Fatal("the model key ignores the modification time of the weights")
	}
	if v, ok := c.Lookup(touched); ok {
		t.Errorf("changed files still find %+v", v)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"num_hidden_layers":2}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if again := calibrationKey(t, dir); again.Model == touched.Model {
		t.Fatal("the model key ignores config.json")
	}
	if v, ok := c.Lookup(k); !ok || v.BaselineBytes != 5*gib {
		t.Fatalf("the original key must still hit: %+v %v", v, ok)
	}
}

func TestCalibrationSetsACorruptFileAsideAndStartsEmpty(t *testing.T) {
	for name, content := range map[string]string{
		"not json":      "{not json",
		"wrong version": `{"version":2,"physical_bytes":1,"runtimes":{},"models":{}}`,
		"unknown field": `{"version":1,"physical_bytes":1,"runtimes":{},"models":{},"extra":1}`,
	} {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), models.CalibrationFileName)
			if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
				t.Fatal(err)
			}
			c := models.OpenCalibration(path, 1, nil)
			if _, ok := c.Lookup(models.VariantKey{Model: "x"}); ok {
				t.Fatal("a corrupt file gave a measurement")
			}
			aside, _ := filepath.Glob(path + ".corrupt-*")
			if len(aside) != 1 {
				t.Fatalf("the file was not kept aside: %v", aside)
			}
			if kept, err := os.ReadFile(aside[0]); err != nil || string(kept) != content {
				t.Fatalf("kept copy: %q %v", kept, err)
			}
			// The gateway starts with an empty store and writes a fresh file on the next measurement.
			c.ObserveRuntime(models.RuntimeKey{EngineVersion: "1.0"}, gib/2)
			if raw, err := os.ReadFile(path); err != nil || !strings.Contains(string(raw), `"runtime_bytes": 536870912`) {
				t.Fatalf("fresh file: %q %v", raw, err)
			}
		})
	}
}

func TestCalibrationOfAnotherMachineSizeIsDropped(t *testing.T) {
	path := filepath.Join(t.TempDir(), models.CalibrationFileName)
	c := models.OpenCalibration(path, 64*gib, nil)
	c.ObserveRuntime(models.RuntimeKey{EngineVersion: "1.0"}, gib/2)
	if _, ok := models.OpenCalibration(path, 64*gib, nil).Runtime(models.RuntimeKey{EngineVersion: "1.0"}); !ok {
		t.Fatal("the same machine must keep its measurements")
	}
	if _, ok := models.OpenCalibration(path, 128*gib, nil).Runtime(models.RuntimeKey{EngineVersion: "1.0"}); ok {
		t.Fatal("measurements of a machine of another size were kept")
	}
}

func TestCalibrationKillsWidenAndResetForgets(t *testing.T) {
	c := models.OpenCalibration("", 64*gib, nil)
	k := models.VariantKey{Model: "abc", ID: "m", EngineVersion: "1.0", Options: "o"}
	c.NoteKill(k, models.KillNote{Kind: models.KillAtLimit, WorkingFloor: 2 * gib})
	c.NoteKill(k, models.KillNote{Kind: models.KillWhileLoading, BaselineFloor: 6 * gib})
	// Nothing narrows a floor: a later, smaller figure is ignored.
	v := c.NoteKill(k, models.KillNote{Kind: models.KillUnderPressure, WorkingFloor: gib, BaselineFloor: gib})
	if v.LimitKills != 2 || v.PressureKills != 1 || v.WorkingFloorBytes != 2*gib || v.BaselineFloorBytes != 6*gib {
		t.Fatalf("%+v", v)
	}
	// The first ready names the MLX version; the kills recorded before it stay with the variant.
	k.MLXVersion = "0.30"
	if v := c.ObserveReady(k, wire.MemoryReport{BaselineBytes: 5 * gib}); v.LimitKills != 2 || v.WorkingFloorBytes != 2*gib || v.Loads != 1 {
		t.Fatalf("after ready: %+v", v)
	}
	if v := c.NoteKill(models.VariantKey{ID: "unreadable"}, models.KillNote{Kind: models.KillAtLimit}); v.LimitKills != 0 {
		t.Fatalf("a model without a key must not be recorded: %+v", v)
	}
	c.Reset()
	if _, ok := c.Lookup(k); ok {
		t.Fatal("reset kept a measurement")
	}
}

func TestRuntimeCalibrationKeepsTheLargest(t *testing.T) {
	c := models.OpenCalibration("", 64*gib, nil)
	versioned := models.RuntimeKey{Python: "/py", EngineVersion: "1.0", MLXVersion: "0.30"}
	if got := c.ObserveRuntime(versioned, 400*mib); got != 400*mib {
		t.Fatal(got)
	}
	if got := c.ObserveRuntime(versioned, 300*mib); got != 400*mib {
		t.Fatalf("a smaller measurement replaced a larger one: %d", got)
	}
	c.ObserveRuntime(models.RuntimeKey{Python: "/py", EngineVersion: "1.0"}, 500*mib)
	if got, ok := c.Runtime(models.RuntimeKey{Python: "/py", EngineVersion: "1.0"}); !ok || got != 500*mib {
		t.Fatalf("largest of any MLX version: %d %v", got, ok)
	}
	for name, k := range map[string]models.RuntimeKey{
		"other interpreter": {Python: "/other", EngineVersion: "1.0"},
		"other engine":      {Python: "/py", EngineVersion: "2.0"},
		"other stacks":      {Python: "/py", EngineVersion: "1.0", Stacks: "vision"},
	} {
		if got, ok := c.Runtime(k); ok {
			t.Errorf("%s found %d", name, got)
		}
	}
}

func TestActivationKeepsAWindowAndIgnoresAValueComingBack(t *testing.T) {
	dir := mkModel(t, t.TempDir(), "m")
	path := filepath.Join(t.TempDir(), models.CalibrationFileName)
	c := models.OpenCalibration(path, 64*gib, nil)
	k := calibrationKey(t, dir)
	if v := c.ObserveActivation(k, 0, 0); v.ActivationBytesPerToken != 0 || len(v.ActivationSamples) != 0 {
		t.Fatalf("no reading must record nothing: %+v", v)
	}
	// One outlier, then lower readings: it leaves once the window has moved past it.
	if v := c.ObserveActivation(k, 900000, 0); v.ActivationBytesPerToken != 900000 {
		t.Fatalf("first reading: %+v", v)
	}
	// The engine was given 900000 and reports it (or less): nothing was measured.
	if v := c.ObserveActivation(k, 900000, 900000); len(v.ActivationSamples) != 1 {
		t.Fatalf("a value coming back was recorded: %+v", v)
	}
	// Given 900000 it measured more: that is a reading.
	if v := c.ObserveActivation(k, 950000, 900000); v.ActivationBytesPerToken != 950000 || len(v.ActivationSamples) != 2 {
		t.Fatalf("a higher measurement was not recorded: %+v", v)
	}
	var v models.Variant
	for range models.ActivationWindow {
		v = c.ObserveActivation(k, 300000, 0)
	}
	if v.ActivationBytesPerToken != 300000 || len(v.ActivationSamples) != models.ActivationWindow {
		t.Fatalf("after a full window of lower readings: %+v", v)
	}
	if got, ok := models.OpenCalibration(path, 64*gib, nil).Lookup(k); !ok || got.ActivationBytesPerToken != 300000 || len(got.ActivationSamples) != models.ActivationWindow {
		t.Fatalf("after a restart: %+v %v", got, ok)
	}
}

func TestActivationForLoadSkipsEveryRemeasureLoad(t *testing.T) {
	for loads := range 3 * models.ActivationRemeasureLoads {
		v := models.Variant{ActivationBytesPerToken: 4096, Loads: loads}
		want := int64(4096)
		if (loads+1)%models.ActivationRemeasureLoads == 0 {
			want = 0
		}
		if got := v.ActivationForLoad(); got != want {
			t.Fatalf("load %d is given %d, want %d", loads+1, got, want)
		}
	}
}

func TestCalibrationWrittenBeforeTheWindowIsRead(t *testing.T) {
	dir := mkModel(t, t.TempDir(), "m")
	path := filepath.Join(t.TempDir(), models.CalibrationFileName)
	k := calibrationKey(t, dir)
	old := `{"version":1,"physical_bytes":68719476736,"runtimes":{},"models":{"` + k.Model + `":{"id":"m","variants":{"` +
		k.EngineVersion + "|" + k.MLXVersion + "|" + k.Options + `":{"baseline_bytes":5368709120,"working_peak_bytes":1,"kv_layers":36,` +
		`"activation_bytes_per_token":8192,"loads":2,"limit_kills":0,"pressure_kills":0,"updated":"2026-12-22T18:00:00Z"}}}}}`
	if err := os.WriteFile(path, []byte(old), 0o600); err != nil {
		t.Fatal(err)
	}
	c := models.OpenCalibration(path, 64*gib, nil)
	v, ok := c.Lookup(k)
	if !ok || v.BaselineBytes != 5*gib || v.ActivationBytesPerToken != 8192 || len(v.ActivationSamples) != 1 || v.ActivationSamples[0] != 8192 {
		t.Fatalf("an older record: %+v %v", v, ok)
	}
	if left, _ := filepath.Glob(path + ".corrupt-*"); len(left) != 0 {
		t.Fatalf("an older file was set aside: %v", left)
	}
	// A lower reading does not replace the old figure at once: the old one is a reading of the window.
	if v := c.ObserveActivation(k, 4096, 0); v.ActivationBytesPerToken != 8192 || len(v.ActivationSamples) != 2 {
		t.Fatalf("window after one more reading: %+v", v)
	}
}

func TestCalibrationDistrustsAPassMeasuredByTheEarlierEngine(t *testing.T) {
	dir := mkModel(t, t.TempDir(), "m")
	path := filepath.Join(t.TempDir(), "state", models.CalibrationFileName)
	c := models.OpenCalibration(path, 64*gib, nil)
	k := calibrationKey(t, dir)
	c.ObserveReady(k, wire.MemoryReport{BaselineBytes: gib, PassBytes: 9 * gib})
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	old := strings.Replace(string(raw), `"pass_fit": true,`, "", 1)
	if old == string(raw) {
		t.Fatalf("a recorded pass must say how it was measured:\n%s", raw)
	}
	if err := os.WriteFile(path, []byte(old), 0o600); err != nil {
		t.Fatal(err)
	}

	reopened := models.OpenCalibration(path, 64*gib, nil)
	v, ok := reopened.Lookup(k)
	if !ok || v.PassFit {
		t.Fatalf("an entry written before the fit must not claim it: %+v %v", v, ok)
	}
	const probe = 600 * mib
	if scratch, _ := models.AutoScratch(probe, v); scratch != probe {
		t.Fatalf("the old pass of 9 GiB raised the scratch to %d", scratch)
	}
	// An engine whose pass was cut short by its ceiling reports none: the old figure goes and nothing replaces it.
	v = reopened.ObserveReady(k, wire.MemoryReport{BaselineBytes: gib})
	if v.PassBytes != 0 || !v.PassFit {
		t.Fatalf("variant after a ready without a pass: %+v", v)
	}
	if scratch, _ := models.AutoScratch(probe, v); scratch != probe {
		t.Fatalf("scratch %d, want the probe %d", scratch, probe)
	}
}
