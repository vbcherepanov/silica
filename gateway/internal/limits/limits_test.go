package limits

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

func ptr[T any](v T) *T { return &v }

func TestParsePatchesAreStrictAndNamePaths(t *testing.T) {
	g, err := ParseGlobalPatch([]byte(`{"memory_limit_bytes":5,"utilization":null,"require_available":false,"force":true}`))
	if err != nil || !g.MemoryLimitBytes.Set || *g.MemoryLimitBytes.Val != 5 || !g.Utilization.Set || g.Utilization.Val != nil ||
		g.SwapLimitBytes.Set || g.RequireAvailable.Val == nil || *g.RequireAvailable.Val || !g.Force {
		t.Fatalf("%+v %v", g, err)
	}
	if p, err := ParseModelPatch(nil); err != nil || p.KVBudgetBytes.Set {
		t.Fatalf("an empty body is an empty patch: %+v %v", p, err)
	}
	for name, tc := range map[string]struct{ body, path string }{
		"unknown":  {`{"bogus":1}`, "bogus"},
		"type":     {`{"max_num_seqs":"x"}`, "max_num_seqs"},
		"float":    {`{"kv_budget_bytes":1.5}`, "kv_budget_bytes"},
		"syntax":   {`{`, ""},
		"not json": {`[1]`, ""},
	} {
		_, err := ParseModelPatch([]byte(tc.body))
		var ve *ValidationError
		if !errors.As(err, &ve) || ve.Fields[0].Path != tc.path {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := ParseGlobalPatch([]byte(`{"force":"yes","a":1,"b":2}`)); err == nil || strings.Count(err.Error(), ";") != 2 {
		t.Fatalf("every bad field is reported: %v", err)
	}
}

func TestValidateGlobal(t *testing.T) {
	physical := int64(64 << 30)
	ok := func(g GlobalOverride, c globalCheck) bool {
		c.physical = physical
		return len(validateGlobal(g, c)) == 0
	}
	if !ok(GlobalOverride{MemoryLimit: ptr(int64(1 << 30)), SwapLimit: ptr(int64(0))}, globalCheck{}) {
		t.Fatal("valid override rejected")
	}
	if ok(GlobalOverride{MemoryLimit: ptr(physical + 1)}, globalCheck{}) || ok(GlobalOverride{Utilization: ptr(0.0)}, globalCheck{}) ||
		ok(GlobalOverride{MemoryLimit: ptr(int64(1)), Utilization: ptr(0.5)}, globalCheck{}) || ok(GlobalOverride{SwapLimit: ptr(int64(-1))}, globalCheck{}) {
		t.Fatal("invalid override accepted")
	}
	low := globalCheck{checkRequired: true, target: 10, required: 100, requiredPath: "memory_limit_bytes", requiredBy: "m"}
	if errs := validateGlobal(GlobalOverride{MemoryLimit: ptr(int64(10))}, low); len(errs) != 1 || !strings.Contains(errs[0].Message, "model m") {
		t.Fatalf("%v", errs)
	}
	low.force = true
	if errs := validateGlobal(GlobalOverride{MemoryLimit: ptr(int64(10))}, low); len(errs) != 0 {
		t.Fatalf("force must pass: %v", errs)
	}
	if errs := validateGlobal(GlobalOverride{Utilization: ptr(0.5)}, globalCheck{}); len(errs) != 1 {
		t.Fatalf("utilization without a known physical size: %v", errs)
	}
}

func TestValidateModel(t *testing.T) {
	w := int64(1 << 30)
	minimum := models.MinimumBytes(w)
	c := modelCheck{bounds: models.CapBounds{MinKV: models.MinKVBudget, MinimumBytes: minimum, KVRoom: minimum - models.Footprint(w, 0)}, memoryLimit: 10 << 30}
	if errs := validateModel(models.ModelOverride{MemoryCap: ptr(minimum), MaxNumSeqs: ptr(1), MaxModelLen: ptr(MaxModelLenCeiling)}, c); len(errs) != 0 {
		t.Fatalf("%v", errs)
	}
	for name, ov := range map[string]models.ModelOverride{
		"cap below minimum": {MemoryCap: ptr(minimum - 1)},
		"cap above limit":   {MemoryCap: ptr(c.memoryLimit + 1)},
		"kv below minimum":  {KVBudget: ptr(models.MinKVBudget - 1)},
		"kv over cap":       {MemoryCap: ptr(minimum), KVBudget: ptr(models.MinKVBudget + 1)},
		"seqs":              {MaxNumSeqs: ptr(MaxNumSeqsCeiling + 1)},
		"len":               {MaxModelLen: ptr(0)},
	} {
		if errs := validateModel(ov, c); len(errs) == 0 {
			t.Errorf("%s accepted", name)
		}
	}
}

func TestStorePersistsAtomicallyAndDropsEmptyOverrides(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state", FileName)
	s := OpenStore(path, nil)
	if err := s.SetGlobal(GlobalOverride{SwapLimit: ptr(int64(7))}); err != nil {
		t.Fatal(err)
	}
	if err := s.SetModel("m", models.ModelOverride{MaxNumSeqs: ptr(3)}); err != nil {
		t.Fatal(err)
	}
	if fi, err := os.Stat(path); err != nil || fi.Mode().Perm() != 0o600 {
		t.Fatalf("%v %v", fi, err)
	}
	if fi, err := os.Stat(filepath.Dir(path)); err != nil || fi.Mode().Perm() != 0o700 {
		t.Fatalf("%v %v", fi, err)
	}
	if left, _ := filepath.Glob(filepath.Join(filepath.Dir(path), ".limits-*")); len(left) != 0 {
		t.Fatalf("temp files left: %v", left)
	}
	again := OpenStore(path, nil).Snapshot()
	if *again.Global.SwapLimit != 7 || *again.Models["m"].MaxNumSeqs != 3 {
		t.Fatalf("%+v", again)
	}
	if err := s.SetModel("m", models.ModelOverride{}); err != nil {
		t.Fatal(err)
	}
	if _, ok := OpenStore(path, nil).Snapshot().Models["m"]; ok {
		t.Fatal("an empty override must be removed")
	}
	snap := s.Snapshot()
	*snap.Global.SwapLimit = 99
	if *s.Snapshot().Global.SwapLimit != 7 {
		t.Fatal("Snapshot must be a deep copy")
	}
}

func TestStoreSetsCorruptFilesAside(t *testing.T) {
	for name, content := range map[string]string{
		"garbage": "{nope", "unknown field": `{"version":1,"global":{"x":1}}`, "version": `{"version":9}`,
		"trailing": `{"version":1} {}`, "empty": "",
	} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, FileName)
			if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
				t.Fatal(err)
			}
			s := OpenStore(path, nil)
			if !s.Snapshot().Global.Empty() || len(s.Snapshot().Models) != 0 {
				t.Fatal("a corrupt file must start empty")
			}
			if matches, _ := filepath.Glob(path + ".corrupt-*"); len(matches) != 1 {
				t.Fatalf("not kept aside: %v", matches)
			}
			if err := s.SetGlobal(GlobalOverride{SwapLimit: ptr(int64(1))}); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestStoreWriteFailureChangesNothing(t *testing.T) {
	dir := t.TempDir()
	blocker := filepath.Join(dir, "file")
	if err := os.WriteFile(blocker, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	s := OpenStore(filepath.Join(blocker, "sub", FileName), nil)
	if err := s.SetModel("m", models.ModelOverride{MaxNumSeqs: ptr(1)}); err == nil {
		t.Fatal("write into an impossible path succeeded")
	}
	if len(s.Snapshot().Models) != 0 {
		t.Fatal("a failed write must not change the overrides")
	}
}

func TestStoreConcurrentUse(t *testing.T) {
	s := OpenStore(filepath.Join(t.TempDir(), FileName), nil)
	var wg sync.WaitGroup
	for i := range 8 {
		wg.Go(func() {
			for j := range 20 {
				_ = s.SetModel("m", models.ModelOverride{MaxNumSeqs: ptr(i*100 + j + 1)})
				_ = s.Snapshot()
			}
		})
	}
	wg.Wait()
	if s.Snapshot().Models["m"].MaxNumSeqs == nil {
		t.Fatal("lost update")
	}
}
