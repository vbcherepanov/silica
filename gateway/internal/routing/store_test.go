package routing

import (
	"bytes"
	"encoding/json"
	"errors"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func openAt(t *testing.T, path string, rules ...Definition) *Store {
	t.Helper()
	set := settings(rules...)
	set.StateFile = path
	st, err := OpenStore(set, nil)
	if err != nil {
		t.Fatal(err)
	}
	return st
}

func names(v RuleSet) []string {
	out := make([]string, len(v.Rules))
	for i, r := range v.Rules {
		out[i] = r.Name
	}
	return out
}

func TestStoreCRUDAndOrder(t *testing.T) {
	st := openAt(t, filepath.Join(t.TempDir(), "routing.json"), def("seed", When{}, "", "m"))
	a, err := st.Create(def("a", When{}, "", "m"))
	if err != nil || !strings.HasPrefix(a.ID, "r-") || a.Source != SourceAPI || a.Priority != 2 {
		t.Fatalf("%+v %v", a, err)
	}
	b, err := st.Create(def("b", When{}, ModePreferLoaded, "m"))
	if err != nil {
		t.Fatal(err)
	}
	if got := names(st.View()); strings.Join(got, ",") != "seed,a,b" {
		t.Fatalf("order %v", got)
	}
	if _, err := st.Update(a.ID, def("a2", When{Stream: ptr(true)}, "", "m", "n")); err != nil {
		t.Fatal(err)
	}
	if v := st.View().Rules[1]; v.Name != "a2" || len(v.Use) != 2 || v.ID != a.ID {
		t.Fatalf("%+v", v)
	}
	if _, err := st.Reorder([]string{b.ID, "cfg-seed", a.ID}); err != nil {
		t.Fatal(err)
	}
	if got := names(st.View()); strings.Join(got, ",") != "b,seed,a2" {
		t.Fatalf("order %v", got)
	}
	if err := st.Delete(b.ID); err != nil {
		t.Fatal(err)
	}
	if got := names(st.View()); strings.Join(got, ",") != "seed,a2" {
		t.Fatalf("order %v", got)
	}
	if err := st.SetEnabled(false); err != nil || st.View().Enabled || st.Snapshot().Active() {
		t.Fatalf("master switch: %v", err)
	}
}

func TestStoreRejectsEditsOfConfigRulesAndUnknownIDs(t *testing.T) {
	st := openAt(t, "", def("seed", When{}, "", "m"))
	if _, err := st.Update("cfg-seed", def("x", When{}, "", "m")); !errors.Is(err, ErrReadOnly) {
		t.Fatalf("update: %v", err)
	}
	if err := st.Delete("cfg-seed"); !errors.Is(err, ErrReadOnly) {
		t.Fatalf("delete: %v", err)
	}
	if _, err := st.Update("r-nope", def("x", When{}, "", "m")); !errors.Is(err, ErrNotFound) {
		t.Fatalf("update unknown: %v", err)
	}
	if err := st.Delete("r-nope"); !errors.Is(err, ErrNotFound) {
		t.Fatalf("delete unknown: %v", err)
	}
	if _, err := st.Create(Definition{}); err == nil {
		t.Fatal("invalid rule accepted")
	}
	if len(st.View().Rules) != 1 {
		t.Fatal("a failed create must not change the set")
	}
}

func TestReorderValidation(t *testing.T) {
	st := openAt(t, "", def("seed", When{}, "", "m"))
	a, _ := st.Create(def("a", When{}, "", "m"))
	for name, ids := range map[string][]string{
		"missing": {a.ID}, "unknown": {a.ID, "cfg-seed", "r-zzz"}, "duplicate": {a.ID, a.ID},
	} {
		_, err := st.Reorder(ids)
		var ve *ValidationError
		if !errors.As(err, &ve) {
			t.Fatalf("%s: %v", name, err)
		}
	}
	if got := names(st.View()); strings.Join(got, ",") != "seed,a" {
		t.Fatalf("a rejected order must not change anything: %v", got)
	}
}

func TestConfigRuleIDsAreStableAndUnique(t *testing.T) {
	st := openAt(t, "", def("Short Chat!", When{}, "", "m"), def("short chat", When{}, "", "m"), def("???", When{}, "", "m"))
	var ids []string
	for _, r := range st.View().Rules {
		ids = append(ids, r.ID)
		if r.Source != SourceConfig {
			t.Fatalf("%+v", r)
		}
	}
	if strings.Join(ids, ",") != "cfg-short-chat,cfg-short-chat-2,cfg-rule" {
		t.Fatalf("%v", ids)
	}
}

func TestInvalidConfigRuleFailsWithItsPath(t *testing.T) {
	_, err := OpenStore(settings(def("ok", When{}, "", "m"), def("bad", When{PromptChars: rng(5, 1)}, "", "m")), nil)
	var ve *ValidationError
	if !errors.As(err, &ve) || ve.Fields[0].Path != "routing.rules[1].when.prompt_chars" {
		t.Fatalf("%v", err)
	}
}

func TestPersistenceSurvivesARestart(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state", "routing.json")
	st := openAt(t, path, def("seed", When{}, "", "m"))
	a, _ := st.Create(def("a", When{TextMatches: "^x"}, ModeLoadedOnly, "m", "n"))
	b, _ := st.Create(def("b", When{}, "", "n"))
	if _, err := st.Reorder([]string{b.ID, a.ID, "cfg-seed"}); err != nil {
		t.Fatal(err)
	}
	if err := st.SetEnabled(false); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil || info.Mode().Perm() != 0o600 {
		t.Fatalf("state file mode: %v %v", info, err)
	}
	if dir, _ := os.Stat(filepath.Dir(path)); dir.Mode().Perm() != 0o700 {
		t.Fatalf("state dir mode %v", dir.Mode())
	}
	leftovers, _ := filepath.Glob(filepath.Join(filepath.Dir(path), ".routing-*"))
	if len(leftovers) != 0 {
		t.Fatalf("temp files left: %v", leftovers)
	}

	again := openAt(t, path, def("seed", When{}, "", "m"))
	v := again.View()
	if v.Enabled || strings.Join(names(v), ",") != "b,a,seed" {
		t.Fatalf("restored %v enabled=%t", names(v), v.Enabled)
	}
	if v.Rules[1].ID != a.ID || v.Rules[1].IfNotLoaded != ModeLoadedOnly || v.Rules[1].When.TextMatches != "^x" || v.Rules[1].Source != SourceAPI {
		t.Fatalf("%+v", v.Rules[1])
	}
	if again.Snapshot().byID[a.ID].conds == nil {
		t.Fatal("restored rules must be compiled")
	}
}

func TestRemovedConfigRuleDropsOutOfAStoredOrder(t *testing.T) {
	path := filepath.Join(t.TempDir(), "routing.json")
	st := openAt(t, path, def("one", When{}, "", "m"), def("two", When{}, "", "m"))
	a, _ := st.Create(def("a", When{}, "", "m"))
	if _, err := st.Reorder([]string{a.ID, "cfg-two", "cfg-one"}); err != nil {
		t.Fatal(err)
	}
	again := openAt(t, path, def("two", When{}, "", "m"), def("three", When{}, "", "m"))
	if got := strings.Join(names(again.View()), ","); got != "a,two,three" {
		t.Fatalf("%s", got)
	}
}

func TestCorruptStateFileIsKeptAsideAndTheGatewayStarts(t *testing.T) {
	cases := map[string]string{
		"garbage":       "{not json",
		"unknown field": `{"version":1,"order":[],"rules":[],"surprise":true}`,
		"bad version":   `{"version":9,"order":[],"rules":[]}`,
		"invalid rule":  `{"version":1,"order":["r-1"],"rules":[{"id":"r-1","name":"","use":[]}]}`,
		"duplicate id":  `{"version":1,"order":[],"rules":[{"id":"cfg-seed","name":"x","use":["m"]}]}`,
		"trailing data": `{"version":1,"order":[],"rules":[]} {}`,
	}
	for name, content := range cases {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, "routing.json")
			if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
				t.Fatal(err)
			}
			var logs bytes.Buffer
			set := settings(def("seed", When{}, "", "m"))
			set.StateFile = path
			st, err := OpenStore(set, slog.New(slog.NewJSONHandler(&logs, nil)))
			if err != nil {
				t.Fatalf("a corrupt state file must not stop the start: %v", err)
			}
			if got := strings.Join(names(st.View()), ","); got != "seed" || !st.View().Enabled {
				t.Fatalf("config rules only expected, got %s", got)
			}
			aside, _ := filepath.Glob(path + ".corrupt-*")
			if len(aside) != 1 {
				t.Fatalf("corrupt file not kept aside: %v", aside)
			}
			if kept, _ := os.ReadFile(aside[0]); string(kept) != content {
				t.Fatalf("kept file differs: %q", kept)
			}
			if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
				t.Fatal("the corrupt file must be moved, not copied")
			}
			if !strings.Contains(logs.String(), `"level":"ERROR"`) {
				t.Fatalf("no error logged: %s", logs.String())
			}
			// and the store keeps working and writes a fresh file
			if _, err := st.Create(def("new", When{}, "", "m")); err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(path); err != nil {
				t.Fatalf("fresh state file expected: %v", err)
			}
		})
	}
}

func TestFailedWriteKeepsTheOldSet(t *testing.T) {
	dir := t.TempDir()
	plain := filepath.Join(dir, "plain")
	if err := os.WriteFile(plain, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	st := openAt(t, filepath.Join(plain, "routing.json"))
	if _, err := st.Create(def("a", When{}, "", "m")); err == nil {
		t.Fatal("expected a write error: the parent is a file")
	}
	if err := st.SetEnabled(false); err == nil || !st.View().Enabled {
		t.Fatal("a failed write must not flip the switch")
	}
	if len(st.View().Rules) != 0 {
		t.Fatal("a failed write must not publish the new set")
	}
}

func TestCountersSurviveUpdatesAndAreAtomic(t *testing.T) {
	st := openAt(t, "")
	r, _ := st.Create(def("a", When{}, "", "m"))
	c := st.Snapshot().byID[r.ID]
	now := time.Now()
	var wg sync.WaitGroup
	for range 50 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			c.stats.hit(now)
		}()
	}
	wg.Wait()
	if _, err := st.Update(r.ID, def("renamed", When{}, "", "m")); err != nil {
		t.Fatal(err)
	}
	v := st.View().Rules[0]
	if v.Matches != 50 || v.LastMatchedAt == nil || !v.LastMatchedAt.Equal(now) {
		t.Fatalf("%+v", v)
	}
}

func TestConcurrentReadersAndWriters(t *testing.T) {
	st := openAt(t, filepath.Join(t.TempDir(), "routing.json"), def("seed", When{}, "", "m"))
	stop := make(chan struct{})
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
				}
				snap := st.Snapshot()
				ec := newEvalCtx(facts("auto"), Env{Now: epoch})
				for _, r := range snap.rules {
					r.match(ec)
				}
				_ = st.View()
			}
		}()
	}
	for i := range 40 {
		r, err := st.Create(def("r", When{PromptChars: rng(0, int64(i))}, "", "m"))
		if err != nil {
			t.Fatal(err)
		}
		if i%2 == 0 {
			if err := st.Delete(r.ID); err != nil {
				t.Fatal(err)
			}
		}
		if err := st.SetEnabled(i%3 != 0); err != nil {
			t.Fatal(err)
		}
	}
	close(stop)
	wg.Wait()
	if n := len(st.View().Rules); n != 21 {
		t.Fatalf("%d rules", n)
	}
}

func TestRuleLimit(t *testing.T) {
	st := openAt(t, "")
	for range MaxRules {
		if _, err := st.Create(def("r", When{}, "", "m")); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := st.Create(def("one more", When{}, "", "m")); !errors.Is(err, ErrTooMany) {
		t.Fatalf("%v", err)
	}
}

func TestStateFileIsPlainJSONWithoutCounters(t *testing.T) {
	path := filepath.Join(t.TempDir(), "routing.json")
	st := openAt(t, path)
	if _, err := st.Create(def("a", When{}, "", "m")); err != nil {
		t.Fatal(err)
	}
	raw, _ := os.ReadFile(path)
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "matches") || doc["version"] != float64(1) {
		t.Fatalf("%s", raw)
	}
}
