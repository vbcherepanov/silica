package models_test

import (
	"strconv"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
)

const kvLimit = 44 * gib

func TestKVBudgetFormulaReferenceValues(t *testing.T) {
	cases := []struct {
		name        string
		cost        models.KVCost
		seqs        int
		want, want2 float64
	}{
		{"0.6B", models.KVCost{PerToken: 114688}, 2, 1.75, 0},
		{"8B", models.KVCost{PerToken: 147456}, 2, 2.25, 0},
		{"35B", models.KVCost{PerToken: 20 << 10, PerSeq: 64389324}, 2, 0.43, 0},
	}
	for _, c := range cases {
		got := float64(models.KVBudgetFor(c.cost, c.seqs, 32768, kvLimit)) / float64(gib)
		if got < c.want-0.01 || got > c.want+0.01 {
			t.Errorf("%s at %d seqs: %.3f GiB, want %.2f", c.name, c.seqs, got, c.want)
		}
		if got := models.KVBudgetFor(c.cost, 32, 32768, kvLimit); got != models.DefaultKVBudget(kvLimit) && c.name != "35B" {
			t.Errorf("%s at 32 seqs: %d, want 25%% of the limit", c.name, got)
		}
	}
	c35 := models.KVCost{PerToken: 20 << 10, PerSeq: 64389324}
	if got := float64(models.KVBudgetFor(c35, 32, 32768, kvLimit)) / float64(gib); got < 6.9 || got > 6.95 {
		t.Errorf("35B at 32 seqs: %.3f", got)
	}
	if got := models.KVBudgetFor(c35, 64, 32768, kvLimit); got != models.DefaultKVBudget(kvLimit) {
		t.Errorf("35B at 64 seqs: %d", got)
	}
	if got := models.KVBudgetFor(models.KVCost{PerToken: 1}, 1, 10, kvLimit); got != 256<<20 {
		t.Errorf("floor: %d", got)
	}
	if got := models.KVBudgetFor(models.KVCost{PerToken: 1 << 30}, 32, 8192, 16*gib); got != 4*gib {
		t.Errorf("25%% of the limit: %d", got)
	}
	if got := models.KVBudgetFor(models.KVCost{}, 2, 8192, kvLimit); got != models.DefaultKVBudget(kvLimit) {
		t.Errorf("unknown cost keeps the constant: %d", got)
	}
}

func limitsOf(h *harness, id string) models.ModelLimits {
	h.t.Helper()
	for _, l := range h.m.ModelLimits() {
		if l.ID == id {
			return l
		}
	}
	h.t.Fatalf("no limits for %s", id)
	return models.ModelLimits{}
}

func derivedOptions(ids ...string) options {
	return options{ids: ids, limit: kvLimit, specs: func(s *models.Spec) { s.KVBudget, s.MaxNumSeqs = 0, 2 }}
}

func TestDefaultKVBudgetBasis(t *testing.T) {
	t.Run("constant when nothing is known", func(t *testing.T) {
		h := newHarness(t, derivedOptions("a"))
		l := limitsOf(h, "a")
		if l.KVBasis != models.BasisConstant || l.KVBudget != models.DefaultKVBudget(kvLimit) || l.KVSource != models.SourceDefault {
			t.Fatalf("%+v", l)
		}
	})
	t.Run("estimate from config.json before the first load", func(t *testing.T) {
		o := derivedOptions("a")
		o.config = `{"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"max_position_embeddings":40960}`
		h := newHarness(t, o)
		l := limitsOf(h, "a")
		if l.KVBasis != models.BasisConfig || l.KVBudget != 7*gib/4 {
			t.Fatalf("%+v", l)
		}
	})
	t.Run("the engine's figures win after a load and are remembered across unloads", func(t *testing.T) {
		o := derivedOptions("a")
		o.config = `{"num_hidden_layers":28,"num_key_value_heads":8,"head_dim":128}`
		o.behavior = func(engine.Spec) enginetest.Behavior {
			var b enginetest.Behavior
			b.ModelInfo.MaxModelLen, b.ModelInfo.KVBytesPerToken, b.ModelInfo.StateBytesPerSeq = 32768, 20<<10, 64389324
			return b
		}
		h := newHarness(t, o)
		h.loadIdle("a")
		if err := h.m.Unload("a", false); err != nil {
			t.Fatal(err)
		}
		h.waitState("a", models.StateUnloaded)
		l := limitsOf(h, "a")
		want := 2 * (8192*int64(20<<10) + 64389324)
		if l.KVBasis != models.BasisReady || l.KVBudget != want {
			t.Fatalf("basis %s budget %d, want %d", l.KVBasis, l.KVBudget, want)
		}
	})
	t.Run("a configured budget wins and has no basis", func(t *testing.T) {
		o := derivedOptions("a")
		o.specs = func(s *models.Spec) { s.KVBudget = 3 * gib }
		h := newHarness(t, o)
		if l := limitsOf(h, "a"); l.KVBudget != 3*gib || l.KVBasis != "" || l.KVSource != models.SourceConfig {
			t.Fatalf("%+v", l)
		}
	})
}

// The real default path: the gateway's config sets max_num_seqs to 32, so a model with no configured budget
// gets the engine's formula at 32 sequences, and the hub estimate, the limits view and the launch argument
// all carry the same number.
func defaultPathOptions(maxLen int) options {
	cfg := `{"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"max_position_embeddings":` + strconv.Itoa(maxLen) + `}`
	o := options{ids: []string{"a"}, limit: kvLimit, config: cfg, specs: func(s *models.Spec) { s.KVBudget, s.MaxNumSeqs = 0, 0 }}
	o.cfg = func(c *models.Config) { c.Defaults.KVBudget, c.Defaults.MaxNumSeqs = 0, config.DefaultMaxNumSeqs }
	return o
}

func TestEstimateFitMatchesTheLocalModelOnTheDefaultPath(t *testing.T) {
	for _, maxLen := range []int{40960, 1024} {
		o := defaultPathOptions(maxLen)
		h := newHarness(t, o)
		local := limitsOf(h, "a")
		if local.KVBasis != models.BasisConfig || local.MaxNumSeqs != config.DefaultMaxNumSeqs {
			t.Fatalf("local limits: %+v", local)
		}
		cost, parsedLen := models.ParseKV([]byte(o.config))
		est := h.m.EstimateFit("chat", 335<<20, cost, parsedLen)
		if est.KVBudgetBytes != local.KVBudget || est.Sequences != config.DefaultMaxNumSeqs ||
			est.FootprintBytes != models.Footprint(335<<20, local.KVBudget) {
			t.Fatalf("max_position_embeddings %d: estimate %+v, local KV budget %d", maxLen, est, local.KVBudget)
		}
		if maxLen == 40960 && local.KVBudget != models.DefaultKVBudget(kvLimit) {
			t.Fatalf("serving capacity changed: %d", local.KVBudget)
		}
		if maxLen == 1024 && local.KVBudget != 32*1024*114688 {
			t.Fatalf("a short-context model keeps a smaller budget: %d", local.KVBudget)
		}
	}
	// An unknown cost keeps the constant; a configured budget always wins.
	h := newHarness(t, defaultPathOptions(40960))
	if flat := h.m.EstimateFit("chat", 335<<20, models.KVCost{}, 0); flat.KVBudgetBytes != models.DefaultKVBudget(kvLimit) {
		t.Fatalf("unknown cost: %+v", flat)
	}
	o := defaultPathOptions(40960)
	o.cfg = func(c *models.Config) { c.Defaults.KVBudget, c.Defaults.MaxNumSeqs = gib, config.DefaultMaxNumSeqs }
	cost, maxLen := models.ParseKV([]byte(o.config))
	if got := newHarness(t, o).m.EstimateFit("chat", 335<<20, cost, maxLen); got.KVBudgetBytes != gib {
		t.Fatalf("configured budget: %+v", got)
	}
	if got := h.m.EstimateFit("asr", 335<<20, models.KVCost{}, 0); got.Sequences != 1 || got.KVBudgetBytes != models.NonChatScratchBytes {
		t.Fatalf("non-chat: %+v", got)
	}
}

func TestLaunchArgumentCarriesTheDefaultPathBudget(t *testing.T) {
	o := defaultPathOptions(40960)
	var got engine.Spec
	o.behavior = func(s engine.Spec) enginetest.Behavior {
		got = s
		return enginetest.Behavior{}
	}
	h := newHarness(t, o)
	h.loadIdle("a")
	if want := limitsOf(h, "a").KVBudget; got.KVBudgetBytes != want || want != models.DefaultKVBudget(kvLimit) || got.MaxNumSeqs != config.DefaultMaxNumSeqs {
		t.Fatalf("engine launched with %d bytes and %d sequences, limits say %d", got.KVBudgetBytes, got.MaxNumSeqs, want)
	}
}

func TestModelInfoExplainsTheFootprint(t *testing.T) {
	h := newHarness(t, defaultPathOptions(40960))
	var info models.Info
	for _, i := range h.m.List() {
		if i.ID == "a" {
			info = i
		}
	}
	if info.KVSequences != config.DefaultMaxNumSeqs || info.WeightsBytes+info.KVBudgetBytes+info.OverheadBytes != info.FootprintBytes || info.OverheadBytes <= 0 {
		t.Fatalf("%+v", info)
	}
}
