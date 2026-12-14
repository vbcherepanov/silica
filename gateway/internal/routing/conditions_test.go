package routing

import (
	"strings"
	"testing"
	"time"
)

func TestGlobMatch(t *testing.T) {
	cases := []struct {
		pattern, name string
		want          bool
	}{
		{"gpt-4o", "gpt-4o", true}, {"gpt-4o", "gpt-4o-mini", false}, {"gpt-*", "gpt-4o-mini", true},
		{"*", "", true}, {"*", "anything/with/slash", true}, {"mlx-community/*", "mlx-community/Qwen3-4bit", true},
		{"gpt-?", "gpt-4", true}, {"gpt-?", "gpt-44", false}, {"*-mini", "gpt-4o-mini", true}, {"*-mini", "gpt-4o-mini2", false},
		{"a*b*c", "aXXbYYc", true}, {"a*b*c", "aXXbYY", false}, {"GPT", "gpt", false}, {"", "", true}, {"", "x", false},
		{"**x", "ax", true}, {"a[b]", "a[b]", true}, {"é?", "éa", true},
	}
	for _, tc := range cases {
		if got := globMatch(tc.pattern, tc.name); got != tc.want {
			t.Errorf("globMatch(%q, %q) = %t, want %t", tc.pattern, tc.name, got, tc.want)
		}
	}
}

func TestConditions(t *testing.T) {
	base := facts("auto")
	withText := func(f Facts, s string) Facts { f.LastText = s; return f }
	tools := func(f Facts) Facts { f.HasTools = true; return f }
	friday2330 := time.Date(2026, 12, 11, 23, 30, 0, 0, time.UTC)
	saturday0130 := time.Date(2026, 12, 12, 1, 30, 0, 0, time.UTC)
	cases := []struct {
		name  string
		when  When
		facts Facts
		env   Env
		want  bool
		fail  string
	}{
		{"requested exact", When{RequestedModel: []string{"auto"}}, base, Env{}, true, ""},
		{"requested glob", When{RequestedModel: []string{"x", "au*"}}, base, Env{}, true, ""},
		{"requested miss", When{RequestedModel: []string{"gpt-*"}}, base, Env{}, false, CondRequestedModel},
		{"route chat", When{Route: RouteChat}, base, Env{}, true, ""},
		{"route completion miss", When{Route: RouteCompletion}, base, Env{}, false, CondRoute},
		{"client match", When{Client: []string{"ide"}}, func() Facts { f := base; f.Client = "ide"; return f }(), Env{}, true, ""},
		{"client unlabeled never matches", When{Client: []string{"ide"}}, base, Env{}, false, CondClient},
		{"prompt_chars inside", When{PromptChars: rng(50, 200)}, base, Env{}, true, ""},
		{"prompt_chars at max", When{PromptChars: rng(-1, 100)}, base, Env{}, true, ""},
		{"prompt_chars above", When{PromptChars: rng(-1, 99)}, base, Env{}, false, CondPromptChars},
		{"prompt_chars below", When{PromptChars: rng(101, -1)}, base, Env{}, false, CondPromptChars},
		{"prompt_tokens estimate used", When{PromptTokens: rng(25, 25)}, base, Env{}, true, ""},
		{"prompt_tokens miss", When{PromptTokens: rng(26, -1)}, base, Env{}, false, CondPromptTokens},
		{"max_tokens inside", When{MaxTokens: rng(-1, 512)}, func() Facts { f := base; f.MaxTokens = ptr(256); return f }(), Env{}, true, ""},
		{"max_tokens outside", When{MaxTokens: rng(-1, 100)}, func() Facts { f := base; f.MaxTokens = ptr(256); return f }(), Env{}, false, CondMaxTokens},
		{"max_tokens unset never satisfies", When{MaxTokens: rng(0, 1000)}, base, Env{}, false, CondMaxTokens},
		{"has_tools true", When{HasTools: ptr(true)}, tools(base), Env{}, true, ""},
		{"has_tools false miss", When{HasTools: ptr(false)}, tools(base), Env{}, false, CondHasTools},
		{"has_images", When{HasImages: ptr(true)}, base, Env{}, false, CondHasImages},
		{"json_output false", When{JSONOutput: ptr(false)}, base, Env{}, true, ""},
		{"stream true miss", When{Stream: ptr(true)}, base, Env{}, false, CondStream},
		{"text_matches hit", When{TextMatches: `(?i)\btranslate\b`}, withText(base, "Please Translate this"), Env{}, true, ""},
		{"text_matches miss", When{TextMatches: `^code:`}, withText(base, "hello"), Env{}, false, CondTextMatches},
		{"time weekday ok", When{Time: &TimeWindow{Weekdays: []string{"fri"}, Timezone: "UTC"}}, base, Env{Now: epoch}, true, ""},
		{"time weekday miss", When{Time: &TimeWindow{Weekdays: []string{"sat", "sun"}, Timezone: "UTC"}}, base, Env{Now: epoch}, false, CondTime},
		{"time window inside", When{Time: &TimeWindow{From: "09:00", To: "18:00", Timezone: "UTC"}}, base, Env{Now: epoch}, true, ""},
		{"time window end exclusive", When{Time: &TimeWindow{From: "08:00", To: "10:00", Timezone: "UTC"}}, base, Env{Now: epoch}, false, CondTime},
		{"time window start inclusive", When{Time: &TimeWindow{From: "10:00", To: "11:00", Timezone: "UTC"}}, base, Env{Now: epoch}, true, ""},
		{"time wraps midnight late", When{Time: &TimeWindow{From: "22:00", To: "06:00", Timezone: "UTC"}}, base, Env{Now: friday2330}, true, ""},
		{"time wraps midnight early", When{Time: &TimeWindow{From: "22:00", To: "06:00", Timezone: "UTC"}}, base, Env{Now: saturday0130}, true, ""},
		{"wrap weekday is the start day (fri ok at sat 01:30)", When{Time: &TimeWindow{Weekdays: []string{"fri"}, From: "22:00", To: "06:00", Timezone: "UTC"}}, base, Env{Now: saturday0130}, true, ""},
		{"wrap weekday sat rejects sat 01:30", When{Time: &TimeWindow{Weekdays: []string{"sat"}, From: "22:00", To: "06:00", Timezone: "UTC"}}, base, Env{Now: saturday0130}, false, CondTime},
		{"time zone shifts the day", When{Time: &TimeWindow{Weekdays: []string{"sat"}, Timezone: "Asia/Tokyo"}}, base, Env{Now: friday2330}, true, ""},
		{"active inside", When{ActiveRequests: rng(2, 5)}, base, Env{Active: 3}, true, ""},
		{"active above", When{ActiveRequests: rng(-1, 2)}, base, Env{Active: 3}, false, CondActive},
		{"available ok", When{AvailableMemoryBytes: rng(1000, -1)}, base, Env{Available: func() (int64, bool) { return 2000, true }}, true, ""},
		{"available low", When{AvailableMemoryBytes: rng(1000, -1)}, base, Env{Available: func() (int64, bool) { return 10, true }}, false, CondAvailable},
		{"available unreadable never holds", When{AvailableMemoryBytes: rng(0, -1)}, base, Env{Available: func() (int64, bool) { return 0, false }}, false, CondAvailable},
		{"available missing reader", When{AvailableMemoryBytes: rng(0, -1)}, base, Env{}, false, CondAvailable},
		{"loaded_model yes", When{LoadedModel: []string{"a", "b"}}, base, Env{Loaded: func() []string { return []string{"b"} }}, true, ""},
		{"loaded_model no", When{LoadedModel: []string{"a"}}, base, Env{Loaded: func() []string { return []string{"b"} }}, false, CondLoadedModel},
		{"empty when matches everything", When{}, base, Env{}, true, ""},
		{"all conditions must hold", When{Route: RouteChat, Stream: ptr(true)}, base, Env{}, false, CondStream},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c, err := compile("r", SourceAPI, Definition{Name: "x", When: tc.when, Use: []string{"m"}}, nil)
			if err != nil {
				t.Fatal(err)
			}
			if tc.env.Now.IsZero() {
				tc.env.Now = epoch
			}
			ok, fail := c.match(newEvalCtx(tc.facts, tc.env))
			if ok != tc.want || fail.Condition != tc.fail {
				t.Fatalf("match = %t (%s: %s), want %t (%s)", ok, fail.Condition, fail.Detail, tc.want, tc.fail)
			}
			if !ok && fail.Detail == "" {
				t.Fatal("a failed condition must explain itself")
			}
		})
	}
}

func TestFirstFailedConditionFollowsTheDocumentedOrder(t *testing.T) {
	w := When{Stream: ptr(true), RequestedModel: []string{"zzz"}, PromptChars: rng(9999, -1)}
	c, err := compile("r", SourceAPI, Definition{Name: "x", When: w, Use: []string{"m"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	_, fail := c.match(newEvalCtx(facts("auto"), Env{Now: epoch}))
	if fail.Condition != CondRequestedModel {
		t.Fatalf("first failure = %s", fail.Condition)
	}
}

func TestTextMatchesLooksOnlyAtTheCappedPrefix(t *testing.T) {
	c, err := compile("r", SourceAPI, Definition{Name: "x", When: When{TextMatches: "NEEDLE"}, Use: []string{"m"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	f := facts("auto")
	f.LastText = strings.Repeat("a", MaxMatchChars) + "NEEDLE"
	if ok, _ := c.match(newEvalCtx(f, Env{})); ok {
		t.Fatal("text beyond the cap must not be searched")
	}
	f.LastText = "NEEDLE" + strings.Repeat("a", MaxMatchChars)
	if ok, _ := c.match(newEvalCtx(f, Env{})); !ok {
		t.Fatal("text inside the cap must be searched")
	}
}

func TestLazyEnvironmentIsReadOnlyWhenNeeded(t *testing.T) {
	var avail, loaded int
	env := Env{
		Available: func() (int64, bool) { avail++; return 1, true },
		Loaded:    func() []string { loaded++; return nil },
	}
	plain, _ := compile("a", SourceAPI, Definition{Name: "a", Use: []string{"m"}}, nil)
	both, _ := compile("b", SourceAPI, Definition{Name: "b", When: When{AvailableMemoryBytes: rng(0, -1), LoadedModel: []string{"x"}}, Use: []string{"m"}}, nil)
	ec := newEvalCtx(facts("auto"), env)
	plain.match(ec)
	if avail != 0 || loaded != 0 {
		t.Fatal("environment read for a rule that does not need it")
	}
	both.match(ec)
	both.match(ec)
	if avail != 1 || loaded != 1 {
		t.Fatalf("environment must be read once per evaluation: %d %d", avail, loaded)
	}
}
