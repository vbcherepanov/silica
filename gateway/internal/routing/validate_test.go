package routing

import (
	"errors"
	"strings"
	"testing"
)

func TestValidationReportsFieldPaths(t *testing.T) {
	long := strings.Repeat("x", MaxPatternBytes+1)
	cases := []struct {
		name string
		d    Definition
		path string
	}{
		{"no name", Definition{Use: []string{"m"}}, "name"},
		{"long name", Definition{Name: strings.Repeat("n", MaxNameLen+1), Use: []string{"m"}}, "name"},
		{"no use", Definition{Name: "x"}, "use"},
		{"empty model", Definition{Name: "x", Use: []string{"a", ""}}, "use[1]"},
		{"duplicate model", Definition{Name: "x", Use: []string{"a", "a"}}, "use[1]"},
		{"too many models", Definition{Name: "x", Use: manyModels(MaxUse + 1)}, "use"},
		{"bad mode", Definition{Name: "x", Use: []string{"a"}, IfNotLoaded: "sometimes"}, "if_not_loaded"},
		{"bad route", Definition{Name: "x", Use: []string{"a"}, When: When{Route: "embeddings"}}, "when.route"},
		{"empty requested entry", Definition{Name: "x", Use: []string{"a"}, When: When{RequestedModel: []string{"ok", ""}}}, "when.requested_model[1]"},
		{"empty client label", Definition{Name: "x", Use: []string{"a"}, When: When{Client: []string{""}}}, "when.client[0]"},
		{"empty range", Definition{Name: "x", Use: []string{"a"}, When: When{PromptChars: &Range{}}}, "when.prompt_chars"},
		{"inverted range", Definition{Name: "x", Use: []string{"a"}, When: When{PromptTokens: rng(10, 5)}}, "when.prompt_tokens"},
		{"negative min", Definition{Name: "x", Use: []string{"a"}, When: When{ActiveRequests: &Range{Min: ptr(int64(-3))}}}, "when.active_requests.min"},
		{"bad regexp", Definition{Name: "x", Use: []string{"a"}, When: When{TextMatches: "(unclosed"}}, "when.text_matches"},
		{"regexp too long", Definition{Name: "x", Use: []string{"a"}, When: When{TextMatches: long}}, "when.text_matches"},
		{"backreference is not RE2", Definition{Name: "x", Use: []string{"a"}, When: When{TextMatches: `(a)\1`}}, "when.text_matches"},
		{"bad zone", Definition{Name: "x", Use: []string{"a"}, When: When{Time: &TimeWindow{Timezone: "Mars/Base", Weekdays: []string{"mon"}}}}, "when.time.timezone"},
		{"bad weekday", Definition{Name: "x", Use: []string{"a"}, When: When{Time: &TimeWindow{Weekdays: []string{"mon", "funday"}}}}, "when.time.weekdays[1]"},
		{"duplicate weekday", Definition{Name: "x", Use: []string{"a"}, When: When{Time: &TimeWindow{Weekdays: []string{"mon", "MON"}}}}, "when.time.weekdays[1]"},
		{"only from", Definition{Name: "x", Use: []string{"a"}, When: When{Time: &TimeWindow{From: "09:00"}}}, "when.time"},
		{"bad clock", Definition{Name: "x", Use: []string{"a"}, When: When{Time: &TimeWindow{From: "9am", To: "17:00"}}}, "when.time.from"},
		{"equal clock", Definition{Name: "x", Use: []string{"a"}, When: When{Time: &TimeWindow{From: "09:00", To: "09:00"}}}, "when.time"},
		{"bad cache ttl", Definition{Name: "x", Use: []string{"a"}, ResponseCache: &ResponseCache{TTL: "soon"}}, "response_cache.ttl"},
		{"negative cache ttl", Definition{Name: "x", Use: []string{"a"}, ResponseCache: &ResponseCache{TTL: "-1h"}}, "response_cache.ttl"},
		{"empty time", Definition{Name: "x", Use: []string{"a"}, When: When{Time: &TimeWindow{}}}, "when.time"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := compile("r", SourceAPI, tc.d, nil)
			var ve *ValidationError
			if !errors.As(err, &ve) {
				t.Fatalf("want a validation error, got %v", err)
			}
			for _, f := range ve.Fields {
				if f.Path == tc.path && f.Message != "" {
					return
				}
			}
			t.Fatalf("no problem reported at %q: %+v", tc.path, ve.Fields)
		})
	}
}

func manyModels(n int) []string {
	out := make([]string, n)
	for i := range out {
		out[i] = strings.Repeat("m", i+1)
	}
	return out
}

func TestValidationCollectsEveryProblem(t *testing.T) {
	_, err := compile("r", SourceAPI, Definition{When: When{Route: "x", PromptChars: &Range{}}}, nil)
	var ve *ValidationError
	if !errors.As(err, &ve) || len(ve.Fields) < 4 {
		t.Fatalf("expected name, use, route and range problems: %v", err)
	}
}

func TestDefaultsAreFilledIn(t *testing.T) {
	c, err := compile("r", SourceAPI, Definition{Name: " spaced ", Use: []string{"a"}}, nil)
	if err != nil {
		t.Fatal(err)
	}
	v := c.view(3)
	if !v.Enabled || v.IfNotLoaded != ModeLoad || v.Name != "spaced" || v.Priority != 3 {
		t.Fatalf("%+v", v)
	}
}
