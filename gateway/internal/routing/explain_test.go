package routing

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

func dry(t *testing.T, s *Service, in DryRunRequest) DryRunResponse {
	t.Helper()
	resp, err := s.DryRun(context.Background(), in)
	if err != nil {
		t.Fatal(err)
	}
	return resp
}

func body(model, content string) json.RawMessage {
	b, _ := json.Marshal(map[string]any{"model": model, "messages": []map[string]string{{"role": "user", "content": content}}})
	return b
}

func ruleByID(t *testing.T, r DryRunResponse, id string) RuleView {
	t.Helper()
	for _, v := range r.Rules {
		if v.ID == id {
			return v
		}
	}
	t.Fatalf("rule %s not in %+v", id, r.Rules)
	return RuleView{}
}

func TestDryRunExplainsEveryRule(t *testing.T) {
	port := newPort("small", "big", "default")
	port.defaultID = "default"
	s := newService(t, port, settings(
		def("long prompts", When{PromptChars: rng(1000, -1)}, "", "big"),
		def("auto chat", When{RequestedModel: []string{"auto"}, Route: RouteChat}, "", "small"),
		def("never", When{Stream: ptr(true)}, "", "big"),
	), nil)
	r := dry(t, s, DryRunRequest{Request: body("auto", "hi")})
	if r.Path != PathRule || r.MatchedRule == nil || *r.MatchedRule != "cfg-auto-chat" || r.Model == nil || *r.Model != "small" {
		t.Fatalf("%+v", r)
	}
	first := ruleByID(t, r, "cfg-long-prompts")
	if first.Matched || first.FailedCondition == nil || *first.FailedCondition != CondPromptChars || first.Detail == nil {
		t.Fatalf("%+v", first)
	}
	second := ruleByID(t, r, "cfg-auto-chat")
	if !second.Matched || len(second.Candidates) != 1 || second.Candidates[0].Status != StatusSelected {
		t.Fatalf("%+v", second)
	}
	third := ruleByID(t, r, "cfg-never")
	if third.Matched || *third.FailedCondition != CondStream {
		t.Fatalf("%+v", third)
	}
	if r.Facts.PromptChars != 2 || r.Facts.RequestedModel != "auto" || r.Facts.ActiveRequests != 2 {
		t.Fatalf("facts %+v", r.Facts)
	}
}

func TestDryRunLaterMatchingRulesAreNotReached(t *testing.T) {
	port := newPort("a", "b")
	s := newService(t, port, settings(def("one", When{}, "", "a", "b"), def("two", When{}, "", "b")), nil)
	r := dry(t, s, DryRunRequest{Request: body("x", "hi")})
	one, two := ruleByID(t, r, "cfg-one"), ruleByID(t, r, "cfg-two")
	if one.Candidates[0].Status != StatusSelected || one.Candidates[1].Status != StatusNotReached {
		t.Fatalf("%+v", one.Candidates)
	}
	if !two.Matched || two.Candidates[0].Status != StatusNotReached {
		t.Fatalf("%+v", two)
	}
}

func TestDryRunNormalPathAndDefault(t *testing.T) {
	port := newPort("a", "default")
	s := newService(t, port, settings(def("tools", When{HasTools: ptr(true)}, "", "a")), nil)
	r := dry(t, s, DryRunRequest{Request: body("auto", "hi")})
	if r.Path != PathDefault || r.Model == nil || *r.Model != "default" || r.MatchedRule != nil {
		t.Fatalf("%+v", r)
	}
	r = dry(t, s, DryRunRequest{Request: body("a", "hi")})
	if r.Path != PathRequested || *r.Model != "a" {
		t.Fatalf("%+v", r)
	}
	r = dry(t, s, DryRunRequest{Request: body("ghost", "hi")})
	if r.Model != nil || r.Path != PathRequested {
		t.Fatalf("an unknown model must give a null model: %+v", r)
	}
}

func TestDryRunReportsDisabledRulesAndTheMasterSwitch(t *testing.T) {
	port := newPort("a")
	off := def("off", When{}, "", "a")
	off.Enabled = ptr(false)
	s := newService(t, port, settings(off, def("on", When{}, "", "a")), nil)
	r := dry(t, s, DryRunRequest{Request: body("x", "hi")})
	if v := ruleByID(t, r, "cfg-off"); v.Matched || *v.FailedCondition != CondEnabled {
		t.Fatalf("%+v", v)
	}
	if err := s.Store().SetEnabled(false); err != nil {
		t.Fatal(err)
	}
	r = dry(t, s, DryRunRequest{Request: body("x", "hi")})
	if r.Enabled || r.MatchedRule != nil || *ruleByID(t, r, "cfg-on").FailedCondition != CondRoutingEnabled {
		t.Fatalf("%+v", r)
	}
}

func TestDryRunOverrides(t *testing.T) {
	port := newPort("night", "day", "b")
	s := newService(t, port, settings(
		def("night", When{Time: &TimeWindow{From: "22:00", To: "06:00", Timezone: "UTC"}}, "", "night"),
		def("busy", When{ActiveRequests: rng(10, -1)}, "", "b"),
		def("rich", When{AvailableMemoryBytes: rng(1<<36, -1)}, "", "b"),
		def("has b", When{LoadedModel: []string{"b"}}, "", "day"),
	), nil)
	noon := time.Date(2026, 12, 11, 12, 0, 0, 0, time.UTC)
	s.now = func() time.Time { return noon }
	at := time.Date(2026, 12, 11, 23, 0, 0, 0, time.UTC)
	r := dry(t, s, DryRunRequest{Request: body("x", "hi"), Overrides: Overrides{Time: &at}})
	if r.MatchedRule == nil || *r.MatchedRule != "cfg-night" {
		t.Fatalf("%+v", r)
	}
	r = dry(t, s, DryRunRequest{Request: body("x", "hi"), Overrides: Overrides{ActiveRequests: ptr(50)}})
	if *r.MatchedRule != "cfg-busy" || r.Facts.ActiveRequests != 50 {
		t.Fatalf("%+v", r)
	}
	r = dry(t, s, DryRunRequest{Request: body("x", "hi"), Overrides: Overrides{AvailableMemoryBytes: ptr(int64(1) << 40)}})
	if *r.MatchedRule != "cfg-rich" || *r.Facts.AvailableMemoryBytes != 1<<40 {
		t.Fatalf("%+v", r)
	}
	r = dry(t, s, DryRunRequest{Request: body("x", "hi"), Overrides: Overrides{LoadedModels: &[]string{"b"}}})
	if *r.MatchedRule != "cfg-has-b" || len(r.Facts.LoadedModels) != 1 {
		t.Fatalf("%+v", r)
	}
	if len(port.acquired) != 0 {
		t.Fatal("a dry run must not load anything")
	}
	if s.Store().View().Rules[0].Matches != 0 {
		t.Fatal("a dry run must not count matches")
	}
}

func TestDryRunCandidateStatuses(t *testing.T) {
	now := time.Now()
	port := newPort("ready", "fits", "evicts", "huge", "protected")
	port.ready["ready"] = true
	port.adm["evicts"] = models.Admission{Victims: []models.Victim{{ID: "ready", Since: now.Add(-time.Hour), Served: 1}}}
	port.adm["huge"] = models.Admission{FitsErr: models.ErrModelTooLarge}
	port.adm["protected"] = models.Admission{Victims: []models.Victim{{ID: "ready", Since: now, Served: 4}}}
	statuses := func(mode string, use ...string) []string {
		s := newService(t, port, settings(def("r", When{}, mode, use...)), nil)
		r := dry(t, s, DryRunRequest{Request: body("x", "hi")})
		var out []string
		for _, c := range ruleByID(t, r, "cfg-r").Candidates {
			out = append(out, c.Model+":"+c.Status)
		}
		return out
	}
	eq := func(got []string, want ...string) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%v want %v", got, want)
		}
		for i := range got {
			if got[i] != want[i] {
				t.Fatalf("%v want %v", got, want)
			}
		}
	}
	eq(statuses(ModeLoad, "ghost", "huge", "protected", "evicts", "fits"),
		"ghost:"+StatusUnknown, "huge:"+StatusInsufficient, "protected:"+StatusDwell, "evicts:"+StatusSelected, "fits:"+StatusNotReached)
	eq(statuses(ModeLoadedOnly, "fits", "ready"), "ready:"+StatusSelected, "fits:"+StatusNotReady)
	eq(statuses(ModePreferLoaded, "fits", "ready"), "ready:"+StatusSelected, "fits:"+StatusNotReached)

	s := newService(t, port, settings(def("r", When{}, "", "evicts")), nil)
	r := dry(t, s, DryRunRequest{Request: body("x", "hi")})
	if d := ruleByID(t, r, "cfg-r").Candidates[0].Detail; d == nil || *d != "would load, evicting ready" {
		t.Fatalf("%v", d)
	}
}

func TestDryRunInputValidation(t *testing.T) {
	s := newService(t, newPort("a"), settings(), nil)
	for name, in := range map[string]DryRunRequest{
		"no request": {}, "bad route": {Route: "embeddings", Request: body("a", "x")}, "not json": {Request: json.RawMessage(`[1]`)},
	} {
		_, err := s.DryRun(context.Background(), in)
		var ve *ValidationError
		if !errors.As(err, &ve) {
			t.Fatalf("%s: %v", name, err)
		}
	}
	r := dry(t, s, DryRunRequest{Route: RouteCompletion, Request: json.RawMessage(`{"model":"a","prompt":"abc"}`)})
	if r.Facts.Route != RouteCompletion || r.Facts.PromptChars != 3 {
		t.Fatalf("%+v", r.Facts)
	}
}

func TestDryRunAcceptsFeaturesTheGatewayRejectsToday(t *testing.T) {
	s := newService(t, newPort("vision"), settings(def("images", When{HasImages: ptr(true)}, "", "vision")), nil)
	raw := json.RawMessage(`{"model":"x","messages":[{"role":"user","content":[{"type":"text","text":"look"},{"type":"image_url","image_url":{"url":"u"}}]}]}`)
	if r := dry(t, s, DryRunRequest{Request: raw}); r.MatchedRule == nil || *r.Model != "vision" {
		t.Fatalf("%+v", r)
	}
}
