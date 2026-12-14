package server_test

import (
	"net/http"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func rules(rs ...routing.Definition) func(*config.Config) {
	return func(c *config.Config) { c.Routing.Rules = rs }
}

func autoTo(name string, mode string, use ...string) routing.Definition {
	return routing.Definition{Name: name, When: routing.When{RequestedModel: []string{"auto"}}, Use: use, IfNotLoaded: mode}
}

func chatTo(e *env, model string, opts ...reqOpt) (*http.Response, []byte) {
	return e.post("/v1/chat/completions", `{"model":"`+model+`","messages":[{"role":"user","content":"hi"}]}`, opts...)
}

func TestAutoIsRoutedByRuleAndReportedEverywhere(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: rules(autoTo("auto to b", "", "b"))})
	resp, body := chatTo(e, "auto")
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if resp.Header.Get("X-Silica-Model") != "b" || resp.Header.Get("X-Silica-Rule") != "cfg-auto-to-b" {
		t.Fatalf("headers %v", resp.Header)
	}
	want(t, body, "model", "b")
	if e.fake.Starts("b") != 1 || e.fake.Starts("a") != 0 {
		t.Fatal("only b may have been started")
	}

	resp, body = chatTo(e, "a")
	if resp.Header.Get("X-Silica-Model") != "a" || resp.Header.Get("X-Silica-Rule") != "" {
		t.Fatalf("no rule matched: %v", resp.Header)
	}
	want(t, body, "model", "a")

	waitFor(t, "journal entries", func() bool {
		_, b := e.get("/admin/api/requests")
		return jget(t, b, "requests.1") != nil && jget(t, b, "requests.0.state") == "done" && jget(t, b, "requests.1.state") == "done"
	})
	_, b := e.get("/admin/api/requests")
	routed, plain := jget(t, b, "requests.1"), jget(t, b, "requests.0")
	asMap := func(v any) map[string]any { m, _ := v.(map[string]any); return m }
	if m := asMap(routed); m["requested_model"] != "auto" || m["model"] != "b" || m["rule"] != "cfg-auto-to-b" {
		t.Fatalf("routed journal entry: %v", m)
	}
	if m := asMap(plain); m["requested_model"] != "a" || m["model"] != "a" || m["rule"] != nil {
		t.Fatalf("plain journal entry: %v", m)
	}

	_, m := e.get("/metrics")
	if v := metricValue(t, m, `silica:routing_matches_total{rule="cfg-auto-to-b"}`); v != 1 {
		t.Fatalf("matches = %v", v)
	}
	if v := metricValue(t, m, `silica:routing_fallthrough_total{reason="no_match"}`); v != 1 {
		t.Fatalf("no_match = %v", v)
	}
	_, view := e.get("/admin/api/routing")
	want(t, view, "rules.0.matches", 1)
	if jget(t, view, "rules.0.last_matched_at") == nil {
		t.Fatal("last_matched_at missing")
	}
}

func TestAutoWithoutRulesResolvesToTheDefaultModel(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}})
	resp, body := chatTo(e, "auto")
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "a" || resp.Header.Get("X-Silica-Rule") != "" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, body)
	}
	if resp, _ := e.post("/tokenize", `{"model":"auto","prompt":"x"}`); resp.StatusCode == 404 {
		t.Fatal("auto must resolve on /tokenize too")
	}
}

func TestCompletionsAreRoutedToo(t *testing.T) {
	d := autoTo("completions", "", "b")
	d.When.Route = routing.RouteCompletion
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: rules(d)})
	resp, _ := e.post("/v1/completions", `{"model":"auto","prompt":"hi"}`)
	if resp.Header.Get("X-Silica-Model") != "b" || resp.Header.Get("X-Silica-Rule") != "cfg-completions" {
		t.Fatalf("%v", resp.Header)
	}
	resp, _ = chatTo(e, "auto")
	if resp.Header.Get("X-Silica-Model") != "a" || resp.Header.Get("X-Silica-Rule") != "" {
		t.Fatalf("a chat request must not match a completion rule: %v", resp.Header)
	}
}

func TestClientLabelRoutesByAPIKey(t *testing.T) {
	d := routing.Definition{Name: "ide", When: routing.When{Client: []string{"ide"}}, Use: []string{"b"}}
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: func(c *config.Config) {
		c.Server.APIKeys = []string{"key-ide", "key-plain"}
		c.Server.APIKeyLabels = map[string]string{"key-ide": "ide"}
		c.Routing.Rules = []routing.Definition{d}
	}})
	if resp, _ := chatTo(e, "a", bearer("key-ide")); resp.Header.Get("X-Silica-Model") != "b" || resp.Header.Get("X-Silica-Rule") != "cfg-ide" {
		t.Fatalf("labelled key: %v", resp.Header)
	}
	if resp, _ := chatTo(e, "a", bearer("key-plain")); resp.Header.Get("X-Silica-Model") != "a" || resp.Header.Get("X-Silica-Rule") != "" {
		t.Fatalf("unlabelled key: %v", resp.Header)
	}
}

func TestConditionsFromTheRequestBody(t *testing.T) {
	long := routing.Definition{Name: "long", When: routing.When{PromptChars: &routing.Range{Min: ptrInt(50)}}, Use: []string{"b"}}
	tools := routing.Definition{Name: "tools", When: routing.When{HasTools: ptrBool(true)}, Use: []string{"b"}}
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: rules(long, tools)})
	resp, _ := e.post("/v1/chat/completions", `{"model":"a","messages":[{"role":"user","content":"`+strings.Repeat("x", 60)+`"}]}`)
	if resp.Header.Get("X-Silica-Rule") != "cfg-long" {
		t.Fatalf("%v", resp.Header)
	}
	resp, _ = e.post("/v1/chat/completions", `{"model":"a","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f","parameters":{}}}]}`)
	if resp.Header.Get("X-Silica-Rule") != "cfg-tools" {
		t.Fatalf("%v", resp.Header)
	}
	resp, _ = chatTo(e, "a")
	if resp.Header.Get("X-Silica-Rule") != "" || resp.Header.Get("X-Silica-Model") != "a" {
		t.Fatalf("%v", resp.Header)
	}
}

func ptrInt(v int64) *int64 { return &v }
func ptrBool(v bool) *bool  { return &v }

func TestDwellProtectsARecentlyUsedModelFromARule(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, limit: testFootprint + 1, cfg: rules(autoTo("to b else a", "", "b", "a"))})
	if resp, _ := chatTo(e, "a"); resp.StatusCode != 200 {
		t.Fatal("warm-up failed")
	}
	resp, _ := chatTo(e, "auto")
	if resp.Header.Get("X-Silica-Model") != "a" || resp.Header.Get("X-Silica-Rule") != "cfg-to-b-else-a" {
		t.Fatalf("a was just used, b must not evict it: %v", resp.Header)
	}
	if e.fake.Starts("b") != 0 {
		t.Fatal("b was started although it would have evicted a protected model")
	}
	_, m := e.get("/metrics")
	if v := metricValue(t, m, `silica:routing_fallthrough_total{reason="dwell"}`); v != 1 {
		t.Fatalf("dwell = %v", v)
	}
}

func TestDwellOffLetsTheRuleEvict(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, limit: testFootprint + 1, cfg: func(c *config.Config) {
		c.Routing.MinDwell = 0
		c.Routing.Rules = []routing.Definition{autoTo("to b", "", "b", "a")}
	}})
	chatTo(e, "a")
	if resp, _ := chatTo(e, "auto"); resp.Header.Get("X-Silica-Model") != "b" {
		t.Fatalf("%v", resp.Header)
	}
}

func TestPinnedModelLeavesNoRoomSoTheRuleFallsToTheNextCandidate(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, limit: testFootprint + 1, cfg: func(c *config.Config) {
		c.Models[0].Pinned = true
		c.Routing.Rules = []routing.Definition{autoTo("b then a", "", "b", "a")}
	}})
	chatTo(e, "a")
	resp, body := chatTo(e, "auto")
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "a" || resp.Header.Get("X-Silica-Rule") != "cfg-b-then-a" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, body)
	}
	_, m := e.get("/metrics")
	if v := metricValue(t, m, `silica:routing_fallthrough_total{reason="insufficient_memory"}`); v != 1 {
		t.Fatalf("insufficient_memory = %v", v)
	}
}

func TestLoadedOnlyRuleIsSkippedWhenNothingIsLoaded(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: rules(autoTo("loaded only", routing.ModeLoadedOnly, "b"))})
	resp, _ := chatTo(e, "auto")
	if resp.Header.Get("X-Silica-Model") != "a" || resp.Header.Get("X-Silica-Rule") != "" {
		t.Fatalf("normal path expected: %v", resp.Header)
	}
	if e.fake.Starts("b") != 0 {
		t.Fatal("loaded_only must never load")
	}
	chatTo(e, "b")
	if resp, _ := chatTo(e, "auto"); resp.Header.Get("X-Silica-Model") != "b" || resp.Header.Get("X-Silica-Rule") != "cfg-loaded-only" {
		t.Fatalf("%v", resp.Header)
	}
}

// ---- admin API ----

func TestRoutingAdminAPILifecycle(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: rules(autoTo("seed", "", "a"))})
	_, view := e.get("/admin/api/routing")
	want(t, view, "enabled", true)
	want(t, view, "min_dwell_ms", 60000)
	want(t, view, "rules.0.source", "config")
	want(t, view, "rules.0.priority", 1)

	resp, body := e.post("/admin/api/routing/rules", `{"name":"to b","when":{"route":"chat","prompt_chars":{"max":10}},"use":["b"],"if_not_loaded":"prefer_loaded"}`)
	if resp.StatusCode != 201 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	id, _ := jget(t, body, "id").(string)
	want(t, body, "source", "api")
	want(t, body, "enabled", true)
	want(t, body, "priority", 2)
	want(t, body, "when.prompt_chars.max", 10)

	resp, body = e.do("PUT", "/admin/api/routing/rules/"+id, `{"id":"`+id+`","priority":9,"source":"x","matches":4,"name":"to b v2","use":["b","a"]}`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "name", "to b v2")
	want(t, body, "if_not_loaded", "load")
	want(t, body, "priority", 2)

	resp, body = e.do("PUT", "/admin/api/routing/order", `{"order":["`+id+`","cfg-seed"]}`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "rules.0.id", id)

	resp, body = e.do("PUT", "/admin/api/routing/enabled", `{"enabled":false}`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "enabled", false)
	if resp, _ := chatTo(e, "auto"); resp.Header.Get("X-Silica-Rule") != "" {
		t.Fatal("rules must not fire while routing is switched off")
	}
	e.do("PUT", "/admin/api/routing/enabled", `{"enabled":true}`)
	if resp, _ := chatTo(e, "auto"); resp.Header.Get("X-Silica-Rule") != id || resp.Header.Get("X-Silica-Model") != "b" {
		t.Fatalf("a rule created through the API must fire at once: %v", resp.Header)
	}

	if resp, body := e.do("DELETE", "/admin/api/routing/rules/"+id, ""); resp.StatusCode != 204 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if resp, _ := e.do("DELETE", "/admin/api/routing/rules/"+id, ""); resp.StatusCode != 404 {
		t.Fatalf("second delete: %d", resp.StatusCode)
	}
}

func TestRoutingAdminAPIErrors(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a"}, cfg: rules(autoTo("seed", "", "a"))})
	field := func(body []byte, path string) bool {
		fields, _ := jget(t, body, "error.fields").([]any)
		for _, f := range fields {
			if m, _ := f.(map[string]any); m["path"] == path && m["message"] != "" {
				return true
			}
		}
		return false
	}
	cases := []struct {
		name, method, path, body string
		status                   int
		code, fieldPath          string
	}{
		{"missing name and use", "POST", "/admin/api/routing/rules", `{}`, 400, "invalid_rule", "name"},
		{"bad range", "POST", "/admin/api/routing/rules", `{"name":"x","use":["a"],"when":{"prompt_chars":{"min":9,"max":1}}}`, 400, "invalid_rule", "when.prompt_chars"},
		{"bad regexp", "POST", "/admin/api/routing/rules", `{"name":"x","use":["a"],"when":{"text_matches":"("}}`, 400, "invalid_rule", "when.text_matches"},
		{"unknown field", "POST", "/admin/api/routing/rules", `{"name":"x","use":["a"],"when":{"colour":"red"}}`, 400, "invalid_rule", "when.colour"},
		{"unknown top-level field", "POST", "/admin/api/routing/rules", `{"name":"x","use":["a"],"shiny":1}`, 400, "invalid_rule", "shiny"},
		{"wrong type", "POST", "/admin/api/routing/rules", `{"name":"x","use":["a"],"when":{"prompt_chars":{"min":"many"}}}`, 400, "invalid_rule", "when.prompt_chars.min"},
		{"broken json", "POST", "/admin/api/routing/rules", `{"name":`, 400, "invalid_rule", ""},
		{"update unknown", "PUT", "/admin/api/routing/rules/r-zzzzzz", `{"name":"x","use":["a"]}`, 404, "not_found", ""},
		{"update config rule", "PUT", "/admin/api/routing/rules/cfg-seed", `{"name":"x","use":["a"]}`, 409, "conflict", ""},
		{"delete config rule", "DELETE", "/admin/api/routing/rules/cfg-seed", ``, 409, "conflict", ""},
		{"order missing rule", "PUT", "/admin/api/routing/order", `{"order":[]}`, 400, "invalid_rule", "order"},
		{"order unknown rule", "PUT", "/admin/api/routing/order", `{"order":["cfg-seed","nope"]}`, 400, "invalid_rule", "order[1]"},
		{"enabled missing", "PUT", "/admin/api/routing/enabled", `{}`, 400, "invalid_rule", "enabled"},
		{"test without request", "POST", "/admin/api/routing/test", `{}`, 400, "invalid_rule", "request"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			resp, body := e.do(tc.method, tc.path, tc.body)
			if resp.StatusCode != tc.status {
				t.Fatalf("%d %s", resp.StatusCode, body)
			}
			want(t, body, "error.code", tc.code)
			if tc.fieldPath != "" && !field(body, tc.fieldPath) {
				t.Fatalf("no field error at %q: %s", tc.fieldPath, body)
			}
		})
	}
	resp, body := e.get("/admin/api/routing")
	if resp.StatusCode != 200 || len(jget(t, body, "rules").([]any)) != 1 {
		t.Fatalf("rejected requests must not change the rules: %s", body)
	}
}

func TestRoutingDryRunEndpoint(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: rules(
		routing.Definition{Name: "long", When: routing.When{PromptChars: &routing.Range{Min: ptrInt(1000)}}, Use: []string{"b"}},
		autoTo("auto small", "", "a"),
	)})
	resp, body := e.post("/admin/api/routing/test", `{"client":"ide","request":{"model":"auto","messages":[{"role":"user","content":"hi"}]},"overrides":{"active_requests":7,"loaded_models":["b"]}}`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	want(t, body, "matched_rule", "cfg-auto-small")
	want(t, body, "model", "a")
	want(t, body, "path", "rule")
	want(t, body, "rules.0.matched", false)
	want(t, body, "rules.0.failed_condition", "prompt_chars")
	want(t, body, "rules.1.candidates.0.status", "selected")
	want(t, body, "facts.active_requests", 7)
	want(t, body, "facts.client", "ide")
	want(t, body, "facts.loaded_models.0", "b")
	if e.fake.Starts("a") != 0 || e.fake.Starts("b") != 0 {
		t.Fatal("the dry run must not start engines")
	}
	_, view := e.get("/admin/api/routing")
	want(t, view, "rules.1.matches", 0)
}

func TestRoutingRulesPersistAcrossARestart(t *testing.T) {
	state := filepath.Join(t.TempDir(), "state", "routing.json")
	mod := func(c *config.Config) {
		c.Routing.StateFile = state
		c.Routing.Rules = []routing.Definition{autoTo("seed", "", "a")}
	}
	first := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: mod})
	resp, body := first.post("/admin/api/routing/rules", `{"name":"kept","when":{"requested_model":["auto"],"stream":false},"use":["b"]}`)
	if resp.StatusCode != 201 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	id, _ := jget(t, body, "id").(string)
	if resp, _ := first.do("PUT", "/admin/api/routing/order", `{"order":["`+id+`","cfg-seed"]}`); resp.StatusCode != 200 {
		t.Fatal("reorder failed")
	}

	second := newEnv(t, envOptions{ids: []string{"a", "b"}, cfg: mod})
	_, view := second.get("/admin/api/routing")
	want(t, view, "rules.0.id", id)
	want(t, view, "rules.0.name", "kept")
	want(t, view, "rules.1.id", "cfg-seed")
	if resp, _ := chatTo(second, "auto"); resp.Header.Get("X-Silica-Rule") != id {
		t.Fatalf("restored rule must fire: %v", resp.Header)
	}
}

func TestRoutingRoutesAreNotOnTheTCPListener(t *testing.T) {
	e := newEnv(t, envOptions{})
	for _, p := range []string{"/admin/api/routing", "/admin/api/routing/test"} {
		if resp, _ := e.do("POST", p, `{}`, onTCP()); resp.StatusCode != 404 {
			t.Fatalf("%s: %d", p, resp.StatusCode)
		}
	}
}

func TestResponseModelIsTheRealIDWhenTheGatewaySubstitutes(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"a", "b"}, aliases: map[string][]string{"b": {"gpt-b"}}, cfg: func(c *config.Config) {
		c.DefaultModel = "b"
		c.Swap.FallbackToDefault = true
	}})
	for _, tc := range []struct{ asked, want string }{{"auto", "b"}, {"no-such-model", "b"}, {"gpt-b", "gpt-b"}, {"a", "a"}} {
		resp, body := chatTo(e, tc.asked)
		if resp.StatusCode != 200 {
			t.Fatalf("%s: %d %s", tc.asked, resp.StatusCode, body)
		}
		want(t, body, "model", tc.want)
		if tc.asked != "gpt-b" && tc.asked != "a" && resp.Header.Get("X-Silica-Model") != "b" {
			t.Fatalf("%s: %v", tc.asked, resp.Header)
		}
		_, body = e.post("/v1/chat/completions", `{"model":"`+tc.asked+`","stream":true,"messages":[{"role":"user","content":"hi"}]}`)
		for _, ev := range sseEvents(t, body) {
			if ev != "[DONE]" && !strings.Contains(ev, `"model":"`+tc.want+`"`) {
				t.Fatalf("%s: chunk %s", tc.asked, ev)
			}
		}
		_, body = e.post("/v1/completions", `{"model":"`+tc.asked+`","prompt":"hi"}`)
		want(t, body, "model", tc.want)
	}
}

func TestRuleSkipsCandidateWithoutTheStructuredFeatureAfterItLoads(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"plain", "schema"}, cfg: rules(autoTo("schema first try plain", "", "plain", "schema")),
		behavior: func(s engine.Spec) enginetest.Behavior {
			features := []string{wire.StructuredJSONObject}
			if s.ModelID == "schema" {
				features = append(features, wire.StructuredJSONSchema)
			}
			return enginetest.Behavior{
				ModelInfo: wire.ModelInfo{Capabilities: &wire.Capabilities{Operations: []string{"generate"}, StructuredOutput: features}},
				Script:    func(wire.Generate) enginetest.Script { return enginetest.TextScript(`{"a":1}`) },
			}
		}})
	resp, body := e.post("/v1/chat/completions", `{"model":"auto","messages":[{"role":"user","content":"hi"}],"response_format":`+schemaFormat+`}`)
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "schema" || resp.Header.Get("X-Silica-Rule") != "cfg-schema-first-try-plain" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, body)
	}
	_, m := e.get("/metrics")
	if v := metricValue(t, m, `silica:routing_fallthrough_total{reason="unsupported_feature"}`); v != 1 {
		t.Fatalf("unsupported_feature = %v", v)
	}
	resp, body = e.post("/v1/chat/completions", `{"model":"plain","messages":[{"role":"user","content":"hi"}],"response_format":`+schemaFormat+`}`)
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("a request no candidate supports stays a 400: %d %s", resp.StatusCode, body)
	}
	want(t, body, "error.code", wire.CodeUnsupportedFeature)
}

func TestRuleSkipsCandidateOfAnotherKindLearnedOnLoad(t *testing.T) {
	e := newModalEnv(t, nil, rules(autoTo("mystery then chat", "", "mystery", "m")), 0)
	resp, body := chatTo(e.env, "auto")
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "m" || resp.Header.Get("X-Silica-Rule") != "cfg-mystery-then-chat" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, body)
	}
	if e.started("mystery") != 1 {
		t.Fatalf("the kind of mystery is only known after it loads: %d", e.started("mystery"))
	}
}
