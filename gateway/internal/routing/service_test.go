package routing

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func acquire(t *testing.T, s *Service, model string) (string, Result, error) {
	t.Helper()
	lease, res, err := s.Acquire(context.Background(), Request{Facts: facts(model), Active: 1})
	if err != nil {
		return "", res, err
	}
	return lease.ModelID, res, nil
}

func TestNoRulesTakesTheNormalPath(t *testing.T) {
	port := newPort("a", "default")
	s := newService(t, port, settings(), nil)
	if got, res, err := acquire(t, s, "a"); err != nil || got != "a" || res.Rule != "" {
		t.Fatalf("%q %+v %v", got, res, err)
	}
	if got, _, _ := acquire(t, s, "auto"); got != "auto" {
		t.Fatalf("the normal path passes the name to the manager, which resolves auto: %q", got)
	}
}

func TestFirstMatchWinsInOrder(t *testing.T) {
	port := newPort("small", "big", "default")
	obs := newObs()
	s := newService(t, port, settings(
		def("big for long", When{PromptChars: rng(500, -1)}, "", "big"),
		def("small for auto", When{RequestedModel: []string{"auto"}}, "", "small"),
		def("catch all", When{}, "", "big"),
	), obs)
	if got, res, _ := acquire(t, s, "auto"); got != "small" || res.Rule != "cfg-small-for-auto" {
		t.Fatalf("%q %+v", got, res)
	}
	if got, res, _ := acquire(t, s, "other"); got != "big" || res.Rule != "cfg-catch-all" {
		t.Fatalf("%q %+v", got, res)
	}
	if obs.matches["cfg-small-for-auto"] != 1 || obs.matches["cfg-catch-all"] != 1 {
		t.Fatalf("%v", obs.matches)
	}
	v := s.Store().View()
	if v.Rules[1].Matches != 1 || v.Rules[1].LastMatchedAt == nil || v.Rules[0].Matches != 0 {
		t.Fatalf("%+v", v.Rules)
	}
}

func TestDisabledRulesAndTheMasterSwitchAreIgnored(t *testing.T) {
	port := newPort("a", "b")
	off := def("off", When{}, "", "a")
	off.Enabled = ptr(false)
	obs := newObs()
	s := newService(t, port, settings(off, def("on", When{}, "", "b")), obs)
	if got, _, _ := acquire(t, s, "x"); got != "b" {
		t.Fatalf("%q", got)
	}
	if err := s.Store().SetEnabled(false); err != nil {
		t.Fatal(err)
	}
	if got, res, _ := acquire(t, s, "x"); got != "x" || res.Rule != "" {
		t.Fatalf("with the switch off the normal path serves: %q %+v", got, res)
	}
	if obs.fall(ReasonNoMatch)+obs.fall(ReasonExhausted) != 0 {
		t.Fatal("nothing to report while routing is off")
	}
}

func TestNoMatchFallsThroughToTheNormalPathAndIsCounted(t *testing.T) {
	port := newPort("a")
	obs := newObs()
	s := newService(t, port, settings(def("tools only", When{HasTools: ptr(true)}, "", "a")), obs)
	if got, res, _ := acquire(t, s, "wanted"); got != "wanted" || res.Rule != "" {
		t.Fatalf("%q %+v", got, res)
	}
	if obs.fall(ReasonNoMatch) != 1 {
		t.Fatalf("%v", obs.falls)
	}
}

func TestUnknownModelsInUseAreSkipped(t *testing.T) {
	port := newPort("real")
	s := newService(t, port, settings(def("r", When{}, "", "ghost", "real")), nil)
	if got, _, err := acquire(t, s, "x"); err != nil || got != "real" {
		t.Fatalf("%q %v", got, err)
	}
	port2 := newPort()
	obs := newObs()
	s2 := newService(t, port2, settings(def("r", When{}, "", "ghost")), obs)
	if got, res, _ := acquire(t, s2, "y"); got != "y" || res.Rule != "" || obs.fall(ReasonExhausted) != 1 {
		t.Fatalf("%q %+v %v", got, res, obs.falls)
	}
}

func TestIfNotLoadedModes(t *testing.T) {
	cases := []struct {
		name  string
		mode  string
		ready []string
		want  string // "" = the rule must be skipped (normal path serves "asked")
	}{
		{"load takes the first even when a later one is loaded", ModeLoad, []string{"b"}, "a"},
		{"load takes the first when nothing is loaded", ModeLoad, nil, "a"},
		{"prefer_loaded uses a loaded candidate", ModePreferLoaded, []string{"b"}, "b"},
		{"prefer_loaded picks the first loaded in use order", ModePreferLoaded, []string{"c", "b"}, "b"},
		{"prefer_loaded loads the first when none is loaded", ModePreferLoaded, nil, "a"},
		{"loaded_only uses a loaded candidate", ModeLoadedOnly, []string{"c"}, "c"},
		{"loaded_only is skipped when none is loaded", ModeLoadedOnly, nil, ""},
		{"loaded_only ignores loaded models outside use", ModeLoadedOnly, []string{"other"}, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			port := newPort("a", "b", "c", "other", "asked")
			for _, id := range tc.ready {
				port.ready[id] = true
			}
			obs := newObs()
			s := newService(t, port, settings(def("r", When{}, tc.mode, "a", "b", "c")), obs)
			got, res, err := acquire(t, s, "asked")
			if err != nil {
				t.Fatal(err)
			}
			if tc.want == "" {
				if got != "asked" || res.Rule != "" {
					t.Fatalf("rule must be skipped: %q %+v", got, res)
				}
				if obs.fall(ReasonLoadedOnly) != 1 || obs.fall(ReasonExhausted) != 1 {
					t.Fatalf("%v", obs.falls)
				}
				return
			}
			if got != tc.want || res.Rule != "cfg-r" {
				t.Fatalf("%q %+v, want %q", got, res, tc.want)
			}
		})
	}
}

func TestAdmissionFallbackChain(t *testing.T) {
	t.Run("candidate that cannot fit is skipped for the next candidate", func(t *testing.T) {
		port := newPort("big", "small")
		port.adm["big"] = models.Admission{FitsErr: models.ErrInsufficientMemory}
		obs := newObs()
		s := newService(t, port, settings(def("r", When{}, "", "big", "small")), obs)
		if got, res, _ := acquire(t, s, "x"); got != "small" || res.Rule != "cfg-r" {
			t.Fatalf("%q %+v", got, res)
		}
		if obs.fall(ReasonInsufficient) != 1 {
			t.Fatalf("%v", obs.falls)
		}
	})
	t.Run("acquire failing with insufficient memory moves on", func(t *testing.T) {
		port := newPort("big", "small")
		port.acquireErr["big"] = fmt.Errorf("wrapped: %w", models.ErrModelTooLarge)
		s := newService(t, port, settings(def("r", When{}, "", "big", "small")), nil)
		if got, _, _ := acquire(t, s, "x"); got != "small" {
			t.Fatalf("%q", got)
		}
	})
	t.Run("load failure moves on", func(t *testing.T) {
		port := newPort("bad", "good")
		port.acquireErr["bad"] = models.ErrLoadFailed
		obs := newObs()
		s := newService(t, port, settings(def("r", When{}, "", "bad", "good")), obs)
		if got, _, _ := acquire(t, s, "x"); got != "good" || obs.fall(ReasonLoadFailed) != 1 {
			t.Fatalf("%q %v", got, obs.falls)
		}
	})
	t.Run("then the next matching rule", func(t *testing.T) {
		port := newPort("big", "other")
		port.adm["big"] = models.Admission{FitsErr: models.ErrInsufficientMemory}
		s := newService(t, port, settings(def("first", When{}, "", "big"), def("second", When{}, "", "other")), nil)
		if got, res, _ := acquire(t, s, "x"); got != "other" || res.Rule != "cfg-second" {
			t.Fatalf("%q %+v", got, res)
		}
	})
	t.Run("then the normal path", func(t *testing.T) {
		port := newPort("big")
		port.adm["big"] = models.Admission{FitsErr: models.ErrModelTooLarge}
		obs := newObs()
		s := newService(t, port, settings(def("first", When{}, "", "big")), obs)
		if got, res, _ := acquire(t, s, "asked"); got != "asked" || res.Rule != "" || obs.fall(ReasonExhausted) != 1 {
			t.Fatalf("%q %+v %v", got, res, obs.falls)
		}
	})
	t.Run("errors that are not about the candidate end the request", func(t *testing.T) {
		for _, cause := range []error{context.Canceled, models.ErrQueueFull, models.ErrShuttingDown, context.DeadlineExceeded} {
			port := newPort("a", "b")
			port.acquireErr["a"] = cause
			s := newService(t, port, settings(def("r", When{}, "", "a", "b")), nil)
			if _, _, err := acquire(t, s, "x"); !errors.Is(err, cause) {
				t.Fatalf("%v: got %v", cause, err)
			}
			if port.last() != "" {
				t.Fatalf("no other candidate may be tried after %v", cause)
			}
		}
	})
}

func TestDwellProtection(t *testing.T) {
	now := time.Now()
	fresh := models.Victim{ID: "hot", Since: now.Add(-10 * time.Second), Served: 3}
	idle := models.Victim{ID: "idle", Since: now.Add(-10 * time.Second), Served: 0}
	old := models.Victim{ID: "old", Since: now.Add(-10 * time.Minute), Served: 9}
	cases := []struct {
		name    string
		victims []models.Victim
		blocked bool
	}{
		{"recently loaded and used is protected", []models.Victim{fresh}, true},
		{"recently loaded but never used is not protected", []models.Victim{idle}, false},
		{"loaded long ago is not protected", []models.Victim{old}, false},
		{"one protected victim among several blocks", []models.Victim{old, fresh}, true},
		{"no victims", nil, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			port := newPort("target", "hot", "other")
			port.adm["target"] = models.Admission{Victims: tc.victims}
			obs := newObs()
			s := newService(t, port, settings(def("r", When{}, "", "target", "other")), obs)
			got, res, err := acquire(t, s, "x")
			if err != nil {
				t.Fatal(err)
			}
			want := "target"
			if tc.blocked {
				want = "other"
			}
			if got != want || res.Rule != "cfg-r" {
				t.Fatalf("%q %+v, want %q", got, res, want)
			}
			if (obs.fall(ReasonDwell) == 1) != tc.blocked {
				t.Fatalf("%v", obs.falls)
			}
		})
	}
}

func TestDwellRoutesToTheLoadedCandidateOrFallsThrough(t *testing.T) {
	now := time.Now()
	protected := []models.Victim{{ID: "hot", Since: now, Served: 1}}
	port := newPort("target", "hot", "asked")
	port.adm["target"] = models.Admission{Victims: protected}
	port.ready["hot"] = true
	s := newService(t, port, settings(def("r", When{}, "", "target", "hot")), nil)
	if got, _, _ := acquire(t, s, "x"); got != "hot" {
		t.Fatalf("the loaded candidate must serve: %q", got)
	}
	obs := newObs()
	s2 := newService(t, port, settings(def("r", When{}, "", "target")), obs)
	if got, res, _ := acquire(t, s2, "asked"); got != "asked" || res.Rule != "" || obs.fall(ReasonDwell) != 1 {
		t.Fatalf("%q %+v %v", got, res, obs.falls)
	}
}

func TestDwellCanBeDisabled(t *testing.T) {
	port := newPort("target")
	port.adm["target"] = models.Admission{Victims: []models.Victim{{ID: "hot", Since: time.Now(), Served: 5}}}
	set := settings(def("r", When{}, "", "target"))
	set.MinDwell = 0
	s := newService(t, port, set, nil)
	if got, _, _ := acquire(t, s, "x"); got != "target" {
		t.Fatalf("%q", got)
	}
}

func TestEnvironmentConditionsUseTheEnvironment(t *testing.T) {
	port := newPort("a", "b", "asked")
	s := newService(t, port, settings(
		def("busy", When{ActiveRequests: rng(3, -1)}, "", "a"),
		def("memory", When{AvailableMemoryBytes: rng(1<<40, -1)}, "", "a"),
		def("loaded", When{LoadedModel: []string{"b"}}, "", "a"),
		def("fallback", When{}, "", "b"),
	), nil)
	if got, _, _ := acquire(t, s, "asked"); got != "b" {
		t.Fatalf("only the fallback rule matches (active=1, 1GiB available, nothing loaded): %q", got)
	}
	port.ready["b"] = true
	if got, res, _ := acquire(t, s, "asked"); got != "a" || res.Rule != "cfg-loaded" {
		t.Fatalf("%q %+v", got, res)
	}
}

func TestConcurrentAcquireWhileRulesChange(t *testing.T) {
	port := newPort("a", "b")
	s := newService(t, port, settings(def("seed", When{}, "", "a")), nil)
	done := make(chan struct{})
	errs := make(chan error, 8)
	for range 4 {
		go func() {
			for {
				select {
				case <-done:
					errs <- nil
					return
				default:
				}
				if _, _, err := s.Acquire(context.Background(), Request{Facts: facts("x")}); err != nil {
					errs <- err
					return
				}
			}
		}()
	}
	for i := range 30 {
		r, err := s.Store().Create(def("r", When{}, "", "b"))
		if err != nil {
			t.Fatal(err)
		}
		if i%2 == 0 {
			if err := s.Store().Delete(r.ID); err != nil {
				t.Fatal(err)
			}
		}
	}
	close(done)
	for range 4 {
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
	}
}

func TestRuleSkipsCandidatesKnownNotToSupportTheRequest(t *testing.T) {
	port := newPort("plain", "schema")
	port.adm["plain"] = models.Admission{Caps: &wire.Capabilities{}}
	port.adm["schema"] = models.Admission{Caps: &wire.Capabilities{StructuredOutput: []string{wire.StructuredJSONSchema}}}
	port.leased["schema"] = leaseInfo{caps: port.adm["schema"].Caps}
	obs := newObs()
	s := newService(t, port, settings(def("r", When{}, "", "plain", "schema")), obs)
	lease, res, err := s.Acquire(context.Background(), Request{Facts: facts("x"), Active: 1, Check: needSchema})
	if err != nil || lease.ModelID != "schema" || res.Rule != "cfg-r" {
		t.Fatalf("%v %+v %v", lease, res, err)
	}
	for _, id := range port.acquired {
		if id == "plain" {
			t.Fatal("a model known not to support the feature must not be loaded")
		}
	}
	if obs.fall(ReasonUnsupported) != 1 {
		t.Fatalf("%v", obs.falls)
	}
}

func TestRuleChecksCapabilitiesOfModelsLearnedOnLoad(t *testing.T) {
	port := newPort("plain", "schema")
	port.leased["plain"] = leaseInfo{caps: &wire.Capabilities{}}
	port.leased["schema"] = leaseInfo{caps: &wire.Capabilities{StructuredOutput: []string{wire.StructuredJSONSchema}}}
	s := newService(t, port, settings(def("r", When{}, "", "plain", "schema")), nil)
	lease, _, err := s.Acquire(context.Background(), Request{Facts: facts("x"), Active: 1, Check: needSchema})
	if err != nil || lease.ModelID != "schema" {
		t.Fatalf("%v %v", lease, err)
	}
}

func TestNormalPathRefusesKnownUnsupportedModelBeforeLoading(t *testing.T) {
	port := newPort("plain")
	port.adm["plain"] = models.Admission{Caps: &wire.Capabilities{}}
	obs := newObs()
	s := newService(t, port, settings(def("r", When{}, "", "plain")), obs)
	_, _, err := s.Acquire(context.Background(), Request{Facts: facts("plain"), Active: 1, Check: needSchema})
	if !errors.Is(err, errNoSchema) {
		t.Fatalf("got %v", err)
	}
	if len(port.acquired) != 0 {
		t.Fatalf("loaded %v for a request it cannot serve", port.acquired)
	}
}

func TestRuleTriesNextCandidateWhenLoadedKindIsWrong(t *testing.T) {
	port := newPort("mystery", "chat")
	port.adm["mystery"] = models.Admission{} // kind unknown until it loads
	port.leased["mystery"] = leaseInfo{kind: wire.KindEmbeddingModel}
	port.leased["chat"] = leaseInfo{kind: wire.KindChatModel}
	obs := newObs()
	s := newService(t, port, settings(def("r", When{}, "", "mystery", "chat")), obs)
	lease, res, err := s.Acquire(context.Background(), Request{Facts: facts("x"), Active: 1, Need: models.NeedChat})
	if err != nil || lease.ModelID != "chat" || res.Rule != "cfg-r" {
		t.Fatalf("%v %+v %v", lease, res, err)
	}
	if obs.fall(ReasonWrongKind) != 1 {
		t.Fatalf("%v", obs.falls)
	}
}

func TestWrongKindLeaseIsReleased(t *testing.T) {
	port := newPort("mystery")
	port.leased["mystery"] = leaseInfo{kind: wire.KindEmbeddingModel}
	s := newService(t, port, settings(def("r", When{}, "", "mystery")), nil)
	lease, res, err := s.Acquire(context.Background(), Request{Facts: facts("other"), Active: 1, Need: models.NeedChat})
	if err != nil || res.Rule != "" || lease.ModelID != "other" {
		t.Fatalf("exhausted rules must fall through to the normal path: %v %+v %v", lease, res, err)
	}
}

var errNoSchema = errors.New("no json_schema")

func needSchema(l *models.Lease) error {
	if !l.Caps.SupportsStructured(wire.StructuredJSONSchema) {
		return errNoSchema
	}
	return nil
}
