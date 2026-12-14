package models_test

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func fakeInterpreter(t *testing.T) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "python")
	if err := os.WriteFile(p, []byte("#!/bin/sh\n"), 0o700); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestInterpreterPerKindAndPerModel(t *testing.T) {
	imgPy, ownPy := fakeInterpreter(t), fakeInterpreter(t)
	o := options{ids: []string{"chat", "img", "own"}, limit: 8 * footprint, specs: func(s *models.Spec) {
		switch s.ID {
		case "img":
			s.Kind = "image"
		case "own":
			s.Python = ownPy
		}
	}, cfg: func(c *models.Config) { c.PythonByKind = map[string]string{"image": imgPy} }}
	h := newHarness(t, o)
	h.loadIdle("chat", "img", "own")
	for id, want := range map[string]string{"chat": "", "img": imgPy, "own": ownPy} {
		if got := h.fake.Last(id).Spec.Python; got != want {
			t.Errorf("%s: interpreter %q, want %q", id, got, want)
		}
	}
}

func TestMissingInterpreterMakesOnlyThatKindUnavailable(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "nope")
	notExec := filepath.Join(t.TempDir(), "python")
	if err := os.WriteFile(notExec, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	o := options{ids: []string{"chat", "img", "img2"}, limit: 8 * footprint, specs: func(s *models.Spec) {
		switch s.ID {
		case "img":
			s.Kind = "image"
		case "img2":
			s.Kind, s.Python = "image", notExec
		}
	}, cfg: func(c *models.Config) { c.PythonByKind = map[string]string{"image": missing} }}
	h := newHarness(t, o)
	for _, id := range []string{"img", "img2"} {
		info, err := h.m.Get(id)
		if err != nil || info.State != models.StateUnavailable || info.Error == "" {
			t.Fatalf("%s: %+v %v", id, info, err)
		}
		if strings.Contains(info.Error, filepath.Dir(missing)) {
			t.Fatalf("the reason leaks a path: %s", info.Error)
		}
	}
	h.loadIdle("chat")
}

// pyProber answers by interpreter: the default one cannot run the image stack, the other one can.
type pyProber struct {
	mu    sync.Mutex
	calls []string
}

func (p *pyProber) Probe(ctx context.Context, path, _ string) (wire.ProbeResult, error) {
	py := engine.PythonFrom(ctx)
	p.mu.Lock()
	p.calls = append(p.calls, filepath.Base(path)+"@"+map[bool]string{true: "other", false: "default"}[py != ""])
	p.mu.Unlock()
	if py == "" {
		return wire.ProbeResult{Kind: "image", Supported: false, Reason: "the torch package is missing"}, nil
	}
	return wire.ProbeResult{Kind: "image", Supported: true, WeightsBytes: 1 << 20, ScratchBytes: 1 << 26,
		Capabilities: &wire.Capabilities{Image: &wire.ImageCaps{MaxImages: 1}}}, nil
}

func TestTwoStepProbeUsesTheKindInterpreterVerdict(t *testing.T) {
	py := fakeInterpreter(t)
	run := func(t *testing.T, byKind map[string]string, specPy string) (*harness, *pyProber) {
		pr := &pyProber{}
		o := options{ids: []string{"flux"}, limit: 8 * footprint, prober: pr,
			specs: func(s *models.Spec) { s.Python = specPy },
			cfg:   func(c *models.Config) { c.PythonByKind = byKind }}
		return newHarness(t, o), pr
	}
	t.Run("a configured interpreter for the kind rescues the model", func(t *testing.T) {
		h, pr := run(t, map[string]string{"image": py}, "")
		info, _ := h.m.Get("flux")
		if info.State == models.StateUnavailable || info.Kind != "image" || info.InterpreterSetting != "engine.python_by_kind.image" {
			t.Fatalf("%+v", info)
		}
		if info.Modal == nil || info.Modal.Image == nil {
			t.Fatal("the capabilities come from the second probe")
		}
		if got := strings.Join(pr.calls, ","); got != "flux@default,flux@other" {
			t.Fatalf("calls %s", got)
		}
	})
	t.Run("without one, the first verdict stands", func(t *testing.T) {
		h, pr := run(t, nil, "")
		info, _ := h.m.Get("flux")
		if info.State != models.StateUnavailable || !strings.Contains(info.Error, "torch") || info.InterpreterSetting != "engine.python" {
			t.Fatalf("%+v", info)
		}
		if len(pr.calls) != 1 {
			t.Fatalf("calls %v", pr.calls)
		}
	})
	t.Run("a per-model interpreter wins over the kind's", func(t *testing.T) {
		h, _ := run(t, map[string]string{"image": filepath.Join(t.TempDir(), "gone")}, py)
		info, _ := h.m.Get("flux")
		if info.State == models.StateUnavailable || info.InterpreterSetting != "models[].python" {
			t.Fatalf("%+v", info)
		}
	})
	t.Run("a missing interpreter is named and the second probe is skipped", func(t *testing.T) {
		h, pr := run(t, map[string]string{"image": filepath.Join(t.TempDir(), "gone")}, "")
		info, _ := h.m.Get("flux")
		if info.State != models.StateUnavailable || !strings.Contains(info.Error, "missing or not executable") {
			t.Fatalf("%+v", info)
		}
		if len(pr.calls) != 1 {
			t.Fatalf("calls %v", pr.calls)
		}
	})
}
