package engine_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
)

// probeScript writes an executable that logs its arguments and runs body.
func probeScript(t *testing.T, body string) (string, string) {
	t.Helper()
	dir := t.TempDir()
	log := filepath.Join(dir, "calls.log")
	script := filepath.Join(dir, "python")
	src := "#!/bin/sh\necho \"$@\" >> " + log + "\n" + body + "\n"
	if err := os.WriteFile(script, []byte(src), 0o700); err != nil {
		t.Fatal(err)
	}
	return script, log
}

func probeModelDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte("{}"), 0o600); err != nil {
		t.Fatal(err)
	}
	return dir
}

func probeCalls(t *testing.T, log string) []string {
	t.Helper()
	data, err := os.ReadFile(log)
	if err != nil {
		return nil
	}
	return strings.Split(strings.TrimSpace(string(data)), "\n")
}

const goodProbe = `echo '{"kind":"embedding","kind_source":"detected","capabilities":{"operations":["embed"]},"weights_bytes":1000,"scratch_bytes":50,"supported":true}'`

func TestProberRunsTheProbeAndCachesByFolder(t *testing.T) {
	python, log := probeScript(t, goodProbe)
	p := engine.NewProber(python, 5*time.Second, 2, nil)
	dir := probeModelDir(t)
	res, err := p.Probe(context.Background(), dir, "")
	if err != nil || res.Kind != "embedding" || res.WeightsBytes != 1000 || res.ScratchBytes != 50 || !res.Supported {
		t.Fatalf("%+v %v", res, err)
	}
	if got := probeCalls(t, log); len(got) != 1 || got[0] != "-m silica_engine --probe "+dir {
		t.Fatalf("%q", got)
	}
	if _, err := p.Probe(context.Background(), dir, ""); err != nil || len(probeCalls(t, log)) != 1 {
		t.Fatalf("the second probe of an unchanged folder must be cached: %v %v", err, probeCalls(t, log))
	}
	if _, err := p.Probe(context.Background(), dir, "tts"); err != nil {
		t.Fatal(err)
	}
	if got := probeCalls(t, log); len(got) != 2 || !strings.HasSuffix(got[1], "--kind tts") {
		t.Fatalf("an override is a different question: %q", got)
	}
	later := time.Now().Add(time.Hour)
	if err := os.Chtimes(filepath.Join(dir, "config.json"), later, later); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Probe(context.Background(), dir, ""); err != nil || len(probeCalls(t, log)) != 3 {
		t.Fatalf("a changed folder is probed again: %v %v", err, probeCalls(t, log))
	}
}

func TestProberFailuresAreErrorsNotGuesses(t *testing.T) {
	dir := probeModelDir(t)
	for name, c := range map[string]struct{ body, want string }{
		"exit status": {"echo 'no such folder' >&2; exit 3", "no such folder"},
		"not json":    {"echo hello", "malformed probe output"},
		"no kind":     {`echo '{"supported":true}'`, "no kind"},
		"bad kind":    {`echo '{"kind":"banana","supported":true}'`, "unknown kind"},
		"empty":       {"true", "malformed probe output"},
	} {
		python, _ := probeScript(t, c.body)
		_, err := engine.NewProber(python, 5*time.Second, 1, nil).Probe(context.Background(), dir, "")
		if !errors.Is(err, engine.ErrProbeFailed) || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", name, err)
		}
	}
	python, _ := probeScript(t, "sleep 5")
	started := time.Now()
	_, err := engine.NewProber(python, 200*time.Millisecond, 1, nil).Probe(context.Background(), dir, "")
	if !errors.Is(err, engine.ErrProbeFailed) || !strings.Contains(err.Error(), "timed out") || time.Since(started) > 3*time.Second {
		t.Fatalf("%v after %v", err, time.Since(started))
	}
	if _, err := engine.NewProber("", time.Second, 1, nil).Probe(context.Background(), dir, ""); !errors.Is(err, engine.ErrProbeFailed) {
		t.Fatalf("no interpreter: %v", err)
	}
	if _, err := engine.NewProber("/bin/true", time.Second, 1, nil).Probe(context.Background(), filepath.Join(dir, "missing"), ""); !errors.Is(err, engine.ErrProbeFailed) {
		t.Fatalf("missing folder: %v", err)
	}
}

func TestProberUnsupportedFolderIsAnAnswerNotAnError(t *testing.T) {
	python, _ := probeScript(t, `echo '{"kind":"asr","kind_source":"detected","weights_bytes":0,"scratch_bytes":0,"supported":false,"reason":"CTranslate2 weights"}'`)
	res, err := engine.NewProber(python, 5*time.Second, 1, nil).Probe(context.Background(), probeModelDir(t), "")
	if err != nil || res.Supported || res.Reason != "CTranslate2 weights" {
		t.Fatalf("%+v %v", res, err)
	}
}

func TestProberUsesTheInterpreterOfTheContext(t *testing.T) {
	def, defLog := probeScript(t, goodProbe)
	other, otherLog := probeScript(t, goodProbe)
	p := engine.NewProber(def, 5*time.Second, 1, nil)
	dir := probeModelDir(t)
	if _, err := p.Probe(engine.WithPython(context.Background(), other), dir, ""); err != nil {
		t.Fatal(err)
	}
	if len(probeCalls(t, otherLog)) != 1 || len(probeCalls(t, defLog)) != 0 {
		t.Fatalf("other %v default %v", probeCalls(t, otherLog), probeCalls(t, defLog))
	}
	if _, err := p.Probe(context.Background(), dir, ""); err != nil || len(probeCalls(t, defLog)) != 1 {
		t.Fatalf("the cache must not mix interpreters: %v %v", err, probeCalls(t, defLog))
	}
	if _, err := engine.NewProber("", time.Second, 1, nil).Probe(engine.WithPython(context.Background(), other), dir, ""); err != nil {
		t.Fatalf("a context interpreter works without a default one: %v", err)
	}
}

func TestProberEnvAppliesToItsOwnInterpreterOnly(t *testing.T) {
	t.Setenv("PYTHONDONTWRITEBYTECODE", "")
	t.Setenv("PYTHONNOUSERSITE", "")
	envProbe := `echo "$PYTHONDONTWRITEBYTECODE$PYTHONNOUSERSITE" >> ` + "%s" + "\n" + goodProbe
	run := func(withEnv bool, ctxPython string) string {
		dir := t.TempDir()
		seen := filepath.Join(dir, "seen")
		python, _ := probeScript(t, strings.Replace(envProbe, "%s", seen, 1))
		p := engine.NewProber(python, 5*time.Second, 1, nil)
		if withEnv {
			p.Env = []string{"PYTHONDONTWRITEBYTECODE=1", "PYTHONNOUSERSITE=1"}
		}
		ctx := context.Background()
		if ctxPython == "own" {
			own, _ := probeScript(t, strings.Replace(envProbe, "%s", seen, 1))
			ctx = engine.WithPython(ctx, own)
		}
		if _, err := p.Probe(ctx, probeModelDir(t), ""); err != nil {
			t.Fatal(err)
		}
		raw, err := os.ReadFile(seen)
		if err != nil {
			t.Fatal(err)
		}
		return strings.TrimSpace(string(raw))
	}
	if got := run(true, ""); got != "11" {
		t.Fatalf("bundled prober: %q", got)
	}
	if got := run(false, ""); got != "" {
		t.Fatalf("user interpreter: %q", got)
	}
	if got := run(true, "own"); got != "" {
		t.Fatalf("per-model interpreter: %q", got)
	}
}
