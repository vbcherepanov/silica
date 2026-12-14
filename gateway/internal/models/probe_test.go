package models_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

type fakeProber struct {
	byName map[string]wire.ProbeResult
	errs   map[string]error
	calls  atomic.Int32
	mu     sync.Mutex
	kinds  map[string]string
}

func (f *fakeProber) Probe(_ context.Context, path, kind string) (wire.ProbeResult, error) {
	f.calls.Add(1)
	name := filepath.Base(path)
	f.mu.Lock()
	if f.kinds != nil {
		f.kinds[name] = kind
	}
	f.mu.Unlock()
	if err := f.errs[name]; err != nil {
		return wire.ProbeResult{}, err
	}
	return f.byName[name], nil
}

func emptyDir(t *testing.T, root, name string, files ...string) string {
	t.Helper()
	dir := filepath.Join(root, name)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, f := range files {
		if err := os.WriteFile(filepath.Join(dir, f), []byte("{}"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func TestModelWithoutKnownWeightsIsListedAsUnavailableNotRefused(t *testing.T) {
	root := t.TempDir()
	dir := emptyDir(t, root, "odd", "config.json", "model.bin")
	m, err := models.NewManager(models.Config{MemoryLimit: 1 << 40}, []models.Spec{{ID: "odd", Path: dir}}, models.Deps{})
	if err != nil {
		t.Fatalf("one unusable folder must not stop the gateway: %v", err)
	}
	t.Cleanup(func() { _ = m.Shutdown(context.Background()) })
	info, _ := m.Get("odd")
	if info.State != models.StateUnavailable || info.Error == "" {
		t.Fatalf("%+v", info)
	}
	if _, err := m.Acquire(context.Background(), "odd"); !errors.Is(err, models.ErrUnavailable) {
		t.Fatalf("a model without weights must not be loaded: %v", err)
	}
}

func TestDiscoveryKeepsFoldersWithOtherWeightFormats(t *testing.T) {
	root := t.TempDir()
	emptyDir(t, root, "ct2", "config.json", "model.bin")
	emptyDir(t, root, "bare", "tokenizer.json")
	found, err := models.Discover([]string{root}, false)
	if err != nil || len(found) != 1 || found[0].ID != "ct2" {
		t.Fatalf("%v %v", found, err)
	}
}

func TestProbeDecidesKindWeightsScratchAndAvailability(t *testing.T) {
	root := t.TempDir()
	var specs []models.Spec
	for _, n := range []string{"emb", "kokoro", "nope", "broken", "chat"} {
		specs = append(specs, models.Spec{ID: n, Path: emptyDir(t, root, n, "config.json")})
	}
	pr := &fakeProber{
		kinds: map[string]string{},
		byName: map[string]wire.ProbeResult{
			"emb":    {Kind: "embedding", KindSource: "detected", WeightsBytes: 300 << 20, ScratchBytes: 256 << 20, Supported: true, Capabilities: &wire.Capabilities{Operations: []string{"embed"}}},
			"kokoro": {Kind: "tts", KindSource: "detected", WeightsBytes: 200 << 20, Supported: true},
			"nope":   {Kind: "asr", Supported: false, Reason: "CTranslate2 weights are not supported"},
			"chat":   {Kind: "chat", KindSource: "detected", WeightsBytes: 1 << 30, Supported: true},
		},
		errs: map[string]error{"broken": errors.New("probe exploded")},
	}
	specs[1].Kind = "tts"
	m, err := models.NewManager(models.Config{MemoryLimit: 1 << 40}, specs, models.Deps{Prober: pr})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Shutdown(context.Background()) })
	if pr.kinds["kokoro"] != "tts" || pr.kinds["emb"] != "" {
		t.Fatalf("the configured kind is the override passed to the probe: %v", pr.kinds)
	}
	emb, _ := m.Get("emb")
	if emb.Kind != "embedding" || emb.WeightsBytes != 300<<20 || emb.KVBudgetBytes != 256<<20 || emb.Modal == nil {
		t.Fatalf("%+v", emb)
	}
	if emb.FootprintBytes != models.Footprint(300<<20, 256<<20) {
		t.Fatalf("footprint %d", emb.FootprintBytes)
	}
	if k, _ := m.Get("kokoro"); k.KVBudgetBytes != models.NonChatScratchBytes {
		t.Fatalf("the default scratch is the fallback: %d", k.KVBudgetBytes)
	}
	for _, id := range []string{"nope", "broken"} {
		i, _ := m.Get(id)
		if i.State != models.StateUnavailable || i.Error == "" {
			t.Fatalf("%s: %+v", id, i)
		}
	}
	if i, _ := m.Get("nope"); i.Error != "CTranslate2 weights are not supported" {
		t.Fatalf("the engine's reason is shown verbatim: %q", i.Error)
	}
	if name, err := m.Select("auto", models.NeedEmbedding, nil); err != nil {
		t.Fatal(err)
	} else if id, _, _ := m.Resolve(name); id != "emb" {
		t.Fatalf("%q", id)
	}
	if _, err := m.Select("auto", models.NeedASR, nil); !errors.Is(err, models.ErrUnknownModel) {
		t.Fatalf("an unavailable model is never chosen: %v", err)
	}
	if id, _, _ := m.Resolve("auto"); id != "chat" {
		t.Fatalf("the chat default is the first usable chat or vision model: %q", id)
	}
}

func TestEngineKindMustMatchTheProbe(t *testing.T) {
	pr := &fakeProber{byName: map[string]wire.ProbeResult{"m": {Kind: "embedding", Supported: true, WeightsBytes: 1 << 20}}}
	h := newHarness(t, options{ids: []string{"m"}, limit: 64 << 30, prober: pr, behavior: func(engine.Spec) enginetest.Behavior {
		b := enginetest.Behavior{}
		b.ModelInfo.Kind = "tts"
		return b
	}})
	ctx, cancel := context.WithTimeout(context.Background(), waitTimeout)
	defer cancel()
	if _, err := h.m.Acquire(ctx, "m"); !errors.Is(err, models.ErrLoadFailed) || !errors.Is(err, models.ErrKindMismatch) {
		t.Fatalf("a mismatch is an engine failure: %v", err)
	}
	h.waitState("m", models.StateFailed)
}

func TestRescanProbesNewFoldersAndRetriesUnavailableOnes(t *testing.T) {
	root := t.TempDir()
	emptyDir(t, root, "later", "config.json")
	pr := &fakeProber{byName: map[string]wire.ProbeResult{"later": {Supported: false, Kind: "tts", Reason: "not yet"}}}
	m, err := models.NewManager(models.Config{MemoryLimit: 1 << 40, ModelsDirs: []string{root}}, nil, models.Deps{Prober: pr})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Shutdown(context.Background()) })
	if added, _, err := m.Rescan(); err != nil || len(added) != 1 {
		t.Fatalf("%v %v", added, err)
	}
	if i, _ := m.Get("later"); i.State != models.StateUnavailable {
		t.Fatalf("%+v", i)
	}
	pr.byName["later"] = wire.ProbeResult{Supported: true, Kind: "tts", WeightsBytes: 10 << 20}
	if _, _, err := m.Rescan(); err != nil {
		t.Fatal(err)
	}
	if i, _ := m.Get("later"); i.State != models.StateUnloaded || i.Kind != "tts" || i.WeightsBytes != 10<<20 {
		t.Fatalf("%+v", i)
	}
}

func TestProbingListsEveryVisibleFolderAndRedactsPathsInReasons(t *testing.T) {
	root := t.TempDir()
	emptyDir(t, root, "ggml-only", "ggml-model.bin")
	emptyDir(t, root, ".hidden", "config.json")
	if found, _ := models.Discover([]string{root}, true); len(found) != 1 || found[0].ID != "ggml-only" {
		t.Fatalf("%v", found)
	}
	path := filepath.Join(root, "ggml-only")
	pr := &fakeProber{byName: map[string]wire.ProbeResult{"ggml-only": {Kind: "asr", Supported: false, Reason: "cannot read " + path + "/ggml-model.bin"}}}
	m, err := models.NewManager(models.Config{MemoryLimit: 1 << 40}, []models.Spec{{ID: "ggml-only", Path: path}}, models.Deps{Prober: pr})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Shutdown(context.Background()) })
	i, _ := m.Get("ggml-only")
	if i.State != models.StateUnavailable || strings.Contains(i.Error, root) || !strings.Contains(i.Error, "cannot read") {
		t.Fatalf("%+v", i)
	}
}
