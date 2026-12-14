package server_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

type mapProber map[string]wire.ProbeResult

func (p mapProber) Probe(_ context.Context, path, _ string) (wire.ProbeResult, error) {
	res, ok := p[filepath.Base(path)]
	if !ok {
		return wire.ProbeResult{}, errors.New("probe timed out")
	}
	return res, nil
}

var _ models.Prober = mapProber{}

func TestProbedKindsAreKnownBeforeLoadAndUnusableFoldersAreListedNotFatal(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"m", "emb", "ct2", "hung"}, limit: modalLimit, prober: mapProber{
		"m":   {Kind: "chat", Supported: true, WeightsBytes: 1 << 30},
		"emb": {Kind: "embedding", Supported: true, WeightsBytes: 1 << 29, ScratchBytes: 1 << 28, Capabilities: &wire.Capabilities{Operations: []string{"embed"}, Embedding: &wire.EmbeddingCaps{Dimensions: 8}}},
		"ct2": {Kind: "asr", Supported: false, Reason: "CTranslate2 weights are not supported"},
	}})
	_, body := e.get("/v1/models")
	want(t, body, "data.0.id", "emb")
	want(t, body, "data.0.silica.kind", "embedding")
	want(t, body, "data.0.silica.capabilities.embedding.dimensions", 8)
	if strings.Contains(string(body), "ct2") || strings.Contains(string(body), "hung") {
		t.Fatalf("unusable models are not listed publicly: %s", body)
	}
	_, admin := e.get("/admin/api/models")
	want(t, admin, "models.2.error", "CTranslate2 weights are not supported")
	if got, _ := jget(t, admin, "models.3.error").(string); !strings.Contains(got, "probe timed out") {
		t.Fatalf("a failed probe is reported, not guessed around: %v", got)
	}
	resp, out := chatTo(e, "emb")
	if resp.StatusCode != 400 || errCode(t, out) != "unsupported_modality" || e.fake.Starts("emb") != 0 {
		t.Fatalf("the probed kind refuses a chat request before any load: %d %s", resp.StatusCode, out)
	}
	resp, out = chatTo(e, "ct2")
	if resp.StatusCode != 400 || errCode(t, out) != "model_unavailable" || !strings.Contains(string(out), "CTranslate2") {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	_, limits := e.get("/admin/api/limits")
	want(t, limits, "models.1.kv_budget_is_scratch", true)
	want(t, limits, "models.1.kv_budget_bytes", 1<<28)
	want(t, limits, "models.0.kv_budget_is_scratch", false)
	want(t, limits, "global.swap_enforcing", false)
	want(t, limits, "global.swap_limit_note", "the swap limit applies only while requests are running; it does not trigger when idle")
	want(t, limits, "models.0.kv_budget_basis", "")
}

func TestNoFilesystemPathIsPublicAndEveryProbedFolderIsListedForAdmins(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"m", "ggml"}, limit: modalLimit, prober: mapProber{
		"m":    {Kind: "chat", Supported: true, WeightsBytes: 1 << 30},
		"ggml": {Kind: "asr", Supported: false, Reason: "ggml weights in the folder are not supported"},
	}})
	_, body := e.get("/v1/models")
	if strings.Contains(string(body), os.TempDir()) || strings.Contains(string(body), `"/`) {
		t.Fatalf("a path leaked: %s", body)
	}
	want(t, body, "data.0.root", "m")
	if strings.Contains(string(body), "ggml") {
		t.Fatalf("public listing shows an unusable model: %s", body)
	}
	_, admin := e.get("/admin/api/models")
	want(t, admin, "models.1.id", "ggml")
	want(t, admin, "models.1.state", "unavailable")
	want(t, admin, "models.1.error", "ggml weights in the folder are not supported")
	want(t, admin, "models.1.unavailable_reason", "ggml weights in the folder are not supported")
	want(t, admin, "models.1.kind", "asr")
	if jget(t, admin, "models.0.unavailable_reason") != nil {
		t.Fatal("a usable model has an unavailable_reason")
	}
	if jget(t, admin, "models.0.path") == "" {
		t.Fatal("the admin view keeps the path")
	}
	resp, out := chatTo(e, "ggml")
	if resp.StatusCode != 400 || strings.Contains(string(out), "/Volumes") || strings.Contains(string(out), "/var/") {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
}

func TestDefaultsArePerKindAndNeverUnavailable(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"asr", "bad", "emb", "m", "tts", "tts2"}, limit: modalLimit, prober: mapProber{
		"asr":  {Kind: "asr", Supported: true, WeightsBytes: 1 << 29},
		"bad":  {Kind: "chat", Supported: false, Reason: "not supported"},
		"emb":  {Kind: "embedding", Supported: true, WeightsBytes: 1 << 29},
		"m":    {Kind: "chat", Supported: true, WeightsBytes: 1 << 29},
		"tts":  {Kind: "tts", Supported: true, WeightsBytes: 1 << 29},
		"tts2": {Kind: "tts", Supported: true, WeightsBytes: 1 << 29},
	}})
	_, admin := e.get("/admin/api/models")
	for id, kinds := range map[string]string{"asr": `["asr"]`, "bad": `[]`, "emb": `["embedding"]`, "m": `["chat"]`, "tts": `["tts"]`, "tts2": `[]`} {
		for i, m := range jget(t, admin, "models").([]any) {
			if m.(map[string]any)["id"] != id {
				continue
			}
			got, _ := json.Marshal(m.(map[string]any)["default_for"])
			if string(got) != kinds {
				t.Errorf("%s (%d): default_for %s, want %s", id, i, got, kinds)
			}
			wantDefault := kinds != `[]`
			if m.(map[string]any)["is_default"] != wantDefault {
				t.Errorf("%s: is_default %v", id, m.(map[string]any)["is_default"])
			}
		}
	}
	if got := e.srv.Manager.DefaultID(); got != "m" {
		t.Fatalf("the chat default is %q", got)
	}
	resp, out := e.post("/v1/chat/completions", `{"messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "m" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, out)
	}
	if got, err := e.srv.Manager.Select("", models.NeedEmbedding, nil); err != nil || got != "emb" {
		t.Fatalf("an embeddings request without a model: %q %v", got, err)
	}
	for need, want := range map[string]string{"asr": "asr", "tts": "tts"} {
		n := map[string]models.Need{"asr": models.NeedASR, "tts": models.NeedTTS}[need]
		got, err := e.srv.Manager.Select("", n, nil)
		if err != nil {
			t.Fatal(err)
		}
		if id, _, _ := e.srv.Manager.Resolve(got); id != want {
			t.Fatalf("%s route without a model picks %q, want %q", need, id, want)
		}
	}
	if resp, _ := e.do(http.MethodPost, "/admin/api/models/tts2/default", ""); resp.StatusCode != 200 {
		t.Fatalf("set default: %d", resp.StatusCode)
	}
	_, admin = e.get("/admin/api/models")
	for _, m := range jget(t, admin, "models").([]any) {
		mm := m.(map[string]any)
		if mm["id"] == "tts2" && len(mm["default_for"].([]any)) != 1 || mm["id"] == "tts" && len(mm["default_for"].([]any)) != 0 {
			t.Fatalf("an explicit default replaces the automatic one: %v", mm)
		}
	}
	if got := e.srv.Manager.DefaultID(); got != "m" {
		t.Fatalf("a tts default must not move the chat default: %q", got)
	}
}

func TestResponsesNameTheRealModelWhenTheRequestNamedNone(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"m"}})
	msg := `"messages":[{"role":"user","content":"hi"}]`
	check := func(name string, resp *http.Response, body []byte) {
		t.Helper()
		if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "m" {
			t.Fatalf("%s: %d %v %s", name, resp.StatusCode, resp.Header, body)
		}
	}
	resp, out := e.post("/v1/chat/completions", `{`+msg+`}`)
	check("chat", resp, out)
	want(t, out, "model", "m")
	resp, out = e.post("/v1/chat/completions", `{`+msg+`,"stream":true}`)
	check("chat stream", resp, out)
	if strings.Contains(string(out), `"model":""`) || !strings.Contains(string(out), `"model":"m"`) {
		t.Fatalf("stream chunks: %s", out)
	}
	resp, out = e.post("/v1/completions", `{"prompt":"hi"}`)
	check("completions", resp, out)
	want(t, out, "model", "m")
	_, reqs := e.get("/admin/api/requests")
	if strings.Contains(string(reqs), `"model":""`) {
		t.Fatalf("the journal has an empty model: %s", reqs)
	}
	want(t, reqs, "requests.0.model", "m")
}

func TestCapabilityChecksComeBeforeMemoryAdmission(t *testing.T) {
	sys := enginetest.NewSystem(0)
	sys.SetAvailable(1 << 20)
	img := &wire.Capabilities{Operations: []string{"generate_image"}, Image: &wire.ImageCaps{MaxImages: 2, MinSide: 16, MaxSide: 64, SideMultiple: 8, MaxPixels: 2048, DefaultWidth: 32, DefaultHeight: 32, Formats: []string{"png"}}}
	e := newEnv(t, envOptions{ids: []string{"flux"}, limit: modalLimit, sys: sys,
		cfg:    func(c *config.Config) { c.Memory.RequireAvailable = true },
		prober: mapProber{"flux": {Kind: "image", Supported: true, WeightsBytes: 1 << 30, Capabilities: img}}})
	for name, body := range map[string]string{
		"size":    `{"prompt":"x","size":"4096x4096"}`,
		"n":       `{"prompt":"x","n":3}`,
		"neg":     `{"prompt":"x","negative_prompt":"y"}`,
		"unknown": `{"prompt":"x","size":"20x16"}`,
	} {
		resp, out := e.post("/v1/images/generations", body)
		if resp.StatusCode != 400 {
			t.Errorf("%s: %d %s", name, resp.StatusCode, out)
		}
	}
	if e.fake.Starts("flux") != 0 {
		t.Fatal("a refused request loaded the model")
	}
	resp, out := e.post("/v1/images/generations", `{"prompt":"x","size":"32x32"}`)
	if resp.StatusCode != 503 || errCode(t, out) != "insufficient_memory" {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	msg, _ := jget(t, out, "error.message").(string)
	if strings.Contains(msg, "pinned") || !strings.Contains(msg, "GiB") || !strings.Contains(msg, "other applications") || strings.Contains(msg, " bytes") {
		t.Fatalf("the message must name the real cause in GiB: %s", msg)
	}
	want(t, out, "error.details.cause", "other_applications")
}
