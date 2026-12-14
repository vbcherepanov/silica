package server_test

import (
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
)

func TestScopesApplyToEveryModalityRoute(t *testing.T) {
	e := newModalEnv(t, nil, func(c *config.Config) {
		for i := range c.Models {
			if c.Models[i].ID == "emb" {
				c.Models[i].Aliases = []string{"embedder"}
			}
		}
	}, 0)
	onlyEmb := e.mkToken(`{"label":"only-emb","models":["embedder"]}`)
	img := dataURL("image/png", pngBytes(t, 8, 8))
	audio, actype := multipartBody(t, "a.wav", wavBytes(10), formField{"model", "asr"})
	inField, inctype := multipartBody(t, "a.wav", wavBytes(10), formField{"model", "emb"}, formField{"model", "asr"})

	t.Run("allowed by alias and by id", func(t *testing.T) {
		for _, m := range []string{"embedder", "emb"} {
			if resp, body := e.embed(m, `"input":"x"`, bearer(onlyEmb.secret)); resp.StatusCode != 200 {
				t.Fatalf("%s: %d %s", m, resp.StatusCode, body)
			}
		}
	})
	t.Run("everything else is 403 and nothing is loaded", func(t *testing.T) {
		for name, c := range map[string]struct{ path, body, ctype string }{
			"embeddings emb2":   {"/v1/embeddings", `{"model":"emb2","input":"x"}`, ""},
			"rerank":            {"/v1/rerank", `{"model":"rr","query":"q","documents":["a"]}`, ""},
			"speech":            {"/v1/audio/speech", `{"model":"tts","input":"x"}`, ""},
			"transcription":     {"/v1/audio/transcriptions", audio, actype},
			"vision chat":       {"/v1/chat/completions", visionBody("vis", img), ""},
			"embeddings auto":   {"/v1/embeddings", `{"model":"auto","input":"x"}`, ""},
			"embeddings no id":  {"/v1/embeddings", `{"input":"x"}`, ""},
			"auto with images":  {"/v1/chat/completions", visionBody("auto", img), ""},
			"model case":        {"/v1/embeddings", `{"model":"EMB2","input":"x"}`, ""},
			"model with spaces": {"/v1/embeddings", `{"model":" emb2 ","input":"x"}`, ""},
		} {
			opts := []reqOpt{bearer(onlyEmb.secret)}
			if c.ctype != "" {
				opts = append(opts, header("Content-Type", c.ctype))
			}
			resp, out := e.post(c.path, c.body, opts...)
			switch name {
			case "embeddings auto", "embeddings no id":
				if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "emb" {
					t.Errorf("%s must only choose among the allowed models: %d %s", name, resp.StatusCode, out)
				}
			case "auto with images":
				if resp.StatusCode != 403 {
					t.Errorf("%s: %d %s", name, resp.StatusCode, out)
				}
			case "model case", "model with spaces":
				if resp.StatusCode != 404 && resp.StatusCode != 403 {
					t.Errorf("%s: %d %s", name, resp.StatusCode, out)
				}
			default:
				if resp.StatusCode != 403 || errCode(t, out) != "model_not_allowed" {
					t.Errorf("%s: %d %s", name, resp.StatusCode, out)
				}
			}
		}
		for _, id := range []string{"emb2", "rr", "tts", "asr", "vis", "m"} {
			if e.started(id) != 0 {
				t.Errorf("%s was loaded for a token that may not use it", id)
			}
		}
	})
	t.Run("a model field smuggled into the multipart body does not widen the scope", func(t *testing.T) {
		resp, out := e.transcribe(inField, inctype, bearer(onlyEmb.secret))
		if resp.StatusCode == 200 || e.started("asr") != 0 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
	})
	t.Run("no token, wrong token", func(t *testing.T) {
		for _, path := range []string{"/v1/embeddings", "/v1/rerank", "/v1/audio/speech", "/v1/audio/transcriptions"} {
			if resp, out := e.post(path, `{}`); resp.StatusCode != 401 || errCode(t, out) != "missing_api_key" && errCode(t, out) != "invalid_api_key" {
				t.Errorf("%s without a token: %d %s", path, resp.StatusCode, out)
			}
			if resp, _ := e.post(path, `{}`, bearer("sk-silica-nope")); resp.StatusCode != 401 {
				t.Errorf("%s with a bad token: %d", path, resp.StatusCode)
			}
		}
	})
	t.Run("listing shows allowed models only", func(t *testing.T) {
		_, models := e.get("/v1/models", bearer(onlyEmb.secret))
		if !strings.Contains(string(models), `"id":"emb"`) || strings.Contains(string(models), `"id":"asr"`) || strings.Contains(string(models), `"id":"tts"`) {
			t.Fatalf("%s", models)
		}
	})
}

func TestAutoWithAScopedTokenChoosesAmongAllowedModelsAnd403WhenNoneCanServe(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	onlyASR := e.mkToken(`{"label":"asr-only","models":["asr"]}`)
	for name, c := range map[string]struct{ path, body string }{
		"embeddings auto":  {"/v1/embeddings", `{"model":"auto","input":"x"}`},
		"embeddings empty": {"/v1/embeddings", `{"input":"x"}`},
		"rerank auto":      {"/v1/rerank", `{"model":"auto","query":"q","documents":["a"]}`},
		"images auto":      {"/v1/chat/completions", visionBody("auto", dataURL("image/png", pngBytes(t, 8, 8)))},
	} {
		resp, out := e.post(c.path, c.body, bearer(onlyASR.secret))
		if resp.StatusCode != 403 || errCode(t, out) != "model_not_allowed" {
			t.Errorf("%s: %d %s", name, resp.StatusCode, out)
		}
	}
	for _, id := range []string{"emb", "emb2", "rr", "vis"} {
		if e.started(id) != 0 {
			t.Errorf("%s was loaded", id)
		}
	}
	two := e.mkToken(`{"label":"emb2-only","models":["emb2"]}`)
	resp, out := e.embed("auto", `"input":"x"`, bearer(two.secret))
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "emb2" || e.started("emb") != 0 {
		t.Fatalf("the allowed embedding model is chosen over the first one: %d %s %v", resp.StatusCode, out, resp.Header)
	}
}

func TestLimitsApplyToModalityRoutes(t *testing.T) {
	t.Run("rate per minute", func(t *testing.T) {
		e := newModalEnv(t, nil, nil, 0)
		tok := e.mkToken(`{"label":"slow","rate_per_min":2}`)
		for range 2 {
			if resp, _ := e.embed("emb", `"input":"x"`, bearer(tok.secret)); resp.StatusCode != 200 {
				t.Fatalf("%d", resp.StatusCode)
			}
		}
		resp, body := e.post("/v1/rerank", `{"model":"rr","query":"q","documents":["a"]}`, bearer(tok.secret))
		if resp.StatusCode != 429 || errCode(t, body) != "rate_limit_exceeded" || resp.Header.Get("Retry-After") == "" {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
	})
	t.Run("parallel requests are counted across routes and held until the op ends", func(t *testing.T) {
		e := newModalEnv(t, map[string]enginetest.ModalScript{"emb": {Hang: func(string) bool { return true }}}, nil, 0)
		tok := e.mkToken(`{"label":"par","max_parallel":1}`)
		e.fire("/v1/embeddings", `{"model":"emb","input":"x"}`, bearer(tok.secret))
		waitFor(t, "the embedding to be in flight", func() bool { return e.srv.Journal.Active() == 1 })
		resp, body := e.speak("tts", `"input":"x"`, bearer(tok.secret))
		if resp.StatusCode != 429 || errCode(t, body) != "too_many_parallel_requests" {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
	})
	t.Run("lockout covers the new routes", func(t *testing.T) {
		e := newModalEnv(t, nil, func(c *config.Config) { c.Server.Auth.MaxFailures = 2 }, 0)
		e.mkToken(`{"label":"x"}`)
		for range 2 {
			e.embed("emb", `"input":"x"`, bearer("sk-silica-wrong"))
		}
		if resp, _ := e.speak("tts", `"input":"x"`, bearer("sk-silica-wrong")); resp.StatusCode != 429 {
			t.Fatalf("%d", resp.StatusCode)
		}
	})
	t.Run("body limits are per route", func(t *testing.T) {
		e := newModalEnv(t, nil, func(c *config.Config) {
			c.Server.BodyLimits.Embeddings = 200
			c.Server.BodyLimits.Rerank = 200
			c.Server.BodyLimits.Speech = 100
		}, 0)
		big := strings.Repeat("x", 300)
		for path, body := range map[string]string{
			"/v1/embeddings":   `{"model":"emb","input":"` + big + `"}`,
			"/v1/rerank":       `{"model":"rr","query":"q","documents":["` + big + `"]}`,
			"/v1/audio/speech": `{"model":"tts","input":"` + big + `"}`,
		} {
			resp, out := e.post(path, body)
			if resp.StatusCode != 413 || errCode(t, out) != "payload_too_large" {
				t.Errorf("%s: %d %s", path, resp.StatusCode, out)
			}
		}
		if e.started("emb")+e.started("rr")+e.started("tts") != 0 {
			t.Error("a model was loaded for an oversized body")
		}
		if resp, _ := chatToModel(e, "m"); resp.StatusCode != 200 {
			t.Errorf("chat has its own limit: %d", resp.StatusCode)
		}
	})
}

func TestMediaDirectoryLifecycleAndCap(t *testing.T) {
	t.Run("private while running and gone after the engine stops", func(t *testing.T) {
		e := newModalEnv(t, nil, nil, 0)
		body, ctype := multipartBody(t, "a.wav", wavBytes(10), formField{"model", "asr"})
		if resp, out := e.transcribe(body, ctype); resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		dir := e.engine("asr").Spec.MediaDir
		if resp, _ := e.post("/admin/api/models/asr/unload", ""); resp.StatusCode != 200 && resp.StatusCode != 202 && resp.StatusCode != 204 {
			t.Fatalf("unload: %d", resp.StatusCode)
		}
		waitFor(t, "the media directory to be removed", func() bool { _, err := statDir(dir); return err != nil })
	})
	t.Run("a full media directory is a retryable 503 and leaves nothing", func(t *testing.T) {
		// One image fits and two do not, whatever size this Go version's PNG encoder produces.
		picture := pngBytes(t, 10, 10)
		limit := len(picture) * 3 / 2
		e := newModalEnv(t, nil, nil, int64(limit))
		body, ctype := multipartBody(t, "a.wav", wavBytes(limit+30), formField{"model", "asr"})
		resp, out := e.transcribe(body, ctype)
		if resp.StatusCode != 413 && resp.StatusCode != 503 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		img := dataURL("image/png", picture)
		resp, out = e.post("/v1/chat/completions", visionBody("vis", img, img))
		if resp.StatusCode != 503 || errCode(t, out) != "media_storage_full" || resp.Header.Get("Retry-After") == "" {
			t.Fatalf("%d %s %v", resp.StatusCode, out, resp.Header)
		}
		e.waitMediaEmpty("vis")
	})
}
