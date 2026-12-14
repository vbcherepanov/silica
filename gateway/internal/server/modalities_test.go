package server_test

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"net/http"
	"strconv"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestModelKindsAndCapabilitiesAreShown(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	_, body := e.get("/v1/models")
	cards := map[string]map[string]any{}
	var list struct{ Data []map[string]any }
	if err := json.Unmarshal(body, &list); err != nil {
		t.Fatal(err)
	}
	for _, c := range list.Data {
		cards[c["id"].(string)] = c["silica"].(map[string]any)
	}
	for id, kind := range map[string]string{"emb": "embedding", "vis": "vision", "rr": "rerank", "asr": "asr", "tts": "tts", "m": "unknown", "mystery": "unknown"} {
		if cards[id]["kind"] != kind {
			t.Errorf("%s: kind %v, want %s", id, cards[id]["kind"], kind)
		}
		if cards[id]["capabilities"] != nil {
			t.Errorf("%s: capabilities before the first load: %v", id, cards[id]["capabilities"])
		}
	}
	if resp, _ := e.embed("emb", `"input":"hi"`); resp.StatusCode != 200 {
		t.Fatal(resp.StatusCode)
	}
	_, body = e.get("/v1/models")
	_ = json.Unmarshal(body, &list)
	for _, c := range list.Data {
		if c["id"] != "emb" {
			continue
		}
		caps := c["silica"].(map[string]any)["capabilities"].(map[string]any)
		if caps["embedding"].(map[string]any)["max_batch"].(float64) != 3 || caps["operations"].([]any)[0] != "embed" {
			t.Fatalf("capabilities: %v", caps)
		}
	}
	_, admin := e.get("/admin/api/models")
	for i, id := range zooIDs {
		if got := jget(t, admin, "models."+strconv.Itoa(i)+".id"); got != id {
			t.Fatalf("model order: %v", got)
		}
	}
	want(t, admin, "models.2.kind", "embedding")
	want(t, admin, "models.2.modality.embedding.dimensions", 8)
	want(t, admin, "models.0.kind", "unknown")
	want(t, admin, "models.0.modality", "<nil>")
}

func TestEmbeddings(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	t.Run("float vectors, usage, header and the op sent to the engine", func(t *testing.T) {
		resp, body := e.embed("emb", `"input":["alpha","beta"],"dimensions":4,"instruction":"find docs","truncate":true`)
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
		if resp.Header.Get("X-Silica-Model") != "emb" {
			t.Fatalf("header %q", resp.Header.Get("X-Silica-Model"))
		}
		want(t, body, "object", "list")
		want(t, body, "model", "emb")
		want(t, body, "data.0.object", "embedding")
		want(t, body, "data.1.index", 1)
		want(t, body, "data.1.embedding.3", 1.375)
		want(t, body, "usage.prompt_tokens", 6)
		want(t, body, "usage.total_tokens", 6)
		if n := len(jget(t, body, "data.0.embedding").([]any)); n != 4 {
			t.Fatalf("dimensions: %d", n)
		}
		op := e.engine("emb").Embeds()[0]
		if op.Dimensions != 4 || op.Instruction != "find docs" || !op.Truncate || len(op.Input) != 2 || op.Op != "embed" {
			t.Fatalf("%+v", op)
		}
	})
	t.Run("a single string and base64 output", func(t *testing.T) {
		resp, body := e.embed("emb", `"input":"one","encoding_format":"base64"`)
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
		raw, err := base64.StdEncoding.DecodeString(jget(t, body, "data.0.embedding").(string))
		if err != nil || len(raw) != 8*4 {
			t.Fatalf("%d %v", len(raw), err)
		}
		if got := math.Float32frombits(binary.LittleEndian.Uint32(raw[4*7:])); got != 0.875 {
			t.Fatalf("component 7 = %v", got)
		}
	})
	t.Run("validation", func(t *testing.T) {
		for name, c := range map[string]struct{ extra, code string }{
			"dimensions above the native":  {`"input":"a","dimensions":9`, ""},
			"dimensions below the minimum": {`"input":"a","dimensions":1`, ""},
			"empty list":                   {`"input":[]`, ""},
			"empty item":                   {`"input":["a",""]`, ""},
			"token ids":                    {`"input":[1,2,3]`, ""},
			"nested token ids":             {`"input":[[1,2],[3]]`, ""},
			"no input":                     {``, ""},
			"bad encoding":                 {`"input":"a","encoding_format":"int8"`, ""},
			"zero dimensions":              {`"input":"a","dimensions":0`, ""},
		} {
			before := len(e.engine("emb").Embeds())
			resp, body := e.embed("emb", c.extra)
			if resp.StatusCode != 400 || (c.code != "" && errCode(t, body) != c.code) {
				t.Errorf("%s: %d %s", name, resp.StatusCode, body)
			}
			if len(e.engine("emb").Embeds()) != before {
				t.Errorf("%s: the engine was called", name)
			}
		}
		resp, body := e.embed("emb2", `"input":"a","instruction":"x"`)
		if resp.StatusCode != 400 || errCode(t, body) != "unsupported_feature" {
			t.Errorf("instruction on a model without it: %d %s", resp.StatusCode, body)
		}
	})
	t.Run("not JSON and the wrong method", func(t *testing.T) {
		if resp, _ := e.post("/v1/embeddings", `{"model":`); resp.StatusCode != 400 {
			t.Fatal(resp.StatusCode)
		}
		if resp, _ := e.get("/v1/embeddings"); resp.StatusCode != 405 {
			t.Fatal(resp.StatusCode)
		}
	})
	t.Run("engine errors keep their status and code", func(t *testing.T) {
		e2 := newModalEnv(t, map[string]enginetest.ModalScript{"emb": {Reject: func(string) *wire.ErrorEvent {
			return &wire.ErrorEvent{Code: "input_too_long", Status: 400, Message: "item 0 has 9000 tokens"}
		}}}, nil, 0)
		resp, body := e2.embed("emb", `"input":"a"`)
		if resp.StatusCode != 400 || errCode(t, body) != "input_too_long" {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
		e3 := newModalEnv(t, map[string]enginetest.ModalScript{"emb": {Reject: func(string) *wire.ErrorEvent {
			return &wire.ErrorEvent{Code: "overloaded", Status: 503, Message: "queue full"}
		}}}, nil, 0)
		resp, body = e3.embed("emb", `"input":"a"`)
		if resp.StatusCode != 503 || errCode(t, body) != "overloaded" || resp.Header.Get("Retry-After") == "" {
			t.Fatalf("%d %s %v", resp.StatusCode, body, resp.Header)
		}
	})
}

func TestRerank(t *testing.T) {
	e := newModalEnv(t, map[string]enginetest.ModalScript{"rr": {Scores: []float64{0.2, 0.9, 0.2}}}, nil, 0)
	t.Run("sorted best first, ties in request order, usage", func(t *testing.T) {
		resp, body := e.post("/v1/rerank", `{"model":"rr","query":"capital of France","documents":["Berlin","Paris","Rome"]}`)
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
		want(t, body, "model", "rr")
		want(t, body, "results.0.index", 1)
		want(t, body, "results.0.relevance_score", 0.9)
		want(t, body, "results.1.index", 0)
		want(t, body, "results.2.index", 2)
		want(t, body, "usage.total_tokens", 9)
		if jget(t, body, "results.0.document") != nil {
			t.Fatalf("documents were not asked for: %s", body)
		}
		if id := jget(t, body, "id").(string); !strings.HasPrefix(id, "rerank-") {
			t.Fatalf("id %q", id)
		}
	})
	t.Run("top_n, return_documents, object documents and the engine request", func(t *testing.T) {
		resp, body := e.post("/v1/rerank", `{"model":"rr","query":"q","documents":[{"text":"a"},"b",{"text":"c"}],"top_n":2,"return_documents":true,"instruction":"judge","truncate":true}`)
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
		if n := len(jget(t, body, "results").([]any)); n != 2 {
			t.Fatalf("%d results", n)
		}
		want(t, body, "results.0.document.text", "b")
		op := e.engine("rr").Reranks()
		last := op[len(op)-1]
		if strings.Join(last.Documents, ",") != "a,b,c" || last.Query != "q" || last.Instruction != "judge" || !last.Truncate {
			t.Fatalf("%+v", last)
		}
		_, body = e.post("/v1/rerank", `{"model":"rr","query":"q","documents":["a","b","c"],"top_n":50}`)
		if n := len(jget(t, body, "results").([]any)); n != 3 {
			t.Fatalf("top_n above the document count is clamped: %d", n)
		}
	})
	t.Run("validation", func(t *testing.T) {
		before := len(e.engine("rr").Reranks())
		for name, body := range map[string]string{
			"no query":       `{"model":"rr","documents":["a"]}`,
			"no documents":   `{"model":"rr","query":"q","documents":[]}`,
			"empty doc":      `{"model":"rr","query":"q","documents":["a",""]}`,
			"bad doc":        `{"model":"rr","query":"q","documents":[1]}`,
			"object no text": `{"model":"rr","query":"q","documents":[{"body":"x"}]}`,
			"top_n zero":     `{"model":"rr","query":"q","documents":["a"],"top_n":0}`,
		} {
			resp, out := e.post("/v1/rerank", body)
			if resp.StatusCode != 400 {
				t.Errorf("%s: %d %s", name, resp.StatusCode, out)
			}
		}
		if len(e.engine("rr").Reranks()) != before {
			t.Error("a refused request reached the engine")
		}
	})
	t.Run("scores that are not probabilities are an engine fault", func(t *testing.T) {
		bad := newModalEnv(t, map[string]enginetest.ModalScript{"rr": {Scores: []float64{1.5, 0, 0}}}, nil, 0)
		resp, body := bad.post("/v1/rerank", `{"model":"rr","query":"q","documents":["a","b","c"]}`)
		if resp.StatusCode != 502 || errCode(t, body) != "engine_protocol_error" {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
		short := newModalEnv(t, map[string]enginetest.ModalScript{"rr": {Scores: []float64{0.5}}}, nil, 0)
		if resp, _ := short.post("/v1/rerank", `{"model":"rr","query":"q","documents":["a","b"]}`); resp.StatusCode != 502 {
			t.Fatalf("a score missing: %d", resp.StatusCode)
		}
	})
}

func TestTheWrongKindIsAClear400AndNothingIsLoadedForIt(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	chatBody := `{"model":"emb","messages":[{"role":"user","content":"hi"}]}`
	for name, c := range map[string]struct{ path, body, kind string }{
		"chat to an embedding model":      {"/v1/chat/completions", chatBody, "embedding"},
		"completion to an embedding":      {"/v1/completions", `{"model":"emb","prompt":"x"}`, "embedding"},
		"chat to a tts model":             {"/v1/chat/completions", `{"model":"tts","messages":[{"role":"user","content":"hi"}]}`, "tts"},
		"embeddings to a chat model":      {"/v1/embeddings", `{"model":"vis","input":"x"}`, "vision"},
		"embeddings to a rerank model":    {"/v1/embeddings", `{"model":"rr","input":"x"}`, "rerank"},
		"rerank to an embedding model":    {"/v1/rerank", `{"model":"emb","query":"q","documents":["a"]}`, "embedding"},
		"speech to an asr model":          {"/v1/audio/speech", `{"model":"asr","input":"x"}`, "asr"},
		"embeddings by alias-less name m": {"/v1/embeddings", `{"model":"tts","input":"x"}`, "tts"},
	} {
		resp, body := e.post(c.path, c.body)
		if resp.StatusCode != 400 || errCode(t, body) != "unsupported_modality" || !strings.Contains(string(body), c.kind) {
			t.Errorf("%s: %d %s", name, resp.StatusCode, body)
		}
	}
	text, ctype := multipartBody(t, "a.wav", wavBytes(10), formField{"model", "emb"})
	if resp, body := e.transcribe(text, ctype); resp.StatusCode != 400 || errCode(t, body) != "unsupported_modality" {
		t.Errorf("transcription to an embedding model: %d %s", resp.StatusCode, body)
	}
	for _, id := range []string{"emb", "tts", "vis", "rr", "asr"} {
		if n := e.started(id); n != 0 {
			t.Errorf("%s was started %d times for a request it cannot serve", id, n)
		}
	}
}

func TestAKindOnlyKnownAfterTheLoadIsCheckedWhenTheEngineReportsIt(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	resp, body := e.post("/v1/chat/completions", `{"model":"mystery","messages":[{"role":"user","content":"hi"}]}`)
	if resp.StatusCode != 400 || errCode(t, body) != "unsupported_modality" {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if e.started("mystery") != 1 {
		t.Fatalf("the model had to be loaded to learn its kind: %d", e.started("mystery"))
	}
	_, admin := e.get("/admin/api/models")
	want(t, admin, "models.8.kind", "embedding")
	before := e.started("mystery")
	if resp, _ := e.post("/v1/chat/completions", `{"model":"mystery","messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 400 {
		t.Fatal(resp.StatusCode)
	}
	if resp, body := e.embed("mystery", `"input":"x"`); resp.StatusCode != 200 {
		t.Fatalf("now it serves embeddings: %d %s", resp.StatusCode, body)
	}
	if e.started("mystery") != before {
		t.Fatal("the learned kind did not stop a second load")
	}
}

func TestAutoAndEmptyModelPickOnlyModelsOfTheNeededKind(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	resp, body := e.post("/v1/embeddings", `{"input":"x"}`)
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "emb" {
		t.Fatalf("no model: %d %s %v", resp.StatusCode, body, resp.Header)
	}
	resp, _ = e.embed("auto", `"input":"x"`)
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "emb" {
		t.Fatalf("auto: %d %v", resp.StatusCode, resp.Header)
	}
	resp, _ = chatToModel(e, "auto")
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "m" {
		t.Fatalf("chat auto keeps the default: %d %v", resp.StatusCode, resp.Header)
	}
	only := newEnv(t, envOptions{ids: []string{"x"}, cfg: func(c *config.Config) { c.Models[0].Kind = "chat" }})
	resp, body = only.post("/v1/embeddings", `{"input":"x"}`)
	if resp.StatusCode != 404 || errCode(t, body) != "model_not_found" {
		t.Fatalf("no embedding model at all: %d %s", resp.StatusCode, body)
	}
}

func chatToModel(e *modalEnv, model string, opts ...reqOpt) (*http.Response, []byte) {
	return e.post("/v1/chat/completions", `{"model":"`+model+`","messages":[{"role":"user","content":"hi"}]}`, opts...)
}

func TestNonChatModelsAreAccountedWithScratchInsteadOfKV(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	if resp, _ := e.embed("emb", `"input":"x"`); resp.StatusCode != 200 {
		t.Fatal(resp.StatusCode)
	}
	if resp, _ := chatToModel(e, "m"); resp.StatusCode != 200 {
		t.Fatal(resp.StatusCode)
	}
	emb, chat := e.engine("emb").Spec, e.engine("m").Spec
	if emb.KVBudgetBytes != models.NonChatScratchBytes || emb.HardLimitBytes != models.Footprint(testWeight, models.NonChatScratchBytes) {
		t.Fatalf("embedding spec: kv %d hard %d", emb.KVBudgetBytes, emb.HardLimitBytes)
	}
	if emb.MaxNumSeqs != 0 || emb.MaxLanes != 0 || emb.CacheDir != "" || emb.Kind != "embedding" || emb.MediaDir == "" {
		t.Fatalf("a non-chat engine got chat options: %+v", emb)
	}
	if chat.KVBudgetBytes != testKV || chat.MaxNumSeqs == 0 || chat.Kind != "" || chat.MediaDir == "" {
		t.Fatalf("chat spec changed: %+v", chat)
	}
	_, admin := e.get("/admin/api/models")
	want(t, admin, "models.2.footprint_bytes", models.Footprint(testWeight, models.NonChatScratchBytes))
	want(t, admin, "models.2.max_num_seqs", 1)
	args := strings.Join(emb.Args(), " ")
	if !strings.Contains(args, "--kind embedding") || !strings.Contains(args, "--media-dir "+emb.MediaDir) || strings.Contains(args, "--max-num-seqs") {
		t.Fatalf("args: %s", args)
	}
}

func TestModalitiesAreInTheJournalAndTheMetrics(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	e.embed("emb", `"input":["a","b"]`)
	e.post("/v1/rerank", `{"model":"rr","query":"q","documents":["a","b"]}`)
	text, ctype := multipartBody(t, "a.wav", wavBytes(10), formField{"model", "asr"})
	e.transcribe(text, ctype)
	e.speak("tts", `"input":"hello"`)
	_, journal := e.get("/admin/api/requests")
	seen := map[string]string{}
	var list struct {
		Requests []struct {
			Route, Modality, State string
			Items                  int
			AudioIn                float64 `json:"audio_in_seconds"`
			AudioOut               float64 `json:"audio_out_seconds"`
			Chars                  int
			PromptTokens           int `json:"prompt_tokens"`
		}
	}
	if err := json.Unmarshal(journal, &list); err != nil {
		t.Fatal(err)
	}
	for _, r := range list.Requests {
		seen[r.Route] = r.Modality + "/" + r.State
		switch r.Route {
		case "embeddings":
			if r.Items != 2 || r.PromptTokens != 6 {
				t.Errorf("%+v", r)
			}
		case "transcription":
			if r.Items != 1 || r.AudioIn != 3.5 {
				t.Errorf("%+v", r)
			}
		case "speech":
			if r.Chars != 5 || r.AudioOut <= 0 {
				t.Errorf("%+v", r)
			}
		}
	}
	for route, v := range map[string]string{"embeddings": "embedding/done", "rerank": "rerank/done", "transcription": "asr/done", "speech": "tts/done"} {
		if seen[route] != v && !strings.HasPrefix(seen[route], strings.Split(v, "/")[0]) {
			t.Errorf("journal %s = %q, want %q (all: %v)", route, seen[route], v, seen)
		}
	}
	_, m := e.get("/metrics")
	for sel, min := range map[string]float64{
		`silica:modality_requests_total{kind="embedding",outcome="ok",route="embeddings"}`: 1,
		`silica:modality_requests_total{kind="rerank",outcome="ok",route="rerank"}`:        1,
		`silica:modality_requests_total{kind="asr",outcome="ok",route="transcription"}`:    1,
		`silica:modality_requests_total{kind="tts",outcome="ok",route="speech"}`:           1,
		`silica:modality_items_total{model_name="emb",route="embeddings"}`:                 2,
		`silica:modality_input_tokens_total{model_name="emb",route="embeddings"}`:          6,
		`silica:modality_audio_seconds_total{direction="in",model_name="asr"}`:             3.5,
		`silica:modality_input_chars_total{model_name="tts"}`:                              5,
		`silica:model_kind{kind="embedding",model_name="emb"}`:                             1,
		`silica:model_kind{kind="unknown",model_name="m"}`:                                 1,
	} {
		if v := metricValue(t, m, sel); v < min {
			t.Errorf("%s = %v, want at least %v", sel, v, min)
		}
	}
	if !strings.Contains(string(m), `silica:modality_request_duration_seconds_count{kind="embedding",route="embeddings"}`) {
		t.Error("no duration histogram")
	}
	if !strings.Contains(string(m), `silica:http_requests_total{code="200",route="embeddings"}`) {
		t.Error("the route label of the HTTP metrics is missing")
	}
}

func TestTokenizeChecksTheKindTheEngineReports(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	resp, body := e.post("/tokenize", `{"model":"mystery","prompt":"x"}`)
	if resp.StatusCode != 400 || errCode(t, body) != "unsupported_modality" {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	resp, body = e.post("/detokenize", `{"model":"mystery","tokens":[1]}`)
	if resp.StatusCode != 400 || errCode(t, body) != "unsupported_modality" {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
}

func TestRefusalsBeforeALeaseAreCounted(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	if resp, body := e.embed("tts", `"input":"x"`); resp.StatusCode != 400 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if resp, body := e.post("/v1/chat/completions", `{"model":"emb","messages":[{"role":"user","content":"hi"}]}`); resp.StatusCode != 400 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	_, m := e.get("/metrics")
	for _, series := range []string{
		`silica:modality_requests_total{kind="unknown",outcome="error",route="embeddings"}`,
		`silica:modality_requests_total{kind="unknown",outcome="error",route="chat"}`,
	} {
		if v := metricValue(t, m, series); v != 1 {
			t.Errorf("%s = %v, want 1", series, v)
		}
	}
}
