package server_test

import (
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const cacheHeader = "X-Silica-Cache"

func cacheOn(mod func(*config.ResponseCache)) func(*config.Config) {
	return func(c *config.Config) {
		c.ResponseCache.Enabled = true
		if mod != nil {
			mod(&c.ResponseCache)
		}
	}
}

func cacheEnv(t *testing.T, mod func(*config.ResponseCache), opts envOptions) *env {
	t.Helper()
	opts.cfg = cacheOn(mod)
	return newEnv(t, opts)
}

func cacheModalEnv(t *testing.T, mod func(*config.ResponseCache)) *modalEnv {
	t.Helper()
	return newModalEnv(t, nil, cacheOn(mod), 0)
}

func chatCalls(e *env) int {
	eng := e.fake.Last("m")
	if eng == nil {
		return 0
	}
	return len(eng.Requests())
}

func TestResponseCacheIsOffByDefault(t *testing.T) {
	e := newEnv(t, envOptions{})
	body := chatBody(`"temperature":0`)
	for range 2 {
		resp, _ := e.post("/v1/chat/completions", body)
		if resp.StatusCode != 200 || resp.Header.Get(cacheHeader) != "" {
			t.Fatalf("%d %v", resp.StatusCode, resp.Header)
		}
	}
	if n := chatCalls(e); n != 2 {
		t.Fatalf("engine calls = %d", n)
	}
}

func TestResponseCacheChatHitSkipsTheEngineAndTheModel(t *testing.T) {
	e := cacheEnv(t, nil, envOptions{})
	body := chatBody(`"temperature":0,"user":"a"`)
	resp, first := e.post("/v1/chat/completions", body)
	if resp.StatusCode != 200 || resp.Header.Get(cacheHeader) != "stored" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, first)
	}
	if e.fake.Starts("m") != 1 {
		t.Fatalf("starts = %d", e.fake.Starts("m"))
	}
	if resp, _ := e.post("/admin/api/models/m/unload", `{"force":true}`); resp.StatusCode >= 300 {
		t.Fatalf("unload: %d", resp.StatusCode)
	}
	waitFor(t, "unloaded", func() bool { i, _ := e.srv.Manager.Get("m"); return i.State == "unloaded" })
	resp, second := e.post("/v1/chat/completions", chatBody(`"user":"b","temperature":0,"priority":1`))
	if resp.StatusCode != 200 || resp.Header.Get(cacheHeader) != "hit" || resp.Header.Get("X-Silica-Model") != "m" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, second)
	}
	if e.fake.Starts("m") != 1 || chatCalls(e) != 1 {
		t.Fatalf("a hit reached the engine: starts=%d calls=%d", e.fake.Starts("m"), chatCalls(e))
	}
	want(t, second, "choices.0.message.content", "Hello world")
	want(t, second, "usage.completion_tokens", 2)
	want(t, second, "usage.prompt_tokens_details.cached_tokens", 5)
	if jget(t, first, "id") == jget(t, second, "id") {
		t.Fatal("a hit must carry a fresh id")
	}
}

func TestResponseCacheChatStreamReplaysValidSSE(t *testing.T) {
	e := cacheEnv(t, nil, envOptions{})
	body := chatBody(`"temperature":0,"stream":true,"stream_options":{"include_usage":true}`)
	resp, live := e.post("/v1/chat/completions", body)
	if resp.StatusCode != 200 || resp.Header.Get(cacheHeader) != "" {
		t.Fatalf("a live stream sends its headers before the result is known: %v", resp.Header)
	}
	resp, hit := e.post("/v1/chat/completions", body)
	if resp.StatusCode != 200 || resp.Header.Get(cacheHeader) != "hit" || chatCalls(e) != 1 {
		t.Fatalf("%d %v calls=%d", resp.StatusCode, resp.Header, chatCalls(e))
	}
	got := sseEvents(t, hit)
	liveEvents := sseEvents(t, live)
	if got[len(got)-1] != "[DONE]" || liveEvents[len(liveEvents)-1] != "[DONE]" || !strings.Contains(got[0], `"role":"assistant"`) {
		t.Fatalf("replay:\n%s", hit)
	}
	text := ""
	for _, ev := range got[:len(got)-1] {
		if strings.Contains(ev, `"choices":[]`) {
			continue
		}
		if c, _ := jget(t, []byte(ev), "choices.0.delta.content").(string); c != "" {
			text += c
		}
	}
	if text != "Hello world" || !strings.Contains(got[len(got)-2], `"usage"`) {
		t.Fatalf("text %q, tail %s", text, got[len(got)-2])
	}
	// A non-stream request of the same answer is a hit as well: the stream flag is not part of the key.
	if resp, _ := e.post("/v1/chat/completions", chatBody(`"temperature":0`)); resp.Header.Get(cacheHeader) != "hit" {
		t.Fatalf("stream flag changed the key: %v", resp.Header)
	}
}

func TestResponseCacheSampledTextNeedsAPermission(t *testing.T) {
	sampled := chatBody(`"temperature":0.7`)
	t.Run("off by default", func(t *testing.T) {
		e := cacheEnv(t, nil, envOptions{})
		for range 2 {
			if resp, _ := e.post("/v1/chat/completions", sampled); resp.Header.Get(cacheHeader) == "hit" {
				t.Fatal("sampled text was cached")
			}
		}
		if chatCalls(e) != 2 {
			t.Fatalf("calls = %d", chatCalls(e))
		}
	})
	t.Run("a seed makes it deterministic", func(t *testing.T) {
		e := cacheEnv(t, nil, envOptions{})
		e.post("/v1/chat/completions", chatBody(`"temperature":0.7,"seed":7`))
		if resp, _ := e.post("/v1/chat/completions", chatBody(`"temperature":0.7,"seed":7`)); resp.Header.Get(cacheHeader) != "hit" {
			t.Fatal("seeded request was not cached")
		}
		if resp, _ := e.post("/v1/chat/completions", chatBody(`"temperature":0.7,"seed":8`)); resp.Header.Get(cacheHeader) == "hit" {
			t.Fatal("another seed hit")
		}
	})
	t.Run("the global switch", func(t *testing.T) {
		e := cacheEnv(t, func(c *config.ResponseCache) { c.AllowSampled = true }, envOptions{})
		e.post("/v1/chat/completions", sampled)
		if resp, _ := e.post("/v1/chat/completions", sampled); resp.Header.Get(cacheHeader) != "hit" {
			t.Fatal("allow_sampled had no effect")
		}
	})
}

func TestResponseCacheHeaders(t *testing.T) {
	e := cacheEnv(t, nil, envOptions{})
	body := chatBody(`"temperature":0`)
	if resp, _ := e.post("/v1/chat/completions", body, header(cacheHeader, "no-store")); resp.Header.Get(cacheHeader) != "" {
		t.Fatalf("no-store stored: %v", resp.Header)
	}
	if resp, _ := e.post("/v1/chat/completions", body); resp.Header.Get(cacheHeader) != "stored" {
		t.Fatalf("no-store must not have stored: %v", resp.Header)
	}
	if resp, _ := e.post("/v1/chat/completions", body, header(cacheHeader, "no-store")); resp.Header.Get(cacheHeader) == "hit" {
		t.Fatal("no-store looked up")
	}
	calls := chatCalls(e)
	if resp, _ := e.post("/v1/chat/completions", body, header(cacheHeader, "refresh")); resp.Header.Get(cacheHeader) != "stored" || chatCalls(e) != calls+1 {
		t.Fatalf("refresh: %v calls=%d", resp.Header, chatCalls(e))
	}
	if resp, _ := e.post("/v1/chat/completions", body); resp.Header.Get(cacheHeader) != "hit" {
		t.Fatalf("after refresh: %v", resp.Header)
	}
}

func TestResponseCacheSeparatesTokensWhenScoped(t *testing.T) {
	for _, scope := range []string{config.ResponseCacheScopeShared, config.ResponseCacheScopeToken} {
		t.Run(scope, func(t *testing.T) {
			e := cacheEnv(t, func(c *config.ResponseCache) { c.Scope = scope }, envOptions{})
			a := bearer(e.mkToken(`{"label":"a"}`).secret)
			b := bearer(e.mkToken(`{"label":"b"}`).secret)
			body := chatBody(`"temperature":0`)
			e.post("/v1/chat/completions", body, a)
			resp, _ := e.post("/v1/chat/completions", body, b)
			shared := resp.Header.Get(cacheHeader) == "hit"
			if shared != (scope == config.ResponseCacheScopeShared) {
				t.Fatalf("scope %s: second token hit = %v", scope, shared)
			}
			if resp, _ := e.post("/v1/chat/completions", body, a); resp.Header.Get(cacheHeader) != "hit" {
				t.Fatal("the same token must hit")
			}
		})
	}
}

func TestResponseCacheDoesNotStoreWhatDidNotFinish(t *testing.T) {
	t.Run("truncated by the server", func(t *testing.T) {
		sc := enginetest.TextScript("Hello", " world")
		sc.Fin = wire.FinLength
		e := cacheEnv(t, nil, envOptions{behavior: script(sc)})
		for range 2 {
			if resp, _ := e.post("/v1/chat/completions", chatBody(`"temperature":0`)); resp.Header.Get(cacheHeader) != "" {
				t.Fatalf("truncated answer stored: %v", resp.Header)
			}
		}
		if chatCalls(e) != 2 {
			t.Fatalf("calls = %d", chatCalls(e))
		}
	})
	t.Run("a failed request", func(t *testing.T) {
		e := cacheEnv(t, nil, envOptions{})
		bad := `{"model":"m","messages":[],"temperature":0}`
		for range 2 {
			if resp, _ := e.post("/v1/chat/completions", bad); resp.StatusCode == 200 {
				t.Fatal("expected an error")
			}
		}
		_, stats := e.get("/admin/api/response-cache")
		want(t, stats, "entries", 0)
	})
	t.Run("a cancelled stream", func(t *testing.T) {
		e := cacheEnv(t, nil, envOptions{behavior: script(hangScript())})
		e.fire("/v1/chat/completions", chatBody(`"temperature":0,"stream":true`))
		waitFor(t, "request in flight", func() bool { i, _ := e.srv.Manager.Get("m"); return i.Inflight == 1 })
		e.post("/admin/api/models/m/unload", `{"force":true}`)
		waitFor(t, "request ended", func() bool { i, _ := e.srv.Manager.Get("m"); return i.Inflight == 0 })
		_, stats := e.get("/admin/api/response-cache")
		want(t, stats, "entries", 0)
	})
}

func TestResponseCacheCompletions(t *testing.T) {
	e := cacheEnv(t, nil, envOptions{})
	body := `{"model":"m","prompt":"hi","temperature":0}`
	_, first := e.post("/v1/completions", body)
	resp, second := e.post("/v1/completions", body)
	if resp.Header.Get(cacheHeader) != "hit" || chatCalls(e) != 1 {
		t.Fatalf("%v calls=%d", resp.Header, chatCalls(e))
	}
	if jget(t, first, "choices.0.text") != jget(t, second, "choices.0.text") {
		t.Fatalf("%s != %s", first, second)
	}
	resp, stream := e.post("/v1/completions", `{"model":"m","prompt":"hi","temperature":0,"stream":true}`)
	ev := sseEvents(t, stream)
	if resp.Header.Get(cacheHeader) != "hit" || ev[len(ev)-1] != "[DONE]" || strings.Contains(ev[0], "role") {
		t.Fatalf("%v %s", resp.Header, stream)
	}
	if resp, _ := e.post("/v1/completions", `{"model":"m","prompt":"hi!","temperature":0}`); resp.Header.Get(cacheHeader) == "hit" {
		t.Fatal("another prompt hit")
	}
}

func TestResponseCacheEmbeddingsAndRerank(t *testing.T) {
	e := cacheModalEnv(t, nil)
	t.Run("embeddings", func(t *testing.T) {
		resp, first := e.embed("emb", `"input":"hello"`)
		if resp.StatusCode != 200 || resp.Header.Get(cacheHeader) != "stored" {
			t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, first)
		}
		calls := len(e.engine("emb").Embeds())
		resp, second := e.embed("emb", `"input":"hello","user":"x"`)
		if resp.Header.Get(cacheHeader) != "hit" || len(e.engine("emb").Embeds()) != calls || string(first) != string(second) {
			t.Fatalf("%v calls=%d\n%s\n%s", resp.Header, len(e.engine("emb").Embeds()), first, second)
		}
		if resp, _ := e.embed("emb", `"input":"hello","dimensions":4`); resp.Header.Get(cacheHeader) == "hit" {
			t.Fatal("dimensions are part of the key")
		}
	})
	t.Run("rerank", func(t *testing.T) {
		body := `{"model":"rr","query":"q","documents":["a","bb"]}`
		_, first := e.post("/v1/rerank", body)
		calls := len(e.engine("rr").Reranks())
		resp, second := e.post("/v1/rerank", body)
		if resp.Header.Get(cacheHeader) != "hit" || len(e.engine("rr").Reranks()) != calls {
			t.Fatalf("%v", resp.Header)
		}
		if jget(t, first, "id") == jget(t, second, "id") {
			t.Fatal("a hit must carry a fresh id")
		}
		want(t, second, "results.0.index", jget(t, first, "results.0.index"))
		if resp, _ := e.post("/v1/rerank", `{"model":"rr","query":"q","documents":["a","bb"],"top_n":1}`); resp.Header.Get(cacheHeader) == "hit" {
			t.Fatal("top_n is part of the key")
		}
	})
}

func TestResponseCacheTranscriptions(t *testing.T) {
	e := cacheModalEnv(t, nil)
	audio := wavBytes(100)
	send := func(a []byte, fields ...formField) (*http.Response, []byte) {
		body, ctype := multipartBody(t, "a.wav", a, append([]formField{{"model", "asr"}}, fields...)...)
		return e.transcribe(body, ctype)
	}
	resp, first := send(audio)
	if resp.StatusCode != 200 || resp.Header.Get(cacheHeader) != "stored" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, first)
	}
	calls := len(e.engine("asr").Transcribes())
	resp, second := send(audio)
	if resp.Header.Get(cacheHeader) != "hit" || len(e.engine("asr").Transcribes()) != calls || string(first) != string(second) {
		t.Fatalf("%v\n%s\n%s", resp.Header, first, second)
	}
	send(audio, formField{"response_format", "text"})
	resp, text := send(audio, formField{"response_format", "text"})
	if resp.Header.Get(cacheHeader) != "hit" || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/plain") || !strings.HasPrefix(string(text), "transcript of") {
		t.Fatalf("a text answer replays as text: %v %q", resp.Header, text)
	}
	if resp, _ := send(wavBytes(101)); resp.Header.Get(cacheHeader) == "hit" {
		t.Fatal("other audio hit")
	}
}

func TestResponseCacheSpeech(t *testing.T) {
	e := cacheModalEnv(t, nil)
	for _, format := range []string{"wav", "pcm"} {
		t.Run(format, func(t *testing.T) {
			extra := `"input":"hello there","response_format":"` + format + `"`
			resp, first := e.speak("tts", extra)
			if resp.StatusCode != 200 {
				t.Fatalf("%d %s", resp.StatusCode, first)
			}
			calls := len(e.engine("tts").Speaks())
			resp, second := e.speak("tts", extra)
			if resp.Header.Get(cacheHeader) != "hit" || len(e.engine("tts").Speaks()) != calls {
				t.Fatalf("%v", resp.Header)
			}
			if resp.Header.Get("X-Audio-Sample-Rate") == "" || len(second) == 0 {
				t.Fatalf("no audio headers: %v", resp.Header)
			}
			if format == "pcm" && string(first) != string(second) {
				t.Fatal("PCM differs")
			}
		})
	}
	t.Run("sse", func(t *testing.T) {
		extra := `"input":"hello there","stream_format":"sse"`
		e.speak("tts", extra)
		resp, out := e.speak("tts", extra)
		ev := sseEvents(t, out)
		if resp.Header.Get(cacheHeader) != "hit" || !strings.Contains(ev[len(ev)-1], "speech.audio.done") {
			t.Fatalf("%v %s", resp.Header, out)
		}
	})
	t.Run("another text", func(t *testing.T) {
		if resp, _ := e.speak("tts", `"input":"something else"`); resp.Header.Get(cacheHeader) == "hit" {
			t.Fatal("hit")
		}
	})
}

func TestResponseCacheImagesNeedASeed(t *testing.T) {
	x := newExtEnvWith(t, cacheOn(nil))
	gen := func(extra string, opts ...reqOpt) (*http.Response, []byte) {
		return x.post("/v1/images/generations", `{"model":"img","prompt":"a cat"`+extra+`}`, opts...)
	}
	for range 2 {
		if resp, _ := gen(""); resp.Header.Get(cacheHeader) == "hit" {
			t.Fatal("an image without a seed was cached")
		}
	}
	ops := len(x.engine("img").ImageOps())
	_, first := gen(`,"seed":5`)
	resp, second := gen(`,"seed":5`)
	if resp.Header.Get(cacheHeader) != "hit" || len(x.engine("img").ImageOps()) != ops+1 {
		t.Fatalf("%v ops=%d", resp.Header, len(x.engine("img").ImageOps()))
	}
	want(t, second, "data.0.b64_json", jget(t, first, "data.0.b64_json"))
	if resp, _ := gen(`,"seed":6`); resp.Header.Get(cacheHeader) == "hit" {
		t.Fatal("another seed hit")
	}
}

func TestResponseCacheKindSwitchAndAdmin(t *testing.T) {
	e := cacheEnv(t, func(c *config.ResponseCache) { c.Kinds.Chat = false }, envOptions{})
	body := chatBody(`"temperature":0`)
	e.post("/v1/chat/completions", body)
	if resp, _ := e.post("/v1/chat/completions", body); resp.Header.Get(cacheHeader) == "hit" {
		t.Fatal("chat is switched off")
	}
	if resp, out := e.do(http.MethodPut, "/admin/api/response-cache/settings", `{"kinds":{"chat":true}}`); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	e.post("/v1/chat/completions", body)
	if resp, _ := e.post("/v1/chat/completions", body); resp.Header.Get(cacheHeader) != "hit" {
		t.Fatal("the runtime switch did not apply")
	}
	_, stats := e.get("/admin/api/response-cache")
	want(t, stats, "enabled", true)
	want(t, stats, "entries", 1)
	want(t, stats, "kinds.chat.hits", 1)
	if resp, out := e.post("/admin/api/response-cache/clear", `{"kind":"images"}`); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	if resp, _ := e.post("/v1/chat/completions", body); resp.Header.Get(cacheHeader) != "hit" {
		t.Fatal("clearing another kind removed the entry")
	}
	_, out := e.post("/admin/api/response-cache/clear", `{"model":"m"}`)
	want(t, out, "removed_entries", 1)
	if resp, _ := e.post("/v1/chat/completions", body); resp.Header.Get(cacheHeader) == "hit" {
		t.Fatal("entry survived a clear")
	}
	if resp, _ := e.do(http.MethodPut, "/admin/api/response-cache/settings", `{"scope":"nope"}`); resp.StatusCode != 400 {
		t.Fatalf("invalid settings: %d", resp.StatusCode)
	}
	_, journal := e.get("/admin/api/requests")
	if !strings.Contains(string(journal), `"cache":"hit"`) {
		t.Fatalf("journal has no cache field: %s", journal)
	}
}

func TestResponseCacheRoutingRuleOverrides(t *testing.T) {
	yes, no := true, false
	rule := func(name string, rc *routing.ResponseCache) routing.Definition {
		return routing.Definition{Name: name, When: routing.When{Client: []string{name}}, Use: []string{"m"}, ResponseCache: rc}
	}
	cfg := func(c *config.Config) {
		c.ResponseCache.Enabled = true
		c.Server.APIKeys = []string{"key-sampled", "key-off", "key-plain"}
		c.Server.APIKeyLabels = map[string]string{"key-sampled": "sampled", "key-off": "off"}
		c.Routing.Rules = []routing.Definition{
			rule("sampled", &routing.ResponseCache{AllowSampled: &yes}),
			rule("off", &routing.ResponseCache{Enabled: &no}),
		}
	}
	e := newEnv(t, envOptions{cfg: cfg})
	sampled := chatBody(`"temperature":0.9`)
	as := func(client string) reqOpt { return bearer("key-" + client) }
	e.post("/v1/chat/completions", sampled, as("sampled"))
	if resp, _ := e.post("/v1/chat/completions", sampled, as("sampled")); resp.Header.Get(cacheHeader) != "hit" {
		t.Fatalf("a rule that allows sampled text: %v", resp.Header)
	}
	e.post("/v1/chat/completions", sampled, as("plain"))
	if resp, _ := e.post("/v1/chat/completions", sampled, as("plain")); resp.Header.Get(cacheHeader) == "hit" {
		t.Fatal("the rule leaked to requests it does not match")
	}
	det := chatBody(`"temperature":0`)
	for range 2 {
		if resp, _ := e.post("/v1/chat/completions", det, as("off")); resp.Header.Get(cacheHeader) != "" {
			t.Fatalf("a rule that switches the cache off: %v", resp.Header)
		}
	}
}

func TestResponseCacheNeverServesATokenWithoutAccess(t *testing.T) {
	shared := func(c *config.ResponseCache) { c.Scope = config.ResponseCacheScopeShared }
	t.Run("generation", func(t *testing.T) {
		e := cacheEnv(t, shared, envOptions{ids: []string{"m", "other"}})
		body := chatBody(`"temperature":0`)
		if resp, _ := e.post("/v1/chat/completions", body); resp.StatusCode != 200 {
			t.Fatalf("%d", resp.StatusCode)
		}
		if resp, _ := e.post("/v1/chat/completions", body); resp.Header.Get(cacheHeader) != "hit" {
			t.Fatal("the entry must be stored")
		}
		only := e.mkToken(`{"label":"other-only","models":["other"]}`)
		resp, out := e.post("/v1/chat/completions", body, bearer(only.secret))
		if resp.StatusCode != 403 || resp.Header.Get(cacheHeader) != "" || errCode(t, out) != "model_not_allowed" {
			t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, out)
		}
	})
	t.Run("modal", func(t *testing.T) {
		e := cacheModalEnv(t, shared)
		e.embed("emb", `"input":"x"`)
		if resp, _ := e.embed("emb", `"input":"x"`); resp.Header.Get(cacheHeader) != "hit" {
			t.Fatal("the entry must be stored")
		}
		only := e.mkToken(`{"label":"emb2-only","models":["emb2"]}`)
		resp, out := e.embed("emb", `"input":"x"`, bearer(only.secret))
		if resp.StatusCode != 403 || resp.Header.Get(cacheHeader) != "" || errCode(t, out) != "model_not_allowed" {
			t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, out)
		}
	})
}

func TestResponseCacheRateLimitedTokenGetsNoHit(t *testing.T) {
	e := cacheEnv(t, func(c *config.ResponseCache) { c.Scope = config.ResponseCacheScopeShared }, envOptions{})
	body := chatBody(`"temperature":0`)
	e.post("/v1/chat/completions", body)
	tok := e.mkToken(`{"label":"slow","rate_per_min":1}`)
	if resp, _ := e.post("/v1/chat/completions", body, bearer(tok.secret)); resp.Header.Get(cacheHeader) != "hit" {
		t.Fatalf("the first request is within the limit: %v", resp.Header)
	}
	resp, out := e.post("/v1/chat/completions", body, bearer(tok.secret))
	if resp.StatusCode != 429 || resp.Header.Get(cacheHeader) != "" || errCode(t, out) != "rate_limit_exceeded" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, out)
	}
}

func TestResponseCacheSpeechSingleflight(t *testing.T) {
	const identical = 4
	scripts := map[string]enginetest.ModalScript{"tts": {ChunkDelay: 150 * time.Millisecond}}
	e := newModalEnv(t, scripts, cacheOn(nil), 0)
	extra := `"input":"hello there","stream_format":"sse"`
	var wg sync.WaitGroup
	hits := make(chan bool, identical)
	for range identical {
		wg.Add(1)
		go func() {
			defer wg.Done()
			resp, _ := e.speak("tts", extra)
			hits <- resp.StatusCode == 200
		}()
	}
	wg.Wait()
	close(hits)
	for ok := range hits {
		if !ok {
			t.Fatal("every identical request must be answered")
		}
	}
	if n := len(e.engine("tts").Speaks()); n != 1 {
		t.Fatalf("identical in-flight requests must share one engine run: %d", n)
	}
}

// damageEntries flips the first payload byte of every stored answer under root, leaving header and trailer intact.
func damageEntries(t *testing.T, root string) int {
	t.Helper()
	n := 0
	err := filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || filepath.Ext(path) != ".rce" {
			return err
		}
		raw, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		raw[0] ^= 0xff
		n++
		return os.WriteFile(path, raw, 0o600)
	})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

func TestResponseCacheCorruptEntryFallsThroughToTheEngine(t *testing.T) {
	t.Run("speech", func(t *testing.T) {
		e := cacheModalEnv(t, nil)
		extra := `"input":"hello there","response_format":"pcm"`
		_, first := e.speak("tts", extra)
		if damageEntries(t, e.root) == 0 {
			t.Fatal("nothing was stored")
		}
		calls := len(e.engine("tts").Speaks())
		resp, second := e.speak("tts", extra)
		if resp.StatusCode != 200 || resp.Header.Get(cacheHeader) == "hit" || string(first) != string(second) ||
			len(e.engine("tts").Speaks()) != calls+1 {
			t.Fatalf("%d %v", resp.StatusCode, resp.Header)
		}
		_, stats := e.get("/admin/api/response-cache")
		if jget(t, stats, "corrupt_entries_dropped").(float64) < 1 {
			t.Fatalf("the drop must be counted: %s", stats)
		}
	})
	t.Run("images", func(t *testing.T) {
		x := newExtEnvWith(t, cacheOn(nil))
		gen := func() (*http.Response, []byte) {
			return x.post("/v1/images/generations", `{"model":"img","prompt":"a cat","seed":5}`)
		}
		_, first := gen()
		if damageEntries(t, x.root) == 0 {
			t.Fatal("nothing was stored")
		}
		ops := len(x.engine("img").ImageOps())
		resp, second := gen()
		if resp.StatusCode != 200 || resp.Header.Get(cacheHeader) == "hit" || len(x.engine("img").ImageOps()) != ops+1 {
			t.Fatalf("%d %v", resp.StatusCode, resp.Header)
		}
		want(t, second, "data.0.b64_json", jget(t, first, "data.0.b64_json"))
		_, stats := x.get("/admin/api/response-cache")
		if jget(t, stats, "corrupt_entries_dropped").(float64) < 1 {
			t.Fatalf("the drop must be counted: %s", stats)
		}
	})
}

// A model that names no interpreter runs on the default one, so the cache must fingerprint the engine of that
// interpreter; an empty name there made every request bypass the cache.
func TestResponseCacheFingerprintsTheDefaultInterpreter(t *testing.T) {
	const python = "/opt/silica/engine/bin/python3"
	e := newEnv(t, envOptions{cfg: func(c *config.Config) {
		c.ResponseCache.Enabled = true
		c.Engine.Python = python
	}})
	resp, body := e.post("/v1/chat/completions", chatBody(`"temperature":0`))
	if resp.StatusCode != 200 || resp.Header.Get(cacheHeader) != "stored" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, body)
	}
	asked := e.enginePython.Load()
	if asked == nil || *asked != python {
		t.Fatalf("engine identity asked for %v, want %q", asked, python)
	}
}
