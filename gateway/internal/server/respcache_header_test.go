package server_test

import (
	"strings"
	"testing"
)

func TestResponseCacheRefusesAnUnknownHeaderValue(t *testing.T) {
	e := cacheEnv(t, nil, envOptions{})
	body := chatBody(`"temperature":0`)
	if resp, _ := e.post("/v1/chat/completions", body); resp.Header.Get(cacheHeader) != "stored" {
		t.Fatalf("the first answer must be stored: %v", resp.Header)
	}
	calls := chatCalls(e)
	resp, raw := e.post("/v1/chat/completions", body, header(cacheHeader, "bogus"))
	if resp.StatusCode != 400 {
		t.Fatalf("status %d, want 400: %s", resp.StatusCode, raw)
	}
	for _, want := range []string{"bogus", "no-store", "refresh"} {
		if !strings.Contains(string(raw), want) {
			t.Errorf("the error does not name %q: %s", want, raw)
		}
	}
	if chatCalls(e) != calls {
		t.Fatal("a refused request reached the engine")
	}
	if resp, _ := e.post("/v1/chat/completions", body, header(cacheHeader, " No-Store ")); resp.StatusCode != 200 {
		t.Fatalf("a known value in another case must pass: %d", resp.StatusCode)
	}
}

func TestResponseCacheRefusesAnUnknownHeaderValueOnModalRoutes(t *testing.T) {
	e := cacheModalEnv(t, nil)
	resp, raw := e.post("/v1/embeddings", `{"model":"emb","input":"hello"}`, header(cacheHeader, "bogus"))
	if resp.StatusCode != 400 || !strings.Contains(string(raw), "no-store") {
		t.Fatalf("%d %s", resp.StatusCode, raw)
	}
}
