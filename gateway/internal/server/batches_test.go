package server_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
)

func numbered(n int) string {
	parts := make([]string, n)
	for i := range parts {
		parts[i] = fmt.Sprintf("%q", fmt.Sprintf("text %d", i))
	}
	return "[" + strings.Join(parts, ",") + "]"
}

func TestEmbeddingsAreSplitIntoEngineSizedBatches(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	t.Run("sequential batches keep order, indices and sum the usage", func(t *testing.T) {
		resp, out := e.embed("emb", `"input":`+numbered(10))
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		data := jget(t, out, "data").([]any)
		if len(data) != 10 {
			t.Fatalf("%d vectors", len(data))
		}
		for i, d := range data {
			row := d.(map[string]any)
			// the fake engine numbers the rows of every request from 0, so the position inside the batch shows
			if int(row["index"].(float64)) != i || row["embedding"].([]any)[0].(float64) != float64(i%3) {
				t.Fatalf("row %d: %v", i, row)
			}
		}
		want(t, out, "usage.prompt_tokens", 30)
		want(t, out, "usage.total_tokens", 30)
		if got := e.engine("emb").Embeds(); len(got) != 4 || len(got[0].Input) != 3 || len(got[3].Input) != 1 {
			t.Fatalf("%d engine requests", len(got))
		}
	})
	t.Run("a model with max_concurrency runs batches in parallel and still keeps the order", func(t *testing.T) {
		resp, out := e.embed("emb2", `"input":`+numbered(40))
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		for i, d := range jget(t, out, "data").([]any) {
			if int(d.(map[string]any)["index"].(float64)) != i {
				t.Fatalf("index %d at %d", int(d.(map[string]any)["index"].(float64)), i)
			}
		}
		if n := len(e.engine("emb2").Embeds()); n != 5 {
			t.Fatalf("%d engine requests", n)
		}
	})
	t.Run("an engine failure fails the whole request", func(t *testing.T) {
		resp, out := e.embed("emb", `"input":`+numbered(10)+`,"dimensions":99`)
		if resp.StatusCode != 400 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
	})
	t.Run("the gateway limit refuses before the engine", func(t *testing.T) {
		small := newModalEnv(t, nil, func(c *config.Config) { c.Modalities.MaxItems = 5 }, 0)
		resp, out := small.embed("emb", `"input":`+numbered(6))
		if resp.StatusCode != 400 || errCode(t, out) != "too_many_items" || small.started("emb") != 0 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		if resp, out := small.embed("emb", `"input":`+numbered(5)); resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
	})
}

func TestRerankIsSplitAndMergedBeforeSortingAndTopN(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	docs := []string{"a", "bb", "ccc", "dddd", "eeeee", "ffffff", "ggggggg"}
	quoted := make([]string, len(docs))
	for i, d := range docs {
		quoted[i] = fmt.Sprintf("%q", d)
	}
	list := "[" + strings.Join(quoted, ",") + "]"
	full, out := e.post("/v1/rerank", `{"model":"rr","query":"q","documents":`+list+`}`)
	if full.StatusCode != 200 {
		t.Fatalf("%d %s", full.StatusCode, out)
	}
	if n := len(e.engine("rr").Reranks()); n != 3 {
		t.Fatalf("%d engine requests for 7 documents at 3 per request", n)
	}
	results := jget(t, out, "results").([]any)
	if len(results) != 7 {
		t.Fatalf("%d results", len(results))
	}
	prev := 2.0
	seen := map[int]bool{}
	for _, r := range results {
		row := r.(map[string]any)
		idx, score := int(row["index"].(float64)), row["relevance_score"].(float64)
		// the fake engine scores a document by its length: (len x 37 mod 100) / 100
		if want := float64(len(docs[idx])*37%100) / 100; score != want || score > prev || seen[idx] {
			t.Fatalf("index %d score %v (want %v), previous %v", idx, score, want, prev)
		}
		prev, seen[idx] = score, true
	}
	_, top := e.post("/v1/rerank", `{"model":"rr","query":"q","top_n":2,"documents":`+list+`}`)
	if got := jget(t, top, "results").([]any); len(got) != 2 ||
		got[0].(map[string]any)["index"] != results[0].(map[string]any)["index"] || got[1].(map[string]any)["index"] != results[1].(map[string]any)["index"] {
		t.Fatalf("top_n is applied after the merge: %s", top)
	}
	want(t, out, "usage.prompt_tokens", 21)
}
