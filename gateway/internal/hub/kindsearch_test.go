package hub

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"
)

func kindRepo(h *fakeHub, id, pipeline string, downloads int64, tags ...string) *fakeRepo {
	return h.add(&fakeRepo{id: id, pipeline: pipeline, library: "mlx", tags: append([]string{"mlx"}, tags...), downloads: downloads,
		files: map[string]*fakeFile{"model.safetensors": {data: payload(1, 10), lfs: true}}})
}

func searchIDs(t *testing.T, cat *Catalog, req SearchRequest) ([]string, *string) {
	t.Helper()
	res, err := cat.Search(context.Background(), req)
	if err != nil {
		t.Fatalf("search %+v: %v", req, err)
	}
	ids := make([]string, len(res.Results))
	for i, e := range res.Results {
		ids[i] = e.ID
	}
	return ids, res.NextCursor
}

func TestSearchKindCoversEveryTaskTagOfTheKind(t *testing.T) {
	h := newFakeHub(t)
	kindRepo(h, "a/fe", "feature-extraction", 100)
	kindRepo(h, "a/ss", "sentence-similarity", 300)
	kindRepo(h, "a/rank", "text-ranking", 50)
	kindRepo(h, "a/clf-reranker", "text-classification", 40, "reranker")
	kindRepo(h, "a/clf-plain", "text-classification", 400)
	kindRepo(h, "a/tts", "text-to-speech", 20)
	kindRepo(h, "a/audio", "text-to-audio", 60)
	kindRepo(h, "a/vlm", "image-text-to-text", 10)
	kindRepo(h, "a/caption", "image-to-text", 70)
	kindRepo(h, "a/chat", "text-generation", 500)
	cat := testCatalog(t, h, "", nil, nil)
	for kind, want := range map[string][]string{
		"embedding": {"a/ss", "a/fe"},
		"rerank":    {"a/rank", "a/clf-reranker"},
		"tts":       {"a/audio", "a/tts"},
		"vision":    {"a/caption", "a/vlm"},
		"chat":      {"a/chat"},
	} {
		got, next := searchIDs(t, cat, SearchRequest{Kind: kind, Format: "mlx"})
		if !slices.Equal(got, want) || next != nil {
			t.Errorf("kind %s: %v (next %v), want %v", kind, got, next, want)
		}
	}
}

func TestSearchKindMergesBranchesAcrossPages(t *testing.T) {
	h := newFakeHub(t)
	for id, d := range map[string]int64{"a/fe1": 500, "a/fe2": 300, "a/fe3": 100} {
		kindRepo(h, id, "feature-extraction", d)
	}
	for id, d := range map[string]int64{"a/ss1": 400, "a/ss2": 200} {
		kindRepo(h, id, "sentence-similarity", d)
	}
	cat := testCatalog(t, h, "", nil, nil)
	var all []string
	cursor := ""
	for page := 0; page < 10; page++ {
		ids, next := searchIDs(t, cat, SearchRequest{Kind: "embedding", Limit: 2, Cursor: cursor})
		if len(ids) > 2 {
			t.Fatalf("page %d holds %d results, limit is 2", page, len(ids))
		}
		all = append(all, ids...)
		if next == nil {
			break
		}
		cursor = *next
	}
	want := []string{"a/fe1", "a/ss1", "a/fe2", "a/ss2", "a/fe3"}
	if !slices.Equal(all, want) {
		t.Fatalf("pages gave %v, want %v", all, want)
	}
}

func TestSearchKindDropsEntriesOfAnotherKind(t *testing.T) {
	h := newFakeHub(t)
	kindRepo(h, "a/Qwen3-Embedding-0.6B", "text-generation", 900)
	kindRepo(h, "a/Qwen3-Reranker-0.6B", "text-generation", 800)
	kindRepo(h, "a/Qwen3-0.6B", "text-generation", 100)
	cat := testCatalog(t, h, "", nil, nil)
	if got, _ := searchIDs(t, cat, SearchRequest{Kind: "chat"}); !slices.Equal(got, []string{"a/Qwen3-0.6B"}) {
		t.Fatalf("a chat search lists models the gateway classifies as embedding or rerank: %v", got)
	}
}

func TestSearchKindWithQueryAndFormat(t *testing.T) {
	h := newFakeHub(t)
	kindRepo(h, "a/bge-fe", "feature-extraction", 10)
	kindRepo(h, "a/bge-ss", "sentence-similarity", 20)
	kindRepo(h, "a/other-ss", "sentence-similarity", 30)
	h.add(&fakeRepo{id: "a/bge-gguf", pipeline: "sentence-similarity", tags: []string{"gguf"}, downloads: 40, files: map[string]*fakeFile{"m.gguf": {data: payload(2, 10), lfs: true}}})
	cat := testCatalog(t, h, "", nil, nil)
	if got, _ := searchIDs(t, cat, SearchRequest{Kind: "embedding", Query: "bge", Format: "mlx"}); !slices.Equal(got, []string{"a/bge-ss", "a/bge-fe"}) {
		t.Fatalf("got %v", got)
	}
}

func TestSearchKindCursorOfAnotherSearchIsRefused(t *testing.T) {
	cat := testCatalog(t, newFakeHub(t), "", nil, nil)
	for _, cursor := range []string{"!!!", "e30", "eyJiIjpbe31dfQ"} {
		_, err := cat.Search(context.Background(), SearchRequest{Kind: "embedding", Cursor: cursor})
		var re *RequestError
		if !errors.As(err, &re) || re.Field != "cursor" {
			t.Errorf("cursor %q: %v", cursor, err)
		}
	}
}

func TestKindOfReadsTagsWhenTheCardHasNoPipelineTag(t *testing.T) {
	for _, tc := range []struct {
		name string
		r    RepoInfo
		want string
	}{
		{"reranker tag", RepoInfo{ID: "x/bge-m3-ish", PipelineTag: "text-classification", Tags: []string{"reranker"}}, "rerank"},
		{"reranker tag over generation", RepoInfo{ID: "x/m", PipelineTag: "text-generation", Tags: []string{"reranker"}}, "rerank"},
		{"task from tags", RepoInfo{ID: "x/m", Tags: []string{"mlx", "automatic-speech-recognition"}}, "asr"},
		{"embedding task from tags", RepoInfo{ID: "x/m", Tags: []string{"sentence-similarity"}}, "embedding"},
		{"pipeline tag wins", RepoInfo{ID: "x/m", PipelineTag: "text-to-speech", Tags: []string{"text-generation"}}, "tts"},
		{"nothing", RepoInfo{ID: "x/m", Tags: []string{"mlx"}}, "unknown"},
	} {
		if got := KindOf(tc.r); got != tc.want {
			t.Errorf("%s: %s, want %s", tc.name, got, tc.want)
		}
	}
}

func TestBetterOrdersBySortKey(t *testing.T) {
	old, fresh := time.Unix(1000, 0), time.Unix(2000, 0)
	a := RepoInfo{ID: "a", Downloads: 5, Likes: 1, LastModified: old, CreatedAt: fresh, TrendingScore: 1}
	b := RepoInfo{ID: "b", Downloads: 3, Likes: 9, LastModified: fresh, CreatedAt: old, TrendingScore: 2}
	for key, aFirst := range map[string]bool{"downloads": true, "likes": false, "lastModified": false, "createdAt": true, "trendingScore": false} {
		if got := better(a, b, key); got != aFirst {
			t.Errorf("%s: better(a, b) = %v, want %v", key, got, aFirst)
		}
		if got := better(b, a, key); got == aFirst {
			t.Errorf("%s: better(b, a) = %v", key, got)
		}
	}
	if !better(RepoInfo{ID: "a", Downloads: 1}, RepoInfo{ID: "b", Downloads: 1}, "downloads") {
		t.Error("ties must break by id")
	}
}

func TestSearchFormatOnlyListsRepositoriesOfThatFormat(t *testing.T) {
	h := newFakeHub(t)
	kindRepo(h, "a/plain-mlx", "text-generation", 10)
	// Tagged mlx and holding GGUF files: the gateway classifies it gguf, so an mlx search must not list it.
	h.add(&fakeRepo{id: "a/both", pipeline: "text-generation", tags: []string{"mlx", "gguf"}, downloads: 99,
		files: map[string]*fakeFile{"m-Q4_K_M.gguf": {data: payload(2, 10), lfs: true}}})
	cat := testCatalog(t, h, "", nil, nil)
	for format, want := range map[string][]string{"mlx": {"a/plain-mlx"}, "gguf": {"a/both"}} {
		for _, kind := range []string{"", "chat"} {
			got, _ := searchIDs(t, cat, SearchRequest{Format: format, Kind: kind})
			if !slices.Equal(got, want) {
				t.Errorf("format %s kind %q: %v, want %v", format, kind, got, want)
			}
		}
	}
}

func TestDownloadsDiskReportsTheRuleItEnforces(t *testing.T) {
	e := newTestEnv(t, func(o *DownloadOptions) { o.MinFree = 5 })
	e.free.Store(1000)
	st, err := e.dl.Disk()
	if err != nil || st != (DiskStatus{FreeBytes: 1000, MinFreeBytes: 5}) {
		t.Fatalf("%+v %v", st, err)
	}
}

func supportSeed(h *fakeHub) {
	kindRepo(h, "mlx-community/chat-4bit", "text-generation", 90)
	h.add(&fakeRepo{id: "ggml-org/chat-GGUF", pipeline: "text-generation", library: "gguf", tags: []string{"gguf"}, downloads: 80,
		files: map[string]*fakeFile{"chat-Q4_K_M.gguf": {data: payload(2, 10), lfs: true}}})
	h.add(&fakeRepo{id: "Systran/faster-whisper-tiny", pipeline: "automatic-speech-recognition", library: "ctranslate2", tags: []string{"ctranslate2"}, downloads: 70,
		files: map[string]*fakeFile{"model.bin": {data: payload(3, 10), lfs: true}, "vocabulary.json": {data: []byte("{}")}}})
	h.add(&fakeRepo{id: "ggerganov/whisper-base", pipeline: "automatic-speech-recognition", tags: []string{"ggml"}, downloads: 60,
		files: map[string]*fakeFile{"ggml-base.bin": {data: payload(4, 10), lfs: true}}})
	// Not runnable: no MLX or GGUF weights, or no known task.
	h.add(&fakeRepo{id: "openai/clip-vit-base-patch32", pipeline: "zero-shot-image-classification", library: "transformers", downloads: 1000,
		files: map[string]*fakeFile{"model.safetensors": {data: payload(5, 10), lfs: true}}})
	h.add(&fakeRepo{id: "google-t5/t5-small", pipeline: "text2text-generation", library: "transformers", downloads: 900,
		files: map[string]*fakeFile{"model.safetensors": {data: payload(6, 10), lfs: true}}})
	h.add(&fakeRepo{id: "facebook/wav2vec2-base", pipeline: "automatic-speech-recognition", library: "transformers", downloads: 800,
		files: map[string]*fakeFile{"model.safetensors": {data: payload(7, 10), lfs: true}}})
	h.add(&fakeRepo{id: "mlx-community/mystery-4bit", pipeline: "zero-shot-image-classification", library: "mlx", tags: []string{"mlx"}, downloads: 50,
		files: map[string]*fakeFile{"model.safetensors": {data: payload(8, 10), lfs: true}}})
}

func TestSearchListsOnlySupportedRepositoriesByDefault(t *testing.T) {
	h := newFakeHub(t)
	supportSeed(h)
	cat := testCatalog(t, h, "", nil, nil)
	ids, _ := searchIDs(t, cat, SearchRequest{})
	if want := []string{"mlx-community/chat-4bit", "ggml-org/chat-GGUF", "Systran/faster-whisper-tiny", "ggerganov/whisper-base"}; !slices.Equal(ids, want) {
		t.Errorf("default: %v, want %v", ids, want)
	}
	ids, _ = searchIDs(t, cat, SearchRequest{Kind: "asr"})
	if want := []string{"Systran/faster-whisper-tiny", "ggerganov/whisper-base"}; !slices.Equal(ids, want) {
		t.Errorf("asr: %v, want %v", ids, want)
	}
	ids, _ = searchIDs(t, cat, SearchRequest{Kind: "chat", Format: "gguf"})
	if want := []string{"ggml-org/chat-GGUF"}; !slices.Equal(ids, want) {
		t.Errorf("chat gguf: %v, want %v", ids, want)
	}
}

func TestSearchCanIncludeUnsupportedRepositoriesAndSaysWhy(t *testing.T) {
	h := newFakeHub(t)
	supportSeed(h)
	cat := testCatalog(t, h, "", nil, nil)
	res, err := cat.Search(context.Background(), SearchRequest{IncludeUnsupported: true, Sizes: true})
	if err != nil || len(res.Results) != 8 {
		t.Fatalf("%d results, %v", len(res.Results), err)
	}
	reasons := map[string]string{}
	for _, e := range res.Results {
		if e.Supported != (e.UnsupportedReason == nil) {
			t.Errorf("%s: supported %v with reason %v", e.ID, e.Supported, e.UnsupportedReason)
		}
		if e.UnsupportedReason != nil {
			reasons[e.ID] = *e.UnsupportedReason
		}
	}
	if len(reasons) != 4 || reasons["facebook/wav2vec2-base"] == "" || reasons["openai/clip-vit-base-patch32"] == "" || reasons["google-t5/t5-small"] != "not an MLX or GGUF model" ||
		!strings.Contains(reasons["mlx-community/mystery-4bit"], "kind") {
		t.Errorf("reasons: %v", reasons)
	}
	for _, e := range res.Results {
		if (e.ID == "Systran/faster-whisper-tiny" || e.ID == "ggerganov/whisper-base") && (!e.Supported || e.Format != FormatOther) {
			t.Errorf("%s: %+v", e.ID, e)
		}
	}
}

func TestSupportedSearchPagesThroughEveryRuntimeWithoutGaps(t *testing.T) {
	h := newFakeHub(t)
	supportSeed(h)
	for i := range 6 {
		kindRepo(h, fmt.Sprintf("mlx-community/extra-%d", i), "text-generation", int64(500+i))
	}
	cat := testCatalog(t, h, "", nil, nil)
	var got []string
	cursor := ""
	for page := 0; page < 20; page++ {
		res, err := cat.Search(context.Background(), SearchRequest{Limit: 3, Cursor: cursor})
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range res.Results {
			if !e.Supported {
				t.Errorf("unsupported %s listed", e.ID)
			}
			got = append(got, e.ID)
		}
		if res.NextCursor == nil {
			break
		}
		cursor = *res.NextCursor
	}
	if len(got) != 10 || len(slices.Compact(slices.Sorted(slices.Values(got)))) != 10 {
		t.Fatalf("%d results: %v", len(got), got)
	}
	if !slices.IsSortedFunc(got, func(a, b string) int { return cmp.Compare(downloadsOf(h, b), downloadsOf(h, a)) }) {
		t.Errorf("not in download order: %v", got)
	}
}

func downloadsOf(h *fakeHub, id string) int64 {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.repos[id].downloads
}

func TestSupportOfByRuntime(t *testing.T) {
	cases := []struct {
		name string
		repo RepoInfo
		kind string
		ok   bool
	}{
		{"mlx chat", RepoInfo{ID: "a/b", PipelineTag: "text-generation", Tags: []string{"mlx"}}, "", true},
		{"mlx tts", RepoInfo{ID: "a/b", PipelineTag: "text-to-speech", Library: "mlx"}, "", true},
		{"gguf chat", RepoInfo{ID: "a/b", PipelineTag: "text-generation", Tags: []string{"gguf"}}, "", true},
		{"mlx separation", RepoInfo{ID: "a/b", PipelineTag: "audio-to-audio", Tags: []string{"mlx"}}, "", true},
		{"gguf separation", RepoInfo{ID: "a/b", PipelineTag: "audio-to-audio", Tags: []string{"gguf"}}, "", false},
		{"gguf image", RepoInfo{ID: "a/b", PipelineTag: "text-to-image", Tags: []string{"gguf"}}, "", false},
		{"ctranslate2 by files", RepoInfo{ID: "a/b", PipelineTag: "automatic-speech-recognition", Files: []RepoFile{{Path: "model.bin"}, {Path: "vocabulary.json"}}}, "", true},
		{"model.bin alone", RepoInfo{ID: "a/b", PipelineTag: "automatic-speech-recognition", Files: []RepoFile{{Path: "model.bin"}}}, "", false},
		{"whisper.cpp by files", RepoInfo{ID: "a/b", PipelineTag: "automatic-speech-recognition", Files: []RepoFile{{Path: "ggml-base.en.bin"}}}, "", true},
		{"ggml file in a subfolder", RepoInfo{ID: "a/b", PipelineTag: "automatic-speech-recognition", Files: []RepoFile{{Path: "x/ggml-base.bin"}}}, "", false},
		{"ctranslate2 chat", RepoInfo{ID: "a/b", PipelineTag: "text-generation", Tags: []string{"ctranslate2"}}, "", false},
		{"transformers weights", RepoInfo{ID: "a/b", PipelineTag: "text-generation", Library: "transformers"}, "", false},
		{"unknown task", RepoInfo{ID: "a/b", Tags: []string{"mlx"}}, "", false},
		{"curated kind wins", RepoInfo{ID: "a/b", Tags: []string{"mlx"}}, "chat", true},
	}
	for _, c := range cases {
		got := SupportOf(c.repo, c.kind)
		if got.OK != c.ok || got.OK != (got.Reason == "") {
			t.Errorf("%s: %+v, want ok=%v", c.name, got, c.ok)
		}
	}
}

func TestDownloadOfAnUnsupportedRepositoryNeedsExplicitPermission(t *testing.T) {
	e := newTestEnv(t)
	supportSeed(e.hub)
	_, err := e.startErr("google-t5/t5-small")
	if !errors.Is(err, ErrUnsupportedModel) || !strings.Contains(err.Error(), "not an MLX or GGUF model") || !strings.Contains(err.Error(), "allow_unsupported") {
		t.Fatalf("err = %v", err)
	}
	if v := e.start("google-t5/t5-small", func(r *StartRequest) { r.AllowUnsupported = true }); v.State == "" {
		t.Fatalf("explicit permission: %+v", v)
	}
	if v := e.start("mlx-community/chat-4bit"); v.State == "" {
		t.Fatalf("supported: %+v", v)
	}
}

func TestDownloadOfACuratedRepositoryNeedsNoPermission(t *testing.T) {
	e := newTestEnv(t, func(o *DownloadOptions) {
		o.CuratedKind = func(repo string) string {
			if repo == "mlx-community/mystery-4bit" {
				return "chat"
			}
			return ""
		}
	})
	supportSeed(e.hub)
	if v := e.start("mlx-community/mystery-4bit"); v.State == "" {
		t.Fatalf("%+v", v)
	}
}
