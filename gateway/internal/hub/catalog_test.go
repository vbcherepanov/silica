package hub

import (
	"context"
	"errors"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"os"
	"path/filepath"
	"testing"
	"time"
)

const testLimit = 8 << 30

func testCatalog(t *testing.T, h *fakeHub, root string, ids []string, featured []FeaturedSpec) *Catalog {
	t.Helper()
	c := testClient(t, h.URL(), nil)
	return NewCatalog(c, fakeHost{limit: testLimit, ids: ids}, CatalogOptions{
		CacheTTL: time.Minute, CacheEntries: 64, EnrichConcurrency: 3, ModelsRoot: root, Featured: featured,
	})
}

func seedCatalog(h *fakeHub) {
	h.smallRepo("mlx-community/Qwen3-0.6B-4bit", 300_000).downloads = 900
	h.smallRepo("mlx-community/Qwen3-1.7B-4bit", 900_000).downloads = 800
	big := h.smallRepo("mlx-community/Huge-70B-4bit", 100)
	big.files["model.safetensors"] = &fakeFile{data: payload(1, 100), lfs: true}
	h.add(&fakeRepo{id: "Qwen/Qwen3-8B-GGUF", tags: []string{"gguf"}, downloads: 500, files: map[string]*fakeFile{
		"README.md":            {data: []byte("r")},
		"Qwen3-8B-Q4_K_M.gguf": {data: payload(2, 4000), lfs: true},
		"Qwen3-8B-Q8_0.gguf":   {data: payload(3, 8000), lfs: true},
	}})
	h.add(&fakeRepo{id: "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ", pipeline: "text-generation", library: "mlx", tags: []string{"mlx", "4-bit"}, downloads: 50,
		files: map[string]*fakeFile{"model.safetensors": {data: payload(5, 2000), lfs: true}}})
}

func TestCatalogSearchBuildsEntries(t *testing.T) {
	h := newFakeHub(t)
	seedCatalog(h)
	root := t.TempDir()
	cat := testCatalog(t, h, root, []string{"Qwen3-0.6B-4bit"}, nil)
	res, err := cat.Search(context.Background(), SearchRequest{Query: "qwen3", Sizes: true})
	if err != nil {
		t.Fatal(err)
	}
	if !res.SizesComplete || res.NextCursor != nil || len(res.Results) != 4 {
		t.Fatalf("response %+v", res)
	}
	byID := map[string]Entry{}
	for _, e := range res.Results {
		byID[e.ID] = e
	}
	e := byID["mlx-community/Qwen3-0.6B-4bit"]
	if e.Kind != "chat" || e.Format != FormatMLX || e.Quantization == nil || *e.Quantization != "4-bit" || e.Downloads != 900 || e.Likes != 7 ||
		e.License == nil || *e.License != "apache-2.0" || e.Gated || e.Author != "mlx-community" || e.Name != "Qwen3-0.6B-4bit" || e.LastModified == nil {
		t.Fatalf("entry %+v", e)
	}
	if e.SizeBytes == nil || *e.SizeBytes != 300_018 || e.WeightsBytes == nil || *e.WeightsBytes != 300_000 {
		t.Fatalf("sizes %v %v", e.SizeBytes, e.WeightsBytes)
	}
	if e.Fit.Verdict != FitFits || e.Fit.FootprintBytes == nil || e.Fit.LimitBytes != testLimit {
		t.Fatalf("fit %+v", e.Fit)
	}
	if !e.Installed || e.InstalledAs == nil || *e.InstalledAs != "Qwen3-0.6B-4bit" {
		t.Fatalf("installed %v %v", e.Installed, e.InstalledAs)
	}
	if other := byID["mlx-community/Qwen3-1.7B-4bit"]; other.Installed || other.InstalledAs != nil {
		t.Fatalf("not installed: %+v", other)
	}
	g := byID["Qwen/Qwen3-8B-GGUF"]
	if g.Format != FormatGGUF || g.VariantCount != 2 || g.SizeBytes != nil || g.Fit.Verdict != FitUnknown || g.Fit.FootprintBytes != nil {
		t.Fatalf("multi-variant gguf %+v", g)
	}
	if emb := byID["mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ"]; emb.Kind != "embedding" {
		t.Fatalf("embedding kind %q", emb.Kind)
	}
}

func TestCatalogFitVerdictExceedsLimit(t *testing.T) {
	h := newFakeHub(t)
	huge := h.smallRepo("acme/huge", 1)
	huge.files["model.safetensors"] = &fakeFile{data: []byte("x"), lfs: true}
	cat := testCatalog(t, h, "", nil, nil)
	cat.host = fakeHost{limit: 1 << 20}
	res, err := cat.Search(context.Background(), SearchRequest{Query: "huge", Sizes: true})
	if err != nil || len(res.Results) != 1 {
		t.Fatalf("%+v %v", res, err)
	}
	if v := res.Results[0].Fit.Verdict; v != FitExceeds {
		t.Fatalf("verdict %q (footprint %v)", v, res.Results[0].Fit.FootprintBytes)
	}
}

func TestCatalogFitVerdictFitsAfterUnloading(t *testing.T) {
	h := newFakeHub(t)
	repo := h.smallRepo("acme/mid", 1)
	repo.files["model.safetensors"] = &fakeFile{data: []byte("x"), lfs: true}
	cat := testCatalog(t, h, "", nil, nil)
	est := fakeHost{limit: 1 << 30}.EstimateFit("chat", 1, models.KVCost{}, 0)
	// The limit holds the model; the memory free now does not.
	cat.host = fakeHost{limit: est.FootprintBytes + 1, free: est.FootprintBytes - 1}
	res, err := cat.Search(context.Background(), SearchRequest{Query: "mid", Sizes: true})
	if err != nil || len(res.Results) != 1 {
		t.Fatalf("%+v %v", res, err)
	}
	f := res.Results[0].Fit
	if f.Verdict != FitAfterUnloading || f.FreeBytes != est.FootprintBytes-1 || f.LimitBytes != est.FootprintBytes+1 || f.FootprintBytes == nil || *f.FootprintBytes != est.FootprintBytes {
		t.Fatalf("fit %+v", f)
	}
	cat.host = fakeHost{limit: est.FootprintBytes + 1, free: est.FootprintBytes}
	cat.Purge()
	res, err = cat.Search(context.Background(), SearchRequest{Query: "mid", Sizes: true})
	if err != nil || res.Results[0].Fit.Verdict != FitFits {
		t.Fatalf("free memory covers the footprint: %+v %v", res, err)
	}
	cat.host = fakeHost{limit: est.FootprintBytes - 1, free: est.FootprintBytes - 1}
	res, err = cat.Search(context.Background(), SearchRequest{Query: "mid", Sizes: true})
	if err != nil || res.Results[0].Fit.Verdict != FitExceeds {
		t.Fatalf("over the limit: %+v %v", res, err)
	}
}

func TestCatalogSearchFiltersSortsAndPaginates(t *testing.T) {
	h := newFakeHub(t)
	seedCatalog(h)
	cat := testCatalog(t, h, "", nil, nil)
	ctx := context.Background()
	res, err := cat.Search(ctx, SearchRequest{Query: "qwen", Format: "mlx", Limit: 2})
	if err != nil || len(res.Results) != 2 || res.NextCursor == nil || res.SizesComplete {
		t.Fatalf("page 1 %+v %v", res, err)
	}
	if res.Results[0].SizeBytes != nil {
		t.Fatal("sizes requested off but present")
	}
	next, err := cat.Search(ctx, SearchRequest{Query: "qwen", Format: "mlx", Limit: 2, Cursor: *res.NextCursor})
	if err != nil || len(next.Results) != 1 || next.NextCursor != nil {
		t.Fatalf("page 2 %+v %v", next, err)
	}
	gg, err := cat.Search(ctx, SearchRequest{Format: "gguf"})
	if err != nil || len(gg.Results) != 1 || gg.Results[0].Format != FormatGGUF {
		t.Fatalf("gguf filter %+v %v", gg, err)
	}
	ch, err := cat.Search(ctx, SearchRequest{Kind: "vision"})
	if err != nil || len(ch.Results) != 0 {
		t.Fatalf("kind filter %+v %v", ch, err)
	}
	by, err := cat.Search(ctx, SearchRequest{Author: "Qwen"})
	if err != nil || len(by.Results) != 1 {
		t.Fatalf("author filter %+v %v", by, err)
	}
}

func TestCatalogSearchValidation(t *testing.T) {
	cat := testCatalog(t, newFakeHub(t), "", nil, nil)
	for name, req := range map[string]SearchRequest{
		"kind":   {Kind: "poetry"},
		"format": {Format: "onnx"},
		"sort":   {Sort: "random"},
		"limit":  {Limit: MaxSearchLimit + 1},
		"author": {Author: "a b"},
		"query":  {Query: string(make([]byte, maxQueryText+1))},
	} {
		_, err := cat.Search(context.Background(), req)
		var re *RequestError
		if !errors.As(err, &re) {
			t.Errorf("%s: err = %v", name, err)
		}
	}
}

func TestCatalogCachesAnswers(t *testing.T) {
	h := newFakeHub(t)
	seedCatalog(h)
	cat := testCatalog(t, h, "", nil, nil)
	ctx := context.Background()
	for range 3 {
		if _, err := cat.Search(ctx, SearchRequest{Query: "qwen", Sizes: true}); err != nil {
			t.Fatal(err)
		}
	}
	feeds := len(formatFilters("")) // a supported-only search is one hub query per runtime
	if n := h.hitCount("api/models"); n != feeds {
		t.Fatalf("search requests %d, want %d", n, feeds)
	}
	if n := h.hitCount("api/revision/mlx-community/Qwen3-0.6B-4bit"); n != 1 {
		t.Fatalf("info requests %d, want 1", n)
	}
	cat.Purge()
	if _, err := cat.Search(ctx, SearchRequest{Query: "qwen"}); err != nil {
		t.Fatal(err)
	}
	if n := h.hitCount("api/models"); n != 2*feeds {
		t.Fatalf("search requests after purge %d", n)
	}
}

func TestCatalogDegradesWhenEnrichmentFails(t *testing.T) {
	h := newFakeHub(t)
	seedCatalog(h)
	cat := testCatalog(t, h, "", nil, nil)
	h.mu.Lock()
	delete(h.repos, "mlx-community/Qwen3-1.7B-4bit")
	h.mu.Unlock()
	// the search still lists it (stale index), but the size lookup answers 404
	h.add(&fakeRepo{id: "mlx-community/ghost-4bit"})
	res, err := cat.Search(context.Background(), SearchRequest{Query: "mlx-community", Sizes: true})
	if err != nil || len(res.Results) == 0 {
		t.Fatalf("%+v %v", res, err)
	}
}

func TestCatalogDetailListsFilesAndVariants(t *testing.T) {
	h := newFakeHub(t)
	seedCatalog(h)
	cat := testCatalog(t, h, "", nil, nil)
	d, err := cat.Detail(context.Background(), "Qwen/Qwen3-8B-GGUF", "")
	if err != nil {
		t.Fatal(err)
	}
	if d.Revision != "main" || d.Commit != testCommit || len(d.Files) != 3 || len(d.Variants) != 2 {
		t.Fatalf("detail %+v", d)
	}
	v := d.Variants[0]
	if v.ID != "Q4_K_M" || v.SizeBytes != 4001 || v.WeightsBytes != 4000 || len(v.Files) != 1 || v.Fit.Verdict != FitFits {
		t.Fatalf("variant %+v", v)
	}
	var lfs *FileView
	for i := range d.Files {
		if d.Files[i].LFS {
			lfs = &d.Files[i]
		}
	}
	if lfs == nil || lfs.SHA256 == nil || len(*lfs.SHA256) != 64 {
		t.Fatalf("lfs file %+v", lfs)
	}
	if _, err := cat.Detail(context.Background(), "nope/none", ""); !errors.Is(err, ErrNotFound) {
		t.Fatalf("missing: %v", err)
	}
	if _, err := cat.Detail(context.Background(), "bad", ""); err == nil {
		t.Fatal("invalid id accepted")
	}
	plain, err := cat.Detail(context.Background(), "mlx-community/Qwen3-0.6B-4bit", "")
	if err != nil || len(plain.Variants) != 0 || plain.SizeBytes == nil {
		t.Fatalf("plain detail %+v %v", plain, err)
	}
}

func TestFeaturedEnrichesAndDegradesOffline(t *testing.T) {
	h := newFakeHub(t)
	seedCatalog(h)
	specs := []FeaturedSpec{
		{Repo: "mlx-community/Qwen3-0.6B-4bit", Kind: "chat", Note: "smallest chat model"},
		{Repo: "Qwen/Qwen3-8B-GGUF", Kind: "chat", Note: "GGUF path", Variant: "Q4_K_M"},
		{Repo: "gone/missing", Kind: "tts", Note: "not on the hub"},
	}
	cat := testCatalog(t, h, "", nil, specs)
	got := cat.Featured(context.Background())
	if got.Offline || len(got.Models) != 3 {
		t.Fatalf("%+v", got)
	}
	a, b, c := got.Models[0], got.Models[1], got.Models[2]
	if !a.Live || a.Note != "smallest chat model" || a.SizeBytes == nil || a.Fit.Verdict != FitFits {
		t.Fatalf("live entry %+v", a)
	}
	if !b.Live || b.Variant != "Q4_K_M" || b.SizeBytes == nil || *b.SizeBytes != 4001 || b.VariantCount != 0 {
		t.Fatalf("variant entry %+v", b)
	}
	if c.Live || c.Kind != "tts" || c.Fit.Verdict != FitUnknown || c.Files == nil {
		t.Fatalf("missing entry %+v", c)
	}

	h.srv.Close()
	cold := testCatalog(t, h, "", nil, specs)
	off := cold.Featured(context.Background())
	if !off.Offline || len(off.Models) != 3 || off.Models[0].Live || off.Models[0].Note != "smallest chat model" || off.Models[0].Name != "Qwen3-0.6B-4bit" {
		t.Fatalf("offline %+v", off)
	}
	warm := cat.Featured(context.Background())
	if !warm.Models[0].Live {
		t.Fatal("a warm cache must keep serving while the hub is down")
	}
}

func TestInstalledDetectionUsesMarkerAndRegistry(t *testing.T) {
	h := newFakeHub(t)
	seedCatalog(h)
	root := t.TempDir()
	dir := filepath.Join(root, "my-renamed-copy")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, markerFileName), []byte(`{"repo":"mlx-community/Qwen3-1.7B-4bit","revision":"main","commit":"c","files":[]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, ".silica-hub", "dl_x"), 0o755); err != nil {
		t.Fatal(err)
	}
	cat := testCatalog(t, h, root, nil, nil)
	res, err := cat.Search(context.Background(), SearchRequest{Query: "Qwen3-1.7B"})
	if err != nil || len(res.Results) != 1 {
		t.Fatalf("%+v %v", res, err)
	}
	if e := res.Results[0]; !e.Installed || e.InstalledAs == nil || *e.InstalledAs != "my-renamed-copy" {
		t.Fatalf("marker detection %+v", e)
	}
}

func TestEmbeddedFeaturedListIsValid(t *testing.T) {
	specs, err := LoadFeatured()
	if err != nil {
		t.Fatal(err)
	}
	if len(specs) == 0 {
		t.Fatal("the embedded featured list is empty")
	}
}

func TestParseFeaturedRejectsBadData(t *testing.T) {
	for name, raw := range map[string]string{
		"unknown field": `{"version":1,"models":[{"repo":"a/b","kind":"chat","note":"n","extra":1}]}`,
		"bad repo":      `{"version":1,"models":[{"repo":"ab","kind":"chat","note":"n"}]}`,
		"bad kind":      `{"version":1,"models":[{"repo":"a/b","kind":"poem","note":"n"}]}`,
		"no note":       `{"version":1,"models":[{"repo":"a/b","kind":"chat","note":""}]}`,
		"duplicate":     `{"version":1,"models":[{"repo":"a/b","kind":"chat","note":"n"},{"repo":"a/b","kind":"chat","note":"n"}]}`,
	} {
		if _, err := parseFeatured([]byte(raw)); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	if _, err := parseFeatured([]byte(`{"version":1,"models":[{"repo":"a/b","kind":"chat","note":"n","files":["x"]},{"repo":"a/b","kind":"chat","note":"n","files":["y"]}]}`)); err != nil {
		t.Fatalf("same repo with different files: %v", err)
	}
}

func TestCatalogEstimatesTheKVBudgetFromTheRepositoryConfig(t *testing.T) {
	const cfg = `{"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"max_position_embeddings":40960}`
	h := newFakeHub(t)
	h.add(&fakeRepo{id: "mlx-community/Qwen3-0.6B-4bit", pipeline: "text-generation", library: "mlx", tags: []string{"mlx"},
		files: map[string]*fakeFile{"model.safetensors": {data: payload(1, 335), lfs: true}, "config.json": {data: []byte(cfg)}}})
	h.add(&fakeRepo{id: "mlx-community/no-config", pipeline: "text-generation", library: "mlx", tags: []string{"mlx"},
		files: map[string]*fakeFile{"model.safetensors": {data: payload(1, 335), lfs: true}}})
	cat := testCatalog(t, h, "", nil, nil)
	cat.host = fakeHost{limit: 44 << 30}
	cost, maxLen := models.ParseKV([]byte(cfg))
	want := models.Footprint(335, models.KVBudgetFor(cost, 0, maxLen, 44<<30))
	res, err := cat.Search(context.Background(), SearchRequest{Query: "Qwen3", Sizes: true})
	if err != nil || len(res.Results) != 1 || res.Results[0].Fit.FootprintBytes == nil || *res.Results[0].Fit.FootprintBytes != want {
		t.Fatalf("search: %+v %v, want footprint %d", res, err, want)
	}
	d, err := cat.Detail(context.Background(), "mlx-community/Qwen3-0.6B-4bit", "")
	if err != nil || d.Fit.FootprintBytes == nil || *d.Fit.FootprintBytes != want {
		t.Fatalf("detail: %+v %v", d.Fit, err)
	}
	f := d.Fit
	if f.WeightsBytes == nil || *f.WeightsBytes != 335 || f.KVBudgetBytes == nil || *f.KVBudgetBytes != models.KVBudgetFor(cost, 0, maxLen, 44<<30) ||
		f.KVSequences == nil || *f.KVSequences != models.EngineDefaultNumSeqs || f.OverheadBytes == nil ||
		*f.WeightsBytes+*f.KVBudgetBytes+*f.OverheadBytes != *f.FootprintBytes {
		t.Fatalf("breakdown: %+v", f)
	}
	unknown := cat.fit("chat", 0, false, models.KVCost{}, 0)
	if unknown.WeightsBytes != nil || unknown.KVBudgetBytes != nil || unknown.OverheadBytes != nil || unknown.KVSequences != nil {
		t.Fatalf("an unknown footprint has no breakdown: %+v", unknown)
	}
	// Without a config.json the estimate keeps the constant default, which the host decides.
	d, err = cat.Detail(context.Background(), "mlx-community/no-config", "")
	if err != nil || d.Fit.FootprintBytes == nil || *d.Fit.FootprintBytes != models.Footprint(335, 256<<20) {
		t.Fatalf("no config: %+v %v", d.Fit, err)
	}
}
