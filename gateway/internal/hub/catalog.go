package hub

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Search request limits and defaults.
const (
	DefaultSearchLimit = 20
	MaxSearchLimit     = 50
	maxQueryText       = 200
	maxCursorLen       = 4096
	defaultRevision    = "main"
	markerFileName     = ".silica-hub.json"
	maxMarkerBytes     = 1 << 20
)

// Search sort keys of the admin API and the hub keys they stand for.
var sortKeys = map[string]string{
	"downloads": "downloads",
	"likes":     "likes",
	"updated":   "lastModified",
	"created":   "createdAt",
	"trending":  "trendingScore",
}

// Host is what the catalog needs from the gateway: memory estimates and the installed models.
type Host interface {
	// EstimateFit sizes a model that is not on disk by the rules of an unprobed model.
	EstimateFit(kind string, weightsBytes int64, kv models.KVCost, modelLen int) models.FitEstimate
	// ModelIDs lists the ids of the registered models.
	ModelIDs() []string
}

// CatalogOptions configure Catalog.
type CatalogOptions struct {
	CacheTTL          time.Duration
	CacheEntries      int
	EnrichConcurrency int
	// ModelsRoot is the directory downloads install into; "" means none (installed detection then uses the registry only).
	ModelsRoot string
	Featured   []FeaturedSpec
	Log        *slog.Logger
	Now        func() time.Time
}

// Catalog answers search, detail and featured requests from the hub, with a short TTL cache.
type Catalog struct {
	client *Client
	host   Host
	opt    CatalogOptions
	log    *slog.Logger
	pages  *cache[SearchPage]
	repos  *cache[RepoInfo]
}

// NewCatalog builds the catalog service.
func NewCatalog(client *Client, host Host, o CatalogOptions) *Catalog {
	if o.Now == nil {
		o.Now = time.Now
	}
	if o.Log == nil {
		o.Log = slog.New(slog.DiscardHandler)
	}
	return &Catalog{
		client: client, host: host, opt: o, log: o.Log,
		pages: newCache[SearchPage](o.CacheTTL, o.CacheEntries, o.Now),
		repos: newCache[RepoInfo](o.CacheTTL, o.CacheEntries, o.Now),
	}
}

// Purge drops the cached hub answers (a changed token can change what is visible).
func (c *Catalog) Purge() {
	c.pages.purge()
	c.repos.purge()
}

// SearchRequest is a catalog search.
type SearchRequest struct {
	Query  string
	Kind   string
	Format string
	Author string
	Sort   string
	Limit  int
	Cursor string
	// IncludeUnsupported lists repositories the engine cannot load too; by default only supported ones (see
	// SupportOf) are listed.
	IncludeUnsupported bool
	// Sizes looks up the file sizes of the results (one hub request per repository, cached).
	Sizes bool
}

// normalize validates the request and fills defaults.
func (r SearchRequest) normalize() (SearchRequest, error) {
	r.Query = strings.TrimSpace(r.Query)
	switch {
	case len(r.Query) > maxQueryText:
		return r, badArg("q", "must be at most %d characters", maxQueryText)
	case r.Kind != "" && !slices.Contains(wire.ModelKinds, r.Kind):
		return r, badArg("kind", "must be one of %s", strings.Join(wire.ModelKinds, ", "))
	case r.Format != "" && r.Format != FormatMLX && r.Format != FormatGGUF:
		return r, badArg("format", "must be %s or %s", FormatMLX, FormatGGUF)
	case r.Author != "" && !repoPart.MatchString(r.Author):
		return r, badArg("author", "%q is not a valid author", r.Author)
	case len(r.Cursor) > maxCursorLen:
		return r, badArg("cursor", "is too long")
	case r.Limit < 0 || r.Limit > MaxSearchLimit:
		return r, badArg("limit", "must be between 1 and %d", MaxSearchLimit)
	}
	if r.Sort == "" {
		r.Sort = "downloads"
	}
	if _, ok := sortKeys[r.Sort]; !ok {
		return r, badArg("sort", "must be one of downloads, likes, updated, created, trending")
	}
	r.Limit = cmp.Or(r.Limit, DefaultSearchLimit)
	return r, nil
}

// Search runs a catalog search.
func (c *Catalog) Search(ctx context.Context, req SearchRequest) (SearchResponse, error) {
	req, err := req.normalize()
	if err != nil {
		return SearchResponse{}, err
	}
	infos, nextCursor, err := c.searchKind(ctx, req.plan(), req.Cursor)
	if err != nil {
		return SearchResponse{}, err
	}
	complete := false
	if req.Sizes {
		complete = c.enrich(ctx, infos)
	}
	installed := c.installedIndex()
	out := SearchResponse{Results: make([]Entry, len(infos))}
	for i, r := range infos {
		out.Results[i] = c.entryOf(r, "", Selection{}, installed)
	}
	if nextCursor != "" {
		out.NextCursor = &nextCursor
	}
	out.SizesComplete = complete
	return out, nil
}

func searchKey(q SearchQuery) string {
	b, err := json.Marshal(q)
	if err != nil {
		return q.Text + "|" + q.Cursor
	}
	return string(b)
}

// enrich replaces the file lists of search results by sized ones (one cached repository lookup each, a
// few in parallel). It reports whether every lookup worked.
func (c *Catalog) enrich(ctx context.Context, infos []RepoInfo) bool {
	var (
		wg      sync.WaitGroup
		stopped atomic.Bool
		failed  atomic.Bool
		sem     = make(chan struct{}, c.opt.EnrichConcurrency)
	)
	for i := range infos {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			if stopped.Load() || ctx.Err() != nil {
				failed.Store(true)
				return
			}
			full, err := c.repo(ctx, infos[i].ID, defaultRevision)
			switch {
			case err == nil:
				infos[i].Files, infos[i].KV, infos[i].ModelLen = full.Files, full.KV, full.ModelLen
			case errors.Is(err, ErrRateLimited):
				stopped.Store(true)
				failed.Store(true)
			default:
				failed.Store(true)
				c.log.Debug("hub: size lookup failed", slog.String("repo", infos[i].ID), slog.String("error", err.Error()))
			}
		}()
	}
	wg.Wait()
	return !failed.Load()
}

// repo returns a repository at a revision from the cache or the hub; on a transient hub failure an
// expired cached answer is better than none.
func (c *Catalog) repo(ctx context.Context, id, revision string) (RepoInfo, error) {
	key := id + "@" + revision
	r, err := c.repos.get(key, func() (RepoInfo, error) {
		info, err := c.client.Repo(context.WithoutCancel(ctx), id, revision)
		if err != nil {
			return info, err
		}
		c.readKV(context.WithoutCancel(ctx), &info)
		return info, nil
	})
	if err != nil && (errors.Is(err, ErrUnavailable) || errors.Is(err, ErrRateLimited)) {
		if stale, ok := c.repos.peek(key, true); ok {
			return stale, nil
		}
	}
	return r, err
}

// readKV fills the KV cost of a repository that runs on the generate path from its config.json, so the memory
// estimate uses the same per-token figure as a local model. A repository without the file, or one the hub
// cannot serve right now, keeps the zero cost: the estimate then falls back to the constant default budget.
func (c *Catalog) readKV(ctx context.Context, info *RepoInfo) {
	if !models.IsChatKind(KindOf(*info)) || !slices.ContainsFunc(info.Files, func(f RepoFile) bool { return f.Path == configFile }) {
		return
	}
	raw, err := c.client.ReadSmallFile(ctx, info.ID, cmp.Or(info.SHA, defaultRevision), configFile, maxConfigFile)
	if err != nil {
		c.log.Debug("hub: config.json lookup failed", slog.String("repo", info.ID), slog.String("error", err.Error()))
		return
	}
	info.KV, info.ModelLen = models.ParseKV(raw)
}

// Detail describes one repository: files with sizes and, for GGUF, the variants.
func (c *Catalog) Detail(ctx context.Context, id, revision string) (Detail, error) {
	revision = cmp.Or(revision, defaultRevision)
	r, err := c.repo(ctx, id, revision)
	if err != nil {
		return Detail{}, err
	}
	d := Detail{Entry: c.entryOf(r, "", Selection{}, c.installedIndex()), Revision: revision, Commit: r.SHA, Files: make([]FileView, 0, len(r.Files)), Variants: []VariantView{}}
	for _, f := range r.Files {
		fv := FileView{Path: f.Path, SizeBytes: max(f.Size, 0), LFS: f.LFS()}
		if f.SHA256 != "" {
			sum := f.SHA256
			fv.SHA256 = &sum
		}
		d.Files = append(d.Files, fv)
	}
	if variants := GGUFVariants(r.Files); len(variants) > 1 {
		kind := d.Kind
		for _, v := range variants {
			d.Variants = append(d.Variants, c.variantView(r, v, kind))
		}
	}
	return d, nil
}

func (c *Catalog) variantView(r RepoInfo, v Variant, kind string) VariantView {
	vv := VariantView{ID: v.ID, Files: make([]string, len(v.Files))}
	for i, f := range v.Files {
		vv.Files[i] = f.Path
	}
	if v.Label != "" {
		vv.Quantization = &v.Label
	}
	if picked, _, err := Select(r.ID, r.Files, Selection{Variant: v.ID}); err == nil {
		total, weights, ok := SumSizes(picked)
		vv.SizeBytes, vv.WeightsBytes = total, weights
		vv.Fit = c.fit(kind, weights, ok, r.KV, r.ModelLen)
	} else {
		vv.Fit = c.fit(kind, 0, false, models.KVCost{}, 0)
	}
	return vv
}

// Featured returns the curated list enriched from the hub, or the static data when the hub cannot be reached.
func (c *Catalog) Featured(ctx context.Context) FeaturedResponse {
	specs := c.opt.Featured
	out := FeaturedResponse{Models: make([]FeaturedEntry, len(specs))}
	installed := c.installedIndex()
	var (
		wg      sync.WaitGroup
		offline atomic.Bool
		sem     = make(chan struct{}, c.opt.EnrichConcurrency)
	)
	for i, s := range specs {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			r, err := c.repo(ctx, s.Repo, defaultRevision)
			if err != nil {
				if !errors.Is(err, ErrNotFound) {
					offline.Store(true)
				}
				out.Models[i] = c.staticEntry(s, installed)
				return
			}
			e := FeaturedEntry{Entry: c.entryOf(r, s.Kind, Selection{Variant: s.Variant, Files: s.Files}, installed), Note: s.Note, Variant: s.Variant, Files: nonNil(s.Files), Live: true}
			e.setSupport(Support{OK: true})
			out.Models[i] = e
		}()
	}
	wg.Wait()
	out.Offline = offline.Load()
	return out
}

func nonNil(s []string) []string {
	if s == nil {
		return []string{}
	}
	return s
}

// staticEntry is a featured entry built without the hub.
func (c *Catalog) staticEntry(s FeaturedSpec, installed installedSet) FeaturedEntry {
	owner, name, _ := strings.Cut(s.Repo, "/")
	// The curated list is verified with silica, so its entries are supported whatever the hub metadata says.
	e := Entry{ID: s.Repo, Author: owner, Name: name, Kind: s.Kind, Format: FormatOther, Fit: c.fit(s.Kind, 0, false, models.KVCost{}, 0), Supported: true}
	e.Installed, e.InstalledAs = installed.lookup(s.Repo)
	return FeaturedEntry{Entry: e, Note: s.Note, Variant: s.Variant, Files: nonNil(s.Files)}
}

// entryOf builds a catalog entry. kind, when not empty, replaces the derived kind; sel narrows the
// download size to what a pull of this selection fetches.
func (c *Catalog) entryOf(r RepoInfo, kind string, sel Selection, installed installedSet) Entry {
	owner, name, _ := strings.Cut(r.ID, "/")
	e := Entry{
		ID: r.ID, Author: cmp.Or(r.Author, owner), Name: name, Kind: cmp.Or(kind, KindOf(r)), Format: FormatOf(r),
		Downloads: r.Downloads, Likes: r.Likes, Gated: r.Gated,
	}
	if q := QuantizationOf(r.Tags, filenames(r.Files, name)...); q != "" {
		e.Quantization = &q
	}
	if r.PipelineTag != "" {
		e.PipelineTag = &r.PipelineTag
	}
	if !r.LastModified.IsZero() {
		e.LastModified = &r.LastModified
	}
	if r.License != "" {
		e.License = &r.License
	}
	if variants := GGUFVariants(r.Files); len(variants) > 1 && sel.Variant == "" && len(sel.Files) == 0 {
		e.VariantCount = len(variants)
	}
	var total, weights int64
	known := false
	if picked, _, err := Select(r.ID, r.Files, sel); err == nil {
		total, weights, known = SumSizes(picked)
	}
	if known {
		e.SizeBytes, e.WeightsBytes = &total, &weights
	}
	e.Fit = c.fit(e.Kind, weights, known && weights > 0, r.KV, r.ModelLen)
	e.setSupport(SupportOf(r, e.Kind))
	e.Installed, e.InstalledAs = installed.lookup(r.ID)
	return e
}

// filenames lists what a quantization can be read from: GGUF file names first, then the repository name.
func filenames(files []RepoFile, repoName string) []string {
	var names []string
	for _, f := range files {
		if strings.HasSuffix(strings.ToLower(f.Path), ggufSuffix) && !strings.Contains(strings.ToLower(f.Path), mmprojMarker) {
			names = append(names, path.Base(f.Path))
			break
		}
	}
	return append(names, repoName)
}

// fit compares the estimated footprint with the memory limit and the memory free now; known false gives the unknown verdict.
func (c *Catalog) fit(kind string, weights int64, known bool, kv models.KVCost, modelLen int) Fit {
	est := c.host.EstimateFit(kind, weights, kv, modelLen)
	if !known {
		return Fit{Verdict: FitUnknown, LimitBytes: est.LimitBytes, FreeBytes: est.FreeBytes}
	}
	overhead := est.FootprintBytes - weights - est.KVBudgetBytes
	return Fit{
		Verdict: string(est.Verdict()), FootprintBytes: &est.FootprintBytes, LimitBytes: est.LimitBytes, FreeBytes: est.FreeBytes,
		WeightsBytes: &weights, KVBudgetBytes: &est.KVBudgetBytes, OverheadBytes: &overhead, KVSequences: &est.Sequences,
	}
}

// Marker is written into an installed model directory; it tells where the model came from.
type Marker struct {
	Repo        string    `json:"repo"`
	Revision    string    `json:"revision"`
	Commit      string    `json:"commit"`
	Variant     string    `json:"variant,omitempty"`
	Files       []string  `json:"files"`
	InstalledAt time.Time `json:"installed_at"`
}

// installedSet maps repositories to the model ids that stand for them.
type installedSet struct {
	byRepo map[string]string
	ids    map[string]bool
}

// installedIndex lists the repositories installed in the models directory (by marker) and the registered model ids.
func (c *Catalog) installedIndex() installedSet {
	s := installedSet{byRepo: map[string]string{}, ids: map[string]bool{}}
	for _, id := range c.host.ModelIDs() {
		s.ids[id] = true
	}
	if c.opt.ModelsRoot == "" {
		return s
	}
	entries, err := os.ReadDir(c.opt.ModelsRoot)
	if err != nil {
		return s
	}
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".") {
			continue
		}
		if m, err := ReadMarker(filepath.Join(c.opt.ModelsRoot, e.Name())); err == nil {
			s.byRepo[m.Repo] = e.Name()
		}
	}
	return s
}

// lookup finds the installed model of a repository: the marked directory, else a model named like the repository.
func (s installedSet) lookup(repo string) (installed bool, id *string) {
	if dir, ok := s.byRepo[repo]; ok {
		return true, &dir
	}
	_, name, _ := strings.Cut(repo, "/")
	if s.ids[name] {
		return true, &name
	}
	return false, nil
}

// ReadMarker reads the marker of an installed model directory.
func ReadMarker(dir string) (Marker, error) {
	f, err := os.Open(filepath.Join(dir, markerFileName))
	if err != nil {
		return Marker{}, err
	}
	defer f.Close()
	var m Marker
	if err := json.NewDecoder(io.LimitReader(f, maxMarkerBytes)).Decode(&m); err != nil {
		return Marker{}, err
	}
	return m, nil
}
