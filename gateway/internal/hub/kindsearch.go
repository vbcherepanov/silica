package hub

import (
	"cmp"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"slices"
)

// maxSearchFetches bounds the hub requests one catalog search page makes when it has to read further into
// several result lists; a page that is still short then ends there and its cursor continues.
const maxSearchFetches = 6

// searchPlan is how a search is put to the hub: one query per task tag of the kind (one query without a
// kind), and the test the results must pass (the kind the gateway derives from the repository).
type searchPlan struct {
	queries []SearchQuery
	keep    func(RepoInfo) bool
	sort    string
	limit   int
}

func (r SearchRequest) plan() searchPlan {
	base := SearchQuery{Text: r.Query, Author: r.Author, Sort: sortKeys[r.Sort], Limit: r.Limit}
	// The hub's filter matches any tag, so a repository tagged mlx may hold GGUF files too; the gateway's own
	// classification has the last word on format, kind and (unless asked otherwise) whether the engine runs it.
	p := searchPlan{sort: base.Sort, limit: r.Limit, keep: func(info RepoInfo) bool {
		return (r.Format == "" || FormatOf(info) == r.Format) && (r.Kind == "" || KindOf(info) == r.Kind) &&
			(r.IncludeUnsupported || SupportOf(info, "").OK)
	}}
	// Format filters: the requested one; else, for a supported-only search, one query per runtime of the kind.
	var formats []string
	switch {
	case r.Format != "":
		formats = []string{r.Format}
	case !r.IncludeUnsupported:
		formats = formatFilters(r.Kind)
	}
	if len(formats) == 0 {
		formats = []string{""}
	}
	pipelines := []kindQuery{{}}
	if r.Kind != "" {
		pipelines = kindQueries[r.Kind]
	}
	for _, kq := range pipelines {
		for _, format := range formats {
			q := base
			q.PipelineTag = kq.pipeline
			q.Filters = nil
			if format != "" {
				q.Filters = append(q.Filters, format)
			}
			if kq.tag != "" {
				q.Filters = append(q.Filters, kq.tag)
			}
			p.queries = append(p.queries, q)
		}
	}
	return p
}

// feedCursor is where one query's result list stands: the hub cursor of the page being read, how many
// results of that page were handed out, and whether the list is used up.
type feedCursor struct {
	Cursor string `json:"c,omitempty"`
	Skip   int    `json:"s,omitempty"`
	Done   bool   `json:"d,omitempty"`
}

type searchCursor struct {
	Feeds []feedCursor `json:"f"`
}

func decodeSearchCursor(raw string, feeds int) ([]feedCursor, error) {
	state := make([]feedCursor, feeds)
	if raw == "" {
		return state, nil
	}
	b, err := base64.RawURLEncoding.DecodeString(raw)
	var c searchCursor
	if err != nil || json.Unmarshal(b, &c) != nil || len(c.Feeds) != feeds {
		return nil, badArg("cursor", "is not a cursor of this search")
	}
	for _, f := range c.Feeds {
		if f.Skip < 0 || f.Skip > MaxSearchLimit || len(f.Cursor) > maxCursorLen {
			return nil, badArg("cursor", "is not a cursor of this search")
		}
	}
	return c.Feeds, nil
}

func encodeSearchCursor(state []feedCursor) (string, error) {
	b, err := json.Marshal(searchCursor{Feeds: state})
	if err != nil {
		return "", fmt.Errorf("encode search cursor: %w", err)
	}
	out := base64.RawURLEncoding.EncodeToString(b)
	if len(out) > maxCursorLen {
		return "", fmt.Errorf("%w: the hub's page cursors are too long to combine", ErrBadResponse)
	}
	return out, nil
}

// feed is one query's result list while a page is put together.
type feed struct {
	query  SearchQuery
	page   SearchPage
	loaded bool
	// rest are the results of the current page that have not been handed out yet.
	rest []RepoInfo
}

// searchKind runs the plan: a single query is passed through (hub cursor and all); several are read side by
// side and merged in the order of the sort key, so the page holds the best results of all of them.
func (c *Catalog) searchKind(ctx context.Context, p searchPlan, cursor string) (items []RepoInfo, next string, err error) {
	if len(p.queries) == 1 {
		q := p.queries[0]
		q.Cursor = cursor
		page, err := c.searchPage(ctx, q)
		if err != nil {
			return nil, "", err
		}
		return filterRepos(page.Items, p.keep), page.NextCursor, nil
	}
	state, err := decodeSearchCursor(cursor, len(p.queries))
	if err != nil {
		return nil, "", err
	}
	feeds := make([]feed, len(p.queries))
	for i, q := range p.queries {
		feeds[i].query = q
	}
	fetches := 0
	load := func(i int) error {
		f := &feeds[i]
		f.query.Cursor = state[i].Cursor
		page, err := c.searchPage(ctx, f.query)
		if err != nil {
			return err
		}
		fetches++
		f.page, f.loaded = page, true
		f.rest = page.Items[min(state[i].Skip, len(page.Items)):]
		return nil
	}
	seen := map[string]bool{}
	for len(items) < p.limit {
		best, starved := -1, false
		for i := range feeds {
			if state[i].Done {
				continue
			}
			if !feeds[i].loaded {
				if err := load(i); err != nil {
					return nil, "", err
				}
			}
			for len(feeds[i].rest) == 0 && !state[i].Done {
				if feeds[i].page.NextCursor == "" {
					state[i].Done = true
					break
				}
				if fetches >= maxSearchFetches {
					starved = true
					break
				}
				state[i] = feedCursor{Cursor: feeds[i].page.NextCursor}
				if err := load(i); err != nil {
					return nil, "", err
				}
			}
			if len(feeds[i].rest) > 0 && (best < 0 || better(feeds[i].rest[0], feeds[best].rest[0], p.sort)) {
				best = i
			}
		}
		if best < 0 || starved {
			break
		}
		r := feeds[best].rest[0]
		feeds[best].rest = feeds[best].rest[1:]
		state[best].Skip++
		if p.keep(r) && !seen[r.ID] {
			seen[r.ID] = true
			items = append(items, r)
		}
	}
	for i := range feeds {
		if feeds[i].loaded && len(feeds[i].rest) == 0 && !state[i].Done {
			if feeds[i].page.NextCursor == "" {
				state[i].Done = true
			} else {
				state[i] = feedCursor{Cursor: feeds[i].page.NextCursor}
			}
		}
	}
	if slices.ContainsFunc(state, func(f feedCursor) bool { return !f.Done }) {
		next, err = encodeSearchCursor(state)
	}
	return items, next, err
}

// searchPage is one hub search page through the catalog's cache.
func (c *Catalog) searchPage(ctx context.Context, q SearchQuery) (SearchPage, error) {
	return c.pages.get(searchKey(q), func() (SearchPage, error) {
		return c.client.Search(context.WithoutCancel(ctx), q)
	})
}

func filterRepos(infos []RepoInfo, keep func(RepoInfo) bool) []RepoInfo {
	out := make([]RepoInfo, 0, len(infos))
	for _, r := range infos {
		if keep(r) {
			out = append(out, r)
		}
	}
	return out
}

// better orders results the way the hub sorts them, descending by the sort key, ties by repository id.
func better(a, b RepoInfo, key string) bool {
	var c int
	switch key {
	case "likes":
		c = cmp.Compare(a.Likes, b.Likes)
	case "lastModified":
		c = a.LastModified.Compare(b.LastModified)
	case "createdAt":
		c = a.CreatedAt.Compare(b.CreatedAt)
	case "trendingScore":
		c = cmp.Compare(a.TrendingScore, b.TrendingScore)
	default:
		c = cmp.Compare(a.Downloads, b.Downloads)
	}
	if c == 0 {
		return a.ID < b.ID
	}
	return c > 0
}
