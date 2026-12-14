package hub

import (
	"encoding/json"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"strings"
	"time"
)

// RepoInfo is a model repository as the hub describes it.
type RepoInfo struct {
	ID           string
	Author       string
	SHA          string
	Private      bool
	Disabled     bool
	Gated        bool
	LastModified time.Time
	CreatedAt    time.Time
	Downloads    int64
	Likes        int64
	// TrendingScore is the hub's trending ranking value; zero when the hub did not send it.
	TrendingScore float64
	PipelineTag   string
	Library       string
	Tags          []string
	License       string
	// Files is the repository's file list; sizes are unknown (-1) in search results.
	Files []RepoFile
	// KV is the per-token KV cache cost read from the repository's config.json and ModelLen its
	// max_position_embeddings; both are zero when the file is missing or says nothing usable. Only the catalog
	// sets them (see Catalog.repo).
	KV       models.KVCost
	ModelLen int
}

// RepoFile is one file of a repository.
type RepoFile struct {
	Path string
	// Size is the size in bytes, -1 when the hub did not say.
	Size int64
	// SHA256 is the LFS object id (sha256 of the content); empty for files stored in git.
	SHA256 string
	// GitOID is the git blob id (sha1) used to verify files that are not in LFS.
	GitOID string
}

// LFS reports whether the file is stored in LFS and so carries a sha256.
func (f RepoFile) LFS() bool { return f.SHA256 != "" }

type apiModel struct {
	ID           string          `json:"id"`
	Author       string          `json:"author"`
	SHA          string          `json:"sha"`
	Private      bool            `json:"private"`
	Disabled     bool            `json:"disabled"`
	Gated        json.RawMessage `json:"gated"`
	LastModified time.Time       `json:"lastModified"`
	CreatedAt    time.Time       `json:"createdAt"`
	Downloads    int64           `json:"downloads"`
	Likes        int64           `json:"likes"`
	Trending     float64         `json:"trendingScore"`
	PipelineTag  string          `json:"pipeline_tag"`
	LibraryName  string          `json:"library_name"`
	Tags         []string        `json:"tags"`
	CardData     struct {
		License json.RawMessage `json:"license"`
	} `json:"cardData"`
	Siblings []apiSibling `json:"siblings"`
}

type apiSibling struct {
	Rfilename string `json:"rfilename"`
	BlobID    string `json:"blobId"`
	Size      *int64 `json:"size"`
	LFS       *struct {
		SHA256 string `json:"sha256"`
		Size   int64  `json:"size"`
	} `json:"lfs"`
}

type apiTreeEntry struct {
	Type string `json:"type"`
	OID  string `json:"oid"`
	Size int64  `json:"size"`
	Path string `json:"path"`
	LFS  *struct {
		OID  string `json:"oid"`
		Size int64  `json:"size"`
	} `json:"lfs"`
}

func (e apiTreeEntry) file() RepoFile {
	f := RepoFile{Path: e.Path, Size: e.Size, GitOID: e.OID}
	if e.LFS != nil {
		f.SHA256, f.Size = strings.ToLower(e.LFS.OID), e.LFS.Size
	}
	return f
}

// info converts a hub model object; sized says whether the siblings carry sizes.
func (m apiModel) info(sized bool) RepoInfo {
	r := RepoInfo{
		ID: m.ID, Author: m.Author, SHA: m.SHA, Private: m.Private, Disabled: m.Disabled, Gated: isGated(m.Gated),
		LastModified: m.LastModified, CreatedAt: m.CreatedAt, Downloads: m.Downloads, Likes: m.Likes, TrendingScore: m.Trending,
		PipelineTag: m.PipelineTag, Library: m.LibraryName,
		Tags: m.Tags, License: licenseOf(m),
	}
	if r.Author == "" {
		r.Author, _, _ = strings.Cut(m.ID, "/")
	}
	r.Files = make([]RepoFile, 0, len(m.Siblings))
	for _, s := range m.Siblings {
		f := RepoFile{Path: s.Rfilename, Size: -1, GitOID: s.BlobID}
		if sized && s.Size != nil {
			f.Size = *s.Size
		}
		if s.LFS != nil {
			f.SHA256 = strings.ToLower(s.LFS.SHA256)
			if sized {
				f.Size = s.LFS.Size
			}
		}
		r.Files = append(r.Files, f)
	}
	return r
}

// isGated reads the hub's gated field: false, or "auto" / "manual".
func isGated(raw json.RawMessage) bool {
	var s string
	if json.Unmarshal(raw, &s) == nil {
		return s != ""
	}
	var b bool
	return json.Unmarshal(raw, &b) == nil && b
}

func licenseOf(m apiModel) string {
	for _, t := range m.Tags {
		if v, ok := strings.CutPrefix(t, "license:"); ok {
			return v
		}
	}
	var s string
	if json.Unmarshal(m.CardData.License, &s) == nil {
		return s
	}
	return ""
}
