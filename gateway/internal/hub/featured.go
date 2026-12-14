package hub

import (
	"bytes"
	_ "embed" // featured.json is the curated list
	"encoding/json"
	"fmt"
	"slices"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

//go:embed featured.json
var featuredJSON []byte

// FeaturedSpec is one entry of the embedded "verified with silica" list.
type FeaturedSpec struct {
	Repo string `json:"repo"`
	Kind string `json:"kind"`
	Note string `json:"note"`
	// Variant and Files select what a download of the entry fetches; both empty means the whole repository.
	Variant string   `json:"variant,omitempty"`
	Files   []string `json:"files,omitempty"`
}

type featuredFile struct {
	Version int            `json:"version"`
	Models  []FeaturedSpec `json:"models"`
}

// LoadFeatured parses and validates the embedded list.
func LoadFeatured() ([]FeaturedSpec, error) { return parseFeatured(featuredJSON) }

func parseFeatured(raw []byte) ([]FeaturedSpec, error) {
	var f featuredFile
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&f); err != nil {
		return nil, fmt.Errorf("featured list: %w", err)
	}
	seen := map[string]bool{}
	for i, m := range f.Models {
		switch {
		case ValidRepo(m.Repo) != nil:
			return nil, fmt.Errorf("featured list: entry %d: invalid repository %q", i, m.Repo)
		case !slices.Contains(wire.ModelKinds, m.Kind):
			return nil, fmt.Errorf("featured list: %s: unknown kind %q", m.Repo, m.Kind)
		case m.Note == "":
			return nil, fmt.Errorf("featured list: %s: note is empty", m.Repo)
		case seen[featuredKey(m)]:
			return nil, fmt.Errorf("featured list: %s listed twice", m.Repo)
		}
		seen[featuredKey(m)] = true
	}
	return f.Models, nil
}

// curatedKind looks a repository up in the curated list.
func curatedKind(list []FeaturedSpec) func(string) string {
	kinds := make(map[string]string, len(list))
	for _, m := range list {
		kinds[m.Repo] = m.Kind
	}
	return func(repo string) string { return kinds[repo] }
}

func featuredKey(m FeaturedSpec) string {
	return m.Repo + "|" + m.Variant + "|" + strings.Join(m.Files, ",")
}
