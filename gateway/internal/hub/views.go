package hub

import (
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

// Fit verdicts: the gateway's answers for local models, and unknown when the size is not known.
const (
	FitFits           = string(models.FitNow)
	FitAfterUnloading = string(models.FitAfterUnloading)
	FitExceeds        = string(models.FitExceedsLimit)
	FitUnknown        = "unknown"
)

// Fit says whether a model fits the gateway's memory, by the footprint rules of an unprobed model
// (see "Model hub" in the gateway spec).
type Fit struct {
	// Verdict is fits (within the memory free now), fits_after_unloading (within the limit, but loading it
	// evicts other models), exceeds_limit, or unknown (the size is not known yet, or a variant has to be chosen).
	Verdict string `json:"verdict"`
	// FootprintBytes is the estimated memory the loaded model reserves; null when unknown.
	FootprintBytes *int64 `json:"footprint_bytes"`
	// LimitBytes is the memory limit it is compared with.
	LimitBytes int64 `json:"limit_bytes"`
	// FreeBytes is the memory that can be reserved right now.
	FreeBytes int64 `json:"free_bytes"`
	// The breakdown of FootprintBytes = WeightsBytes + KVBudgetBytes + OverheadBytes; all null when the
	// footprint is unknown. KVSequences is the number of parallel sequences the KV budget is sized for.
	WeightsBytes  *int64 `json:"weights_bytes"`
	KVBudgetBytes *int64 `json:"kv_budget_bytes"`
	OverheadBytes *int64 `json:"overhead_bytes"`
	KVSequences   *int   `json:"kv_sequences"`
}

// Entry is a model of the catalog, in search results and in the featured list.
type Entry struct {
	// ID is the repository id, owner/name.
	ID     string `json:"id"`
	Author string `json:"author"`
	Name   string `json:"name"`
	// Kind is chat, vision, embedding, rerank, asr, tts, image, separation, or unknown.
	Kind string `json:"kind"`
	// Format is mlx, gguf or other.
	Format       string     `json:"format"`
	Quantization *string    `json:"quantization"`
	PipelineTag  *string    `json:"pipeline_tag"`
	Downloads    int64      `json:"downloads"`
	Likes        int64      `json:"likes"`
	LastModified *time.Time `json:"last_modified"`
	License      *string    `json:"license"`
	Gated        bool       `json:"gated"`
	// SizeBytes is what a download with no selection fetches; null when the size is not known, and for a
	// GGUF repository with several variants (VariantCount > 1), where the variant decides.
	SizeBytes *int64 `json:"size_bytes"`
	// WeightsBytes is the part of SizeBytes that is weights (safetensors, gguf, bin files).
	WeightsBytes *int64 `json:"weights_bytes"`
	// VariantCount is the number of GGUF variants when there are several to choose from, else 0.
	VariantCount int `json:"variant_count"`
	Fit          Fit `json:"fit"`
	// Supported says whether the engine can load the repository (see SupportOf); UnsupportedReason is a short
	// sentence when it cannot, null otherwise.
	Supported         bool    `json:"supported"`
	UnsupportedReason *string `json:"unsupported_reason"`
	Installed         bool    `json:"installed"`
	// InstalledAs is the id of the installed model (its directory name); null when not installed.
	InstalledAs *string `json:"installed_as"`
}

// SearchResponse is one page of search results.
type SearchResponse struct {
	Results []Entry `json:"results"`
	// NextCursor is the cursor of the next page; null on the last one.
	NextCursor *string `json:"next_cursor"`
	// SizesComplete is false when the size of some result could not be looked up (rate limit, hub error).
	SizesComplete bool `json:"sizes_complete"`
}

// FileView is a file of a repository.
type FileView struct {
	Path      string  `json:"path"`
	SizeBytes int64   `json:"size_bytes"`
	SHA256    *string `json:"sha256"`
	LFS       bool    `json:"lfs"`
}

// VariantView is one GGUF variant of a repository.
type VariantView struct {
	// ID is what `variant` of a download takes.
	ID           string   `json:"id"`
	Quantization *string  `json:"quantization"`
	Files        []string `json:"files"`
	// SizeBytes is the download of this variant (its files plus the repository's non-GGUF files).
	SizeBytes    int64 `json:"size_bytes"`
	WeightsBytes int64 `json:"weights_bytes"`
	Fit          Fit   `json:"fit"`
}

// Detail is the answer of the model detail route.
type Detail struct {
	Entry
	// Revision is what was asked for; Commit the commit it resolved to (a download is pinned to it).
	Revision string        `json:"revision"`
	Commit   string        `json:"commit"`
	Files    []FileView    `json:"files"`
	Variants []VariantView `json:"variants"`
}

// FeaturedEntry is an entry of the featured list.
type FeaturedEntry struct {
	Entry
	Note string `json:"note"`
	// Variant and Files are the selection a download of this entry uses; empty means the whole repository.
	Variant string   `json:"variant"`
	Files   []string `json:"files"`
	// Live is false when the hub could not be asked: the entry then carries only the static data.
	Live bool `json:"live"`
}

// FeaturedResponse is the featured list.
type FeaturedResponse struct {
	Models []FeaturedEntry `json:"models"`
	// Offline is true when the hub could not be reached for at least one entry.
	Offline bool `json:"offline"`
}

func (e *Entry) setSupport(s Support) {
	e.Supported = s.OK
	if !s.OK {
		e.UnsupportedReason = &s.Reason
	}
}
