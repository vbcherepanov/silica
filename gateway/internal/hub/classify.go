package hub

import (
	"cmp"
	"path"
	"regexp"
	"slices"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Formats of a model repository.
const (
	FormatMLX   = "mlx"
	FormatGGUF  = "gguf"
	FormatOther = "other"
)

const (
	ggufSuffix    = ".gguf"
	gitattributes = ".gitattributes"
	mmprojMarker  = "mmproj"
	unknownKind   = models.KindUnknown
)

// pipelineKinds maps a hub pipeline tag to the gateway's model kind.
var pipelineKinds = map[string]string{
	"text-generation":              wire.KindChatModel,
	"text2text-generation":         wire.KindChatModel,
	"image-text-to-text":           wire.KindVisionModel,
	"image-to-text":                wire.KindVisionModel,
	"visual-question-answering":    wire.KindVisionModel,
	"feature-extraction":           wire.KindEmbeddingModel,
	"sentence-similarity":          wire.KindEmbeddingModel,
	"text-ranking":                 wire.KindRerankModel,
	"automatic-speech-recognition": wire.KindASRModel,
	"text-to-speech":               wire.KindTTSModel,
	"text-to-audio":                wire.KindTTSModel,
	"text-to-image":                wire.KindImageModel,
	// audio-to-audio holds speech separation and enhancement models; the engine runs the separation ones (SepFormer),
	// which the hub metadata cannot tell apart, so a repository of this task is offered as a separation model.
	"audio-to-audio": wire.KindSeparationModel,
}

// kindQuery is one hub query that finds models of a kind: the documented server-side filters of the model
// list, `pipeline_tag` (one task) and `filter` (a tag every result carries, here a task or a marker tag).
type kindQuery struct {
	pipeline string
	tag      string
}

// kindQueries are the hub queries a kind is searched with. The hub ANDs its filters and takes one
// pipeline_tag per query, so a kind that models are filed under in several tasks needs several queries; the
// catalog merges their results (see searchKind) and keeps the entries KindOf takes for the kind.
var kindQueries = map[string][]kindQuery{
	wire.KindChatModel:       {{pipeline: "text-generation"}},
	wire.KindVisionModel:     {{pipeline: "image-text-to-text"}, {pipeline: "image-to-text"}},
	wire.KindEmbeddingModel:  {{pipeline: "feature-extraction"}, {pipeline: "sentence-similarity"}},
	wire.KindRerankModel:     {{pipeline: "text-ranking"}, {tag: "reranker"}},
	wire.KindASRModel:        {{pipeline: "automatic-speech-recognition"}},
	wire.KindTTSModel:        {{pipeline: "text-to-speech"}, {pipeline: "text-to-audio"}},
	wire.KindImageModel:      {{pipeline: "text-to-image"}},
	wire.KindSeparationModel: {{pipeline: "audio-to-audio"}},
}

// rerankerTag is the tag reranker repositories carry whatever their task is filed as.
const rerankerTag = "reranker"

// pipelineOf is the task of a repository: its pipeline tag, else the first of its tags that names a task.
func pipelineOf(r RepoInfo) string {
	if r.PipelineTag != "" {
		return r.PipelineTag
	}
	for _, t := range r.Tags {
		if _, ok := pipelineKinds[t]; ok {
			return t
		}
	}
	return ""
}

// KindOf derives the gateway model kind of a repository: the hub pipeline tag (or, without one, a task
// named by its tags), except that repositories tagged reranker or named like embedding or reranker models are
// taken for those even when their pipeline tag says text-generation (conversions often keep that tag).
// unknown when nothing identifies it.
func KindOf(r RepoInfo) string {
	name := strings.ToLower(r.ID)
	pipeline := pipelineOf(r)
	switch {
	case strings.Contains(name, "rerank"), slices.Contains(r.Tags, rerankerTag):
		return wire.KindRerankModel
	case strings.Contains(name, "embed") && (pipeline == "text-generation" || pipeline == "feature-extraction" || pipeline == ""):
		return wire.KindEmbeddingModel
	}
	if k, ok := pipelineKinds[pipeline]; ok {
		return k
	}
	return unknownKind
}

// FormatOf is gguf when the repository holds GGUF files or is tagged so, mlx when it is an MLX
// conversion, else other.
func FormatOf(r RepoInfo) string {
	gguf := slices.ContainsFunc(r.Files, func(f RepoFile) bool { return strings.HasSuffix(strings.ToLower(f.Path), ggufSuffix) })
	switch {
	case gguf, slices.Contains(r.Tags, "gguf"):
		return FormatGGUF
	case slices.Contains(r.Tags, "mlx"), strings.HasPrefix(r.Library, "mlx"):
		return FormatMLX
	}
	return FormatOther
}

var (
	ggufQuantRe = regexp.MustCompile(`(?i)(?:^|[-._/ ])(IQ\d_[A-Z0-9]+|Q\d(?:_K)?(?:_[A-Z0-9]+)?|MXFP4|NVFP4|BF16|F16|F32|FP16)(?:$|[-._/ ])`)
	bitsTagRe   = regexp.MustCompile(`^(\d{1,2})-bit$`)
	bitsNameRe  = regexp.MustCompile(`(?i)(?:^|[-._ ])(\d{1,2})[-_]?bit(?:$|[-._ ])`)
	floatNameRe = regexp.MustCompile(`(?i)(?:^|[-._ ])(bf16|fp16|fp8|fp32|f16)(?:$|[-._ ])`)
)

// QuantizationOf names the quantization of a repository or file when it can be read from a tag or a
// name: "4-bit", "Q4_K_M", "bf16"; empty otherwise.
func QuantizationOf(tags []string, names ...string) string {
	for _, t := range tags {
		if m := bitsTagRe.FindStringSubmatch(t); m != nil {
			return m[1] + "-bit"
		}
	}
	for _, n := range names {
		if m := ggufQuantRe.FindStringSubmatch(n); m != nil {
			return normalizeQuant(m[1])
		}
		if m := bitsNameRe.FindStringSubmatch(n); m != nil {
			return m[1] + "-bit"
		}
		if m := floatNameRe.FindStringSubmatch(n); m != nil {
			return strings.ToLower(m[1])
		}
	}
	return ""
}

func normalizeQuant(q string) string {
	u := strings.ToUpper(q)
	switch u {
	case "BF16", "F16", "FP16", "F32":
		return strings.ToLower(u)
	}
	return u
}

// weightSuffixes are the file types that make up a model's weights.
var weightSuffixes = []string{".safetensors", ggufSuffix, ".bin"}

func isWeightFile(p string) bool {
	l := strings.ToLower(p)
	return slices.ContainsFunc(weightSuffixes, func(s string) bool { return strings.HasSuffix(l, s) })
}

// SumSizes totals file sizes and the weight part of them; ok is false when a size is unknown.
func SumSizes(files []RepoFile) (total, weights int64, ok bool) {
	for _, f := range files {
		if f.Size < 0 {
			return 0, 0, false
		}
		total += f.Size
		if isWeightFile(f.Path) {
			weights += f.Size
		}
	}
	return total, weights, true
}

// Variant is one quantization of a GGUF repository: a single file or a set of shards.
type Variant struct {
	// ID is what a download names: the quantization when it is unique in the repository, else the file stem.
	ID    string
	Label string
	Stem  string
	Files []RepoFile
}

var shardRe = regexp.MustCompile(`^(.*)-\d{5}-of-\d{5}$`)

// GGUFVariants groups the model GGUF files of a repository into variants. Projector files (mmproj)
// are not variants.
func GGUFVariants(files []RepoFile) []Variant {
	groups := map[string]*Variant{}
	var order []string
	for _, f := range files {
		if !strings.HasSuffix(strings.ToLower(f.Path), ggufSuffix) || strings.Contains(strings.ToLower(path.Base(f.Path)), mmprojMarker) {
			continue
		}
		stem := strings.TrimSuffix(f.Path, path.Ext(f.Path))
		if m := shardRe.FindStringSubmatch(stem); m != nil {
			stem = m[1]
		}
		v, ok := groups[stem]
		if !ok {
			v = &Variant{Stem: stem, Label: QuantizationOf(nil, path.Base(f.Path))}
			groups[stem] = v
			order = append(order, stem)
		}
		v.Files = append(v.Files, f)
	}
	out := make([]Variant, 0, len(order))
	labels := map[string]int{}
	for _, s := range order {
		labels[strings.ToLower(groups[s].Label)]++
	}
	for _, s := range order {
		v := *groups[s]
		v.ID = cmp.Or(v.Label, path.Base(v.Stem))
		if v.Label == "" || labels[strings.ToLower(v.Label)] > 1 {
			v.ID = v.Stem
		}
		out = append(out, v)
	}
	slices.SortFunc(out, func(a, b Variant) int {
		return cmp.Or(cmp.Compare(variantSize(a), variantSize(b)), strings.Compare(a.ID, b.ID))
	})
	return out
}

func variantSize(v Variant) int64 {
	var n int64
	for _, f := range v.Files {
		n += max(f.Size, 0)
	}
	return n
}

// Selection says which files of a repository to take.
type Selection struct {
	// Variant names a GGUF variant: its files plus every file that is not a GGUF file.
	Variant string
	// Files are exact paths or globs (path.Match; '*' does not cross '/').
	Files []string
}

// Select returns the files a selection stands for, and the id of the chosen variant ("" for none).
//
// With neither a variant nor files, every file except .gitattributes is taken; a GGUF repository with
// several variants then needs a choice (VariantError). Explicit files are taken as given, without the
// companion files of a variant.
func Select(repo string, files []RepoFile, sel Selection) (picked []RepoFile, variant string, err error) {
	variants := GGUFVariants(files)
	chosen := map[string]bool{}
	if sel.Variant != "" {
		v, ok := findVariant(variants, sel.Variant)
		if !ok {
			return nil, "", &VariantError{Repo: repo, Variants: variantIDs(variants), Unknown: sel.Variant}
		}
		variant = v.ID
		for _, f := range v.Files {
			chosen[f.Path] = true
		}
		for _, f := range files {
			if !strings.HasSuffix(strings.ToLower(f.Path), ggufSuffix) && f.Path != gitattributes {
				chosen[f.Path] = true
			}
		}
	}
	for _, pat := range sel.Files {
		n := 0
		for _, f := range files {
			if ok, merr := path.Match(pat, f.Path); merr == nil && ok {
				chosen[f.Path] = true
				n++
			}
		}
		if n == 0 {
			return nil, "", badArg("files", "%q matches no file of %s", pat, repo)
		}
	}
	if sel.Variant == "" && len(sel.Files) == 0 {
		if len(variants) > 1 {
			return nil, "", &VariantError{Repo: repo, Variants: variantIDs(variants)}
		}
		for _, f := range files {
			if f.Path != gitattributes {
				chosen[f.Path] = true
			}
		}
	}
	for _, f := range files {
		if chosen[f.Path] {
			picked = append(picked, f)
		}
	}
	if len(picked) == 0 {
		return nil, "", ErrNoFiles
	}
	return picked, variant, nil
}

func findVariant(vs []Variant, want string) (Variant, bool) {
	for _, v := range vs {
		if strings.EqualFold(v.ID, want) || strings.EqualFold(v.Stem, want) || (v.Label != "" && strings.EqualFold(v.Label, want)) {
			return v, true
		}
	}
	return Variant{}, false
}

func variantIDs(vs []Variant) []string {
	ids := make([]string, len(vs))
	for i, v := range vs {
		ids[i] = v.ID
	}
	return ids
}
