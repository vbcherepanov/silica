package hub

import (
	"path"
	"slices"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Hub tags (and library names) of the non-MLX, non-GGUF speech-to-text runtimes the engine loads.
const (
	tagCTranslate2 = "ctranslate2"
	tagGGML        = "ggml"
)

// Names of the files that identify those runtimes in a model folder, as the engine's detection reads them.
const (
	ctranslate2Weights = "model.bin"
	ctranslate2Vocab   = "vocabulary.json"
	ggmlPrefix         = "ggml-"
	ggmlSuffix         = ".bin"
)

// Support says whether the engine can load a repository and, when not, why. It is decided from the hub
// metadata alone (tags, library, pipeline tag and, when known, file names) by the same rules as the engine's
// model detection, so a "supported" repository is one the engine would recognise after the download.
type Support struct {
	OK bool
	// Reason is a short sentence for the user; empty when OK.
	Reason string
}

// Runtimes the engine loads, by the kind of model: MLX runs every kind, GGUF (llama.cpp) the kinds below, and
// the two speech-to-text runtimes (whisper.cpp ggml files, CTranslate2) only ASR.
var ggufKinds = []string{wire.KindChatModel, wire.KindVisionModel, wire.KindEmbeddingModel, wire.KindRerankModel, wire.KindASRModel}

// SupportOf decides whether the engine can load the repository as a model of the given kind (KindOf when
// empty).
func SupportOf(r RepoInfo, kind string) Support {
	if kind == "" {
		kind = KindOf(r)
	}
	if kind == unknownKind {
		return Support{Reason: "the kind of the model (chat, vision, embedding, ...) cannot be determined"}
	}
	switch FormatOf(r) {
	case FormatMLX:
		return Support{OK: true}
	case FormatGGUF:
		if slices.Contains(ggufKinds, kind) {
			return Support{OK: true}
		}
		return Support{Reason: "GGUF runs chat, vision, embedding, rerank and speech-to-text models only"}
	}
	if kind == wire.KindASRModel && (isCTranslate2(r) || isWhisperCpp(r)) {
		return Support{OK: true}
	}
	return Support{Reason: "not an MLX or GGUF model"}
}

func isCTranslate2(r RepoInfo) bool {
	if r.Library == tagCTranslate2 || slices.Contains(r.Tags, tagCTranslate2) {
		return true
	}
	return hasFile(r.Files, ctranslate2Weights) && hasFile(r.Files, ctranslate2Vocab)
}

func isWhisperCpp(r RepoInfo) bool {
	if r.Library == tagGGML || slices.Contains(r.Tags, tagGGML) {
		return true
	}
	return slices.ContainsFunc(r.Files, func(f RepoFile) bool {
		base := strings.ToLower(path.Base(f.Path))
		return path.Dir(f.Path) == "." && strings.HasPrefix(base, ggmlPrefix) && strings.HasSuffix(base, ggmlSuffix)
	})
}

// hasFile reports whether the repository root holds a file of that name.
func hasFile(files []RepoFile, name string) bool {
	return slices.ContainsFunc(files, func(f RepoFile) bool { return f.Path == name })
}

// formatFilters are the hub tags a supported-only search is split into: the hub ANDs its filters and has no
// OR, so each runtime of a kind is a query of its own and the results are merged (see searchKind).
func formatFilters(kind string) []string {
	switch kind {
	case "":
		return []string{FormatMLX, FormatGGUF, tagCTranslate2, tagGGML}
	case wire.KindASRModel:
		return []string{FormatMLX, FormatGGUF, tagCTranslate2, tagGGML}
	case wire.KindTTSModel, wire.KindImageModel, wire.KindSeparationModel:
		return []string{FormatMLX}
	}
	return []string{FormatMLX, FormatGGUF}
}
