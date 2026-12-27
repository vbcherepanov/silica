package api

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const float32Bytes = 4

type embedJob struct {
	req    *openai.EmbeddingRequest
	params openai.EmbeddingParams
	// images holds, per input, the loaded images in the order of its image parts; nil for a text-only request.
	images [][]*imageRef
	// files holds, per input, its audio and video in part order; nil when the request has neither.
	files [][]*mediaRef
}

func (h *Handlers) embeddings(w http.ResponseWriter, r *http.Request) {
	maxItems := h.maxItems
	serveModal(h, modalEndpoint[embedJob]{
		route: RouteEmbeddings, need: models.NeedEmbedding,
		parse: func(r *http.Request) (*embedJob, *openai.Error) {
			req, oerr := decodeBody[openai.EmbeddingRequest](r)
			if oerr != nil {
				return nil, oerr
			}
			p, oerr := req.Normalize()
			if oerr == nil && maxItems > 0 && len(p.Inputs) > maxItems {
				oerr = modalFailure(http.StatusBadRequest, wire.CodeTooManyItems, "input", "input has %d items, the gateway accepts at most %d per request", len(p.Inputs), maxItems)
			}
			job := &embedJob{req: &req, params: p}
			if oerr == nil && p.HasImages() {
				job.images, oerr = h.gen.loadEmbedImages(r.Context(), p.Inputs)
			}
			if oerr == nil && (p.HasMedia(openai.MediaAudio) || p.HasMedia(openai.MediaVideo)) {
				job.files, oerr = h.gen.loadEmbedMedia(r.Context(), p.Inputs)
			}
			return job, oerr
		},
		model:   func(j *embedJob) string { return j.req.Model },
		prepare: checkEmbedLimits,
		exec:    execEmbed,
		cache:   h.gen.embedCacheSpec,
		replay:  replayEmbed,
	}, w, r)
}

// loadEmbedImages loads, sniffs and size-checks every image of the inputs before any model is touched; remote
// images follow the same switch and bound as the images of a chat request.
func (g *Generator) loadEmbedImages(ctx context.Context, inputs []openai.EmbedInput) ([][]*imageRef, *openai.Error) {
	remote := 0
	for _, in := range inputs {
		for _, p := range in.Parts {
			if p.Image && isRemote(p.URL) {
				remote++
			}
		}
	}
	if remote > MaxRemoteImages {
		return nil, modalFailure(http.StatusBadRequest, wire.CodeTooManyImages, "input", "a request may reference at most %d remote images", MaxRemoteImages)
	}
	out := make([][]*imageRef, len(inputs))
	for i, in := range inputs {
		for _, p := range in.Parts {
			if !p.Image {
				continue
			}
			ref, oerr := g.resolveImage(ctx, p.URL)
			if oerr != nil {
				oerr.Param = ptr("input[" + itoa(i) + "]")
				return nil, oerr
			}
			out[i] = append(out[i], ref)
		}
	}
	return out, nil
}

func checkEmbedLimits(j *embedJob, l *models.Lease) (func(), error) {
	caps, err := engineCaps(l, func(c *wire.Capabilities) *wire.EmbeddingCaps { return c.Embedding })
	if err != nil {
		return nil, err
	}
	switch {
	case j.params.Dimensions > 0 && !caps.AllowsDimensions(j.params.Dimensions):
		return nil, dimensionsError(caps)
	case j.req.Instruction != "" && !caps.Instruction:
		return nil, modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, "instruction", "this model does not take an instruction")
	}
	if err := checkEmbedInputs(j, caps); err != nil {
		return nil, err
	}
	if (j.images == nil && j.files == nil) || l.Client == nil {
		return nil, nil // text only, or the pre-check against the probed capabilities: nothing to write yet
	}
	return putEmbedFiles(l, j)
}

// putEmbedFiles writes the images, audio and video of the job to the media directory; nothing stays behind on a
// failure.
func putEmbedFiles(l *models.Lease, j *embedJob) (func(), error) {
	var releases []func()
	release := func() {
		for _, r := range releases {
			r()
		}
	}
	if j.images != nil {
		r, err := putImages(l, flatten(j.images))
		if err != nil {
			return nil, err
		}
		releases = append(releases, r)
	}
	if j.files != nil {
		r, err := putMedia(l, flattenMedia(j.files))
		if err != nil {
			release()
			return nil, err
		}
		releases = append(releases, r)
	}
	return release, nil
}

func dimensionsError(caps *wire.EmbeddingCaps) error {
	if len(caps.MatryoshkaDimensions) > 0 {
		return openai.BadRequest("dimensions", "dimensions must be one of %v for this model", caps.MatryoshkaDimensions)
	}
	return openai.BadRequest("dimensions", "dimensions must be between %d and %d for this model", caps.MinDimensions, caps.Dimensions)
}

// checkEmbedInputs refuses inputs the model cannot take: a kind of media it does not list (system and multi-part
// inputs also need a multimodal model), and files beyond the model's limits.
func checkEmbedInputs(j *embedJob, caps *wire.EmbeddingCaps) error {
	if !caps.Multimodal() {
		switch _, plain := j.params.Texts(); {
		case j.params.HasImages():
			return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, "input", "this model embeds text only; it takes no images")
		case j.params.HasMedia(openai.MediaAudio), j.params.HasMedia(openai.MediaVideo):
			return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, "input", "this model embeds text only; it takes no audio or video")
		case !plain:
			return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, "input", "this model embeds plain text only: no system message and one text part per input")
		}
		return nil
	}
	for _, kind := range []string{wire.EmbedPartImage, wire.EmbedPartAudio, wire.EmbedPartVideo} {
		if j.params.HasMedia(kind) && !caps.Accepts(kind) {
			return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, "input", "this model takes no %s inputs; it takes %s", kind, strings.Join(caps.Inputs, ", "))
		}
	}
	if err := checkImageInputs(j, caps); err != nil {
		return err
	}
	return checkMediaInputs(j, caps)
}

func checkImageInputs(j *embedJob, caps *wire.EmbeddingCaps) error {
	if caps.Image == nil || j.images == nil {
		return nil
	}
	for i, refs := range j.images {
		if caps.Image.MaxImages > 0 && len(refs) > caps.Image.MaxImages {
			return modalFailure(http.StatusBadRequest, wire.CodeTooManyImages, "input["+itoa(i)+"]", "an input has %d images, the model accepts at most %d", len(refs), caps.Image.MaxImages)
		}
	}
	return checkImageFiles(flatten(j.images), caps.Image, "input")
}

func checkMediaInputs(j *embedJob, caps *wire.EmbeddingCaps) error {
	if j.files == nil {
		return nil
	}
	files := flattenMedia(j.files)
	if caps.Audio != nil {
		if err := checkAudioFiles(ofKind(files, openai.MediaAudio), caps.Audio, "input"); err != nil {
			return err
		}
	}
	if caps.Video != nil {
		return checkVideoFiles(ofKind(files, openai.MediaVideo), caps.Video, "input")
	}
	return nil
}

func flatten(groups [][]*imageRef) []*imageRef {
	var out []*imageRef
	for _, g := range groups {
		out = append(out, g...)
	}
	return out
}

// wireItems turns the inputs [lo, hi) into engine items; the image files exist by now.
func (j *embedJob) wireItems(lo, hi int) []wire.EmbedItem {
	items := make([]wire.EmbedItem, 0, hi-lo)
	for i := lo; i < hi; i++ {
		in := j.params.Inputs[i]
		item := wire.EmbedItem{System: in.System, Parts: make([]wire.EmbedPart, 0, len(in.Parts))}
		nextImage, nextFile := 0, 0
		for _, p := range in.Parts {
			switch {
			case p.Image:
				item.Parts = append(item.Parts, wire.EmbedPart{Type: wire.EmbedPartImage, Path: j.images[i][nextImage].file.Path})
				nextImage++
				continue
			case p.Media != "":
				item.Parts = append(item.Parts, wire.EmbedPart{Type: p.Media, Path: j.files[i][nextFile].file.Path})
				nextFile++
				continue
			}
			item.Parts = append(item.Parts, wire.EmbedPart{Type: wire.EmbedPartText, Text: p.Text})
		}
		items = append(items, item)
	}
	return items
}

// execEmbed splits an input list the model cannot take in one engine request into batches of its max_batch,
// runs them (in parallel up to the model's max_concurrency, else one after another), keeps the order and the
// indices of the input and sums the usage.
func execEmbed(w http.ResponseWriter, run *ModalRun, j *embedJob) (Units, error) {
	caps := run.Caps().Embedding
	inputs := len(j.params.Inputs)
	texts, plain := j.params.Texts()
	spans := splitSpans(inputs, caps.MaxBatch)
	results := make([]wire.Embeddings, len(spans))
	err := runSpans(run.Context(), spans, run.Caps().MaxConcurrency, func(ctx context.Context, i int, s span) error {
		op := wire.Embed{Dimensions: j.params.Dimensions, Instruction: j.req.Instruction, Truncate: j.params.Truncate}
		if plain {
			op.Input = texts[s.lo:s.hi]
		} else {
			op.Items = j.wireItems(s.lo, s.hi)
		}
		res, err := run.Client().Embed(ctx, op)
		results[i] = res
		return err
	})
	if err != nil {
		return Units{}, err
	}
	data := make([]openai.EmbeddingData, 0, inputs)
	var tokens int
	for i, s := range spans {
		part, err := embeddingData(results[i], s.hi-s.lo, j.params.Base64)
		if err != nil {
			return Units{}, err
		}
		for k := range part {
			part[k].Index = s.lo + k
		}
		data = append(data, part...)
		tokens += results[i].Usage.PromptTokens
	}
	resp := openai.EmbeddingResponse{
		Object: openai.ObjectList, Data: data, Model: run.Model,
		Usage: openai.TokenUsage{PromptTokens: tokens, TotalTokens: tokens},
	}
	units := Units{Items: inputs, InputTokens: tokens}
	if run.StoreJSON(modalInfo{Units: units}, resp) {
		w.Header().Set(HeaderCache, CacheStored)
	}
	WriteJSON(w, http.StatusOK, resp)
	return units, nil
}

// replayEmbed answers from a stored result.
func replayEmbed(w http.ResponseWriter, run *ModalRun, _ *embedJob) (Units, error) {
	v, resp, err := cachedResult[openai.EmbeddingResponse](run)
	if err != nil {
		return Units{}, err
	}
	resp.Model = run.Model
	WriteJSON(w, http.StatusOK, resp)
	return v.Info.Units, nil
}

// embeddingData splits the engine's row-major float32 block into one vector per input, as JSON number
// arrays or, for encoding_format base64, as base64 strings of little-endian float32.
func embeddingData(res wire.Embeddings, inputs int, asBase64 bool) ([]openai.EmbeddingData, error) {
	raw, err := base64.StdEncoding.DecodeString(res.Data)
	if err != nil || res.Encoding != wire.EmbeddingEncoding || res.Count != inputs || res.Dimensions < 1 ||
		len(raw) != res.Count*res.Dimensions*float32Bytes {
		return nil, fmt.Errorf("%w: embeddings frame does not match the request", engine.ErrUnexpectedReply)
	}
	row := res.Dimensions * float32Bytes
	out := make([]openai.EmbeddingData, res.Count)
	for i := range out {
		vec, err := encodeVector(raw[i*row:(i+1)*row], asBase64)
		if err != nil {
			return nil, err
		}
		out[i] = openai.EmbeddingData{Object: openai.ObjectEmbedding, Index: i, Embedding: vec}
	}
	return out, nil
}

func encodeVector(row []byte, asBase64 bool) (json.RawMessage, error) {
	if asBase64 {
		return json.Marshal(base64.StdEncoding.EncodeToString(row))
	}
	buf := make([]byte, 0, len(row)/float32Bytes*maxFloatChars)
	buf = append(buf, '[')
	for i := 0; i < len(row); i += float32Bytes {
		f := math.Float32frombits(binary.LittleEndian.Uint32(row[i:]))
		if math.IsNaN(float64(f)) || math.IsInf(float64(f), 0) {
			return nil, fmt.Errorf("%w: the embedding holds a non-finite value", engine.ErrUnexpectedReply)
		}
		if i > 0 {
			buf = append(buf, ',')
		}
		buf = strconv.AppendFloat(buf, float64(f), 'g', -1, 32)
	}
	return append(buf, ']'), nil
}

// maxFloatChars is a size hint for one printed float32.
const maxFloatChars = 14
