package api

import (
	"encoding/json"
	"io"

	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/respcache"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// The keys below hash the normalised parameters of a request, never its raw body: what is left out (user,
// priority, stream, stream_options, request ids) does not change the answer, only its shape or its accounting.

// genParams adds the parameters every generation request shares.
func genParams(b *respcache.Builder, p openai.Params) {
	b.Value("sampling", p.Sampling).OptInt("max_tokens", p.MaxTokens).Int("n", int64(p.N)).Strs("stop", p.Stop)
	b.Bool("logprobs", p.Logprobs).Int("top_logprobs", int64(p.TopLogprobs))
	b.JSON("response_format", p.Structured.ResponseFormat).Value("grammar", p.Structured.Grammar).JSON("tool_choice", p.Structured.ToolChoice)
}

func (g *Generator) chatCacheSpec(req *openai.ChatRequest, p openai.Params, imgs *chatImages) *CacheSpec {
	if g.cache == nil {
		return nil
	}
	return &CacheSpec{
		Kind: respcache.KindChat, Deterministic: deterministicText(p),
		Digest: func() (respcache.Digest, error) {
			b := respcache.NewBuilder(respcache.KindChat)
			b.JSON("messages", req.Messages).JSON("tools", req.EffectiveTools())
			genParams(b, p)
			b.JSON("chat_template_kwargs", req.ChatTemplateKwargs).Str("reasoning_effort", p.ReasoningEffort).Value("thinking_budget", p.ThinkingBudget)
			b.OptBool("add_generation_prompt", req.AddGenerationPrompt).Bool("continue_final_message", req.ContinueFinalMessage)
			if imgs != nil {
				for _, ref := range imgs.refs {
					b.Content("image", ref.data)
				}
			}
			return b.Sum()
		},
	}
}

func (g *Generator) completionCacheSpec(req *openai.CompletionRequest, p openai.Params) *CacheSpec {
	if g.cache == nil {
		return nil
	}
	return &CacheSpec{
		Kind: respcache.KindCompletions, Deterministic: deterministicText(p),
		Digest: func() (respcache.Digest, error) {
			b := respcache.NewBuilder(respcache.KindCompletions)
			b.Value("prompt", req.Prompt).Bool("echo", req.Echo)
			genParams(b, p)
			return b.Sum()
		},
	}
}

// modalValue is a stored answer of a modality route: the header of the entry and, for small typed results, the
// decoded result. Audio and images stay in the payload to be streamed.
type modalValue struct {
	Info   modalInfo
	Result any
}

// modalInfo is the header kept next to a stored modality answer.
type modalInfo struct {
	Units Units `json:"units"`
	// Rate and Bytes describe stored audio: its sample rate and the bytes of raw PCM16 in the payload.
	Rate  int   `json:"rate,omitempty"`
	Bytes int64 `json:"bytes,omitempty"`
	// Images lists the pictures in the payload, in order.
	Images []imageInfo `json:"images,omitempty"`
	// Separation describes the streams of a stored speech separation, in the order of the payload.
	Separation *separationInfo `json:"separation,omitempty"`
}

type imageInfo struct {
	Seed  int64 `json:"seed"`
	Bytes int64 `json:"bytes"`
}

// loadTyped reads the header and decodes the payload into a new T.
func loadTyped[T any](hit *respcache.Hit) (any, error) {
	var info modalInfo
	if err := json.Unmarshal(hit.Meta.Info, &info); err != nil {
		return nil, err
	}
	var res T
	if err := json.NewDecoder(hit.Payload()).Decode(&res); err != nil {
		return nil, err
	}
	return &modalValue{Info: info, Result: &res}, nil
}

// loadStreamed reads the header of an answer whose payload is replayed as a stream, and checks that the payload is
// as long as the header says.
func loadStreamed(hit *respcache.Hit) (any, error) {
	var info modalInfo
	if err := json.Unmarshal(hit.Meta.Info, &info); err != nil {
		return nil, err
	}
	want := info.Bytes
	for _, img := range info.Images {
		want += img.Bytes
	}
	if want != hit.Meta.PayloadBytes || want == 0 {
		return nil, io.ErrUnexpectedEOF
	}
	return &modalValue{Info: info}, nil
}

// cachedValue is the stored answer a replay serves; errCacheValue when it is not of the shape the route stores.
func cachedValue(run *ModalRun) (*modalValue, error) {
	v, ok := run.CacheValue().(*modalValue)
	if !ok {
		return nil, errCacheValue
	}
	return v, nil
}

// cachedResult is the typed result of a stored answer.
func cachedResult[T any](run *ModalRun) (*modalValue, T, error) {
	var zero T
	v, err := cachedValue(run)
	if err != nil {
		return nil, zero, err
	}
	res, ok := v.Result.(*T)
	if !ok {
		return nil, zero, errCacheValue
	}
	return v, *res, nil
}

func (g *Generator) embedCacheSpec(j *embedJob) *CacheSpec {
	if g.cache == nil {
		return nil
	}
	return &CacheSpec{
		Kind: respcache.KindEmbeddings, Deterministic: true, Load: loadTyped[openai.EmbeddingResponse],
		Digest: func() (respcache.Digest, error) {
			b := respcache.NewBuilder(respcache.KindEmbeddings)
			b.Int("inputs", int64(len(j.params.Inputs)))
			for i, in := range j.params.Inputs {
				b.Str("system", in.System).Int("parts", int64(len(in.Parts)))
				nextImage, nextFile := 0, 0
				for _, p := range in.Parts {
					switch {
					case p.Image:
						b.Str("part", wire.EmbedPartImage).Content("image", j.images[i][nextImage].data)
						nextImage++
					case p.Media != "":
						b.Str("part", p.Media).Content("media", j.files[i][nextFile].data)
						nextFile++
					default:
						b.Str("part", wire.EmbedPartText).Str("text", p.Text)
					}
				}
			}
			b.Str("instruction", j.req.Instruction).Int("dimensions", int64(j.params.Dimensions)).Bool("truncate", j.params.Truncate).Bool("base64", j.params.Base64)
			return b.Sum()
		},
	}
}

func (g *Generator) rerankCacheSpec(j *rerankJob) *CacheSpec {
	if g.cache == nil {
		return nil
	}
	return &CacheSpec{
		Kind: respcache.KindRerank, Deterministic: true, Load: loadTyped[openai.RerankResponse],
		Digest: func() (respcache.Digest, error) {
			b := respcache.NewBuilder(respcache.KindRerank)
			b.Str("query", j.req.Query).Strs("documents", j.req.Documents).Str("instruction", j.req.Instruction)
			b.Bool("truncate", j.params.Truncate).Int("top_n", int64(j.params.TopN)).Bool("return_documents", j.params.ReturnDocuments)
			return b.Sum()
		},
	}
}

func (g *Generator) transcribeCacheSpec(j *transcribeJob) *CacheSpec {
	if g.cache == nil {
		return nil
	}
	// The fields are read from the request, not from the params that the capability check rewrites for the model it
	// meets: the same request must have the same key before and after the model was probed.
	language, prompt, format, grans, task := j.req.Language, j.req.Prompt, j.req.ResponseFormat, j.req.Granularities, j.params.Task
	return &CacheSpec{
		Kind: respcache.KindTranscriptions, Deterministic: true, Load: loadTyped[wire.Transcript],
		Digest: func() (respcache.Digest, error) {
			b := respcache.NewBuilder(respcache.KindTranscriptions)
			b.Content("audio", j.req.Audio).Str("language", language).Str("task", task).Str("prompt", prompt)
			b.Strs("timestamp_granularities", grans).Str("response_format", format)
			return b.Sum()
		},
	}
}

func (g *Generator) separateCacheSpec(j *separateJob) *CacheSpec {
	if g.cache == nil {
		return nil
	}
	return &CacheSpec{
		Kind: respcache.KindSeparations, Deterministic: true, Load: loadStreamed,
		Digest: func() (respcache.Digest, error) {
			b := respcache.NewBuilder(respcache.KindSeparations)
			b.Content("audio", j.req.Audio).Int("speakers", int64(j.params.Speakers))
			return b.Sum()
		},
	}
}

func (g *Generator) speechCacheSpec(j *speechJob) *CacheSpec {
	if g.cache == nil {
		return nil
	}
	// A stored voice is identified by the bytes of its sample and its text, never by its name: the name can be
	// given to another sample. The values are taken now, before the capability check adjusts the job.
	ref, refText, voice := j.ref, j.refText, j.voice
	return &CacheSpec{
		Kind: respcache.KindSpeech, Deterministic: true, Load: loadStreamed,
		Digest: func() (respcache.Digest, error) {
			b := respcache.NewBuilder(respcache.KindSpeech)
			b.Str("input", j.req.Input).Str("voice", voice).OptFloat("speed", j.req.Speed).Str("language", j.req.Language)
			b.Str("instructions", j.req.Instructions).Str("response_format", j.req.ResponseFormat).Str("stream_format", j.req.StreamFormat)
			b.Bool("cloned", ref != nil)
			if ref != nil {
				b.Content("reference_audio", ref).Str("reference_text", refText)
			}
			return b.Sum()
		},
	}
}

func (g *Generator) imageCacheSpec(j *imageJob) *CacheSpec {
	if g.cache == nil {
		return nil
	}
	return &CacheSpec{
		Kind: respcache.KindImages, Deterministic: j.req.Seed != nil, Never: j.req.Seed == nil, Load: loadStreamed,
		Digest: func() (respcache.Digest, error) {
			b := respcache.NewBuilder(respcache.KindImages)
			b.Str("prompt", j.req.Prompt).Str("negative_prompt", j.req.NegativePrompt).Int("width", int64(j.params.Width)).Int("height", int64(j.params.Height))
			b.OptInt("steps", j.req.Steps).OptFloat("guidance", j.req.Guidance).Int("n", int64(j.params.N)).OptInt64("seed", j.req.Seed)
			return b.Sum()
		},
	}
}
