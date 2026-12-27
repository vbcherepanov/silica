package api

import (
	"context"
	"errors"
	"io"
	"net/http"
	"sort"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/voices"
)

// Handlers are the OpenAI-compatible routes.
type Handlers struct {
	gen      *Generator
	models   ModelProvider
	auth     Authenticator
	guard    Guard
	version  string
	timeout  time.Duration
	started  time.Time
	limits   BodyLimits
	maxItems int
	voices   *VoiceAPI
	live     LiveDeps
}

// HandlersDeps are the constructor dependencies of Handlers.
type HandlersDeps struct {
	Generator *Generator
	Models    ModelProvider
	// Auth checks the bearer tokens.
	Auth Authenticator
	// Guard counts failed token checks and locks out brute-forcing clients; may be nil.
	Guard   Guard
	Version string
	Timeout time.Duration
	// Limits are the body limits of the routes that have one of their own; zero keeps the router default.
	Limits BodyLimits
	// MaxItems is the most inputs or documents of one embeddings or rerank request; 0 means no limit.
	MaxItems int
	// Voices is the store of cloned-voice samples; nil answers the voice routes with 503.
	Voices *voices.Store
	// Live configures the live transcription socket.
	Live LiveDeps
}

// BodyLimits are the request body limits, in bytes, of the routes with a limit of their own.
type BodyLimits struct {
	Chat, Embeddings, Rerank, Transcriptions, Speech, Voices, Images, Separations int64
}

func NewHandlers(d HandlersDeps) *Handlers {
	return &Handlers{gen: d.Generator, models: d.Models, auth: d.Auth, guard: d.Guard,
		version: d.Version, timeout: d.Timeout, started: time.Now(), limits: d.Limits, maxItems: d.MaxItems, voices: &VoiceAPI{Store: d.Voices}, live: d.Live.withDefaults()}
}

// Register mounts every OpenAI-compatible and operational route.
func (h *Handlers) Register(r *Router) {
	authed := func(f http.HandlerFunc) http.Handler { return RequireToken(h.auth, h.guard, f) }
	r.Handle("GET /health", "health", http.HandlerFunc(h.health))
	r.Handle("GET /ping", "health", http.HandlerFunc(h.health))
	r.Handle("GET /version", "version", authed(h.versionInfo))
	r.Handle("GET /v1/models", "models", authed(h.listModels))
	r.HandleLimited("POST /v1/chat/completions", RouteChat, h.limits.Chat, authed(h.chat))
	r.HandleLimited("POST /v1/embeddings", RouteEmbeddings, h.limits.Embeddings, authed(h.embeddings))
	r.HandleLimited("POST /v1/rerank", RouteRerank, h.limits.Rerank, authed(h.rerank))
	r.HandleLimited("POST /v1/images/generations", RouteImages, h.limits.Images, authed(h.imageGenerations))
	r.HandleLimited("POST /v1/audio/transcriptions", RouteTranscription, h.limits.Transcriptions, authed(h.transcriptions))
	r.Handle("GET /v1/audio/transcriptions/realtime", RouteTranscriptionLive, authed(h.liveTranscribe))
	r.HandleLimited("POST /v1/audio/translations", RouteTranslation, h.limits.Transcriptions, authed(h.translations))
	r.HandleLimited("POST /v1/audio/separations", RouteSeparation, h.limits.Separations, authed(h.separations))
	r.HandleLimited("POST /v1/audio/voices", RouteVoices, h.limits.Voices, authed(h.voiceCreate))
	r.Handle("GET /v1/audio/voices", RouteVoices, authed(h.voiceList))
	r.Handle("GET /v1/audio/voices/{id}", RouteVoices, authed(h.voiceGet))
	r.Handle("DELETE /v1/audio/voices/{id}", RouteVoices, authed(h.voiceDelete))
	r.HandleLimited("POST /v1/audio/speech", RouteSpeech, h.limits.Speech, authed(h.speech))
	r.Handle("POST /v1/completions", RouteCompletion, authed(h.completions))
	r.Handle("POST /tokenize", RouteTokenize, authed(h.tokenize))
	r.Handle("POST /detokenize", RouteDetokenize, authed(h.detokenize))
}

func (h *Handlers) health(w http.ResponseWriter, _ *http.Request) {
	WriteJSON(w, http.StatusOK, struct {
		Status string `json:"status"`
	}{"ok"})
}

func (h *Handlers) versionInfo(w http.ResponseWriter, _ *http.Request) {
	WriteJSON(w, http.StatusOK, openai.Version{Version: h.version})
}

func (h *Handlers) listModels(w http.ResponseWriter, r *http.Request) {
	names := h.models.Names()
	grant := GrantOf(r.Context())
	canon := func(n string) string {
		if i, ok := names[n]; ok {
			return i.ID
		}
		return n
	}
	ids := make([]string, 0, len(names))
	for id, info := range names {
		if info.State != models.StateUnavailable && grant.Allows(info.ID, canon) {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)
	list := openai.ModelList{Object: openai.ObjectList, Data: make([]openai.ModelCard, 0, len(ids))}
	for _, id := range ids {
		list.Data = append(list.Data, modelCard(id, names[id], h.started))
	}
	WriteJSON(w, http.StatusOK, list)
}

func modelCard(name string, i models.Info, created time.Time) openai.ModelCard {
	return openai.ModelCard{
		ID: name, Object: openai.ObjectModel, Created: created.Unix(), OwnedBy: openai.OwnedBy, Root: name,
		MaxModelLen: i.MaxModelLen,
		Silica:      openai.SilicaInfo{State: string(i.State), Loaded: i.Loaded(), Kind: kindName(i.Kind), Capabilities: i.Modal},
	}
}

// kindName is the kind shown to clients; a model that was never loaded and has no configured kind is unknown.
func kindName(kind string) string {
	if kind == "" {
		return openai.KindUnknown
	}
	return kind
}

// endpoint wires one generation route: parse, start, stream or aggregate.
type endpoint[Req, Resp any] struct {
	parse  func(*http.Request) (*Req, openai.Params, *openai.Error)
	start  func(context.Context, *Req, openai.Params) (*Run, error)
	stream func(http.ResponseWriter, *Run, *Req, openai.Params)
	build  func(*Run, *Req) (Resp, error)
	// replay answers from the response cache: the same writers as a live answer, fed with the stored result.
	replay func(http.ResponseWriter, *Run, *Req, openai.Params)
}

func serveGeneration[Req, Resp any](ep endpoint[Req, Resp], w http.ResponseWriter, r *http.Request) {
	req, params, oerr := ep.parse(r)
	if oerr != nil {
		WriteError(w, oerr)
		return
	}
	ctx, oerr := withCacheMode(r.Context(), r.Header)
	if oerr != nil {
		WriteError(w, oerr)
		return
	}
	run, err := ep.start(ctx, req, params)
	if err != nil {
		WriteError(w, ToError(err))
		return
	}
	defer run.Close()
	SetModel(r.Context(), run.Model)
	run.SetHeaders(w.Header())
	if run.Hit() {
		ep.replay(w, run, req, params)
		return
	}
	if run.Stream() {
		ep.stream(w, run, req, params)
		return
	}
	resp, err := ep.build(run, req)
	if err != nil {
		run.Fail(err)
		WriteError(w, ToError(err))
		return
	}
	if run.CommitCache() {
		w.Header().Set(HeaderCache, CacheStored)
	}
	WriteJSON(w, http.StatusOK, resp)
}

func (h *Handlers) chat(w http.ResponseWriter, r *http.Request) {
	serveGeneration(endpoint[openai.ChatRequest, openai.ChatResponse]{
		parse: func(r *http.Request) (*openai.ChatRequest, openai.Params, *openai.Error) {
			return parseBody[openai.ChatRequest](r, (*openai.ChatRequest).Normalize)
		},
		start: h.gen.StartChat,
		stream: func(w http.ResponseWriter, run *Run, _ *openai.ChatRequest, p openai.Params) {
			StreamChat(w, run, p.IncludeUsage)
		},
		build: func(run *Run, _ *openai.ChatRequest) (openai.ChatResponse, error) { return ChatResponse(run) },
		replay: func(w http.ResponseWriter, run *Run, _ *openai.ChatRequest, p openai.Params) {
			ReplayChat(w, run, p.IncludeUsage)
		},
	}, w, r)
}

func (h *Handlers) completions(w http.ResponseWriter, r *http.Request) {
	serveGeneration(endpoint[openai.CompletionRequest, openai.CompletionResponse]{
		parse: func(r *http.Request) (*openai.CompletionRequest, openai.Params, *openai.Error) {
			return parseBody[openai.CompletionRequest](r, (*openai.CompletionRequest).Normalize)
		},
		start: h.gen.StartCompletion,
		stream: func(w http.ResponseWriter, run *Run, req *openai.CompletionRequest, p openai.Params) {
			StreamCompletion(w, run, req, p.IncludeUsage)
		},
		build: CompletionResponse,
		replay: func(w http.ResponseWriter, run *Run, req *openai.CompletionRequest, p openai.Params) {
			ReplayCompletion(w, run, req, p.IncludeUsage)
		},
	}, w, r)
}

// parseBody decodes the JSON body and runs the request's own validation.
func parseBody[T any](r *http.Request, normalize func(*T) (openai.Params, *openai.Error)) (*T, openai.Params, *openai.Error) {
	req, oerr := decodeBody[T](r)
	if oerr != nil {
		return nil, openai.Params{}, oerr
	}
	params, oerr := normalize(&req)
	return &req, params, oerr
}

// decodeBody reads and parses a JSON request body.
func decodeBody[T any](r *http.Request) (T, *openai.Error) {
	var zero T
	body, err := io.ReadAll(r.Body)
	if err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			return zero, openai.NewError(http.StatusRequestEntityTooLarge, openai.TypeInvalidRequest, CodePayloadTooLarge, "request body is too large")
		}
		return zero, openai.BadRequest("", "cannot read request body: %v", err)
	}
	return openai.Decode[T](body)
}

// RegisterMetrics mounts GET /metrics without any key check: only the admin socket serves it.
func RegisterMetrics(r *Router, metrics http.Handler) {
	r.Handle("GET /metrics", "metrics", metrics)
}
