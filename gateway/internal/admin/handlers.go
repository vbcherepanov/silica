package admin

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strconv"

	"github.com/vbcherepanov/silica/gateway/internal/api"
	"github.com/vbcherepanov/silica/gateway/internal/limits"
	"github.com/vbcherepanov/silica/gateway/internal/respcache"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/sse"
)

const (
	defaultRequestLimit = 100
	maxRequestLimit     = JournalCapacity + 1000
	apiPrefix           = "/admin/api"
	eventsPath          = apiPrefix + "/events"
)

// Handlers are the admin API routes.
type Handlers struct {
	svc       *Service
	hub       *Hub
	done      <-chan struct{}
	rt        *routing.Service
	tok       *TokenService
	lim       *limits.Service
	net       func() NetworkView
	voices    *api.VoiceAPI
	voiceBody int64
	modelHub  *HubDeps
	cache     *respcache.Cache
}

// HandlersDeps are the constructor dependencies of Handlers.
type HandlersDeps struct {
	Service *Service
	Hub     *Hub
	// Done ends long-lived SSE connections on shutdown.
	Done <-chan struct{}
	// Routing serves /admin/api/routing/*; nil leaves those routes unmounted.
	Routing *routing.Service
	// Tokens serves /admin/api/tokens*; nil leaves those routes unmounted.
	Tokens *TokenService
	// Limits serves /admin/api/limits*; nil leaves those routes unmounted.
	Limits *limits.Service
	// Network serves GET /admin/api/network; nil leaves it unmounted.
	Network func() NetworkView
	// Voices serves /admin/api/voices*; nil leaves those routes unmounted. VoiceBodyLimit is the body limit of
	// a voice upload (the rest of the admin API has a tiny one).
	Voices         *api.VoiceAPI
	VoiceBodyLimit int64
	// ModelHub serves /admin/api/hub/*; nil leaves those routes unmounted.
	ModelHub *HubDeps
	// ResponseCache serves /admin/api/response-cache*; nil leaves those routes unmounted.
	ResponseCache *respcache.Cache
}

// NewHandlers builds the admin routes.
func NewHandlers(d HandlersDeps) *Handlers {
	return &Handlers{svc: d.Service, hub: d.Hub, done: d.Done, rt: d.Routing, tok: d.Tokens, lim: d.Limits, net: d.Network, voices: d.Voices, voiceBody: d.VoiceBodyLimit, modelHub: d.ModelHub, cache: d.ResponseCache}
}

// Register mounts the admin API on the router.
func (h *Handlers) Register(r *api.Router) {
	r.Handle("GET "+apiPrefix+"/overview", "admin_overview", http.HandlerFunc(h.overview))
	r.Handle("GET "+apiPrefix+"/models", "admin_models", http.HandlerFunc(h.models))
	r.Handle("POST "+apiPrefix+"/models/{id}/load", "admin_load", http.HandlerFunc(h.load))
	r.Handle("POST "+apiPrefix+"/models/{id}/unload", "admin_unload", http.HandlerFunc(h.unload))
	r.Handle("POST "+apiPrefix+"/models/{id}/pin", "admin_pin", http.HandlerFunc(h.pin))
	r.Handle("POST "+apiPrefix+"/models/{id}/default", "admin_default", http.HandlerFunc(h.setDefault))
	r.Handle("POST "+apiPrefix+"/models/{id}/activate", "admin_activate", http.HandlerFunc(h.activate))
	r.Handle("POST "+apiPrefix+"/rescan", "admin_rescan", http.HandlerFunc(h.rescan))
	r.Handle("GET "+apiPrefix+"/requests", "admin_requests", http.HandlerFunc(h.requests))
	r.Handle("GET "+eventsPath, "admin_events", http.HandlerFunc(h.events))
	if h.rt != nil {
		h.registerRouting(r)
	}
	if h.tok != nil {
		h.registerTokens(r)
	}
	if h.lim != nil {
		h.registerLimits(r)
	}
	if h.voices != nil {
		h.registerVoices(r)
	}
	if h.modelHub != nil {
		h.registerModelHub(r)
	}
	if h.cache != nil {
		h.registerResponseCache(r)
	}
	if h.net != nil {
		r.Handle("GET "+apiPrefix+"/network", "admin_network", http.HandlerFunc(h.network))
	}
	r.Handle(apiPrefix+"/", "admin_unknown", http.HandlerFunc(h.unknown))
}

func fail(w http.ResponseWriter, err error) {
	status, body := httpError(err)
	api.WriteJSON(w, status, body)
}

func badRequest(w http.ResponseWriter, msg string) {
	api.WriteJSON(w, http.StatusBadRequest, ErrorBody{Error: ErrorDetail{Code: CodeBadRequest, Message: msg}})
}

func (h *Handlers) unknown(w http.ResponseWriter, _ *http.Request) {
	api.WriteJSON(w, http.StatusNotFound, ErrorBody{Error: ErrorDetail{Code: CodeNotFound, Message: "unknown admin route"}})
}

func (h *Handlers) overview(w http.ResponseWriter, _ *http.Request) {
	api.WriteJSON(w, http.StatusOK, h.svc.Overview())
}

func (h *Handlers) models(w http.ResponseWriter, _ *http.Request) {
	api.WriteJSON(w, http.StatusOK, ModelsResponse{Models: h.svc.Models()})
}

func (h *Handlers) load(w http.ResponseWriter, r *http.Request) {
	v, err := h.svc.Load(r.PathValue("id"))
	reply(w, http.StatusAccepted, v, err)
}

func (h *Handlers) activate(w http.ResponseWriter, r *http.Request) {
	v, err := h.svc.Activate(r.PathValue("id"))
	reply(w, http.StatusAccepted, v, err)
}

func (h *Handlers) setDefault(w http.ResponseWriter, r *http.Request) {
	v, err := h.svc.SetDefault(r.PathValue("id"))
	reply(w, http.StatusOK, v, err)
}

func (h *Handlers) unload(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeOptional[UnloadRequest](w, r)
	if ok {
		v, err := h.svc.Unload(r.PathValue("id"), body.Force)
		reply(w, http.StatusAccepted, v, err)
	}
}

func (h *Handlers) pin(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeOptional[PinRequest](w, r)
	if !ok {
		return
	}
	if _, err := h.svc.models.Get(r.PathValue("id")); err != nil {
		fail(w, err)
		return
	}
	if body.Pinned == nil {
		badRequest(w, `the body must be {"pinned": true} or {"pinned": false}`)
		return
	}
	v, err := h.svc.Pin(r.PathValue("id"), *body.Pinned)
	reply(w, http.StatusOK, v, err)
}

func (h *Handlers) rescan(w http.ResponseWriter, _ *http.Request) {
	v, err := h.svc.Rescan()
	if err == nil && h.lim != nil {
		h.lim.RestoreFor(v.Added)
	}
	reply(w, http.StatusOK, v, err)
}

func (h *Handlers) requests(w http.ResponseWriter, r *http.Request) {
	limit, err := parseLimit(r.URL.Query().Get("limit"))
	if err != nil {
		badRequest(w, err.Error())
		return
	}
	api.WriteJSON(w, http.StatusOK, RequestsResponse{Requests: h.svc.Requests(limit)})
}

func (h *Handlers) events(w http.ResponseWriter, r *http.Request) {
	frames, cancel := h.hub.Subscribe()
	defer cancel()
	sw := sse.New(w)
	if sse.Event(sw, eventSnapshot, h.svc.Snapshot()) != nil {
		return
	}
	for {
		select {
		case f := <-frames:
			if sse.Event(sw, f.Event, f.Data) != nil {
				return
			}
		case <-r.Context().Done():
			return
		case <-h.done:
			return
		}
	}
}

// reply writes a (value, error) result with the success status.
func reply[T any](w http.ResponseWriter, status int, v T, err error) {
	if err != nil {
		fail(w, err)
		return
	}
	api.WriteJSON(w, status, v)
}

// decodeOptional parses a JSON body; an empty body yields the zero value.
func decodeOptional[T any](w http.ResponseWriter, r *http.Request) (T, bool) {
	var v T
	err := json.NewDecoder(r.Body).Decode(&v)
	if err != nil && !errors.Is(err, io.EOF) {
		badRequest(w, "invalid JSON body: "+err.Error())
		return v, false
	}
	return v, true
}

func parseLimit(raw string) (int, error) {
	if raw == "" {
		return defaultRequestLimit, nil
	}
	n, err := strconv.Atoi(raw)
	if err != nil || n < 1 || n > maxRequestLimit {
		return 0, errors.New("limit must be a positive integer up to " + strconv.Itoa(maxRequestLimit))
	}
	return n, nil
}
