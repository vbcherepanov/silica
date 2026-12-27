package admin

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/api"
	"github.com/vbcherepanov/silica/gateway/internal/respcache"
)

const responseCachePath = apiPrefix + "/response-cache"

// maxCacheBodyBytes bounds the body of a settings change or a clear request.
const maxCacheBodyBytes = 64 << 10

// ResponseCacheSettingsView is the settings of the response cache as the admin API shows them.
type ResponseCacheSettingsView struct {
	Enabled      bool   `json:"enabled"`
	Scope        string `json:"scope"`
	AllowSampled bool   `json:"allow_sampled"`
	// TTL is a Go duration such as "168h0m0s".
	TTL string `json:"ttl"`
	// MaxBytes is a number of bytes, or "auto".
	MaxBytes      respcache.Bytes `json:"max_bytes"`
	MaxEntryBytes int64           `json:"max_entry_bytes"`
	Kinds         map[string]bool `json:"kinds"`
}

// ResponseCacheKindView is the counters of one kind of answer since the gateway started.
type ResponseCacheKindView struct {
	Entries        int   `json:"entries"`
	Hits           int64 `json:"hits"`
	Misses         int64 `json:"misses"`
	Stores         int64 `json:"stores"`
	Evictions      int64 `json:"evictions"`
	Bypasses       int64 `json:"bypasses"`
	InflightShared int64 `json:"inflight_shared"`
}

// ResponseCacheView is GET /admin/api/response-cache.
type ResponseCacheView struct {
	Enabled bool  `json:"enabled"`
	Entries int   `json:"entries"`
	Bytes   int64 `json:"bytes"`
	// MaxBytes is the cap in force; 0 while the cache was never opened.
	MaxBytes int64 `json:"max_bytes"`
	// OldestAgeSeconds is the age of the oldest entry; 0 when there are none.
	OldestAgeSeconds float64 `json:"oldest_age_seconds"`
	Corrupt          int64   `json:"corrupt_entries_dropped"`
	// Scanning is true while the entries left on disk are being indexed; lookups miss until it is done.
	Scanning bool `json:"scanning"`
	// Unavailable says why the cache is on but cannot be used (for example another process holds its directory).
	Unavailable string                           `json:"unavailable"`
	Kinds       map[string]ResponseCacheKindView `json:"kinds"`
	Settings    ResponseCacheSettingsView        `json:"settings"`
}

// ResponseCacheClearRequest is the body of POST /admin/api/response-cache/clear; both fields are optional and
// together narrow what is removed (neither removes everything).
type ResponseCacheClearRequest struct {
	Kind  string `json:"kind"`
	Model string `json:"model"`
}

// ResponseCacheClearResponse says what a clear removed.
type ResponseCacheClearResponse struct {
	RemovedEntries int   `json:"removed_entries"`
	RemovedBytes   int64 `json:"removed_bytes"`
}

func (h *Handlers) registerResponseCache(r *api.Router) {
	r.Handle("GET "+responseCachePath, "admin_response_cache", http.HandlerFunc(h.cacheGet))
	r.Handle("POST "+responseCachePath+"/clear", "admin_response_cache_clear", http.HandlerFunc(h.cacheClear))
	r.Handle("PUT "+responseCachePath+"/settings", "admin_response_cache_settings", http.HandlerFunc(h.cachePut))
}

func (h *Handlers) cacheView() ResponseCacheView {
	st := h.cache.Stats()
	v := ResponseCacheView{
		Enabled: st.Enabled, Entries: st.Entries, Bytes: st.Bytes, MaxBytes: st.MaxBytes, OldestAgeSeconds: st.OldestAge.Seconds(),
		Corrupt: st.Corrupt, Scanning: st.Scanning, Unavailable: st.Unavailable, Kinds: make(map[string]ResponseCacheKindView, len(st.ByKind)), Settings: settingsView(h.cache.Settings()),
	}
	for k, n := range st.ByKind {
		v.Kinds[string(k)] = ResponseCacheKindView(n)
	}
	return v
}

func settingsView(s respcache.Settings) ResponseCacheSettingsView {
	v := ResponseCacheSettingsView{
		Enabled: s.Enabled, Scope: s.Scope, AllowSampled: s.AllowSampled, TTL: s.TTL.Round(time.Second).String(),
		MaxBytes: respcache.Bytes(s.MaxBytes), MaxEntryBytes: s.MaxEntryBytes, Kinds: make(map[string]bool, len(s.Kinds)),
	}
	for k, on := range s.Kinds {
		v.Kinds[string(k)] = on
	}
	return v
}

func (h *Handlers) cacheGet(w http.ResponseWriter, _ *http.Request) {
	api.WriteJSON(w, http.StatusOK, h.cacheView())
}

func (h *Handlers) cacheClear(w http.ResponseWriter, r *http.Request) {
	var req ResponseCacheClearRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, maxCacheBodyBytes)).Decode(&req); err != nil && !errors.Is(err, io.EOF) {
		badRequest(w, "invalid JSON body: "+err.Error())
		return
	}
	var kind respcache.Kind
	if req.Kind != "" {
		k, ok := respcache.ParseKind(req.Kind)
		if !ok {
			badRequest(w, "kind must be one of "+kindNames())
			return
		}
		kind = k
	}
	entries, bytes := h.cache.Clear(kind, req.Model)
	api.WriteJSON(w, http.StatusOK, ResponseCacheClearResponse{RemovedEntries: entries, RemovedBytes: bytes})
}

func kindNames() string {
	out := ""
	for i, k := range respcache.AllKinds {
		if i > 0 {
			out += ", "
		}
		out += string(k)
	}
	return out
}

func (h *Handlers) cachePut(w http.ResponseWriter, r *http.Request) {
	raw, err := io.ReadAll(io.LimitReader(r.Body, maxCacheBodyBytes))
	if err != nil {
		badRequest(w, "cannot read the request body: "+err.Error())
		return
	}
	patch, err := respcache.ParsePatch(raw)
	if err != nil {
		badRequest(w, err.Error())
		return
	}
	s, err := h.cache.Apply(patch)
	if err != nil {
		badRequest(w, "invalid settings: "+err.Error())
		return
	}
	api.WriteJSON(w, http.StatusOK, settingsView(s))
}
