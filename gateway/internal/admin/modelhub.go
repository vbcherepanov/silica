package admin

import (
	"context"
	"errors"
	"net/http"
	"strconv"

	"github.com/vbcherepanov/silica/gateway/internal/api"
	"github.com/vbcherepanov/silica/gateway/internal/hub"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
)

const hubPath = apiPrefix + "/hub"

// Error codes of the model hub routes.
const (
	CodeNoModelsDir        = "no_models_dir"
	CodeInsufficientDisk   = "insufficient_disk"
	CodeGatedRepo          = "gated_repo"
	CodeHubAuthRequired    = "hub_auth_required"
	CodeUnsupportedModel   = "unsupported_model"
	CodeNotFoundOrPrivate  = "not_found_or_private"
	CodeHubRateLimited     = "hub_rate_limited"
	CodeHubUnavailable     = "hub_unavailable"
	CodeHubBadResponse     = "hub_bad_response"
	CodeVariantRequired    = "variant_required"
	CodeUnknownVariant     = "unknown_variant"
	CodeAlreadyInstalled   = "already_installed"
	CodeDownloadInProgress = "download_in_progress"
	CodeDownloadNotFound   = "download_not_found"
	CodeInvalidHubToken    = "invalid_hub_token"
)

type hubDownload = hub.DownloadView

// ModelCatalog is the catalog part of the model hub.
type ModelCatalog interface {
	Search(ctx context.Context, req hub.SearchRequest) (hub.SearchResponse, error)
	Detail(ctx context.Context, id, revision string) (hub.Detail, error)
	Featured(ctx context.Context) hub.FeaturedResponse
}

// DownloadManager is the download part of the model hub.
type DownloadManager interface {
	StartDownload(ctx context.Context, req hub.StartRequest) (hub.DownloadView, error)
	List() []hub.DownloadView
	Active() []hub.DownloadView
	Version() uint64
	Get(id string) (hub.DownloadView, error)
	Pause(id string) (hub.DownloadView, error)
	Resume(id string) (hub.DownloadView, error)
	Cancel(id string) (hub.DownloadView, error)
	Remove(id string) error
	ClearFinished() (int, error)
	Disk() (hub.DiskStatus, error)
}

// HubTokens is the hub token store.
type HubTokens interface {
	Status() hub.TokenStatus
	Set(token string) (hub.TokenStatus, error)
	Delete() (hub.TokenStatus, error)
}

// HubDeps are the model hub services the routes need.
type HubDeps struct {
	Catalog   ModelCatalog
	Downloads DownloadManager
	Token     HubTokens
	// BaseURL is the hub the catalog talks to; ModelsDir is where downloads install, "" when the gateway has none.
	BaseURL   string
	ModelsDir string
}

// HubInfo is the answer of GET /admin/api/hub.
type HubInfo struct {
	BaseURL string `json:"base_url"`
	// DownloadsEnabled is false when the gateway has no models directory: search works, downloads are refused.
	DownloadsEnabled bool            `json:"downloads_enabled"`
	ModelsDir        *string         `json:"models_dir"`
	Token            hub.TokenStatus `json:"token"`
	// Disk is the disk rule of downloads, null without a models directory.
	// A download of N bytes is accepted when free_bytes >= N + reserved_bytes + min_free_bytes.
	FreeBytes     *int64 `json:"free_bytes"`
	MinFreeBytes  *int64 `json:"min_free_bytes"`
	ReservedBytes *int64 `json:"reserved_bytes"`
}

// DownloadRequest is the body of POST /admin/api/hub/downloads.
type DownloadRequest struct {
	Repo     string   `json:"repo"`
	Revision string   `json:"revision"`
	Variant  string   `json:"variant"`
	Files    []string `json:"files"`
	Name     string   `json:"name"`
	// AllowUnsupported downloads a repository the engine cannot load (the catalog marks it supported: false).
	AllowUnsupported bool `json:"allow_unsupported"`
}

// DownloadsResponse is the answer of GET /admin/api/hub/downloads.
type DownloadsResponse struct {
	Downloads []hub.DownloadView `json:"downloads"`
}

// DownloadsEvent is the data of the "downloads" server-sent event.
type DownloadsEvent struct {
	Downloads []hub.DownloadView `json:"downloads"`
}

// RemovedResponse is the answer of the routes that forget finished downloads.
type RemovedResponse struct {
	Removed int `json:"removed"`
}

// TokenRequest is the body of PUT /admin/api/hub/token.
type TokenRequest struct {
	Token string `json:"token"`
}

func (h *Handlers) registerModelHub(r *api.Router) {
	r.Handle("GET "+hubPath, "admin_hub", http.HandlerFunc(h.hubInfo))
	r.Handle("GET "+hubPath+"/search", "admin_hub_search", http.HandlerFunc(h.hubSearch))
	r.Handle("GET "+hubPath+"/models/{owner}/{name}", "admin_hub_model", http.HandlerFunc(h.hubModel))
	r.Handle("GET "+hubPath+"/featured", "admin_hub_featured", http.HandlerFunc(h.hubFeatured))
	r.Handle("GET "+hubPath+"/downloads", "admin_hub_downloads", http.HandlerFunc(h.hubDownloads))
	r.Handle("POST "+hubPath+"/downloads", "admin_hub_download_start", http.HandlerFunc(h.hubDownloadStart))
	r.Handle("POST "+hubPath+"/downloads/clear", "admin_hub_downloads_clear", http.HandlerFunc(h.hubDownloadsClear))
	r.Handle("GET "+hubPath+"/downloads/{id}", "admin_hub_download", http.HandlerFunc(h.hubDownload))
	r.Handle("POST "+hubPath+"/downloads/{id}/pause", "admin_hub_download_pause", http.HandlerFunc(h.hubDownloadPause))
	r.Handle("POST "+hubPath+"/downloads/{id}/resume", "admin_hub_download_resume", http.HandlerFunc(h.hubDownloadResume))
	r.Handle("POST "+hubPath+"/downloads/{id}/cancel", "admin_hub_download_cancel", http.HandlerFunc(h.hubDownloadCancel))
	r.Handle("DELETE "+hubPath+"/downloads/{id}", "admin_hub_download_remove", http.HandlerFunc(h.hubDownloadRemove))
	r.Handle("GET "+hubPath+"/token", "admin_hub_token", http.HandlerFunc(h.hubTokenStatus))
	r.Handle("PUT "+hubPath+"/token", "admin_hub_token_set", http.HandlerFunc(h.hubTokenSet))
	r.Handle("DELETE "+hubPath+"/token", "admin_hub_token_delete", http.HandlerFunc(h.hubTokenDelete))
}

func (h *Handlers) hubInfo(w http.ResponseWriter, _ *http.Request) {
	info := HubInfo{BaseURL: h.modelHub.BaseURL, DownloadsEnabled: h.modelHub.ModelsDir != "", Token: h.modelHub.Token.Status()}
	if h.modelHub.ModelsDir != "" {
		info.ModelsDir = &h.modelHub.ModelsDir
		disk, err := h.modelHub.Downloads.Disk()
		if err != nil {
			fail(w, err)
			return
		}
		info.FreeBytes, info.MinFreeBytes, info.ReservedBytes = &disk.FreeBytes, &disk.MinFreeBytes, &disk.ReservedBytes
	}
	api.WriteJSON(w, http.StatusOK, info)
}

func (h *Handlers) hubSearch(w http.ResponseWriter, r *http.Request) {
	req, err := searchRequest(r)
	if err != nil {
		fail(w, err)
		return
	}
	res, err := h.modelHub.Catalog.Search(r.Context(), req)
	reply(w, http.StatusOK, res, err)
}

// searchRequest reads the query string of a search; numbers and flags that do not parse are request errors.
func searchRequest(r *http.Request) (hub.SearchRequest, error) {
	q := r.URL.Query()
	req := hub.SearchRequest{
		Query: q.Get("q"), Kind: q.Get("kind"), Format: q.Get("format"), Author: q.Get("author"), Sort: q.Get("sort"),
		Cursor: q.Get("cursor"), Sizes: true,
	}
	if v := q.Get("limit"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil {
			return req, &hub.RequestError{Field: "limit", Message: "must be an integer"}
		}
		req.Limit = n
	}
	if v := q.Get("sizes"); v != "" {
		b, err := strconv.ParseBool(v)
		if err != nil {
			return req, &hub.RequestError{Field: "sizes", Message: "must be true or false"}
		}
		req.Sizes = b
	}
	if v := q.Get("supported"); v != "" {
		b, err := strconv.ParseBool(v)
		if err != nil {
			return req, &hub.RequestError{Field: "supported", Message: "must be true or false"}
		}
		req.IncludeUnsupported = !b
	}
	return req, nil
}

func (h *Handlers) hubModel(w http.ResponseWriter, r *http.Request) {
	d, err := h.modelHub.Catalog.Detail(r.Context(), r.PathValue("owner")+"/"+r.PathValue("name"), r.URL.Query().Get("revision"))
	reply(w, http.StatusOK, d, err)
}

func (h *Handlers) hubFeatured(w http.ResponseWriter, r *http.Request) {
	api.WriteJSON(w, http.StatusOK, h.modelHub.Catalog.Featured(r.Context()))
}

func (h *Handlers) hubDownloads(w http.ResponseWriter, _ *http.Request) {
	api.WriteJSON(w, http.StatusOK, DownloadsResponse{Downloads: h.modelHub.Downloads.List()})
}

func (h *Handlers) hubDownloadStart(w http.ResponseWriter, r *http.Request) {
	body, err := decodeBody[DownloadRequest](r)
	if err != nil {
		fail(w, requestError(err))
		return
	}
	v, err := h.modelHub.Downloads.StartDownload(r.Context(), hub.StartRequest{Repo: body.Repo, Revision: body.Revision, Variant: body.Variant, Files: body.Files, Name: body.Name, AllowUnsupported: body.AllowUnsupported})
	reply(w, http.StatusAccepted, v, err)
}

func (h *Handlers) hubDownload(w http.ResponseWriter, r *http.Request) {
	v, err := h.modelHub.Downloads.Get(r.PathValue("id"))
	reply(w, http.StatusOK, v, err)
}

func (h *Handlers) hubDownloadPause(w http.ResponseWriter, r *http.Request) {
	v, err := h.modelHub.Downloads.Pause(r.PathValue("id"))
	reply(w, http.StatusOK, v, err)
}

func (h *Handlers) hubDownloadResume(w http.ResponseWriter, r *http.Request) {
	v, err := h.modelHub.Downloads.Resume(r.PathValue("id"))
	reply(w, http.StatusOK, v, err)
}

func (h *Handlers) hubDownloadCancel(w http.ResponseWriter, r *http.Request) {
	v, err := h.modelHub.Downloads.Cancel(r.PathValue("id"))
	reply(w, http.StatusOK, v, err)
}

func (h *Handlers) hubDownloadRemove(w http.ResponseWriter, r *http.Request) {
	err := h.modelHub.Downloads.Remove(r.PathValue("id"))
	reply(w, http.StatusOK, RemovedResponse{Removed: 1}, err)
}

func (h *Handlers) hubDownloadsClear(w http.ResponseWriter, _ *http.Request) {
	n, err := h.modelHub.Downloads.ClearFinished()
	reply(w, http.StatusOK, RemovedResponse{Removed: n}, err)
}

func (h *Handlers) hubTokenStatus(w http.ResponseWriter, _ *http.Request) {
	api.WriteJSON(w, http.StatusOK, h.modelHub.Token.Status())
}

func (h *Handlers) hubTokenSet(w http.ResponseWriter, r *http.Request) {
	body, err := decodeBody[TokenRequest](r)
	if err != nil {
		fail(w, requestError(err))
		return
	}
	st, err := h.modelHub.Token.Set(body.Token)
	reply(w, http.StatusOK, st, err)
}

func (h *Handlers) hubTokenDelete(w http.ResponseWriter, _ *http.Request) {
	st, err := h.modelHub.Token.Delete()
	reply(w, http.StatusOK, st, err)
}

// requestError turns a body decoding failure into a request error that names the field.
func requestError(err error) error {
	var ve *routing.ValidationError
	if errors.As(err, &ve) && len(ve.Fields) > 0 {
		return &hub.RequestError{Field: ve.Fields[0].Path, Message: ve.Fields[0].Message}
	}
	return err
}

// hubError maps the model hub's domain errors to the admin error body.
func hubError(err error) (int, ErrorBody, bool) {
	var (
		re   *hub.RequestError
		he   *hub.HubError
		de   *hub.DiskError
		ve   *hub.VariantError
		conf *hub.ConflictError
	)
	body := func(status int, code string, d *ErrorDetails) (int, ErrorBody, bool) {
		return status, ErrorBody{Error: ErrorDetail{Code: code, Message: err.Error(), Details: d}}, true
	}
	switch {
	case errors.As(err, &re):
		return http.StatusBadRequest, ErrorBody{Error: ErrorDetail{Code: CodeBadRequest, Message: err.Error(), Fields: []routing.FieldError{{Path: re.Field, Message: re.Message}}}}, true
	case errors.As(err, &de):
		need, free := de.NeedBytes, de.FreeBytes
		return body(http.StatusConflict, CodeInsufficientDisk, &ErrorDetails{NeedBytes: &need, FreeBytes: &free})
	case errors.As(err, &ve):
		code := CodeVariantRequired
		if errors.Is(err, hub.ErrUnknownVariant) {
			code = CodeUnknownVariant
		}
		return body(http.StatusBadRequest, code, &ErrorDetails{Variants: ve.Variants})
	case errors.As(err, &conf) && errors.Is(err, hub.ErrInProgress):
		return body(http.StatusConflict, CodeDownloadInProgress, &ErrorDetails{JobID: conf.JobID})
	case errors.As(err, &conf):
		return body(http.StatusConflict, CodeAlreadyInstalled, nil)
	case errors.Is(err, hub.ErrRateLimited):
		var d *ErrorDetails
		if errors.As(err, &he) && he.RetryAfter > 0 {
			ms := he.RetryAfter.Milliseconds()
			d = &ErrorDetails{RetryAfterMS: &ms}
		}
		return body(http.StatusTooManyRequests, CodeHubRateLimited, d)
	}
	return hubStatusError(err, body)
}

func hubStatusError(err error, body func(int, string, *ErrorDetails) (int, ErrorBody, bool)) (int, ErrorBody, bool) {
	switch {
	case errors.Is(err, hub.ErrNoModelsDir):
		return body(http.StatusConflict, CodeNoModelsDir, nil)
	case errors.Is(err, hub.ErrGated):
		return body(http.StatusForbidden, CodeGatedRepo, nil)
	case errors.Is(err, hub.ErrAuthRequired):
		return body(http.StatusUnauthorized, CodeHubAuthRequired, nil)
	case errors.Is(err, hub.ErrUnsupportedModel):
		return body(http.StatusUnprocessableEntity, CodeUnsupportedModel, nil)
	case errors.Is(err, hub.ErrNotFoundOrPrivate):
		return body(http.StatusNotFound, CodeNotFoundOrPrivate, nil)
	case errors.Is(err, hub.ErrNotFound):
		return body(http.StatusNotFound, CodeNotFound, nil)
	case errors.Is(err, hub.ErrUnavailable):
		return body(http.StatusBadGateway, CodeHubUnavailable, nil)
	case errors.Is(err, hub.ErrBadResponse):
		return body(http.StatusBadGateway, CodeHubBadResponse, nil)
	case errors.Is(err, hub.ErrDownloadNotFound):
		return body(http.StatusNotFound, CodeDownloadNotFound, nil)
	case errors.Is(err, hub.ErrDownloadState), errors.Is(err, hub.ErrClosed):
		return body(http.StatusConflict, CodeConflict, nil)
	case errors.Is(err, hub.ErrInvalidToken):
		return body(http.StatusBadRequest, CodeInvalidHubToken, nil)
	case errors.Is(err, hub.ErrNoFiles):
		return body(http.StatusBadRequest, CodeBadRequest, nil)
	}
	return 0, ErrorBody{}, false
}
