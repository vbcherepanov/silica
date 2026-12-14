package api

import (
	"errors"
	"net/http"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/voices"
)

// Error codes of the voice routes.
const (
	CodeVoiceNotFound   = "voice_not_found"
	CodeVoiceExists     = "voice_exists"
	CodeVoiceQuota      = "voice_quota_exceeded"
	CodeVoicesDisabled  = "voices_unavailable"
	formVoiceName       = "name"
	formVoiceFile       = "file"
	formVoiceText       = "reference_text"
	objectVoice         = "voice"
	voiceFormParamAudio = "file"
)

// Principal is who calls a voice route: a token (public API) or the admin socket.
type Principal struct {
	// ID and Label are the token id and label; both empty for the admin socket and for an open gateway.
	ID, Label string
	// Admin sees and deletes every voice and creates shared ones.
	Admin bool
}

// VoiceView is the public shape of a voice; it names no owner and no file.
type VoiceView struct {
	ID            string  `json:"id"`
	Object        string  `json:"object"`
	Name          string  `json:"name"`
	CreatedAt     int64   `json:"created_at"`
	Format        string  `json:"format"`
	Bytes         int64   `json:"bytes"`
	Seconds       float64 `json:"duration_seconds,omitempty"`
	ReferenceText string  `json:"reference_text,omitempty"`
	Shared        bool    `json:"shared"`
}

// VoiceAdminView adds the owner, which only the admin socket shows.
type VoiceAdminView struct {
	VoiceView
	Owner      string `json:"owner"`
	OwnerLabel string `json:"owner_label"`
}

// VoiceList is the answer of the list routes.
type VoiceList[T any] struct {
	Object string `json:"object"`
	Data   []T    `json:"data"`
}

func voiceView(v voices.Voice) VoiceView {
	return VoiceView{
		ID: v.ID, Object: objectVoice, Name: v.Name, CreatedAt: v.CreatedAt.Unix(), Format: v.Format, Bytes: v.Bytes,
		Seconds: v.Seconds, ReferenceText: v.ReferenceText, Shared: v.Shared(),
	}
}

// VoiceAPI serves the voice routes for both the public API and the admin socket.
type VoiceAPI struct{ Store *voices.Store }

// Create stores an uploaded sample: multipart with name, file and an optional reference_text.
func (a *VoiceAPI) Create(w http.ResponseWriter, r *http.Request, who Principal) {
	if a.Store == nil {
		WriteError(w, voicesDisabled())
		return
	}
	f, oerr := readForm(r, formVoiceFile)
	if oerr != nil {
		WriteError(w, oerr)
		return
	}
	sample, ok := f.files[formVoiceFile]
	if !ok {
		WriteError(w, openai.BadRequest(voiceFormParamAudio, "file is required"))
		return
	}
	owner := who.ID
	if who.Admin {
		owner = ""
	}
	v, err := a.Store.Create(owner, who.Label, f.values[formVoiceName], sample, strings.TrimSpace(f.values[formVoiceText]))
	if err != nil {
		WriteError(w, voiceError(err))
		return
	}
	if who.Admin {
		WriteJSON(w, http.StatusCreated, adminVoiceView(v))
		return
	}
	WriteJSON(w, http.StatusCreated, voiceView(v))
}

// List answers the voices the caller may use.
func (a *VoiceAPI) List(w http.ResponseWriter, _ *http.Request, who Principal) {
	if a.Store == nil {
		WriteError(w, voicesDisabled())
		return
	}
	list := a.Store.List(who.ID, who.Admin)
	if who.Admin {
		out := VoiceList[VoiceAdminView]{Object: openai.ObjectList, Data: make([]VoiceAdminView, 0, len(list))}
		for _, v := range list {
			out.Data = append(out.Data, adminVoiceView(v))
		}
		WriteJSON(w, http.StatusOK, out)
		return
	}
	out := VoiceList[VoiceView]{Object: openai.ObjectList, Data: make([]VoiceView, 0, len(list))}
	for _, v := range list {
		out.Data = append(out.Data, voiceView(v))
	}
	WriteJSON(w, http.StatusOK, out)
}

// Get answers one voice.
func (a *VoiceAPI) Get(w http.ResponseWriter, r *http.Request, who Principal) {
	if a.Store == nil {
		WriteError(w, voicesDisabled())
		return
	}
	v, err := a.Store.Get(who.ID, r.PathValue("id"), who.Admin)
	switch {
	case err != nil:
		WriteError(w, voiceError(err))
	case who.Admin:
		WriteJSON(w, http.StatusOK, adminVoiceView(v))
	default:
		WriteJSON(w, http.StatusOK, voiceView(v))
	}
}

// Delete removes a voice; a token deletes only the voices it created.
func (a *VoiceAPI) Delete(w http.ResponseWriter, r *http.Request, who Principal) {
	if a.Store == nil {
		WriteError(w, voicesDisabled())
		return
	}
	if err := a.Store.Delete(who.ID, r.PathValue("id"), who.Admin); err != nil {
		WriteError(w, voiceError(err))
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func adminVoiceView(v voices.Voice) VoiceAdminView {
	return VoiceAdminView{VoiceView: voiceView(v), Owner: v.Owner, OwnerLabel: v.OwnerLabel}
}

func voicesDisabled() *openai.Error {
	return openai.NewError(http.StatusServiceUnavailable, openai.TypeServer, CodeVoicesDisabled, "stored voices are not available: the gateway has no state directory")
}

func voiceError(err error) *openai.Error {
	switch {
	case errors.Is(err, voices.ErrBadName):
		return openai.BadRequest(formVoiceName, "%s", err.Error())
	case errors.Is(err, voices.ErrExists):
		return withStatus(openai.BadRequest(formVoiceName, "%s", err.Error()), http.StatusConflict, CodeVoiceExists)
	case errors.Is(err, voices.ErrQuotaCount), errors.Is(err, voices.ErrQuotaBytes):
		return withStatus(openai.BadRequest("", "%s", err.Error()), http.StatusForbidden, CodeVoiceQuota)
	case errors.Is(err, voices.ErrSampleBig):
		return withStatus(openai.BadRequest(voiceFormParamAudio, "%s", err.Error()), http.StatusRequestEntityTooLarge, "audio_too_large")
	case errors.Is(err, voices.ErrSampleLong):
		return withStatus(openai.BadRequest(voiceFormParamAudio, "%s", err.Error()), http.StatusBadRequest, "audio_too_long")
	case errors.Is(err, voices.ErrNotAudio):
		return withStatus(openai.BadRequest(voiceFormParamAudio, "%s", err.Error()), http.StatusUnsupportedMediaType, "unsupported_media")
	case errors.Is(err, voices.ErrEmptySample), errors.Is(err, voices.ErrRefText):
		return openai.BadRequest(voiceFormParamAudio, "%s", err.Error())
	case errors.Is(err, voices.ErrNotFound):
		return withStatus(openai.BadRequest("id", "%s", err.Error()), http.StatusNotFound, CodeVoiceNotFound)
	}
	return ToError(err)
}

func withStatus(e *openai.Error, status int, code string) *openai.Error {
	e.Status, e.Code = status, &code
	return e
}

// principalOf is the caller of a public request.
func principalOf(r *http.Request) Principal {
	return Principal{ID: TokenIDOf(r.Context()), Label: ClientOf(r.Context())}
}

func (h *Handlers) voiceCreate(w http.ResponseWriter, r *http.Request) {
	h.voices.Create(w, r, principalOf(r))
}
func (h *Handlers) voiceList(w http.ResponseWriter, r *http.Request) {
	h.voices.List(w, r, principalOf(r))
}
func (h *Handlers) voiceGet(w http.ResponseWriter, r *http.Request) {
	h.voices.Get(w, r, principalOf(r))
}
func (h *Handlers) voiceDelete(w http.ResponseWriter, r *http.Request) {
	h.voices.Delete(w, r, principalOf(r))
}
