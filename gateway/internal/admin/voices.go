package admin

import (
	"net/http"

	"github.com/vbcherepanov/silica/gateway/internal/api"
)

const voicesPath = apiPrefix + "/voices"

// registerVoices mounts the voice routes of the admin socket: it sees every voice, and the voices it
// creates are shared with every token.
func (h *Handlers) registerVoices(r *api.Router) {
	admin := api.Principal{Admin: true}
	with := func(f func(http.ResponseWriter, *http.Request, api.Principal)) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) { f(w, req, admin) })
	}
	r.Handle("GET "+voicesPath, "admin_voices", with(h.voices.List))
	r.HandleLimited("POST "+voicesPath, "admin_voice_create", h.voiceBody, with(h.voices.Create))
	r.Handle("GET "+voicesPath+"/{id}", "admin_voice", with(h.voices.Get))
	r.Handle("DELETE "+voicesPath+"/{id}", "admin_voice_delete", with(h.voices.Delete))
}
