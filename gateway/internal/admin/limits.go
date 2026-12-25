package admin

import (
	"io"
	"net/http"

	"github.com/vbcherepanov/silica/gateway/internal/api"
	"github.com/vbcherepanov/silica/gateway/internal/limits"
)

const limitsPath = apiPrefix + "/limits"

func (h *Handlers) registerLimits(r *api.Router) {
	r.Handle("GET "+limitsPath, "admin_limits", http.HandlerFunc(h.limitsGet))
	r.Handle("PUT "+limitsPath+"/global", "admin_limits_global_set", http.HandlerFunc(h.limitsGlobalSet))
	r.Handle("DELETE "+limitsPath+"/global", "admin_limits_global_reset", http.HandlerFunc(h.limitsGlobalReset))
	r.Handle("PUT "+limitsPath+"/models/{id}", "admin_limits_model_set", http.HandlerFunc(h.limitsModelSet))
	r.Handle("DELETE "+limitsPath+"/models/{id}", "admin_limits_model_reset", http.HandlerFunc(h.limitsModelReset))
	r.Handle("DELETE "+limitsPath+"/calibration", "admin_limits_calibration_reset", http.HandlerFunc(h.limitsCalibrationReset))
}

func (h *Handlers) limitsCalibrationReset(w http.ResponseWriter, _ *http.Request) {
	api.WriteJSON(w, http.StatusOK, h.lim.ResetCalibration())
}

func (h *Handlers) limitsGet(w http.ResponseWriter, _ *http.Request) {
	api.WriteJSON(w, http.StatusOK, h.lim.View())
}

func (h *Handlers) limitsGlobalSet(w http.ResponseWriter, r *http.Request) {
	raw, ok := limitsBody(w, r)
	if !ok {
		return
	}
	patch, err := limits.ParseGlobalPatch(raw)
	if err != nil {
		fail(w, err)
		return
	}
	res, err := h.lim.SetGlobal(patch)
	reply(w, http.StatusOK, res, err)
}

func (h *Handlers) limitsGlobalReset(w http.ResponseWriter, _ *http.Request) {
	res, err := h.lim.ResetGlobal()
	reply(w, http.StatusOK, res, err)
}

func (h *Handlers) limitsModelSet(w http.ResponseWriter, r *http.Request) {
	raw, ok := limitsBody(w, r)
	if !ok {
		return
	}
	patch, err := limits.ParseModelPatch(raw)
	if err != nil {
		fail(w, err)
		return
	}
	res, err := h.lim.SetModel(r.PathValue("id"), patch)
	reply(w, http.StatusOK, res, err)
}

func (h *Handlers) limitsModelReset(w http.ResponseWriter, r *http.Request) {
	res, err := h.lim.ResetModel(r.PathValue("id"))
	reply(w, http.StatusOK, res, err)
}

// limitsBody reads the request body of a limits change.
func limitsBody(w http.ResponseWriter, r *http.Request) ([]byte, bool) {
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		badRequest(w, "cannot read the request body: "+err.Error())
		return nil, false
	}
	return raw, true
}
