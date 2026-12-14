package api

import (
	"net/http"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// checkStructured refuses a decoding constraint the leased engine did not announce in capabilities.structured_output.
func checkStructured(st openai.Structured) func(*models.Lease) error {
	features := st.Features()
	if len(features) == 0 {
		return nil
	}
	return func(l *models.Lease) error {
		for _, f := range features {
			if !l.Caps.SupportsStructured(f) {
				return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, openai.ParamOf(f), "model %q does not support %s", l.ModelID, f)
			}
		}
		return nil
	}
}

// preflight runs the request's capability check against what is already known about the named model, before
// it is admitted or loaded. Routed requests are checked by the router (see routing.Request.Check) and models not
// yet reported on the lease instead.
func (g *Generator) preflight(spec RunSpec) error {
	if spec.Check == nil || g.router != nil {
		return nil
	}
	id, _, err := g.models.Resolve(spec.Model)
	if err != nil {
		return nil // the acquire answers it
	}
	info, ok := g.models.Names()[id]
	if !ok || info.Modal == nil {
		return nil
	}
	return spec.Check(&models.Lease{ModelID: id, Kind: info.Kind, Caps: info.Modal})
}
