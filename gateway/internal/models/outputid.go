package models

import (
	"encoding/json"
	"fmt"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// OutputIdentity is what decides the output of a model for a request, apart from the request itself: its folder, the
// per-model options that change what it generates, and the engine that runs it.
type OutputIdentity struct {
	// ID is the canonical model id.
	ID string
	// Path is the model folder.
	Path string
	// Options is the JSON of the effective per-model options that change the output.
	Options json.RawMessage
	// Interpreter is the interpreter that runs the model.
	Interpreter string
	// Generation changes whenever the model table changes (a rescan, a registration).
	Generation uint64
}

// outputOptions are the options that change what a model generates. Options that only change memory or speed
// (offload, the resident n-gram scales, prefill sizes) are left out.
type outputOptions struct {
	ComputeDtype       string               `json:"compute_dtype,omitempty"`
	VisionDtype        string               `json:"vision_dtype,omitempty"`
	MoeActiveExperts   int                  `json:"moe_active_experts,omitempty"`
	MoeRescale         string               `json:"moe_rescale,omitempty"`
	Draft              string               `json:"draft,omitempty"`
	DraftSeeded        *bool                `json:"draft_seeded,omitempty"`
	ThinkingBudget     *wire.ThinkingBudget `json:"thinking_budget,omitempty"`
	FastPath           *bool                `json:"fast_path,omitempty"`
	MtpSampling        string               `json:"mtp_sampling,omitempty"`
	MtpDraftVocab      string               `json:"mtp_draft_vocab,omitempty"`
	MtpSeeded          *bool                `json:"mtp_seeded,omitempty"`
	ChatTemplateKwargs json.RawMessage      `json:"chat_template_kwargs,omitempty"`
}

// OutputIdentity describes the model id (or alias) for the response cache.
func (m *Manager) OutputIdentity(id string) (OutputIdentity, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, _, err := m.resolveLocked(id)
	if err != nil {
		return OutputIdentity{}, err
	}
	o := m.engineOptionsLocked(e)
	opts, err := json.Marshal(outputOptions{
		ComputeDtype: o.ComputeDtype, VisionDtype: o.VisionDtype, MoeActiveExperts: o.MoeActiveExperts, MoeRescale: o.MoeRescale,
		Draft: o.Draft, DraftSeeded: o.DraftSeeded, ThinkingBudget: o.ThinkingBudget, FastPath: o.FastPath,
		MtpSampling: o.Vision.MtpSampling, MtpDraftVocab: o.Vision.MtpDraftVocab, MtpSeeded: o.Vision.MtpSeeded,
		ChatTemplateKwargs: e.spec.ChatTemplateKwargs,
	})
	if err != nil {
		return OutputIdentity{}, fmt.Errorf("encode the options of model %q: %w", e.spec.ID, err)
	}
	py := m.pythonFor(e.spec, kindLocked(e))
	out := OutputIdentity{ID: e.spec.ID, Path: e.spec.Path, Options: opts, Interpreter: py, Generation: m.generation}
	return out, nil
}
