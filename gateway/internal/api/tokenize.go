package api

import (
	"context"
	"errors"
	"net/http"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func (h *Handlers) tokenize(w http.ResponseWriter, r *http.Request) {
	req, oerr := decodeBody[openai.TokenizeRequest](r)
	var effort string
	if oerr == nil {
		effort, oerr = validateTokenize(&req)
	}
	if oerr != nil {
		WriteError(w, oerr)
		return
	}
	resp, err := h.runTokenize(r.Context(), req, effort)
	respondWith(w, resp, err)
}

func (h *Handlers) detokenize(w http.ResponseWriter, r *http.Request) {
	req, oerr := decodeBody[openai.DetokenizeRequest](r)
	if oerr != nil {
		WriteError(w, oerr)
		return
	}
	resp, err := h.runDetokenize(r.Context(), req)
	respondWith(w, resp, err)
}

func (h *Handlers) runTokenize(ctx context.Context, req openai.TokenizeRequest, effort string) (openai.TokenizeResponse, error) {
	var resp openai.TokenizeResponse
	err := h.withEngine(ctx, RouteTokenize, req.Model, func(ctx context.Context, l *models.Lease) (Units, error) {
		res, err := l.Client.Tokenize(ctx, wire.Tokenize{
			Text: req.Prompt, AddSpecialTokens: req.AddSpecialTokens, Messages: req.Messages, Tools: req.Tools,
			AddGenerationPrompt: req.AddGenerationPrompt, ChatTemplateKwargs: req.ChatTemplateKwargs, ReasoningEffort: effort,
		})
		resp = openai.TokenizeResponse{Count: res.Count, MaxModelLen: res.MaxModelLen, Tokens: append([]int{}, res.Tokens...)}
		return Units{Items: 1, InputTokens: res.Count}, err
	})
	return resp, err
}

func (h *Handlers) runDetokenize(ctx context.Context, req openai.DetokenizeRequest) (openai.DetokenizeResponse, error) {
	var resp openai.DetokenizeResponse
	err := h.withEngine(ctx, RouteDetokenize, req.Model, func(ctx context.Context, l *models.Lease) (Units, error) {
		res, err := l.Client.Detokenize(ctx, req.Tokens)
		resp = openai.DetokenizeResponse{Prompt: res.Text}
		return Units{Items: 1, InputTokens: len(req.Tokens)}, err
	})
	return resp, err
}

// validateTokenize checks the request and returns the normalized reasoning effort ("" when unset).
func validateTokenize(req *openai.TokenizeRequest) (string, *openai.Error) {
	hasPrompt, hasMessages := req.Prompt != nil, len(req.Messages) > 0
	if hasPrompt == hasMessages {
		return "", openai.BadRequest("", "exactly one of prompt or messages must be provided")
	}
	effort, err := openai.NormalizeReasoningEffort(req.ReasoningEffort, req.Reasoning)
	if err != nil {
		return "", err
	}
	if hasPrompt {
		// A plain prompt goes through no chat template, so the effort has nothing to act on.
		return "", nil
	}
	if err := openai.ValidateMessages(req.Messages); err != nil {
		return "", err
	}
	return effort, nil
}

func respondWith[T any](w http.ResponseWriter, v T, err error) {
	if err != nil {
		WriteError(w, ToError(err))
		return
	}
	WriteJSON(w, http.StatusOK, v)
}

// withEngine runs fn with a leased engine under the request deadline and records the request in the journal.
func (h *Handlers) withEngine(parent context.Context, route, model string, fn func(context.Context, *models.Lease) (Units, error)) (err error) {
	grant := GrantOf(parent)
	canon := h.gen.canonical()
	if err := h.gen.checkRequestedModel(grant, model, canon); err != nil {
		return err
	}
	started := h.gen.now()
	rec := h.gen.journal.Begin(NewID(route+"-"), model, route, false)
	rec.Authed(TokenIDOf(parent), ClientOf(parent))
	var units Units
	defer func() { rec.Finish(utilityOutcome(err, units)) }()

	ctx, cancel := context.WithTimeout(parent, h.timeout)
	defer cancel()
	allow := scopeOf(grant, canon)
	name, err := h.models.Select(model, models.NeedChat, allow)
	if err != nil {
		return err
	}
	if err := checkResolved(h.models, name, allow); err != nil {
		return RejectionError(grant.RejectModel())
	}
	lease, err := h.models.Acquire(ctx, name)
	if err != nil {
		return err
	}
	defer lease.Release()
	if allow != nil && !allow(lease.ModelID) {
		return RejectionError(grant.RejectModel())
	}
	SetModel(parent, lease.ModelID)
	rec.Routed(lease.ModelID, "")
	rec.Modality(lease.Kind)
	if err := models.NeedChat.CheckKind(lease.ModelID, lease.Kind); err != nil {
		return err
	}
	rec.Running(h.gen.now().Sub(started))
	units, err = fn(ctx, lease)
	return err
}

// utilityOutcome is the journal outcome of a tokenize or detokenize request.
func utilityOutcome(err error, u Units) Outcome {
	out := Outcome{State: StateDone, FinishReason: "stop", PromptTokens: u.InputTokens, Units: u}
	switch {
	case err != nil && errors.Is(err, context.Canceled):
		out.State, out.FinishReason = StateCancelled, "abort"
	case err != nil:
		out.State, out.FinishReason, out.Error = StateError, "abort", ToError(err).Message
	}
	return out
}
