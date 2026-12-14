package api

import (
	"context"
	"errors"
	"net/http"
	"sync"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/metrics"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/tokens"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// ModalSpec describes one request of a modality route.
type ModalSpec struct {
	ID    string
	Route string
	Need  models.Need
	// Model is the requested model name; empty or "auto" lets the gateway pick a model of the needed kind.
	Model string
	// Stream marks responses that are streamed to the client.
	Stream bool
	// Prepare runs once the model is leased and checked, before the request touches the engine: it enforces
	// the capability limits and writes media files. It returns what to run when the request ends.
	Prepare func(*models.Lease) (release func(), err error)
}

// ModalRun owns the lease, journal record and metrics of one modality request.
type ModalRun struct {
	g       *Generator
	spec    ModalSpec
	started time.Time
	ctx     context.Context
	cancel  context.CancelCauseFunc
	lease   *models.Lease
	rec     RequestRecord
	release func()
	once    sync.Once
	timer   *time.Timer
	// firstOut is when the first piece of output (audio) went to the client; zero until then.
	firstOut time.Time

	// Model is the canonical id of the model that serves the request.
	Model   string
	units   Units
	failure error
	done    bool
}

// StartModal selects and leases a model of the needed kind and runs the capability checks. Scope,
// kind and limit refusals all happen before anything is written for the engine.
func (g *Generator) StartModal(parent context.Context, spec ModalSpec) (*ModalRun, error) {
	started := g.now()
	ctx, cancel := context.WithCancelCause(parent)
	timer := time.AfterFunc(g.timeout, func() { cancel(ErrRequestTimeout) })
	r := &ModalRun{g: g, spec: spec, started: started, ctx: ctx, Model: spec.Model}
	r.timer = timer
	r.cancel = func(cause error) {
		timer.Stop()
		cancel(cause)
	}
	grant := GrantOf(parent)
	canon := g.canonical()
	if err := g.checkRequestedModel(grant, spec.Model, canon); err != nil {
		r.cancel(err)
		return nil, err
	}
	r.rec = g.journal.Begin(spec.ID, spec.Model, spec.Route, spec.Stream)
	r.rec.Authed(TokenIDOf(parent), ClientOf(parent))
	if err := r.acquire(grant, canon); err != nil {
		r.failure = err
		r.Close()
		return nil, err
	}
	r.rec.Running(g.now().Sub(started))
	return r, nil
}

func (r *ModalRun) acquire(grant *tokens.Grant, canon func(string) string) error {
	g := r.g
	allow := scopeOf(grant, canon)
	name, err := g.models.Select(r.spec.Model, r.spec.Need, allow)
	if err != nil {
		return err
	}
	if err := checkResolved(g.models, name, allow); err != nil {
		return RejectionError(grant.RejectModel())
	}
	if err := r.preflight(name); err != nil {
		return err
	}
	lease, err := g.models.Acquire(r.ctx, name)
	if err != nil {
		if errors.Is(err, ErrRequestTimeout) {
			return errors.Join(ErrQueueTimeout, err)
		}
		return err
	}
	r.lease, r.Model = lease, lease.ModelID
	if allow != nil && !allow(lease.ModelID) {
		return RejectionError(grant.RejectModel())
	}
	r.rec.Routed(lease.ModelID, "")
	r.rec.Modality(lease.Kind)
	if err := r.spec.Need.CheckKind(lease.ModelID, lease.Kind); err != nil {
		return err
	}
	if r.spec.Prepare != nil {
		release, err := r.spec.Prepare(lease)
		if err != nil {
			return err
		}
		r.release = release
	}
	return nil
}

// Context is the request context (deadline and client disconnect).
func (r *ModalRun) Context() context.Context { return r.ctx }

// Client is the engine connection of the leased model.
func (r *ModalRun) Client() *engine.Client { return r.lease.Client }

// Caps are the capabilities the engine reported; never nil for a kind this route accepts.
func (r *ModalRun) Caps() *wire.Capabilities { return r.lease.Caps }

// Kind is the kind the engine reported.
func (r *ModalRun) Kind() string { return r.lease.Kind }

// ID is the response id.
func (r *ModalRun) ID() string { return r.spec.ID }

// SetHeaders adds the X-Silica-Model response header.
func (r *ModalRun) SetHeaders(h http.Header) { h.Set(HeaderModel, r.lease.ModelID) }

// Done records a successful request with what it processed.
func (r *ModalRun) Done(u Units) {
	r.units, r.done = u, true
}

// FirstOutput records the time to first output of a streamed answer (the journal's ttft and the metric).
func (r *ModalRun) FirstOutput() {
	if r.firstOut.IsZero() {
		r.firstOut = r.g.now()
		r.rec.FirstToken()
	}
}

// Touch restarts the whole-request deadline: a stream that keeps producing output is never cut by it, only a
// stalled one is.
func (r *ModalRun) Touch() { r.timer.Reset(r.g.timeout) }

// Fail records why the request did not complete.
func (r *ModalRun) Fail(err error) { r.failure = err }

// Close releases everything; it is idempotent and must be called exactly when the handler ends.
func (r *ModalRun) Close() {
	r.once.Do(func() {
		r.cancel(context.Canceled)
		if r.release != nil {
			r.release()
		}
		if r.lease != nil {
			r.lease.Release()
		}
		r.finalize()
	})
}

func (r *ModalRun) finalize() {
	out := Outcome{State: StateDone, FinishReason: "stop", PromptTokens: r.units.InputTokens, Units: r.units}
	switch {
	case r.failure != nil && errors.Is(r.failure, context.Canceled):
		out.State, out.FinishReason = StateCancelled, "abort"
	case r.failure != nil:
		out.State, out.FinishReason, out.Error = StateError, "abort", ToError(r.failure).Message
	case !r.done:
		out.State, out.FinishReason = StateCancelled, "abort"
	}
	r.rec.Finish(out)
	// A request refused before it got a lease (queue full, no memory, wrong kind) is counted too, under no kind.
	kind := models.KindUnknown
	if r.lease != nil {
		kind = r.lease.Kind
	}
	r.g.met.Modal(metrics.ModalRequest{
		Route: r.spec.Route, Kind: kind, Model: r.Model, Outcome: modalOutcome(out.State),
		Duration: r.g.now().Sub(r.started), Items: r.units.Items, InputTokens: r.units.InputTokens,
		AudioInSeconds: r.units.AudioInSeconds, AudioOutSeconds: r.units.AudioOutSeconds, Chars: r.units.Chars,
		FirstOutput: r.firstOutputAfter(),
	})
}

// preflight enforces the capability limits against what the probe already told, before the model is admitted
// or loaded: a request the model cannot serve is a 400 even when the Mac has no room for the model.
func (r *ModalRun) preflight(name string) error {
	if r.spec.Prepare == nil {
		return nil
	}
	id, _, err := r.g.models.Resolve(name)
	if err != nil {
		return nil // the acquire answers it
	}
	info, ok := r.g.models.Names()[id]
	if !ok || info.Modal == nil {
		return nil
	}
	_, err = r.spec.Prepare(&models.Lease{ModelID: id, Kind: info.Kind, Caps: info.Modal})
	return err
}

func (r *ModalRun) firstOutputAfter() time.Duration {
	if r.firstOut.IsZero() {
		return 0
	}
	return r.firstOut.Sub(r.started)
}
