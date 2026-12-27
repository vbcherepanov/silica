package api

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"sync"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/metrics"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/respcache"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/tokens"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const idBytes = 16

// ModelProvider is the part of the model manager the HTTP layer needs.
type ModelProvider interface {
	Acquire(ctx context.Context, name string) (*models.Lease, error)
	Names() map[string]models.Info
	// Resolve maps a request model name to the canonical id the model manager would serve it with.
	Resolve(name string) (id string, fellBack bool, err error)
	// Select picks the model of a request that needs the given kind of model; see models.Manager.Select.
	Select(name string, need models.Need, allow func(string) bool) (string, error)
}

// Selector chooses and acquires the model of a request (the routing rules); *routing.Service implements it.
type Selector interface {
	Acquire(ctx context.Context, in routing.Request) (*models.Lease, routing.Result, error)
}

// Response headers that tell which model and routing rule served a request.
const (
	HeaderModel = "X-Silica-Model"
	HeaderRule  = "X-Silica-Rule"
)

// RequestMetrics receives per-request measurements.
type RequestMetrics interface {
	Finished(metrics.Request)
	InterToken(model string, d time.Duration)
	Modal(metrics.ModalRequest)
}

// Generator turns validated OpenAI requests into engine sequences.
type Generator struct {
	models  ModelProvider
	met     RequestMetrics
	journal Journal
	router  Selector
	log     *slog.Logger
	timeout time.Duration
	now     func() time.Time
	fetch   *media.Fetcher
	cache   *respcache.Cache
	ident   *respcache.Identities
}

// GeneratorDeps are the constructor dependencies of Generator.
type GeneratorDeps struct {
	Models  ModelProvider
	Metrics RequestMetrics
	Journal Journal
	// Router chooses the model; nil resolves the requested name directly.
	Router  Selector
	Log     *slog.Logger
	Timeout time.Duration
	// Fetcher downloads remote image URLs of chat requests; nil means they are refused.
	Fetcher *media.Fetcher
	// Cache is the response cache and Identity resolves the model a key is bound to; nil Cache turns the cache off.
	Cache    *respcache.Cache
	Identity *respcache.Identities
}

func NewGenerator(d GeneratorDeps) *Generator {
	return &Generator{models: d.Models, met: d.Metrics, journal: d.Journal, router: d.Router, log: d.Log, timeout: d.Timeout, now: time.Now, fetch: d.Fetcher, cache: d.Cache, ident: d.Identity}
}

// NewID returns prefix + 32 hex characters.
func NewID(prefix string) string {
	var b [idBytes]byte
	if _, err := rand.Read(b[:]); err != nil {
		// crypto/rand failing means the OS entropy source is broken; time keeps ids unique enough to log.
		return fmt.Sprintf("%s%x", prefix, time.Now().UnixNano())
	}
	return prefix + hex.EncodeToString(b[:])
}

type sequence struct {
	index       int
	promptIndex int
	stream      *engine.Stream
	lastToken   time.Time
	finished    bool
}

// Event is one delta of one sequence.
type Event struct {
	Seq   int
	Delta wire.Delta
}

type seqEvent struct {
	seq   int
	delta wire.Delta
	ended bool
	err   error
}

// RunSpec describes the sequences of one HTTP request.
type RunSpec struct {
	ID      string
	Route   string
	Model   string
	Params  openai.Params
	Prompts int
	// Facts describe the request for the routing rules.
	Facts routing.Facts
	// Build returns the engine request of sequence i (prompt index p, choice c).
	Build func(id string, p, c, i int) wire.Generate
	// Need is the kind of model that can serve the request; the zero value means chat or vision.
	Need models.Need
	// Attach runs once the model is leased and before any sequence is submitted. It may reject the request
	// (capability limits) and returns what to run when the request ends (removing the media files it wrote).
	Attach func(*models.Lease) (release func(), err error)
	// Check refuses a request the leased model cannot serve (an unsupported decoding constraint). It runs on the
	// capabilities the probe or an earlier ready reported before the model is admitted, and again on the lease.
	Check func(*models.Lease) error
	// Images is the number of image parts of the request, for the metrics.
	Images int
	// Cache says how the response cache may serve the request; nil keeps the request out of it.
	Cache *CacheSpec
}

// Run owns the lease, streams, journal record and metrics of one request.
type Run struct {
	g     *Generator
	spec  RunSpec
	Model string
	// Rule is the id of the routing rule that chose the model ("" when none did).
	Rule    string
	Created int64
	ctx     context.Context
	cancel  context.CancelCauseFunc
	lease   *models.Lease
	seqs    []*sequence
	rec     RequestRecord
	started time.Time
	events  chan seqEvent
	once    sync.Once
	wg      sync.WaitGroup

	firstToken time.Time
	tokens     int
	prompt     map[int]int
	cached     map[int]int
	completion map[int]int
	// reasoning is what each sequence's final usage said about its reasoning, by sequence index.
	reasoning map[int]openai.CompletionTokensDetails
	finish    string
	timing    *wire.Timing
	failure   error
	allDone   bool
	release   func()
	// modelID is the canonical id of the model that serves the request.
	modelID string
	// cache is the response cache state of the request; nil when the cache is not involved.
	cache *runCache
}

// Start acquires the model and submits every sequence; errors here are plain HTTP errors.
func (g *Generator) Start(parent context.Context, spec RunSpec) (*Run, error) {
	started := g.now()
	ctx, cancel := context.WithCancelCause(parent)
	timer := time.AfterFunc(g.timeout, func() { cancel(ErrRequestTimeout) })
	r := &Run{
		g: g, spec: spec, Model: spec.Model, Created: started.Unix(), ctx: ctx, started: started,
		prompt: make(map[int]int), cached: make(map[int]int), completion: make(map[int]int), reasoning: make(map[int]openai.CompletionTokensDetails),
	}
	r.cancel = func(cause error) {
		timer.Stop()
		cancel(cause)
	}
	grant := GrantOf(parent)
	canon := g.canonical()
	if err := g.checkRequestedModel(grant, spec.Model, canon); err != nil {
		cancel(err)
		timer.Stop()
		return nil, err
	}
	others := g.journal.Active()
	r.rec = g.journal.Begin(spec.ID, spec.Model, spec.Route, spec.Params.Stream)
	r.rec.Authed(TokenIDOf(parent), ClientOf(parent))
	r.cache = g.newRunCache(ctx, spec.Cache, loadGenResult)
	defer r.cache.releaseOnPanic()
	if len(spec.Need.Kinds) == 0 {
		spec.Need = models.NeedChat
	}
	r.spec = spec
	if err := g.preflight(spec); err != nil {
		r.failure = err
		r.Close()
		return nil, err
	}
	lease, res, err := g.acquire(ctx, spec, others, scopeOf(grant, canon), r.cache)
	if err != nil {
		if errors.Is(err, routing.ErrNotAllowed) {
			err = RejectionError(grant.RejectModel())
		}
		if errors.Is(err, ErrRequestTimeout) {
			err = fmt.Errorf("%w: %w", ErrQueueTimeout, err)
		}
		r.failure = err
		r.Close()
		return nil, err
	}
	if res.Cached != nil {
		return g.startFromCache(r, res, started)
	}
	r.lease, r.modelID = lease, lease.ModelID
	if !grant.Allows(lease.ModelID, canon) {
		err := RejectionError(grant.RejectModel())
		r.failure = err
		r.Close()
		return nil, err
	}
	r.rec.Modality(lease.Kind)
	if err := spec.Need.CheckKind(lease.ModelID, lease.Kind); err != nil {
		r.failure = err
		r.Close()
		return nil, err
	}
	if spec.Check != nil {
		if err := spec.Check(lease); err != nil {
			r.failure = err
			r.Close()
			return nil, err
		}
	}
	if spec.Attach != nil {
		release, err := spec.Attach(lease)
		if err != nil {
			r.failure = err
			r.Close()
			return nil, err
		}
		r.release = release
	}
	if lease.FellBack || res.Rule != "" || spec.Model == models.AutoModel || spec.Model == "" {
		r.Model = lease.ModelID
	}
	r.Rule = res.Rule
	r.rec.Routed(lease.ModelID, res.Rule)
	r.rec.Running(g.now().Sub(started))
	if err := r.submit(); err != nil {
		r.failure = err
		r.Close()
		return nil, err
	}
	return r, nil
}

// canonical maps a model id or alias to the canonical model id; unknown names map to themselves.
// The model table is read on first use: a token that may use every model never needs it.
func (g *Generator) canonical() func(string) string {
	names := sync.OnceValue(g.models.Names)
	return func(n string) string {
		if i, ok := names()[n]; ok {
			return i.ID
		}
		return n
	}
}

// checkRequestedModel refuses, before anything is loaded, a request that names a model the token
// may not use. "auto" and unknown names pass: routing decides, or the lookup answers 404.
func (g *Generator) checkRequestedModel(grant *tokens.Grant, name string, canon func(string) string) error {
	if !grant.Scoped() || name == models.AutoModel {
		return nil
	}
	if id := canon(name); id != name || g.knows(name) {
		if !grant.Allows(id, canon) {
			return RejectionError(grant.RejectModel())
		}
	}
	return nil
}

func (g *Generator) knows(name string) bool {
	_, ok := g.models.Names()[name]
	return ok
}

// scopeOf returns the model filter of a scoped token, nil when the token may use every model.
func scopeOf(grant *tokens.Grant, canon func(string) string) func(string) bool {
	if !grant.Scoped() {
		return nil
	}
	return func(id string) bool { return grant.Allows(id, canon) }
}

// defaultReservedNewTokens is the generation length admission reserves KV for when the request sets no max_tokens.
const defaultReservedNewTokens = 1024

// kvNeedOf is the KV cache the request can use: every sequence holds its prompt and what it may generate.
func kvNeedOf(spec RunSpec) models.KVNeed {
	newTokens := defaultReservedNewTokens
	if mt := spec.Params.MaxTokens; mt != nil {
		newTokens = *mt
	}
	return models.KVNeed{Tokens: spec.Facts.PromptTokens + newTokens, Seqs: max(spec.Prompts, 1) * max(spec.Params.N, 1)}
}

func (g *Generator) acquire(ctx context.Context, spec RunSpec, others int, allow func(string) bool, rc *runCache) (*models.Lease, routing.Result, error) {
	ctx = models.WithKVNeed(ctx, kvNeedOf(spec))
	if g.router == nil {
		name, err := g.models.Select(spec.Model, spec.Need, allow)
		if err != nil {
			return nil, routing.Result{}, err
		}
		if err := checkResolved(g.models, name, allow); err != nil {
			return nil, routing.Result{}, err
		}
		if cached, err := g.interceptResolved(rc, name); err != nil || cached != nil {
			return nil, routing.Result{Cached: cached}, err
		}
		lease, err := g.models.Acquire(ctx, name)
		return lease, routing.Result{}, err
	}
	return g.router.Acquire(ctx, routing.Request{
		Facts: spec.Facts, Active: others, Allow: allow, Need: spec.Need, Check: spec.Check, Intercept: rc.intercept(),
	})
}

// checkResolved fails with routing.ErrNotAllowed when the model that name resolves to (the default one
// for "auto" or, with fallback_to_default, for an unknown name) is outside the scope; nothing is loaded.
func checkResolved(p ModelProvider, name string, allow func(string) bool) error {
	if allow == nil {
		return nil
	}
	if id, _, err := p.Resolve(name); err == nil && !allow(id) {
		return routing.ErrNotAllowed
	}
	return nil
}

// SetHeaders adds the X-Silica-Model and X-Silica-Rule response headers.
func (r *Run) SetHeaders(h http.Header) {
	h.Set(HeaderModel, r.modelID)
	if r.Rule != "" {
		h.Set(HeaderRule, r.Rule)
	}
	r.cache.setHeader(h)
}

func (r *Run) submit() error {
	n := r.spec.Params.N
	for p := range r.spec.Prompts {
		for c := range n {
			i := p*n + c
			id := fmt.Sprintf("%s-%d", r.spec.ID, i)
			s, err := r.lease.Client.Generate(r.ctx, r.spec.Build(id, p, c, i))
			if err != nil {
				return err
			}
			r.seqs = append(r.seqs, &sequence{index: i, promptIndex: p, stream: s})
			if c == 0 {
				r.prompt[p] = s.PromptTokens
			}
		}
	}
	return nil
}

// Stream reports whether the client asked for SSE.
func (r *Run) Stream() bool { return r.spec.Params.Stream }

// ID is the response id.
func (r *Run) ID() string { return r.spec.ID }

// Choices is the number of choices of the response.
func (r *Run) Choices() int { return len(r.seqs) }

// PromptIndex returns the prompt a choice belongs to.
func (r *Run) PromptIndex(choice int) int { return r.seqs[choice].promptIndex }

// Context is the request context (deadline and client disconnect).
func (r *Run) Context() context.Context { return r.ctx }

// direct reports whether the run has one sequence, which Next reads without a forwarding goroutine.
func (r *Run) direct() bool { return len(r.seqs) == 1 }

func (r *Run) start() {
	r.events = make(chan seqEvent)
	for _, s := range r.seqs {
		r.wg.Add(1)
		go func() {
			defer r.wg.Done()
			for {
				d, err := s.stream.Recv(r.ctx)
				if err != nil {
					if errors.Is(err, io.EOF) {
						select {
						case r.events <- seqEvent{seq: s.index, ended: true, err: s.stream.Err()}:
						case <-r.ctx.Done():
						}
					}
					return
				}
				select {
				case r.events <- seqEvent{seq: s.index, delta: d}:
				case <-r.ctx.Done():
					return
				}
			}
		}()
	}
	go func() {
		r.wg.Wait()
		close(r.events)
	}()
}

// Next returns the next delta of any sequence, or io.EOF when every sequence finished.
func (r *Run) Next() (Event, error) {
	if r.direct() {
		return r.nextDirect()
	}
	if r.events == nil {
		r.start()
	}
	for {
		select {
		case ev, ok := <-r.events:
			if !ok {
				return Event{}, r.drained()
			}
			out, emit, err := r.observe(ev)
			if err != nil {
				return Event{}, err
			}
			if emit {
				return out, nil
			}
		case <-r.ctx.Done():
			return Event{}, r.ctxError()
		}
	}
}

// TryNext returns the next delta only when one is ready now; ok is false when Next would have to wait.
// The end of the run is reported by Next, never by TryNext.
func (r *Run) TryNext() (ev Event, ok bool, err error) {
	if r.direct() {
		for {
			d, ready := r.seqs[0].stream.TryRecv()
			if !ready {
				return Event{}, false, nil
			}
			out, emit, err := r.observe(seqEvent{seq: 0, delta: d})
			if err != nil {
				return Event{}, false, err
			}
			if emit {
				return out, true, nil
			}
		}
	}
	if r.events == nil {
		return Event{}, false, nil
	}
	for {
		select {
		case se, open := <-r.events:
			if !open {
				return Event{}, false, nil
			}
			out, emit, err := r.observe(se)
			if err != nil {
				return Event{}, false, err
			}
			if emit {
				return out, true, nil
			}
		default:
			return Event{}, false, nil
		}
	}
}

func (r *Run) nextDirect() (Event, error) {
	s := r.seqs[0]
	for {
		d, err := s.stream.Recv(r.ctx)
		var se seqEvent
		switch {
		case err == nil:
			se = seqEvent{seq: 0, delta: d}
		case errors.Is(err, io.EOF):
			se = seqEvent{seq: 0, ended: true, err: s.stream.Err()}
		default:
			return Event{}, r.ctxError()
		}
		out, emit, oerr := r.observe(se)
		if oerr != nil {
			return Event{}, oerr
		}
		if emit {
			return out, nil
		}
		if se.ended {
			return Event{}, r.drained()
		}
	}
}

// drained is the result of Next once every sequence has ended.
func (r *Run) drained() error {
	if r.finished() {
		r.allDone = true
		return io.EOF
	}
	if err := r.ctxError(); err != nil {
		return err
	}
	return io.ErrUnexpectedEOF
}

func (r *Run) finished() bool {
	for _, s := range r.seqs {
		if !s.finished {
			return false
		}
	}
	return true
}

func (r *Run) ctxError() error {
	cause := context.Cause(r.ctx)
	if errors.Is(cause, ErrRequestTimeout) {
		return ErrRequestTimeout
	}
	return cause
}

func (r *Run) observe(ev seqEvent) (Event, bool, error) {
	s := r.seqs[ev.seq]
	if ev.ended {
		if ev.err != nil && !s.finished {
			return Event{}, false, ev.err
		}
		return Event{}, false, nil
	}
	d := ev.delta
	if !r.spec.Params.Logprobs {
		d.Logprobs = nil
	}
	r.cache.capture(ev.seq, s.promptIndex, d)
	now := r.g.now()
	if d.Tokens > 0 {
		r.noteTokens(s, d.Tokens, now)
	}
	if d.Fin != "" {
		s.finished = true
		if err := r.noteFinish(s, d); err != nil {
			return Event{}, false, err
		}
	}
	return Event{Seq: ev.seq, Delta: d}, true, nil
}

func (r *Run) noteTokens(s *sequence, n int, now time.Time) {
	r.tokens += n
	if r.firstToken.IsZero() {
		r.firstToken = now
		r.rec.FirstToken()
	}
	if !s.lastToken.IsZero() {
		per := now.Sub(s.lastToken) / time.Duration(n)
		for range n {
			r.g.met.InterToken(r.Model, per)
		}
	}
	s.lastToken = now
	r.rec.Tokens(r.tokens)
}

func (r *Run) noteFinish(s *sequence, d wire.Delta) error {
	if d.Usage != nil {
		r.prompt[s.promptIndex] = d.Usage.PromptTokens
		r.cached[s.promptIndex] = d.Usage.CachedTokens
		r.completion[s.index] = d.Usage.CompletionTokens
		r.reasoning[s.index] = reasoningOf(d.Usage)
	}
	if s.index == 0 {
		r.finish = d.Fin
		r.timing = d.Timing
	}
	switch d.Fin {
	case wire.FinCancelled:
		if r.ctx.Err() == nil {
			return ErrServerCancelled
		}
		return r.ctxError()
	case wire.FinError:
		return deltaError(d.Err)
	}
	return nil
}

// Fail records why the request did not complete.
func (r *Run) Fail(err error) { r.failure = err }

// Usage totals the request: prompts are counted once per prompt, completions per choice.
func (r *Run) Usage() openai.Usage {
	var prompt, cached int
	for p, n := range r.prompt {
		prompt += n
		cached += r.cached[p]
	}
	u := openai.NewUsage(prompt, r.completionTokens(), cached)
	u.CompletionTokensDetails = r.reasoningDetails()
	return u
}

// reasoningOf is what one sequence's final usage says about its reasoning.
func reasoningOf(u *wire.Usage) openai.CompletionTokensDetails {
	d := openai.CompletionTokensDetails{ReasoningTokens: u.ReasoningTokens, ThinkingBudgetAuto: u.ThinkingBudgetAuto, ThinkingTruncated: u.ThinkingCut}
	if u.ThinkingBudget != nil {
		budget := *u.ThinkingBudget
		d.ThinkingBudget = &budget
	}
	return d
}

// reasoningDetails sums the reasoning tokens of the sequences. The budget is each sequence's own and the same
// for all of them (one request, one limit), so the first sequence's stands for the request; the reasoning counts
// as truncated when the budget ended it in any sequence.
func (r *Run) reasoningDetails() *openai.CompletionTokensDetails {
	out := openai.CompletionTokensDetails{}
	if first, ok := r.reasoning[0]; ok {
		out.ThinkingBudget, out.ThinkingBudgetAuto = first.ThinkingBudget, first.ThinkingBudgetAuto
	}
	for _, d := range r.reasoning {
		out.ReasoningTokens += d.ReasoningTokens
		out.ThinkingTruncated = out.ThinkingTruncated || d.ThinkingTruncated
	}
	return &out
}

func (r *Run) completionTokens() int {
	if len(r.completion) < len(r.seqs) {
		return r.tokens
	}
	var sum int
	for _, n := range r.completion {
		sum += n
	}
	return sum
}

// Close releases everything; it is idempotent and must be called exactly when the handler ends.
func (r *Run) Close() {
	r.once.Do(func() {
		r.cancel(context.Canceled)
		for _, s := range r.seqs {
			s.stream.Close()
		}
		if r.release != nil {
			r.release()
		}
		if r.lease != nil {
			r.lease.Release()
		}
		r.finalize()
	})
}

func (r *Run) finalize() {
	if r.cache.isHit() {
		r.finalizeHit()
		return
	}
	r.commitCache()
	r.cache.close()
	u := r.Usage()
	out := Outcome{State: StateDone, FinishReason: r.finish, PromptTokens: u.PromptTokens, CompletionTokens: u.CompletionTokens}
	if u.PromptTokensDetails != nil {
		out.CachedTokens = u.PromptTokensDetails.CachedTokens
	}
	if r.timing != nil {
		out.EngineQueueMS = r.timing.QueueMS
	}
	reason := r.finish
	switch {
	case r.failure != nil && errors.Is(r.failure, context.Canceled):
		out.State, out.FinishReason = StateCancelled, "abort"
	case r.failure != nil:
		out.State, out.FinishReason, out.Error = StateError, "abort", ToError(r.failure).Message
	case !r.allDone:
		out.State, out.FinishReason = StateCancelled, "abort"
	}
	if reason == "" || out.State != StateDone {
		reason = "abort"
	}
	out.Cache = r.cache.journalState()
	r.rec.Finish(out)
	if r.lease == nil {
		// Refused before it got a lease (queue full, no memory, wrong kind): counted by route and outcome only.
		r.g.met.Modal(metrics.ModalRequest{
			Route: r.spec.Route, Kind: models.KindUnknown, Outcome: modalOutcome(out.State), Duration: r.g.now().Sub(r.started),
		})
		return
	}
	req := metrics.Request{
		Model: r.Model, FinishReason: reason, PromptTokens: u.PromptTokens, CompletionTokens: u.CompletionTokens,
		E2E: r.g.now().Sub(r.started),
	}
	if !r.firstToken.IsZero() {
		req.TTFT = r.firstToken.Sub(r.started)
	}
	if r.timing != nil && out.State == StateDone {
		req.HasTiming, req.QueueMS, req.PrefillMS, req.DecodeMS = true, r.timing.QueueMS, r.timing.PrefillMS, r.timing.DecodeMS
	}
	r.g.met.Finished(req)
	if r.spec.Images > 0 {
		r.g.met.Modal(metrics.ModalRequest{
			Route: r.spec.Route, Kind: r.lease.Kind, Model: r.Model, Outcome: modalOutcome(out.State),
			Duration: req.E2E, Items: r.spec.Images, InputTokens: u.PromptTokens,
		})
	}
}

func modalOutcome(state string) string {
	switch state {
	case StateDone:
		return metrics.OutcomeOK
	case StateCancelled:
		return metrics.OutcomeCancelled
	}
	return metrics.OutcomeError
}
