package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/respcache"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// HeaderCache is the request header that opts a request out of the response cache and the response header that
// tells how the cache took part: hit when the answer came from it, stored when the live answer was stored.
const HeaderCache = respcache.Header

type cacheModeKey struct{}

// errCacheValue is a stored answer of another shape than the endpoint that found it expects.
var errCacheValue = errors.New("response cache: the stored answer does not fit the request")

// withCacheMode reads the cache header of the request into the context; a value that is no mode is a 400.
func withCacheMode(ctx context.Context, h http.Header) (context.Context, *openai.Error) {
	mode, err := respcache.ParseMode(h.Get(HeaderCache))
	if err != nil {
		return ctx, openai.BadRequest(HeaderCache, "%s", err.Error())
	}
	return context.WithValue(ctx, cacheModeKey{}, mode), nil
}

func cacheModeOf(ctx context.Context) respcache.Mode {
	m, _ := ctx.Value(cacheModeKey{}).(respcache.Mode)
	return m
}

// CacheSpec says how the response cache may serve one request.
type CacheSpec struct {
	Kind respcache.Kind
	// Deterministic is true when the same request always gives the same answer.
	Deterministic bool
	// Never keeps the request out of the cache whatever the settings.
	Never bool
	// Digest hashes the request's own parameters and media (never the raw body). It runs only once the cache is
	// known to be in play for the request.
	Digest func() (respcache.Digest, error)
	// Load decodes and checks a stored answer; the value it returns is handed to the replay. An error makes the
	// entry count as corrupt and the request run normally.
	Load func(*respcache.Hit) (any, error)
}

// runCache is the response cache state of one request.
type runCache struct {
	g    *Generator
	spec *CacheSpec
	ctx  context.Context
	// load decodes a stored answer for this family of routes when the spec does not bring its own.
	load func(*respcache.Hit) (any, error)

	digest   respcache.Digest
	digested bool
	slot     *respcache.Slot
	hit      *respcache.Hit
	value    any
	modelID  string
	rule     string
	fellBack bool
	state    string
	// result is the lookup outcome of the request (hit, miss, bypass, inflight_shared), counted once when the
	// request ends; the last model the request asked about decides it.
	result   string
	cap      *genCapture
	released bool
}

// newRunCache is nil when the request is not to be cached.
func (g *Generator) newRunCache(ctx context.Context, spec *CacheSpec, load func(*respcache.Hit) (any, error)) *runCache {
	if g.cache == nil || g.ident == nil || spec == nil {
		return nil
	}
	return &runCache{g: g, spec: spec, ctx: ctx, load: load}
}

// releaseOnPanic is deferred by Start: a panic after the cache was asked leaves the slot of a leader that will never
// finish, and every identical request would wait for it. It releases the slot and lets the panic go on.
func (rc *runCache) releaseOnPanic() {
	if p := recover(); p != nil {
		rc.close()
		panic(p)
	}
}

// intercept is the routing hook: it is asked about each model the request is about to lease.
func (rc *runCache) intercept() func(routing.Candidate) (any, error) {
	if rc == nil {
		return nil
	}
	return rc.ask
}

// interceptResolved asks the cache about the model a request name resolves to, on the path without routing rules.
func (g *Generator) interceptResolved(rc *runCache, name string) (any, error) {
	if rc == nil {
		return nil, nil
	}
	id, fellBack, err := g.models.Resolve(name)
	if err != nil {
		return nil, nil // the acquire answers it
	}
	return rc.ask(routing.Candidate{ModelID: id, FellBack: fellBack})
}

func (rc *runCache) ask(c routing.Candidate) (any, error) {
	rc.abandon() // a candidate that was refused before leaves its slot
	g := rc.g
	plan := g.cache.Plan(respcache.Request{
		Kind: rc.spec.Kind, Deterministic: rc.spec.Deterministic, Never: rc.spec.Never, Mode: cacheModeOf(rc.ctx),
		Rule: respcache.RuleOptions{Enabled: c.Cache.Enabled, AllowSampled: c.Cache.AllowSampled, TTL: c.Cache.TTL},
	})
	rc.result = ""
	if !plan.Eligible {
		rc.state = bypassIf(plan.Bypass)
		if plan.Bypass {
			rc.result = respcache.ResultBypass
		}
		return nil, nil
	}
	key, ok := rc.keyFor(c.ModelID, plan)
	if !ok {
		rc.state, rc.result = CacheBypass, respcache.ResultBypass
		return nil, nil
	}
	for {
		hit, slot, err := g.cache.Find(rc.ctx, respcache.Lookup{Kind: rc.spec.Kind, Key: key, Plan: plan})
		if err != nil {
			if rc.ctx.Err() != nil {
				return nil, err // the request ended while it waited for an identical one
			}
			g.log.WarnContext(rc.ctx, "response cache bypassed: the cache cannot be opened", slog.String("error", err.Error()))
			rc.state, rc.result = CacheBypass, respcache.ResultBypass
			return nil, nil
		}
		if hit == nil {
			rc.slot, rc.modelID, rc.rule, rc.fellBack = slot, c.ModelID, c.Rule, c.FellBack
			rc.state, rc.result = "", respcache.ResultMiss
			return nil, nil
		}
		value, err := rc.loadHit(hit)
		if err != nil {
			g.log.WarnContext(rc.ctx, "response cache entry is unusable and was dropped", slog.String("kind", string(rc.spec.Kind)), slog.String("error", err.Error()))
			hit.Corrupt()
			continue
		}
		rc.hit, rc.value, rc.state = hit, value, CacheHit
		rc.result = respcache.ResultHit
		if hit.Shared {
			rc.result = respcache.ResultInflightShared
		}
		rc.modelID, rc.rule, rc.fellBack = c.ModelID, c.Rule, c.FellBack
		return rc, nil
	}
}

func bypassIf(b bool) string {
	if b {
		return CacheBypass
	}
	return ""
}

func (rc *runCache) loadHit(hit *respcache.Hit) (any, error) {
	if rc.spec.Load != nil {
		return rc.spec.Load(hit)
	}
	return rc.load(hit)
}

// keyFor binds the request to the model: the key covers the request, the model's files and options, and the token
// when the cache is scoped per token. ok is false when the model cannot be fingerprinted.
func (rc *runCache) keyFor(modelID string, plan respcache.Plan) (respcache.Key, bool) {
	g := rc.g
	if !rc.digested {
		d, err := rc.spec.Digest()
		if err != nil {
			g.log.WarnContext(rc.ctx, "response cache bypassed: the request cannot be hashed", slog.String("kind", string(rc.spec.Kind)), slog.String("error", err.Error()))
			return respcache.Key{}, false
		}
		rc.digest, rc.digested = d, true
	}
	ident, err := g.ident.Resolve(modelID)
	if err != nil {
		g.log.WarnContext(rc.ctx, "response cache bypassed: the model cannot be fingerprinted", slog.String("model", modelID), slog.String("error", err.Error()))
		return respcache.Key{}, false
	}
	token := ""
	if plan.PerToken {
		token = TokenIDOf(rc.ctx)
	}
	return respcache.Compose(rc.spec.Kind, rc.digest, ident, token), true
}

// abandon releases a slot taken for a model that was not used after all.
func (rc *runCache) abandon() {
	if rc.slot != nil {
		rc.slot.Close()
		rc.slot = nil
	}
}

// close releases the slot and the stored entry.
func (rc *runCache) close() {
	if rc == nil || rc.released {
		return
	}
	rc.released = true
	rc.abandon()
	if rc.result != "" {
		rc.g.cache.Count(rc.spec.Kind, rc.result)
	}
	if rc.hit != nil {
		if err := rc.hit.Close(); err != nil {
			rc.g.log.Debug("response cache: close an entry", slog.String("error", err.Error()))
		}
	}
}

func (rc *runCache) isHit() bool { return rc != nil && rc.hit != nil }

func (rc *runCache) setHeader(h http.Header) {
	switch {
	case rc == nil:
	case rc.hit != nil:
		h.Set(HeaderCache, CacheHit)
	}
}

func (rc *runCache) journalState() string {
	if rc == nil {
		return ""
	}
	return rc.state
}

// leader reports whether the request is to store its answer.
func (rc *runCache) leader() bool { return rc != nil && rc.slot != nil && !rc.slot.Stored() }

// startFromCache finishes Start for a request that the cache answered: no lease was taken, nothing is submitted.
func (g *Generator) startFromCache(r *Run, res routing.Result, started time.Time) (*Run, error) {
	rc := r.cache
	r.modelID, r.Rule = rc.modelID, res.Rule
	if rc.fellBack || res.Rule != "" || r.spec.Model == models.AutoModel || r.spec.Model == "" {
		r.Model = rc.modelID
	}
	if info, ok := g.models.Names()[rc.modelID]; ok {
		r.rec.Modality(info.Kind)
	}
	r.rec.Routed(rc.modelID, res.Rule)
	r.rec.Running(g.now().Sub(started))
	return r, nil
}

// Hit reports whether the cache answered the request: the run has no engine sequences, and the handler replays the
// stored answer.
func (r *Run) Hit() bool { return r.cache.isHit() }

// finalizeHit records a request answered from the cache. It is not counted in the latency and token metrics of the
// model: no model ran.
func (r *Run) finalizeHit() {
	res, ok := r.cache.value.(*genResult)
	out := Outcome{State: StateCached, FinishReason: "stop", Cache: CacheHit}
	if ok {
		out.PromptTokens, out.CompletionTokens = res.Usage.PromptTokens, res.Usage.CompletionTokens
		if len(res.Choices) > 0 {
			out.FinishReason = res.Choices[0].Finish
		}
	}
	switch {
	case r.failure != nil && errors.Is(r.failure, context.Canceled):
		out.State, out.FinishReason = StateCancelled, "abort"
	case r.failure != nil:
		out.State, out.FinishReason, out.Error = StateError, "abort", ToError(r.failure).Message
	}
	r.rec.Finish(out)
	r.cache.close()
}

// genChoice is one choice of a stored generation result.
type genChoice struct {
	Prompt    int                 `json:"prompt"`
	Content   string              `json:"content,omitempty"`
	Reasoning string              `json:"reasoning,omitempty"`
	Logprobs  []wire.TokenLogprob `json:"logprobs,omitempty"`
	Tools     []wire.ToolCall     `json:"tools,omitempty"`
	Finish    string              `json:"finish"`
}

// genResult is the typed result of a chat or completions request: what the engine produced and the usage, not the
// bytes of any HTTP response.
type genResult struct {
	Choices []genChoice  `json:"choices"`
	Usage   openai.Usage `json:"usage"`
}

// genInfo is the small header kept next to a stored generation result.
type genInfo struct {
	Choices          int `json:"choices"`
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
}

func loadGenResult(hit *respcache.Hit) (any, error) {
	var res genResult
	dec := json.NewDecoder(hit.Payload())
	if err := dec.Decode(&res); err != nil {
		return nil, err
	}
	if len(res.Choices) == 0 {
		return nil, errors.New("a stored result without choices")
	}
	return &res, nil
}

// genCapture collects the deltas of a live request as they pass.
type genCapture struct {
	choices   []genChoice
	content   []strings.Builder
	reasoning []strings.Builder
}

func (c *genCapture) add(seq, prompt int, d wire.Delta) {
	for len(c.choices) <= seq {
		c.choices = append(c.choices, genChoice{})
		c.content = append(c.content, strings.Builder{})
		c.reasoning = append(c.reasoning, strings.Builder{})
	}
	ch := &c.choices[seq]
	ch.Prompt = prompt
	if d.Channel == wire.ChannelReasoning {
		c.reasoning[seq].WriteString(d.Text)
	} else {
		c.content[seq].WriteString(d.Text)
	}
	ch.Logprobs = append(ch.Logprobs, d.Logprobs...)
	if d.Fin != "" {
		ch.Finish, ch.Tools = d.Fin, d.ToolCalls
	}
}

func (c *genCapture) result(u openai.Usage) *genResult {
	out := &genResult{Choices: make([]genChoice, len(c.choices)), Usage: u}
	for i, ch := range c.choices {
		ch.Content, ch.Reasoning = c.content[i].String(), c.reasoning[i].String()
		out.Choices[i] = ch
	}
	return out
}

// capture feeds a delta to the capture of a request that may store its answer.
func (rc *runCache) capture(seq, prompt int, d wire.Delta) {
	if rc == nil || rc.slot == nil {
		return
	}
	if rc.cap == nil {
		rc.cap = &genCapture{}
	}
	rc.cap.add(seq, prompt, d)
}

// CommitCache stores the answer of a live request that finished normally and reports whether it did. The handler
// calls it before it writes a non-streamed answer, to tell the client with the cache header; a streamed answer is
// stored when the run is closed.
func (r *Run) CommitCache() bool { return r.commitCache() }

func (r *Run) commitCache() bool {
	rc := r.cache
	if !rc.leader() || rc.cap == nil || !r.allDone || r.failure != nil {
		return false
	}
	res := rc.cap.result(r.Usage())
	if !r.cacheableResult(res) {
		return false
	}
	payload, err := json.Marshal(res)
	if err != nil {
		r.g.log.Warn("response cache: cannot encode a result", slog.String("error", err.Error()))
		return false
	}
	info := genInfo{Choices: len(res.Choices), PromptTokens: res.Usage.PromptTokens, CompletionTokens: res.Usage.CompletionTokens}
	if err := rc.slot.Put(rc.modelID, info, payload); err != nil {
		r.g.logStoreFailure(err)
		return false
	}
	rc.state = CacheStored
	return true
}

// cacheableResult is false for a result that was cut: only a normal end (a stop, a call of a tool) or the
// request's own max_tokens may end an answer that is stored. A cut by a limit of the server (the context length, or a
// length with no max_tokens in the request) depends on the server and not on the request.
func (r *Run) cacheableResult(res *genResult) bool {
	for i, ch := range res.Choices {
		switch ch.Finish {
		case wire.FinStop, wire.FinToolCalls:
		case wire.FinLength:
			if mt := r.spec.Params.MaxTokens; mt == nil || r.completion[i] < *mt {
				return false
			}
		default:
			return false
		}
	}
	return true
}

func (g *Generator) logStoreFailure(err error) {
	if errors.Is(err, respcache.ErrTooLarge) || errors.Is(err, respcache.ErrNoSpace) || errors.Is(err, respcache.ErrScanning) {
		g.log.Debug("response cache: an answer was not stored", slog.String("reason", err.Error()))
		return
	}
	g.log.Warn("response cache: an answer could not be stored", slog.String("error", err.Error()))
}

// deterministicText is true for a text request whose answer is the same each time: an explicit temperature 0 or
// an explicit seed.
func deterministicText(p openai.Params) bool {
	s := p.Sampling
	return s != nil && (s.Seed != nil || (s.Temperature != nil && *s.Temperature == 0))
}

// Hit reports whether the cache answered the request: no lease was taken and the handler replays the stored answer.
func (r *ModalRun) Hit() bool { return r.cache.isHit() }

// CacheValue is what the spec's Load decoded from the stored answer.
func (r *ModalRun) CacheValue() any { return r.cache.value }

// CacheCorrupt drops the stored answer being replayed: its payload could not be read to the end.
func (r *ModalRun) CacheCorrupt() {
	if r.cache.isHit() {
		r.cache.hit.Corrupt()
	}
}

// CachePayload reads the stored payload of the answer.
func (r *ModalRun) CachePayload() io.Reader { return r.cache.hit.Payload() }

// CacheMeta is the header of the stored answer.
func (r *ModalRun) CacheMeta() respcache.Meta { return r.cache.hit.Meta }

// StoreJSON stores the typed result of a live request that finished and reports whether it did; info is the small
// description kept in the header of the entry.
func (r *ModalRun) StoreJSON(info, result any) bool {
	rc := r.cache
	if !rc.leader() {
		return false
	}
	payload, err := json.Marshal(result)
	if err != nil {
		r.g.log.Warn("response cache: cannot encode a result", slog.String("error", err.Error()))
		return false
	}
	if err := rc.slot.Put(rc.modelID, info, payload); err != nil {
		r.g.logStoreFailure(err)
		return false
	}
	rc.state = CacheStored
	return true
}

// BeginStore starts writing a large answer (audio, images); nil when the request does not store its answer.
func (r *ModalRun) BeginStore() *respcache.Pending {
	rc := r.cache
	if !rc.leader() {
		return nil
	}
	p, err := rc.slot.Begin(rc.modelID)
	if err != nil {
		r.g.logStoreFailure(err)
		return nil
	}
	return p
}

// FinishStore commits an answer started with BeginStore.
func (r *ModalRun) FinishStore(p *respcache.Pending, info any) bool {
	if err := p.Commit(info); err != nil {
		r.g.logStoreFailure(err)
		return false
	}
	r.cache.state = CacheStored
	return true
}

// cacheOutcome is the journal outcome of a replayed answer.
func (r *ModalRun) cacheOutcome(out Outcome) Outcome {
	switch {
	case r.failure != nil && errors.Is(r.failure, context.Canceled):
		out.State, out.FinishReason = StateCancelled, "abort"
	case r.failure != nil:
		out.State, out.FinishReason, out.Error = StateError, "abort", ToError(r.failure).Message
	case !r.done:
		out.State, out.FinishReason = StateCancelled, "abort"
	}
	return out
}

// clientGone is the failure of a replay whose writer failed: the client went away, so the request is cancelled
// and not an answer from the cache.
func clientGone(err error) error {
	return fmt.Errorf("the client went away: %w: %w", context.Canceled, err)
}
