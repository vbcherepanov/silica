// Package admin implements the admin API: overview, model control, request journal and SSE hub.
package admin

import (
	"sync"
	"sync/atomic"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/api"
)

const (
	// JournalCapacity is how many finished requests are kept (metadata only).
	JournalCapacity = 500
	rateWindow      = 10 * time.Second
)

// RequestView is one journal entry as served by the admin API.
type RequestView struct {
	ID             string  `json:"id"`
	Model          string  `json:"model"`
	RequestedModel string  `json:"requested_model"`
	Rule           *string `json:"rule"`
	TokenID        *string `json:"token_id"`
	Client         *string `json:"client"`
	Route          string  `json:"route"`
	// Modality is the kind of the model that served the request (chat, vision, embedding, rerank, asr, tts, image, separation).
	Modality string `json:"modality"`
	// Items, AudioInSeconds, AudioOutSeconds and Chars are what a non-chat request processed.
	Items           int     `json:"items"`
	AudioInSeconds  float64 `json:"audio_in_seconds"`
	AudioOutSeconds float64 `json:"audio_out_seconds"`
	Chars           int     `json:"chars"`
	// Cache is the response cache state of the request: hit, stored, bypass, or empty when the cache took no part.
	Cache            string    `json:"cache"`
	Stream           bool      `json:"stream"`
	State            string    `json:"state"`
	StartedAt        time.Time `json:"started_at"`
	QueueMS          *float64  `json:"queue_ms"`
	TTFTMS           *float64  `json:"ttft_ms"`
	DurationMS       float64   `json:"duration_ms"`
	PromptTokens     int       `json:"prompt_tokens"`
	CachedTokens     int       `json:"cached_tokens"`
	CompletionTokens int       `json:"completion_tokens"`
	TokensPerSecond  float64   `json:"tokens_per_second"`
	FinishReason     *string   `json:"finish_reason"`
	Error            *string   `json:"error"`
}

// Totals are the gateway-wide request counters.
type Totals struct {
	Requests         int64
	Errors           int64
	PromptTokens     int64
	CompletionTokens int64
}

// Journal keeps in-flight requests and the last JournalCapacity finished ones.
type Journal struct {
	now func() time.Time

	mu     sync.Mutex
	active map[string]*Record
	recent []RequestView
	next   int
	full   bool
	totals Totals
	starts []time.Time
}

// NewJournal creates an empty journal.
func NewJournal() *Journal {
	return &Journal{now: time.Now, active: make(map[string]*Record), recent: make([]RequestView, JournalCapacity)}
}

// Record is the mutable state of one in-flight request.
type Record struct {
	j      *Journal
	view   RequestView
	waited time.Duration
	first  time.Time
	// streamed is the completion token count while the request runs; it is atomic so that counting a token
	// never takes the journal lock that every other request shares.
	streamed atomic.Int64
}

// Begin registers a request as queued.
func (j *Journal) Begin(id, model, route string, stream bool) api.RequestRecord {
	now := j.now()
	r := &Record{j: j, view: RequestView{ID: id, Model: model, RequestedModel: model, Route: route, Stream: stream, State: api.StateQueued, StartedAt: now}}
	j.mu.Lock()
	defer j.mu.Unlock()
	j.active[id] = r
	j.totals.Requests++
	j.starts = append(trimBefore(j.starts, now.Add(-rateWindow)), now)
	return r
}

func trimBefore(ts []time.Time, cutoff time.Time) []time.Time {
	i := 0
	for i < len(ts) && ts[i].Before(cutoff) {
		i++
	}
	return ts[i:]
}

// Routed implements api.RequestRecord.
func (r *Record) Routed(model, rule string) {
	r.j.mu.Lock()
	defer r.j.mu.Unlock()
	r.view.Model = model
	if rule != "" {
		r.view.Rule = &rule
	}
}

// Modality implements api.RequestRecord.
func (r *Record) Modality(kind string) {
	r.j.mu.Lock()
	defer r.j.mu.Unlock()
	r.view.Modality = kind
}

// Authed implements api.RequestRecord.
func (r *Record) Authed(tokenID, label string) {
	r.j.mu.Lock()
	defer r.j.mu.Unlock()
	if tokenID != "" {
		r.view.TokenID = &tokenID
	}
	if label != "" {
		r.view.Client = &label
	}
}

// Active is the number of requests in flight.
func (j *Journal) Active() int {
	j.mu.Lock()
	defer j.mu.Unlock()
	return len(j.active)
}

func (r *Record) Running(wait time.Duration) {
	r.j.mu.Lock()
	defer r.j.mu.Unlock()
	r.waited = wait
	r.view.State = api.StateRunning
}

func (r *Record) FirstToken() {
	r.j.mu.Lock()
	defer r.j.mu.Unlock()
	r.first = r.j.now()
}

func (r *Record) Tokens(total int) {
	r.streamed.Store(int64(total))
}

func (r *Record) Finish(o api.Outcome) {
	j := r.j
	j.mu.Lock()
	defer j.mu.Unlock()
	r.view.State, r.view.Cache = o.State, o.Cache
	r.view.PromptTokens, r.view.CachedTokens, r.view.CompletionTokens = o.PromptTokens, o.CachedTokens, o.CompletionTokens
	r.view.Items, r.view.AudioInSeconds, r.view.AudioOutSeconds, r.view.Chars = o.Units.Items, o.Units.AudioInSeconds, o.Units.AudioOutSeconds, o.Units.Chars
	if o.FinishReason != "" {
		reason := o.FinishReason
		r.view.FinishReason = &reason
	}
	if o.Error != "" {
		msg := o.Error
		r.view.Error = &msg
	}
	queue := float64(r.waited.Microseconds())/1000 + o.EngineQueueMS
	r.view.QueueMS = &queue
	j.snapshotLocked(r, &r.view)
	delete(j.active, r.view.ID)
	if o.State == api.StateError {
		j.totals.Errors++
	}
	if o.State != api.StateCached { // an answer from the cache did not run a model
		j.totals.PromptTokens += int64(o.PromptTokens)
		j.totals.CompletionTokens += int64(o.CompletionTokens)
	}
	j.recent[j.next] = r.view
	j.next = (j.next + 1) % len(j.recent)
	if j.next == 0 {
		j.full = true
	}
}

// snapshotLocked fills the time-derived fields of v from r.
func (j *Journal) snapshotLocked(r *Record, v *RequestView) {
	elapsed := j.now().Sub(v.StartedAt)
	v.DurationMS = float64(elapsed.Microseconds()) / 1000
	if !r.first.IsZero() {
		ttft := float64(r.first.Sub(v.StartedAt).Microseconds()) / 1000
		v.TTFTMS = &ttft
	}
	if v.QueueMS == nil && v.State == api.StateRunning {
		queue := float64(r.waited.Microseconds()) / 1000
		v.QueueMS = &queue
	}
	if elapsed > 0 && v.CompletionTokens > 0 && v.State != api.StateCached {
		v.TokensPerSecond = float64(v.CompletionTokens) / elapsed.Seconds()
	}
}

// List returns in-flight requests first (newest first), then finished ones (newest first).
func (j *Journal) List(limit int) []RequestView {
	j.mu.Lock()
	defer j.mu.Unlock()
	out := make([]RequestView, 0, len(j.active)+len(j.recent))
	for _, r := range j.active {
		v := r.view
		v.CompletionTokens = int(r.streamed.Load())
		j.snapshotLocked(r, &v)
		out = append(out, v)
	}
	sortNewestFirst(out)
	count := j.next
	if j.full {
		count = len(j.recent)
	}
	for i := 1; i <= count; i++ {
		out = append(out, j.recent[(j.next-i+len(j.recent))%len(j.recent)])
	}
	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out
}

func sortNewestFirst(v []RequestView) {
	for i := 1; i < len(v); i++ {
		for k := i; k > 0 && v[k].StartedAt.After(v[k-1].StartedAt); k-- {
			v[k], v[k-1] = v[k-1], v[k]
		}
	}
}

// Totals returns the counters since start.
func (j *Journal) Totals() Totals {
	j.mu.Lock()
	defer j.mu.Unlock()
	return j.totals
}

// RequestsPerSecond is the arrival rate over the last rateWindow.
func (j *Journal) RequestsPerSecond() float64 {
	j.mu.Lock()
	defer j.mu.Unlock()
	recent := trimBefore(j.starts, j.now().Add(-rateWindow))
	return float64(len(recent)) / rateWindow.Seconds()
}

var _ api.Journal = (*Journal)(nil)
