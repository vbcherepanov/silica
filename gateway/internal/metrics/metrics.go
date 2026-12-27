// Package metrics exposes the vLLM-compatible and silica-specific Prometheus series.
package metrics

import (
	"net/http"
	"strconv"
	"sync"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/collectors"
	"github.com/prometheus/client_golang/prometheus/promhttp"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/respcache"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	labelEvictionReason = "reason"
	labelModel          = "model_name"
	labelReason         = "finished_reason"
	labelState          = "state"
	labelFallthrough    = "reason"
	labelTier           = "tier"
	labelRoute          = "route"
	labelKind           = "kind"
	labelOutcome        = "outcome"
	labelOp             = "op"
	labelRetryReason    = "reason"
	labelDirection      = "direction"
	labelCounter        = "counter"
	labelCode           = "code"
	labelResult         = "result"
	tierRAM             = "ram"
	tierDisk            = "disk"
	msPerSecond         = 1000.0
)

var (
	ttftBuckets  = []float64{0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1, 2.5, 5, 7.5, 10, 20, 40, 80}
	itlBuckets   = []float64{0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1, 2.5, 5, 7.5, 10, 20, 40, 80}
	e2eBuckets   = []float64{0.3, 0.5, 0.8, 1, 1.5, 2, 2.5, 5, 10, 15, 20, 30, 40, 50, 60, 120, 240, 480, 960, 1920, 7680}
	tokenBuckets = []float64{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000}
	loadBuckets  = []float64{0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300}
	// hubDownloadBuckets span a few seconds to several hours.
	// cacheLookupBuckets span a lookup in memory to a slow disk.
	cacheLookupBuckets = []float64{0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5, 1}
	hubDownloadBuckets = []float64{5, 30, 60, 300, 600, 1800, 3600, 7200, 14400, 28800}
	modelLabel         = []string{labelModel}
	reasonLabels       = []string{labelModel, labelReason}
	httpLabels         = []string{labelRoute, labelCode}
	routeLabel         = []string{labelRoute}
)

// Source provides model and memory snapshots for gauge metrics; *models.Manager implements it.
type Source interface {
	List() []models.Info
	Memory() models.MemoryStats
}

// Request is the outcome of one finished request.
type Request struct {
	Model            string
	FinishReason     string
	PromptTokens     int
	CompletionTokens int
	E2E              time.Duration
	// TTFT is zero when no token was produced.
	TTFT      time.Duration
	QueueMS   float64
	PrefillMS float64
	DecodeMS  float64
	// HasTiming is false when the engine did not report timing (cancelled, errored).
	HasTiming bool
}

// ModalRequest is the outcome of one finished request of a non-chat route, or of a chat request with images.
type ModalRequest struct {
	Route string
	Kind  string
	Model string
	// Outcome is ok, error or cancelled.
	Outcome         string
	Duration        time.Duration
	Items           int
	InputTokens     int
	AudioInSeconds  float64
	AudioOutSeconds float64
	Chars           int
	// FirstOutput is the time to the first byte of a streamed answer; 0 when nothing streamed.
	FirstOutput time.Duration
}

// Outcomes of a ModalRequest.
const (
	OutcomeOK        = "ok"
	OutcomeError     = "error"
	OutcomeCancelled = "cancelled"
)

// Metrics owns the registry and every collector.
type Metrics struct {
	reg *prometheus.Registry

	promptTokens, genTokens, prefixQueries, prefixHits, preemptions    *prometheus.CounterVec
	spills, loads, swaps                                               *prometheus.CounterVec
	draftTokens, draftAccepted, draftPasses                            *prometheus.CounterVec
	offloadHits, offloadMisses, offloadBytesRead                       *prometheus.CounterVec
	success                                                            *prometheus.CounterVec
	ttft, itl, e2e, queueTime, prefillTime, decodeTime                 *prometheus.HistogramVec
	reqPrompt, reqGen, loadSeconds                                     *prometheus.HistogramVec
	httpRequests                                                       *prometheus.CounterVec
	httpDuration                                                       *prometheus.HistogramVec
	queueRejected                                                      prometheus.Counter
	queueWakeups                                                       prometheus.Counter
	memoryEvictions, authFailures                                      *prometheus.CounterVec
	authLockouts                                                       prometheus.Counter
	routingMatches, routingFallthrough, tokenRequests, tokenRejections *prometheus.CounterVec
	modalRequests, modalItems, modalTokens, modalAudio, modalChars     *prometheus.CounterVec
	modalDuration, modalFirstOutput                                    *prometheus.HistogramVec
	engineModal                                                        *prometheus.CounterVec
	hubRequests, hubDownloads, hubRetries                              *prometheus.CounterVec
	hubRequestDuration, hubDownloadDuration                            *prometheus.HistogramVec
	hubBytes                                                           prometheus.Counter
	cacheRequests, cacheEvictions                                      *prometheus.CounterVec
	cacheLookup                                                        prometheus.Histogram
	cacheBytes, cacheEntries                                           prometheus.Gauge
	live                                                               *LiveMetrics

	mu   sync.Mutex
	prev map[string]wire.Stats
}

// New builds the metrics and registers them; src may be attached later via Attach.
func New() *Metrics {
	m := &Metrics{reg: prometheus.NewRegistry(), prev: make(map[string]wire.Stats)}
	counter := func(name, help string, labels []string) *prometheus.CounterVec {
		return prometheus.NewCounterVec(prometheus.CounterOpts{Name: name, Help: help}, labels)
	}
	hist := func(name, help string, buckets []float64, labels []string) *prometheus.HistogramVec {
		return prometheus.NewHistogramVec(prometheus.HistogramOpts{Name: name, Help: help, Buckets: buckets}, labels)
	}
	m.promptTokens = counter("vllm:prompt_tokens_total", "Prompt tokens processed.", modelLabel)
	m.genTokens = counter("vllm:generation_tokens_total", "Generation tokens produced.", modelLabel)
	m.success = counter("vllm:request_success_total", "Finished requests by reason.", reasonLabels)
	m.prefixQueries = counter("vllm:prefix_cache_queries_total", "Prefix cache queries.", modelLabel)
	m.prefixHits = counter("vllm:prefix_cache_hits_total", "Prefix cache hits.", modelLabel)
	m.preemptions = counter("vllm:num_preemptions_total", "Sequence preemptions.", modelLabel)
	m.ttft = hist("vllm:time_to_first_token_seconds", "Time to first token.", ttftBuckets, modelLabel)
	m.itl = hist("vllm:inter_token_latency_seconds", "Inter-token latency.", itlBuckets, modelLabel)
	m.e2e = hist("vllm:e2e_request_latency_seconds", "End-to-end request latency.", e2eBuckets, modelLabel)
	m.queueTime = hist("vllm:request_queue_time_seconds", "Time spent waiting in the engine queue.", e2eBuckets, modelLabel)
	m.prefillTime = hist("vllm:request_prefill_time_seconds", "Prefill time.", e2eBuckets, modelLabel)
	m.decodeTime = hist("vllm:request_decode_time_seconds", "Decode time.", e2eBuckets, modelLabel)
	m.reqPrompt = hist("vllm:request_prompt_tokens", "Prompt tokens per request.", tokenBuckets, modelLabel)
	m.reqGen = hist("vllm:request_generation_tokens", "Generated tokens per request.", tokenBuckets, modelLabel)
	m.loads = counter("silica:model_loads_total", "Model loads by result.", []string{labelModel, "result"})
	m.swaps = counter("silica:model_swaps_total", "Loads that required evicting another model.", modelLabel)
	m.loadSeconds = hist("silica:model_load_seconds", "Model load duration.", loadBuckets, modelLabel)
	m.spills = counter("silica:prefix_cache_spills_total", "Prefix cache RAM-to-disk spills.", modelLabel)
	m.draftTokens = counter("silica:draft_tokens_total", "Tokens proposed by draft decoding.", modelLabel)
	m.draftAccepted = counter("silica:draft_accepted_tokens_total", "Drafted tokens the model accepted.", modelLabel)
	m.draftPasses = counter("silica:draft_passes_total", "Draft verify passes.", modelLabel)
	m.offloadHits = counter("silica:offload_expert_hits_total", "Expert lookups the expert cache answered.", modelLabel)
	m.offloadMisses = counter("silica:offload_expert_misses_total", "Expert lookups read from the weight files.", modelLabel)
	m.offloadBytesRead = counter("silica:offload_read_bytes_total", "Bytes of experts read from the weight files.", modelLabel)
	m.httpRequests = counter("silica:http_requests_total", "HTTP requests.", httpLabels)
	m.httpDuration = hist("silica:http_request_duration_seconds", "HTTP request duration.", prometheus.DefBuckets, routeLabel)
	m.queueRejected = prometheus.NewCounter(prometheus.CounterOpts{Name: "silica:queue_rejected_total", Help: "Requests rejected because the queue was full."})
	m.queueWakeups = prometheus.NewCounter(prometheus.CounterOpts{Name: "silica:queue_wakeups_total", Help: "Times a request waiting for a model or for memory was woken."})
	m.memoryEvictions = counter("silica:memory_evictions_total", "Engines stopped to enforce a memory ceiling, by reason.", []string{labelEvictionReason})
	m.authFailures = counter("silica:auth_failures_total", "Wrong keys presented, by route.", routeLabel)
	m.authLockouts = prometheus.NewCounter(prometheus.CounterOpts{Name: "silica:auth_lockouts_total", Help: "Clients locked out after repeated authentication failures."})
	m.tokenRequests = counter("silica:token_requests_total", "Requests accepted, by token id.", []string{"token"})
	m.tokenRejections = counter("silica:token_rejections_total", "Requests refused for token reasons, by reason.", []string{"reason"})
	m.routingMatches = counter("silica:routing_matches_total", "Requests served by a routing rule.", []string{"rule"})
	m.routingFallthrough = counter("silica:routing_fallthrough_total", "Routing decisions that fell through to another rule or the normal path, by reason.", []string{labelFallthrough})
	m.modalRequests = counter("silica:modality_requests_total", "Requests of the modality routes, by route, model kind and outcome.", []string{labelRoute, labelKind, labelOutcome})
	m.modalDuration = hist("silica:modality_request_duration_seconds", "Duration of modality requests, by route and model kind.", e2eBuckets, []string{labelRoute, labelKind})
	m.modalFirstOutput = hist("silica:modality_time_to_first_output_seconds", "Time to the first byte of a streamed modality answer (first audio of speech), by route and model kind.", ttftBuckets, []string{labelRoute, labelKind})
	m.modalItems = counter("silica:modality_items_total", "Texts embedded, pairs reranked, images and audio files processed, speech requests served.", []string{labelModel, labelRoute})
	m.modalTokens = counter("silica:modality_input_tokens_total", "Input tokens reported by embedding and rerank requests.", []string{labelModel, labelRoute})
	m.modalAudio = counter("silica:modality_audio_seconds_total", "Seconds of audio transcribed or separated (in) and synthesised or separated (out).", []string{labelModel, labelDirection})
	m.modalChars = counter("silica:modality_input_chars_total", "Characters sent to text-to-speech.", modelLabel)
	m.engineModal = counter("silica:engine_modality_total", "Counters reported by non-chat engines.", []string{labelModel, labelCounter})
	m.hubRequests = counter("silica:hub_requests_total", "Requests to the model hub, by operation and outcome.", []string{labelOp, labelOutcome})
	m.hubRequestDuration = hist("silica:hub_request_duration_seconds", "Duration of requests to the model hub, by operation.", prometheus.DefBuckets, []string{labelOp})
	m.hubDownloads = counter("silica:hub_downloads_total", "Model downloads that ended, by outcome.", []string{labelOutcome})
	m.hubDownloadDuration = hist("silica:hub_download_duration_seconds", "Duration of model downloads that ended.", hubDownloadBuckets, nil)
	m.hubRetries = counter("silica:hub_download_retries_total", "Retried download attempts, by reason.", []string{labelRetryReason})
	m.hubBytes = prometheus.NewCounter(prometheus.CounterOpts{Name: "silica:hub_downloaded_bytes_total", Help: "Bytes received for model downloads."})
	m.cacheRequests = counter("silica:response_cache_requests_total", "Requests seen by the response cache, by kind and result (hit, miss, stored, bypass, inflight_shared).", []string{labelKind, labelResult})
	m.cacheEvictions = counter("silica:response_cache_evictions_total", "Stored answers dropped, by reason.", []string{labelEvictionReason})
	m.cacheLookup = prometheus.NewHistogram(prometheus.HistogramOpts{Name: "silica:response_cache_lookup_seconds", Help: "Time of one response cache lookup.", Buckets: cacheLookupBuckets})
	m.cacheBytes = prometheus.NewGauge(prometheus.GaugeOpts{Name: "silica:response_cache_bytes", Help: "Bytes of stored answers on disk."})
	m.cacheEntries = prometheus.NewGauge(prometheus.GaugeOpts{Name: "silica:response_cache_entries", Help: "Stored answers."})
	m.live = newLiveMetrics(m.reg)
	m.reg.MustRegister(
		m.cacheRequests, m.cacheEvictions, m.cacheLookup, m.cacheBytes, m.cacheEntries,
		m.hubRequests, m.hubRequestDuration, m.hubDownloads, m.hubDownloadDuration, m.hubRetries, m.hubBytes,
		m.modalRequests, m.modalDuration, m.modalFirstOutput, m.modalItems, m.modalTokens, m.modalAudio, m.modalChars, m.engineModal,
		m.tokenRequests, m.tokenRejections, m.routingMatches, m.routingFallthrough, m.authFailures, m.authLockouts, m.memoryEvictions, m.promptTokens, m.genTokens, m.success, m.prefixQueries, m.prefixHits, m.preemptions,
		m.ttft, m.itl, m.e2e, m.queueTime, m.prefillTime, m.decodeTime, m.reqPrompt, m.reqGen,
		m.loads, m.swaps, m.loadSeconds, m.spills, m.draftTokens, m.draftAccepted, m.draftPasses, m.offloadHits, m.offloadMisses, m.offloadBytesRead, m.httpRequests, m.httpDuration, m.queueRejected, m.queueWakeups,
		collectors.NewGoCollector(), collectors.NewProcessCollector(collectors.ProcessCollectorOpts{}),
	)
	return m
}

// Attach registers the gauge collector backed by src.
func (m *Metrics) Attach(src Source) {
	m.reg.MustRegister(newGauges(src))
}

// Handler serves /metrics.
func (m *Metrics) Handler() http.Handler {
	return promhttp.HandlerFor(m.reg, promhttp.HandlerOpts{})
}

// HTTP records one served HTTP request.
func (m *Metrics) HTTP(route string, code int, d time.Duration) {
	m.httpRequests.WithLabelValues(route, strconv.Itoa(code)).Inc()
	m.httpDuration.WithLabelValues(route).Observe(d.Seconds())
}

// InterToken records the latency between two consecutive tokens.
func (m *Metrics) InterToken(model string, d time.Duration) {
	m.itl.WithLabelValues(model).Observe(d.Seconds())
}

// Finished records the outcome of a request.
func (m *Metrics) Finished(r Request) {
	m.success.WithLabelValues(r.Model, r.FinishReason).Inc()
	m.reqPrompt.WithLabelValues(r.Model).Observe(float64(r.PromptTokens))
	m.reqGen.WithLabelValues(r.Model).Observe(float64(r.CompletionTokens))
	m.e2e.WithLabelValues(r.Model).Observe(r.E2E.Seconds())
	if r.TTFT > 0 {
		m.ttft.WithLabelValues(r.Model).Observe(r.TTFT.Seconds())
	}
	if r.HasTiming {
		m.queueTime.WithLabelValues(r.Model).Observe(r.QueueMS / msPerSecond)
		m.prefillTime.WithLabelValues(r.Model).Observe(r.PrefillMS / msPerSecond)
		m.decodeTime.WithLabelValues(r.Model).Observe(r.DecodeMS / msPerSecond)
	}
}

// Modal records the outcome of a modality request.
func (m *Metrics) Modal(r ModalRequest) {
	m.modalRequests.WithLabelValues(r.Route, r.Kind, r.Outcome).Inc()
	m.modalDuration.WithLabelValues(r.Route, r.Kind).Observe(r.Duration.Seconds())
	if r.FirstOutput > 0 {
		m.modalFirstOutput.WithLabelValues(r.Route, r.Kind).Observe(r.FirstOutput.Seconds())
	}
	if r.Items > 0 {
		m.modalItems.WithLabelValues(r.Model, r.Route).Add(float64(r.Items))
	}
	if r.InputTokens > 0 {
		m.modalTokens.WithLabelValues(r.Model, r.Route).Add(float64(r.InputTokens))
	}
	if r.AudioInSeconds > 0 {
		m.modalAudio.WithLabelValues(r.Model, "in").Add(r.AudioInSeconds)
	}
	if r.AudioOutSeconds > 0 {
		m.modalAudio.WithLabelValues(r.Model, "out").Add(r.AudioOutSeconds)
	}
	if r.Chars > 0 {
		m.modalChars.WithLabelValues(r.Model).Add(float64(r.Chars))
	}
}

// LoadFinished implements models.Observer.
func (m *Metrics) LoadFinished(model string, d time.Duration, err error) {
	if err != nil {
		m.loads.WithLabelValues(model, "error").Inc()
		return
	}
	m.loads.WithLabelValues(model, "ok").Inc()
	m.loadSeconds.WithLabelValues(model).Observe(d.Seconds())
	m.mu.Lock()
	delete(m.prev, model) // a fresh process restarts its counters from zero
	m.mu.Unlock()
}

// Swap implements models.Observer.
func (m *Metrics) Swap(model string) { m.swaps.WithLabelValues(model).Inc() }

// AuthFailure implements security.AuthObserver.
func (m *Metrics) AuthFailure(route string) { m.authFailures.WithLabelValues(route).Inc() }

// AuthLockout implements security.AuthObserver.
func (m *Metrics) AuthLockout() { m.authLockouts.Inc() }

// TokenRequest implements tokens.Observer.
func (m *Metrics) TokenRequest(id string) { m.tokenRequests.WithLabelValues(id).Inc() }

// TokenRejection implements tokens.Observer.
func (m *Metrics) TokenRejection(reason string) { m.tokenRejections.WithLabelValues(reason).Inc() }

// RoutingMatch implements routing.Observer.
func (m *Metrics) RoutingMatch(rule string) { m.routingMatches.WithLabelValues(rule).Inc() }

// RoutingFallthrough implements routing.Observer.
func (m *Metrics) RoutingFallthrough(reason string) {
	m.routingFallthrough.WithLabelValues(reason).Inc()
}

// MemoryEviction implements models.Observer.
func (m *Metrics) MemoryEviction(reason string) { m.memoryEvictions.WithLabelValues(reason).Inc() }

// QueueRejected implements models.Observer.
func (m *Metrics) QueueRejected() { m.queueRejected.Inc() }

// QueueWakeup implements models.Observer.
func (m *Metrics) QueueWakeup() { m.queueWakeups.Inc() }

// Stats implements models.Observer: engine totals become counter increments.
func (m *Metrics) Stats(model string, s wire.Stats) {
	m.mu.Lock()
	p := m.prev[model]
	m.prev[model] = s
	m.mu.Unlock()
	add := func(c *prometheus.CounterVec, cur, prev int64) {
		d := cur - prev
		if cur < prev {
			d = cur // total went backwards: the engine restarted
		}
		if d > 0 {
			c.WithLabelValues(model).Add(float64(d))
		}
	}
	add(m.promptTokens, s.PromptTokensTotal, p.PromptTokensTotal)
	add(m.genTokens, s.GenerationTokensTotal, p.GenerationTokensTotal)
	add(m.prefixQueries, s.PrefixQueriesTotal, p.PrefixQueriesTotal)
	add(m.prefixHits, s.PrefixHitsTotal, p.PrefixHitsTotal)
	add(m.preemptions, s.PreemptionsTotal, p.PreemptionsTotal)
	add(m.spills, s.SpillsTotal, p.SpillsTotal)
	add(m.draftTokens, s.DraftTokensTotal, p.DraftTokensTotal)
	add(m.draftAccepted, s.DraftAcceptedTotal, p.DraftAcceptedTotal)
	add(m.draftPasses, s.DraftPassesTotal, p.DraftPassesTotal)
	if cur := s.Offload; cur != nil {
		var was wire.OffloadStats
		if p.Offload != nil {
			was = *p.Offload
		}
		add(m.offloadHits, cur.Hits, was.Hits)
		add(m.offloadMisses, cur.Misses, was.Misses)
		add(m.offloadBytesRead, cur.BytesRead, was.BytesRead)
	}
	m.engineModalStats(model, s.Modality, p.Modality)
}

// engineModalStats turns the monotonic counters of a non-chat engine into counter increments.
func (m *Metrics) engineModalStats(model string, cur, prev *wire.ModalityStats) {
	if cur == nil {
		return
	}
	var p wire.ModalityStats
	if prev != nil {
		p = *prev
	}
	add := func(name string, cur, prev float64) {
		d := cur - prev
		if cur < prev {
			d = cur
		}
		if d > 0 {
			m.engineModal.WithLabelValues(model, name).Add(d)
		}
	}
	add("requests", float64(cur.RequestsTotal), float64(p.RequestsTotal))
	add("errors", float64(cur.ErrorsTotal), float64(p.ErrorsTotal))
	add("cancelled", float64(cur.CancelledTotal), float64(p.CancelledTotal))
	add("items", float64(cur.ItemsTotal), float64(p.ItemsTotal))
	add("input_tokens", float64(cur.InputTokensTotal), float64(p.InputTokensTotal))
	add("images", float64(cur.ImagesTotal), float64(p.ImagesTotal))
	add("chars", float64(cur.CharsTotal), float64(p.CharsTotal))
	add("compute_seconds", cur.ComputeMSTotal/msPerSecond, p.ComputeMSTotal/msPerSecond)
	add("audio_in_seconds", cur.AudioInSecondsTotal, p.AudioInSecondsTotal)
	add("audio_out_seconds", cur.AudioOutSecondsTotal, p.AudioOutSecondsTotal)
}

var _ models.Observer = (*Metrics)(nil)

// HubRequest implements hub.Observer.
func (m *Metrics) HubRequest(op, outcome string, d time.Duration) {
	m.hubRequests.WithLabelValues(op, outcome).Inc()
	m.hubRequestDuration.WithLabelValues(op).Observe(d.Seconds())
}

// HubDownloadFinished implements hub.Observer.
func (m *Metrics) HubDownloadFinished(outcome string, d time.Duration) {
	m.hubDownloads.WithLabelValues(outcome).Inc()
	m.hubDownloadDuration.WithLabelValues().Observe(d.Seconds())
}

// HubDownloadBytes implements hub.Observer.
func (m *Metrics) HubDownloadBytes(n int64) { m.hubBytes.Add(float64(n)) }

// HubDownloadRetry implements hub.Observer.
func (m *Metrics) HubDownloadRetry(reason string) { m.hubRetries.WithLabelValues(reason).Inc() }

// CacheRequest implements respcache.Observer.
func (m *Metrics) CacheRequest(kind respcache.Kind, result string) {
	m.cacheRequests.WithLabelValues(string(kind), result).Inc()
}

// CacheLookup implements respcache.Observer.
func (m *Metrics) CacheLookup(d time.Duration) { m.cacheLookup.Observe(d.Seconds()) }

// CacheEvicted implements respcache.Observer.
func (m *Metrics) CacheEvicted(_ respcache.Kind, reason string) {
	m.cacheEvictions.WithLabelValues(reason).Inc()
}

// CacheSize implements respcache.Observer.
func (m *Metrics) CacheSize(bytes int64, entries int) {
	m.cacheBytes.Set(float64(bytes))
	m.cacheEntries.Set(float64(entries))
}

var _ respcache.Observer = (*Metrics)(nil)
