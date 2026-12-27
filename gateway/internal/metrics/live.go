package metrics

import (
	"time"

	"github.com/prometheus/client_golang/prometheus"
)

// liveLatencyBuckets span a commit answered at once to one that waits for a model to reload.
var liveLatencyBuckets = []float64{0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 30, 60}

// LiveMetrics are the series of live transcription; it implements live.Metrics.
type LiveMetrics struct {
	sessions *prometheus.GaugeVec
	turns    *prometheus.CounterVec
	audio    *prometheus.CounterVec
	errors   *prometheus.CounterVec
	ignored  *prometheus.CounterVec
	latency  *prometheus.HistogramVec
}

func newLiveMetrics(reg *prometheus.Registry) *LiveMetrics {
	l := &LiveMetrics{
		sessions: prometheus.NewGaugeVec(prometheus.GaugeOpts{Name: "silica:live_sessions", Help: "Open live transcription sockets."}, modelLabel),
		turns:    prometheus.NewCounterVec(prometheus.CounterOpts{Name: "silica:live_turns_total", Help: "Live transcription turns completed."}, modelLabel),
		audio: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "silica:live_audio_seconds_total", Help: "Seconds of live audio received from clients (received) and sent on to the engine (forwarded).",
		}, []string{labelModel, labelDirection}),
		errors: prometheus.NewCounterVec(prometheus.CounterOpts{Name: "silica:live_errors_total", Help: "Live transcription sockets ended by an error, by code."}, []string{labelCode}),
		ignored: prometheus.NewCounterVec(prometheus.CounterOpts{
			Name: "silica:live_ignored_events_total", Help: "Client events of live transcription the gateway does not act on, by type (unknown for any other).",
		}, []string{labelKind}),
		latency: prometheus.NewHistogramVec(prometheus.HistogramOpts{
			Name: "silica:live_commit_latency_seconds", Help: "Time from a commit to the completed event of its turn.", Buckets: liveLatencyBuckets,
		}, modelLabel),
	}
	reg.MustRegister(l.sessions, l.turns, l.audio, l.errors, l.ignored, l.latency)
	return l
}

// SessionOpened implements live.Metrics.
func (l *LiveMetrics) SessionOpened(model string) { l.sessions.WithLabelValues(model).Inc() }

// SessionClosed implements live.Metrics.
func (l *LiveMetrics) SessionClosed(model string) { l.sessions.WithLabelValues(model).Dec() }

// Turn implements live.Metrics.
func (l *LiveMetrics) Turn(model string, commitToCompleted time.Duration) {
	l.turns.WithLabelValues(model).Inc()
	l.latency.WithLabelValues(model).Observe(commitToCompleted.Seconds())
}

// Audio implements live.Metrics.
func (l *LiveMetrics) Audio(model string, received, forwarded float64) {
	l.audio.WithLabelValues(model, "received").Add(received)
	l.audio.WithLabelValues(model, "forwarded").Add(forwarded)
}

// Error implements live.Metrics.
func (l *LiveMetrics) Error(code string) { l.errors.WithLabelValues(code).Inc() }

// Ignored implements live.Metrics.
func (l *LiveMetrics) Ignored(eventType string) { l.ignored.WithLabelValues(eventType).Inc() }

// Live returns the series of live transcription.
func (m *Metrics) Live() *LiveMetrics { return m.live }
