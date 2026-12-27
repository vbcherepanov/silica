package api

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"path"
	"strconv"
	"strings"
	"time"

	"github.com/coder/websocket"

	"github.com/vbcherepanov/silica/gateway/internal/live"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// RouteTranscriptionLive is the journal and metrics name of the live transcription socket.
const RouteTranscriptionLive = "transcription_live"

// Codes of the refusals before the upgrade.
const (
	CodeOriginNotAllowed = "origin_not_allowed"
	CodeUpgradeRequired  = "upgrade_required"
	CodeOverloaded       = "overloaded"
	CodeModelNotLive     = "model_not_live"
)

const (
	liveQueryModel    = "model"
	liveQueryLanguage = "language"
	liveQueryDelay    = "delay_ms"
	liveIDPrefix      = "live-"
	headerOrigin      = "Origin"
	websocketToken    = "websocket"
)

// LiveDeps are the collaborators of the live transcription route.
type LiveDeps struct {
	// Registry counts the open sessions; nil makes a private one.
	Registry *live.Registry
	// Metrics receives the session measurements; nil records nothing.
	Metrics live.Metrics
	// Clock is the time source of the sessions; nil is the wall clock.
	Clock  live.Clock
	Timing live.Timing
	// Stop is closed when the gateway shuts down; sessions end then.
	Stop <-chan struct{}
	// AllowedHosts are the host names, besides the gateway's own, whose pages may open the socket.
	AllowedHosts []string
}

type nopLiveMetrics struct{}

func (nopLiveMetrics) SessionOpened(string)           {}
func (nopLiveMetrics) SessionClosed(string)           {}
func (nopLiveMetrics) Turn(string, time.Duration)     {}
func (nopLiveMetrics) Audio(string, float64, float64) {}
func (nopLiveMetrics) Error(string)                   {}
func (nopLiveMetrics) Ignored(string)                 {}
func (d LiveDeps) withDefaults() LiveDeps {
	if d.Registry == nil {
		d.Registry = live.NewRegistry()
	}
	if d.Metrics == nil {
		d.Metrics = nopLiveMetrics{}
	}
	if d.Clock == nil {
		d.Clock = live.SystemClock{}
	}
	return d
}

type liveQuery struct {
	model    string
	language string
	delay    *int
}

func parseLiveQuery(r *http.Request) (liveQuery, *openai.Error) {
	q := r.URL.Query()
	out := liveQuery{model: q.Get(liveQueryModel)}
	lang := q.Get(liveQueryLanguage)
	code, ok := live.NormalizeLanguage(lang)
	if !ok {
		return out, openai.BadRequest(liveQueryLanguage, "language %q is not a language code", lang)
	}
	out.language = code
	if raw := q.Get(liveQueryDelay); raw != "" {
		v, err := strconv.Atoi(raw)
		if err != nil || v <= 0 {
			return out, openai.BadRequest(liveQueryDelay, "delay_ms must be a positive number of milliseconds")
		}
		out.delay = &v
	}
	return out, nil
}

// liveTranscribe is GET /v1/audio/transcriptions/realtime: it checks the request, leases a model and hands the
// socket to a live session.
func (h *Handlers) liveTranscribe(w http.ResponseWriter, r *http.Request) {
	call, oerr := h.openLiveCall(r)
	if oerr != nil {
		WriteError(w, oerr)
		return
	}
	defer call.close()
	call.serve(w, r)
}

// liveCall is one live request between its admission and the end of its socket.
type liveCall struct {
	h     *Handlers
	run   *ModalRun
	q     liveQuery
	caps  *wire.ASRCaps
	leave func()
}

// openLiveCall runs every check that can still be answered as an HTTP error: origin, upgrade headers, query,
// token scope, model choice, the first lease and the session limits.
func (h *Handlers) openLiveCall(r *http.Request) (*liveCall, *openai.Error) {
	if oerr := h.checkLiveRequest(r); oerr != nil {
		return nil, oerr
	}
	q, oerr := parseLiveQuery(r)
	if oerr != nil {
		return nil, oerr
	}
	run, err := h.gen.StartModal(r.Context(), ModalSpec{
		ID: NewID(liveIDPrefix), Route: RouteTranscriptionLive, Need: models.NeedLiveASR, Model: q.model, Stream: true,
		Prepare: func(l *models.Lease) (func(), error) { return nil, checkLiveLease(l, q) },
	})
	if err != nil {
		return nil, ToError(err)
	}
	SetModel(r.Context(), run.Model)
	caps := run.Caps().ASR
	var maxParallel int
	if grant := GrantOf(r.Context()); grant != nil {
		maxParallel = grant.MaxParallel
	}
	leave, err := h.live.Registry.Enter(run.Model, caps.Live.MaxSessions, TokenIDOf(r.Context()), maxParallel)
	if err != nil {
		run.Fail(err)
		run.Close()
		return nil, liveRefusal(err)
	}
	return &liveCall{h: h, run: run, q: q, caps: caps, leave: leave}, nil
}

func (c *liveCall) close() {
	c.leave()
	c.run.Close()
}

// serve upgrades the connection and runs the session until the socket ends.
func (c *liveCall) serve(w http.ResponseWriter, r *http.Request) {
	h := c.h
	conn, err := websocket.Accept(w, r, &websocket.AcceptOptions{OriginPatterns: originPatterns(h.live.AllowedHosts)})
	if err != nil {
		c.run.Fail(fmt.Errorf("websocket handshake: %w", err))
		return
	}
	h.releaseHijacked(w, r)
	conn.SetReadLimit(live.ReadLimit(c.caps.Live))
	// The parallel slot of the token covers the handshake only: a live socket is counted under the token's own
	// live-session limit (Registry.Enter), so a meeting does not starve the token's other requests.
	GrantOf(r.Context()).Release()
	sess := live.NewSession(live.Config{
		ID: c.run.ID(), Model: c.run.Model, Caps: c.caps, Language: c.q.language, Delay: c.q.delay, Timing: h.live.liveTiming(h.timeout),
		SameModel: h.sameModel(c.run.Model),
	}, live.Deps{
		Conn: conn, Clock: h.live.Clock, Log: h.gen.log, Metrics: h.live.Metrics, Initial: c.run.TakeLease(), Stop: h.live.Stop,
		Leaser:   &liveLeaser{models: h.models, model: c.run.Model},
		NewGate:  func(rate int) live.Gate { return live.NewEnergyGate(rate) },
		Describe: describeLeaseError,
	})
	res := sess.Run(r.Context())
	if res.Err != nil {
		c.run.Fail(liveFailure(res.Err))
		return
	}
	c.run.Done(Units{Items: res.Turns, AudioInSeconds: res.AudioSeconds})
}

func (d LiveDeps) liveTiming(requestTimeout time.Duration) live.Timing {
	t := d.Timing
	if t.LeaseTimeout <= 0 {
		t.LeaseTimeout = requestTimeout
	}
	return t
}

// releaseHijacked clears the deadlines the server set for the HTTP exchange: they would end the socket.
func (h *Handlers) releaseHijacked(w http.ResponseWriter, r *http.Request) {
	rc := http.NewResponseController(w)
	for name, set := range map[string]func(time.Time) error{"write": rc.SetWriteDeadline, "read": rc.SetReadDeadline} {
		if err := set(time.Time{}); err != nil && !errors.Is(err, http.ErrNotSupported) {
			h.gen.log.Debug("cannot clear a deadline of the upgraded connection", slog.String("deadline", name), slog.String("error", err.Error()), slog.String("request_id", RequestID(r.Context())))
		}
	}
}

func (h *Handlers) sameModel(canonical string) func(string) bool {
	return func(name string) bool {
		id, _, err := h.models.Resolve(name)
		return err == nil && id == canonical
	}
}

// checkLiveRequest refuses what cannot become a socket, before a model is touched.
func (h *Handlers) checkLiveRequest(r *http.Request) *openai.Error {
	if !originAllowed(r, originPatterns(h.live.AllowedHosts)) {
		return openai.NewError(http.StatusForbidden, openai.TypePermission, CodeOriginNotAllowed, "this page may not open a socket to the gateway")
	}
	if !strings.EqualFold(r.Header.Get("Upgrade"), websocketToken) {
		return openai.NewError(http.StatusUpgradeRequired, openai.TypeInvalidRequest, CodeUpgradeRequired, "this route is a WebSocket: connect with an Upgrade: websocket request")
	}
	return nil
}

// originPatterns turns host names into the host patterns of the WebSocket library, which matches them against
// the host of the Origin header including its port.
func originPatterns(hosts []string) []string {
	out := make([]string, 0, 2*len(hosts))
	for _, h := range hosts {
		out = append(out, h, h+":*")
	}
	return out
}

// originAllowed applies the rule of the WebSocket library ahead of the handshake, so a refused page costs no
// model lease: no Origin (not a browser) and the gateway's own origin pass, others must match allowed hosts.
func originAllowed(r *http.Request, patterns []string) bool {
	origin := r.Header.Get(headerOrigin)
	if origin == "" {
		return true
	}
	u, err := url.Parse(origin)
	if err != nil || u.Host == "" {
		return false
	}
	if strings.EqualFold(r.Host, u.Host) {
		return true
	}
	for _, p := range patterns {
		if ok, err := path.Match(strings.ToLower(p), strings.ToLower(u.Host)); err == nil && ok {
			return true
		}
	}
	return false
}

// checkLiveLease refuses a model that cannot serve live transcription and options it cannot take.
func checkLiveLease(l *models.Lease, q liveQuery) error {
	caps, err := engineCaps(l, func(c *wire.Capabilities) *wire.ASRCaps { return c.ASR })
	if err != nil {
		return err
	}
	if !l.Caps.ServesLive() {
		return modalFailure(http.StatusBadRequest, CodeModelNotLive, liveQueryModel, "model %q does not serve live transcription", l.ModelID)
	}
	if oe := live.CheckOptions(caps, q.language, q.delay); oe != nil {
		return modalFailure(http.StatusBadRequest, oe.Code, oe.Param, "%s", oe.Message)
	}
	return nil
}

func liveRefusal(err error) *openai.Error {
	if errors.Is(err, live.ErrTokenFull) {
		return openai.NewError(http.StatusTooManyRequests, openai.TypeRateLimit, CodeTooManyParallel, "Too many live sessions for this token")
	}
	return retryable(http.StatusTooManyRequests, CodeOverloaded, "the model serves as many live sessions as it can, retry shortly")
}

// liveLeaser takes the model of a session again after it gave the lease back.
type liveLeaser struct {
	models ModelProvider
	model  string
}

func (l *liveLeaser) Acquire(ctx context.Context) (*models.Lease, error) {
	lease, err := l.models.Acquire(ctx, l.model)
	if err != nil {
		return nil, err
	}
	if !lease.Caps.ServesLive() {
		lease.Release()
		return nil, modalFailure(http.StatusBadRequest, CodeModelNotLive, liveQueryModel, "model %q does not serve live transcription", lease.ModelID)
	}
	return lease, nil
}

// describeLeaseError is the error event for a model that could not be leased in the middle of a session.
func describeLeaseError(err error) *live.Failure {
	oe := ToError(err)
	code := CodeInternal
	if oe.Code != nil {
		code = *oe.Code
	}
	closeCode := websocket.StatusInternalError
	if oe.Status == http.StatusTooManyRequests || oe.Status == http.StatusServiceUnavailable {
		closeCode = websocket.StatusTryAgainLater
	}
	return &live.Failure{Code: code, Message: oe.Message, Type: oe.Type, Close: closeCode}
}

// liveFailure records a failed session in the journal like the error the client was sent.
func liveFailure(err error) error {
	var f *live.Failure
	if errors.As(err, &f) {
		return openai.NewError(http.StatusInternalServerError, f.Type, f.Code, f.Message)
	}
	return err
}
