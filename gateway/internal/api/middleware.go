package api

import (
	"context"
	"errors"
	"log/slog"
	"math"
	"net/http"
	"net/netip"
	"runtime/debug"
	"strconv"
	"strings"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/security"
	"github.com/vbcherepanov/silica/gateway/internal/tokens"
)

const (
	headerRequestID = "X-Request-Id"
	routeUnmatched  = "unmatched"
	maxRequestIDLen = 128
	bearerPrefix    = "Bearer "
)

type ctxKey struct{}

// requestInfo is shared between middleware and handlers through the request context.
type requestInfo struct {
	id    string
	route string
	model string
	// client is the label of the token that authenticated the request.
	client string
	// tokenID and grant identify the token and its limits; empty/nil when the gateway is open.
	tokenID string
	grant   *tokens.Grant
}

func infoFrom(ctx context.Context) *requestInfo {
	if v, ok := ctx.Value(ctxKey{}).(*requestInfo); ok {
		return v
	}
	return &requestInfo{}
}

// RequestID returns the id assigned to the request by the middleware.
func RequestID(ctx context.Context) string { return infoFrom(ctx).id }

// ClientOf returns the label of the token the request used ("" when unlabelled or no token is needed).
func ClientOf(ctx context.Context) string { return infoFrom(ctx).client }

// TokenIDOf returns the id of the token the request used ("" when none).
func TokenIDOf(ctx context.Context) string { return infoFrom(ctx).tokenID }

// GrantOf returns the grant of the authenticated request; nil means anonymous (no limits).
func GrantOf(ctx context.Context) *tokens.Grant { return infoFrom(ctx).grant }

// SetModel records the resolved model for the access log.
func SetModel(ctx context.Context, model string) { infoFrom(ctx).model = model }

type statusRecorder struct {
	http.ResponseWriter
	status int
	bytes  int64
	wrote  bool
}

func (s *statusRecorder) WriteHeader(code int) {
	if !s.wrote {
		s.status, s.wrote = code, true
	}
	s.ResponseWriter.WriteHeader(code)
}

func (s *statusRecorder) Write(b []byte) (int, error) {
	if !s.wrote {
		s.status, s.wrote = http.StatusOK, true
	}
	n, err := s.ResponseWriter.Write(b)
	s.bytes += int64(n)
	return n, err
}

// Unwrap lets http.ResponseController reach the underlying Flusher.
func (s *statusRecorder) Unwrap() http.ResponseWriter { return s.ResponseWriter }

// HTTPMetrics records served requests.
type HTTPMetrics interface {
	HTTP(route string, code int, d time.Duration)
}

// instrument assigns the request id, writes the structured access log and records HTTP metrics.
func instrument(log *slog.Logger, met HTTPMetrics, quietReads bool, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		info := &requestInfo{id: sanitizeID(r.Header.Get(headerRequestID)), route: routeUnmatched}
		if info.id == "" {
			info.id = NewID("")
		}
		w.Header().Set(headerRequestID, info.id)
		rec := &statusRecorder{ResponseWriter: w, status: http.StatusOK}
		ctx := context.WithValue(r.Context(), ctxKey{}, info)
		// Deferred: a handler that aborts the response with panic(http.ErrAbortHandler) must still be measured and logged.
		defer func() {
			d := time.Since(start)
			met.HTTP(info.route, rec.status, d)
			log.LogAttrs(ctx, accessLevel(rec.status, quietReads && r.Method == http.MethodGet), "http request",
				slog.String("request_id", info.id), slog.String("method", r.Method), slog.String("path", r.URL.Path),
				slog.String("route", info.route), slog.String("model", info.model), slog.Int("status", rec.status),
				slog.String("token", info.tokenID), slog.String("client", info.client),
				slog.Float64("duration_ms", float64(d.Microseconds())/1000), slog.Int64("bytes", rec.bytes),
				slog.String("remote", r.RemoteAddr))
		}()
		next.ServeHTTP(rec, r.WithContext(ctx))
	})
}

func accessLevel(status int, quiet bool) slog.Level {
	if status >= http.StatusInternalServerError {
		return slog.LevelWarn
	}
	if quiet && status < http.StatusBadRequest {
		return slog.LevelDebug
	}
	return slog.LevelInfo
}

func sanitizeID(id string) string {
	if len(id) > maxRequestIDLen {
		return ""
	}
	for _, c := range id {
		if c < ' ' || c > '~' {
			return ""
		}
	}
	return id
}

// recoverPanics turns a handler panic into a 500 and a logged stack trace.
func recoverPanics(log *slog.Logger, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			if rv := recover(); rv != nil {
				handlePanic(log, w, r, rv)
			}
		}()
		next.ServeHTTP(w, r)
	})
}

func handlePanic(log *slog.Logger, w http.ResponseWriter, r *http.Request, rv any) {
	if err, ok := rv.(error); ok && errors.Is(err, http.ErrAbortHandler) {
		panic(rv)
	}
	log.ErrorContext(r.Context(), "panic in handler", slog.Any("panic", rv),
		slog.String("request_id", RequestID(r.Context())), slog.String("stack", string(debug.Stack())))
	if rec, ok := w.(*statusRecorder); !ok || !rec.wrote {
		WriteError(w, openai.NewError(http.StatusInternalServerError, openai.TypeServer, CodeInternal, "internal server error"))
	}
}

func limitBody(maxBytes int64, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.Body = http.MaxBytesReader(w, r.Body, maxBytes)
		next.ServeHTTP(w, r)
	})
}

// routeName labels the request for metrics and the access log.
func routeName(name string, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		infoFrom(r.Context()).route = name
		next.ServeHTTP(w, r)
	})
}

// Guard is the brute-force protection consulted around every key check.
type Guard interface {
	// Locked reports whether the client of r is locked out and for how long.
	Locked(r *http.Request) (retryAfter time.Duration, locked bool)
	// Failed records a wrong key on the given route.
	Failed(r *http.Request, route string)
}

// RouteOf is the metrics route label of the request.
func RouteOf(r *http.Request) string { return infoFrom(r.Context()).route }

// RejectLocked answers a locked-out client with 429 and Retry-After.
func RejectLocked(w http.ResponseWriter, retryAfter time.Duration) {
	w.Header().Set("Retry-After", strconv.Itoa(int(math.Ceil(retryAfter.Seconds()))))
	WriteJSON(w, http.StatusTooManyRequests, struct {
		Error struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}{Error: struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	}{Code: CodeTooManyFailures, Message: "too many failed authentication attempts, try again later"}})
}

// Authenticator checks bearer tokens; *tokens.Auth implements it.
type Authenticator interface {
	// Open reports whether no token is configured, so every request is accepted.
	Open() bool
	// Authenticate returns the grant of a valid token; the error is a *tokens.Rejection.
	Authenticate(bearer string, peer netip.Addr) (*tokens.Grant, error)
	// Rejected counts a refusal decided by the caller (lockout).
	Rejected(reason tokens.Reason)
}

// BearerToken extracts the token from an Authorization header.
func BearerToken(r *http.Request) string {
	h := r.Header.Get("Authorization")
	if !strings.HasPrefix(h, bearerPrefix) {
		return ""
	}
	return strings.TrimSpace(strings.TrimPrefix(h, bearerPrefix))
}

const hostNeedsTokenMessage = "A token is required for this host name; create one with `silica token create --label NAME`"

// RequireToken lets a request through only with a valid token; the grant's parallel slot is held
// until the handler returns.
func RequireToken(auth Authenticator, guard Guard, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		open := auth.Open()
		if open && security.LoopbackHost(r.Host) {
			next.ServeHTTP(w, r)
			return
		}
		if guard != nil {
			if retry, locked := guard.Locked(r); locked {
				auth.Rejected(tokens.ReasonLockedOut)
				RejectLocked(w, retry)
				return
			}
		}
		bearer := BearerToken(r)
		if open && bearer == "" {
			// Nothing was guessed: a container on the loopback peer must not lock the local user out.
			auth.Rejected(tokens.ReasonMissing)
			w.Header().Set("WWW-Authenticate", "Bearer")
			WriteError(w, openai.NewError(http.StatusUnauthorized, openai.TypeAuth, CodeUnauthorized, hostNeedsTokenMessage))
			return
		}
		grant, err := authenticate(auth, bearer, r)
		if err != nil {
			rejectToken(w, r, guard, err)
			return
		}
		defer grant.Release()
		if grant != nil {
			info := infoFrom(r.Context())
			info.client, info.tokenID, info.grant = grant.Label, grant.ID, grant
		}
		next.ServeHTTP(w, r)
	})
}

// authenticate checks bearer; with no token in existence a bearer cannot be right, and the request
// is not anonymous because its Host name is not loopback.
func authenticate(auth Authenticator, bearer string, r *http.Request) (*tokens.Grant, error) {
	if auth.Open() {
		auth.Rejected(tokens.ReasonUnknown)
		return nil, &tokens.Rejection{Reason: tokens.ReasonUnknown}
	}
	return auth.Authenticate(bearer, security.Peer(r))
}

func rejectToken(w http.ResponseWriter, r *http.Request, guard Guard, err error) {
	var rj *tokens.Rejection
	if !errors.As(err, &rj) {
		WriteError(w, openai.NewError(http.StatusInternalServerError, openai.TypeServer, CodeInternal, "internal server error"))
		return
	}
	switch rj.Reason {
	case tokens.ReasonMissing, tokens.ReasonMalformed, tokens.ReasonUnknown:
		if guard != nil {
			guard.Failed(r, RouteOf(r))
		}
		w.Header().Set("WWW-Authenticate", "Bearer")
	}
	if rj.RetryAfter > 0 {
		w.Header().Set("Retry-After", strconv.Itoa(int(math.Ceil(rj.RetryAfter.Seconds()))))
	}
	WriteError(w, RejectionError(rj))
}

// RejectionError is the OpenAI-shaped error of a refused token.
func RejectionError(rj *tokens.Rejection) *openai.Error {
	switch rj.Reason {
	case tokens.ReasonExpired:
		return openai.NewError(http.StatusUnauthorized, openai.TypeAuth, CodeTokenExpired, "This token has expired")
	case tokens.ReasonRevoked:
		return openai.NewError(http.StatusUnauthorized, openai.TypeAuth, CodeTokenRevoked, "This token has been revoked")
	case tokens.ReasonCIDR:
		return openai.NewError(http.StatusForbidden, openai.TypePermission, CodeIPNotAllowed, "This token cannot be used from your address")
	case tokens.ReasonRateLimit:
		return openai.NewError(http.StatusTooManyRequests, openai.TypeRateLimit, CodeRateLimited, "Rate limit of this token exceeded")
	case tokens.ReasonMaxParallel:
		return openai.NewError(http.StatusTooManyRequests, openai.TypeRateLimit, CodeTooManyParallel, "Too many parallel requests for this token")
	case tokens.ReasonModelNotAllowed:
		return openai.NewError(http.StatusForbidden, openai.TypePermission, CodeModelNotAllowed, "This token is not allowed to use this model")
	}
	return openai.NewError(http.StatusUnauthorized, openai.TypeAuth, CodeUnauthorized, "Incorrect API key provided")
}

// deadlineWriter arms a fresh write deadline before every write and flush.
type deadlineWriter struct {
	http.ResponseWriter
	rc      *http.ResponseController
	timeout time.Duration
}

// writeDeadline gives every write of the response the deadline d (0 leaves writes unbounded). The
// deadline is re-armed per write, so a long stream that keeps up with its client is never cut.
func writeDeadline(d time.Duration, next http.Handler) http.Handler {
	if d <= 0 {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		next.ServeHTTP(&deadlineWriter{ResponseWriter: w, rc: http.NewResponseController(w), timeout: d}, r)
	})
}

// arm extends the deadline; connections without deadline support (tests) are left alone.
func (w *deadlineWriter) arm() {
	_ = w.rc.SetWriteDeadline(time.Now().Add(w.timeout))
}

func (w *deadlineWriter) WriteHeader(code int) {
	w.arm()
	w.ResponseWriter.WriteHeader(code)
}

func (w *deadlineWriter) Write(b []byte) (int, error) {
	w.arm()
	return w.ResponseWriter.Write(b)
}

// FlushError lets http.ResponseController flush through the wrapper.
func (w *deadlineWriter) FlushError() error {
	w.arm()
	return w.rc.Flush()
}

// Unwrap exposes the wrapped writer to http.ResponseController.
func (w *deadlineWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }
