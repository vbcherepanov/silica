package api

import (
	"log/slog"
	"net/http"
	"time"
)

// Router is the shared mux; the api and admin packages register their routes on it.
type Router struct {
	mux     *http.ServeMux
	log     *slog.Logger
	met     HTTPMetrics
	maxBody int64

	quietReads   bool
	writeTimeout time.Duration
}

// NewRouter creates a router with request-id, access-log, metrics, recovery and body-limit middleware.
func NewRouter(log *slog.Logger, met HTTPMetrics, maxBodyBytes int64) *Router {
	return &Router{mux: http.NewServeMux(), log: log, met: met, maxBody: maxBodyBytes}
}

// Handle registers a handler under a ServeMux pattern with a metrics route label and the router's body limit.
func (r *Router) Handle(pattern, route string, h http.Handler) {
	r.HandleLimited(pattern, route, r.maxBody, h)
}

// HandleLimited is Handle with a body limit of its own for this route.
func (r *Router) HandleLimited(pattern, route string, maxBody int64, h http.Handler) {
	r.mux.Handle(pattern, routeName(route, limitBody(maxBody, h)))
}

// Handler returns the fully wrapped http.Handler.
func (r *Router) Handler() http.Handler {
	return instrument(r.log, r.met, r.quietReads, recoverPanics(r.log, writeDeadline(r.writeTimeout, r.mux)))
}

// QuietReads makes successful GET requests log at debug level instead of info.
func (r *Router) QuietReads() *Router {
	r.quietReads = true
	return r
}

// WriteTimeout sets the deadline of every single response write and flush; 0 disables it. A client
// that stops reading makes the write fail instead of holding the request, its lease and its slots forever.
func (r *Router) WriteTimeout(d time.Duration) *Router {
	r.writeTimeout = d
	return r
}
