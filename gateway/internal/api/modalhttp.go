package api

import (
	"errors"
	"net/http"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// modalEndpoint wires one modality route: parse, lease a model of the needed kind, run, respond.
type modalEndpoint[J any] struct {
	route string
	need  models.Need
	// parse reads and validates the whole request, before any model is touched.
	parse func(*http.Request) (*J, *openai.Error)
	model func(*J) string
	// prepare enforces the capability limits of the leased model and writes media files.
	prepare func(*J, *models.Lease) (release func(), err error)
	// exec talks to the engine and writes the response.
	exec func(http.ResponseWriter, *ModalRun, *J) (Units, error)
	// cache describes how the response cache may serve the request; nil keeps the route out of it. replay answers
	// from a stored result with the writers of exec.
	cache  func(*J) *CacheSpec
	replay func(http.ResponseWriter, *ModalRun, *J) (Units, error)
}

// trackedWriter remembers whether the response has started, which decides how a late failure is reported.
type trackedWriter struct {
	http.ResponseWriter
	started bool
}

func (t *trackedWriter) WriteHeader(code int) {
	t.started = true
	t.ResponseWriter.WriteHeader(code)
}

func (t *trackedWriter) Write(b []byte) (int, error) {
	t.started = true
	return t.ResponseWriter.Write(b)
}

// Unwrap lets http.ResponseController reach the Flusher and the write deadline.
func (t *trackedWriter) Unwrap() http.ResponseWriter { return t.ResponseWriter }

func serveModal[J any](h *Handlers, ep modalEndpoint[J], w http.ResponseWriter, r *http.Request) {
	job, oerr := ep.parse(r)
	if oerr != nil {
		WriteError(w, oerr)
		return
	}
	spec := ModalSpec{
		ID: NewID(idPrefix(ep.route)), Route: ep.route, Need: ep.need, Model: ep.model(job),
		Prepare: func(l *models.Lease) (func(), error) { return ep.prepare(job, l) },
	}
	if ep.cache != nil {
		spec.Cache = ep.cache(job)
	}
	ctx, oerr := withCacheMode(r.Context(), r.Header)
	if oerr != nil {
		WriteError(w, oerr)
		return
	}
	run, err := h.gen.StartModal(ctx, spec)
	if err != nil {
		WriteError(w, ToError(err))
		return
	}
	defer run.Close()
	SetModel(r.Context(), run.Model)
	run.SetHeaders(w.Header())
	tw := &trackedWriter{ResponseWriter: w}
	exec := ep.exec
	if run.Hit() {
		exec = ep.replay
	}
	units, err := exec(tw, run, job)
	var reported *reportedError
	switch {
	case err == nil:
		run.Done(units)
	case errors.As(err, &reported):
		run.Fail(reported.err) // the failure was already delivered inside the response body
	case tw.started:
		run.Fail(err)
		panic(http.ErrAbortHandler) // the status is out: cut the connection so the client sees a truncated body, not a clean end
	default:
		run.Fail(err)
		WriteError(w, ToError(err))
	}
}

// reportedError marks a failure that exec already wrote into a response that had started (an SSE error event),
// so serveModal records it without cutting the connection.
type reportedError struct{ err error }

func (e *reportedError) Error() string { return e.err.Error() }
func (e *reportedError) Unwrap() error { return e.err }

func idPrefix(route string) string {
	switch route {
	case RouteImages:
		return "img-"
	case RouteTranslation:
		return "transl-"
	case RouteEmbeddings:
		return "emb-"
	case RouteRerank:
		return "rerank-"
	case RouteTranscription:
		return "transcr-"
	case RouteSeparation:
		return "separation-"
	}
	return "speech-"
}

// modalFailure is a 4xx/5xx refusal with a code, for limits the gateway enforces from the capabilities.
func modalFailure(status int, code, param, format string, args ...any) *openai.Error {
	e := openai.BadRequest(param, format, args...)
	e.Status = status
	e.Code = &code
	return e
}

// engineCaps returns the capability object of a leased engine, refusing an engine that reported none for
// the kind it announced.
func engineCaps[T any](l *models.Lease, pick func(*wire.Capabilities) *T) (*T, error) {
	if l.Caps == nil {
		return nil, &openai.Error{Message: "the engine did not report its capabilities", Type: openai.TypeServer, Status: http.StatusBadGateway, Code: &codeEngineProtocol}
	}
	c := pick(l.Caps)
	if c == nil {
		return nil, &openai.Error{Message: "the engine did not report capabilities for its kind", Type: openai.TypeServer, Status: http.StatusBadGateway, Code: &codeEngineProtocol}
	}
	return c, nil
}

var codeEngineProtocol = CodeEngineProtocol

// errNoMediaDir means the engine was started without a media directory although the request needs one.
var errNoMediaDir = errors.New("the engine has no media directory")
