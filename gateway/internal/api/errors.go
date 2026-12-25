// Package api implements the HTTP layer: router, middleware and thin handlers.
package api

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"regexp"
	"strconv"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Error codes produced by the gateway itself.
const (
	CodeModelNotFound         = "model_not_found"
	CodeModelTooLarge         = "model_too_large"
	CodeModelUnavailable      = "model_unavailable"
	CodeInsufficientMem       = "insufficient_memory"
	CodeQueueFull             = "queue_full"
	CodeQueueTimeout          = "queue_timeout"
	CodeModelLoadFailed       = "model_load_failed"
	CodeModelLoadBackoff      = "model_load_backoff"
	CodeEngineCrashed         = "engine_crashed"
	CodeSlowConsumer          = "slow_consumer"
	CodeRequestTimeout        = "request_timeout"
	CodeServerCancelled       = "request_cancelled"
	CodeShuttingDown          = "shutting_down"
	CodeInternal              = "internal_error"
	CodePayloadTooLarge       = "payload_too_large"
	CodeTooManyFailures       = "too_many_failed_attempts"
	CodeUnauthorized          = "invalid_api_key"
	CodeTokenExpired          = "token_expired"
	CodeTokenRevoked          = "token_revoked"
	CodeIPNotAllowed          = "ip_not_allowed"
	CodeRateLimited           = "rate_limit_exceeded"
	CodeTooManyParallel       = "too_many_parallel_requests"
	CodeModelNotAllowed       = "model_not_allowed"
	CodeUnsupportedModality   = "unsupported_modality"
	CodeMediaStorageFull      = "media_storage_full"
	CodeImageFetchFailed      = "image_fetch_failed"
	CodeImageFetchBlocked     = "image_url_not_allowed"
	CodeRemoteImagesDisabled  = "remote_images_disabled"
	CodeEngineProtocol        = "engine_protocol_error"
	defaultRetryAfter         = 5 * time.Second
	statusClientClosedRequest = 499
)

// ErrServerCancelled means the engine cancelled a sequence the client still wanted
// (for example a forced model unload).
var ErrServerCancelled = errors.New("request cancelled by the server")

// ErrQueueTimeout means the deadline expired while waiting for a model to become available.
var ErrQueueTimeout = errors.New("timed out waiting for the model to become available")

// ErrRequestTimeout means the whole-request deadline expired.
var ErrRequestTimeout = errors.New("request deadline exceeded")

// absPath matches an absolute filesystem path of two or more segments that does not continue a URL.
var absPath = regexp.MustCompile(`(^|[\s"'(=\[])(/(?:[\w.@+~-]+/)+[\w.@+~-]*)`)

// ScrubPaths replaces absolute filesystem paths in text that is sent to API clients.
func ScrubPaths(s string) string { return absPath.ReplaceAllString(s, "${1}<path>") }

// ToError is the single place where domain and engine errors become HTTP errors. Messages never carry
// filesystem paths: they would tell a network client how the host is laid out.
func ToError(err error) *openai.Error {
	e := toError(err)
	if scrubbed := ScrubPaths(e.Message); scrubbed != e.Message {
		c := *e
		c.Message = scrubbed
		return &c
	}
	return e
}

func toError(err error) *openai.Error {
	var oe *openai.Error
	var re *engine.RequestError
	switch {
	case errors.As(err, &oe):
		return oe
	case errors.Is(err, models.ErrWrongKind):
		return openai.WrongKind("model", err.Error())
	case errors.Is(err, media.ErrFull):
		return retryable(http.StatusServiceUnavailable, CodeMediaStorageFull, "the media storage of the engine is full, retry shortly")
	case errors.Is(err, engine.ErrOpCancelled):
		return retryable(http.StatusServiceUnavailable, CodeServerCancelled, err.Error())
	case errors.Is(err, engine.ErrUnexpectedReply):
		return openai.NewError(http.StatusBadGateway, openai.TypeServer, CodeEngineProtocol, "the engine answered with an unexpected frame")
	case errors.Is(err, models.ErrUnknownModel):
		return openai.NewError(http.StatusNotFound, openai.TypeNotFound, CodeModelNotFound, err.Error())
	case errors.Is(err, models.ErrUnavailable):
		return openai.NewError(http.StatusBadRequest, openai.TypeInvalidRequest, CodeModelUnavailable, err.Error())
	case errors.Is(err, models.ErrModelTooLarge):
		return openai.NewError(http.StatusBadRequest, openai.TypeInvalidRequest, CodeModelTooLarge, err.Error())
	case errors.Is(err, models.ErrInsufficientMemory):
		e := retryable(http.StatusServiceUnavailable, CodeInsufficientMem, err.Error())
		var me *models.MemoryError
		if errors.As(err, &me) {
			e.Details = map[string]any{
				"cause": me.Cause, "model": me.Model, "needed_bytes": me.NeedBytes, "available_bytes": me.AvailableBytes,
				"memory_limit_bytes": me.LimitBytes, "pinned_bytes": me.PinnedBytes, "offload_minimum_bytes": me.OffloadMinimumBytes,
			}
		}
		return e
	case errors.Is(err, models.ErrQueueFull):
		return retryable(http.StatusServiceUnavailable, CodeQueueFull, err.Error())
	case errors.Is(err, models.ErrLoadBackoff):
		e := retryable(http.StatusServiceUnavailable, CodeModelLoadBackoff, err.Error())
		var be *models.LoadBackoffError
		if errors.As(err, &be) {
			e.RetryAfter = max(be.RetryAfter.Truncate(time.Second)+time.Second, time.Second)
		}
		return e
	case errors.Is(err, models.ErrLoadFailed):
		return retryable(http.StatusServiceUnavailable, CodeModelLoadFailed, err.Error())
	case errors.Is(err, models.ErrShuttingDown):
		return openai.NewError(http.StatusServiceUnavailable, openai.TypeServer, CodeShuttingDown, "server is shutting down")
	case errors.As(err, &re):
		return fromEngine(re)
	case errors.Is(err, engine.ErrEngineCrashed):
		return retryable(http.StatusServiceUnavailable, CodeEngineCrashed, err.Error())
	case errors.Is(err, engine.ErrSlowConsumer):
		return openai.NewError(http.StatusServiceUnavailable, openai.TypeServer, CodeSlowConsumer, err.Error())
	case errors.Is(err, ErrServerCancelled):
		return retryable(http.StatusServiceUnavailable, CodeServerCancelled, err.Error())
	case errors.Is(err, ErrQueueTimeout):
		return retryable(http.StatusServiceUnavailable, CodeQueueTimeout, ErrQueueTimeout.Error())
	case errors.Is(err, ErrRequestTimeout):
		return openai.NewError(http.StatusGatewayTimeout, openai.TypeServer, CodeRequestTimeout, err.Error())
	case errors.Is(err, context.DeadlineExceeded):
		return retryable(http.StatusServiceUnavailable, CodeQueueTimeout, "timed out waiting for the model to become available")
	case errors.Is(err, context.Canceled):
		return openai.NewError(statusClientClosedRequest, openai.TypeInvalidRequest, "client_closed_request", "client closed the request")
	default:
		return openai.NewError(http.StatusInternalServerError, openai.TypeServer, CodeInternal, "internal server error")
	}
}

func retryable(status int, code, msg string) *openai.Error {
	e := openai.NewError(status, openai.TypeServer, code, msg)
	e.RetryAfter = defaultRetryAfter
	return e
}

func fromEngine(re *engine.RequestError) *openai.Error {
	status := re.Status
	if status == 0 {
		status = http.StatusInternalServerError
	}
	typ := openai.TypeServer
	if status >= http.StatusBadRequest && status < http.StatusInternalServerError {
		typ = openai.TypeInvalidRequest
	}
	e := openai.NewError(status, typ, re.Code, re.Message)
	if re.Code == wire.CodeOverloaded {
		e.RetryAfter = defaultRetryAfter
	}
	return e
}

// deltaError converts a terminal error delta into an error value.
func deltaError(d *wire.DeltaError) error {
	if d == nil {
		return &engine.RequestError{Code: wire.CodeInternal, Status: http.StatusInternalServerError, Message: "engine reported an error"}
	}
	return &engine.RequestError{Code: d.Code, Status: http.StatusInternalServerError, Message: d.Message}
}

// WriteError writes an OpenAI-shaped error response.
func WriteError(w http.ResponseWriter, e *openai.Error) {
	if e.RetryAfter > 0 {
		w.Header().Set("Retry-After", strconv.Itoa(int(e.RetryAfter.Seconds())))
	}
	WriteJSON(w, e.Status, openai.ErrorBody{Error: *e})
}

// WriteJSON encodes v with the given status.
func WriteJSON[T any](w http.ResponseWriter, status int, v T) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	// An encode error here means the client is gone; there is nobody left to report it to.
	_ = json.NewEncoder(w).Encode(v)
}
