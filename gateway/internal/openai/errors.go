// Package openai holds the OpenAI-compatible request/response DTOs and request validation.
package openai

import (
	"fmt"
	"net/http"
	"time"
)

// Error types of the OpenAI error object.
const (
	TypeInvalidRequest = "invalid_request_error"
	TypeServer         = "server_error"
	TypeAuth           = "authentication_error"
	TypeNotFound       = "not_found_error"
	TypePermission     = "permission_error"
	TypeRateLimit      = "rate_limit_error"
)

// Error is both the wire error object and a Go error carrying its HTTP status.
type Error struct {
	Message string  `json:"message"`
	Type    string  `json:"type"`
	Param   *string `json:"param"`
	Code    *string `json:"code"`
	// Details carries machine-readable numbers of some errors (insufficient memory); omitted otherwise.
	Details map[string]any `json:"details,omitempty"`

	Status     int           `json:"-"`
	RetryAfter time.Duration `json:"-"`
}

// ErrorBody is the response envelope.
type ErrorBody struct {
	Error Error `json:"error"`
}

func (e *Error) Error() string { return e.Message }

func strPtr(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}

// NewError builds an error with an explicit status, type and code.
func NewError(status int, typ, code, message string) *Error {
	return &Error{Message: message, Type: typ, Code: strPtr(code), Status: status}
}

// BadRequest is a 400 invalid_request_error about a request parameter.
func BadRequest(param, format string, args ...any) *Error {
	return &Error{Message: fmt.Sprintf(format, args...), Type: TypeInvalidRequest, Param: strPtr(param), Status: http.StatusBadRequest}
}

// Unsupported is a 400 for features the gateway deliberately does not implement.
func Unsupported(param, format string, args ...any) *Error {
	e := BadRequest(param, format, args...)
	e.Code = strPtr("unsupported_parameter")
	return e
}
