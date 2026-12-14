// Package hub is the model hub of the gateway: a catalog over the Hugging Face Hub HTTP API (search,
// repository details, a curated list) and a download manager that installs repositories into the
// models directory. It never touches the model API path and is reachable through the admin socket only.
package hub

import (
	"errors"
	"fmt"
	"strings"
	"time"
)

// Domain errors. Handlers map them to admin error codes in one place.
var (
	// ErrNotFound: the repository, revision or file does not exist on the hub.
	ErrNotFound = errors.New("not found on the hub")
	// ErrAuthRequired: the hub refused the request for lack of valid credentials.
	ErrAuthRequired = errors.New("the hub requires authentication")
	// ErrNotFoundOrPrivate: the hub answered 401 to a request without a token and did not call the repository
	// gated. It answers the same for repositories that do not exist and for private ones.
	ErrNotFoundOrPrivate = errors.New("the repository does not exist, or it is private")
	// ErrGated: the repository is gated and the token (if any) has no access to it.
	ErrGated = errors.New("gated repository: access is not granted")
	// ErrRateLimited: the hub answered 429.
	ErrRateLimited = errors.New("hub rate limit reached")
	// ErrUnavailable: the hub could not be reached or answered with a server error.
	ErrUnavailable = errors.New("hub unavailable")
	// ErrBadResponse: the hub answered something this client cannot use (also unsafe file names).
	ErrBadResponse = errors.New("unexpected answer from the hub")

	ErrUnsupportedModel = errors.New("the engine cannot load this repository")
	ErrNoModelsDir      = errors.New("downloads need a models directory: start the gateway with --models-dir")
	ErrInsufficientDisk = errors.New("not enough free disk space")
	ErrChecksum         = errors.New("checksum mismatch")
	ErrTargetExists     = errors.New("a model with this name is already installed")
	ErrInProgress       = errors.New("this repository is already being downloaded")
	ErrVariantRequired  = errors.New("the repository has several variants: choose one")
	ErrUnknownVariant   = errors.New("unknown variant")
	ErrNoFiles          = errors.New("the selection matches no files")
	ErrDownloadNotFound = errors.New("download not found")
	ErrDownloadState    = errors.New("the download is in a state that does not allow this")
	ErrInvalidToken     = errors.New("invalid hub token")
	ErrClosed           = errors.New("the download manager is shutting down")
)

// RequestError is a rejected request argument.
type RequestError struct {
	Field   string
	Message string
}

func (e *RequestError) Error() string { return e.Field + ": " + e.Message }

func badArg(field, format string, args ...any) error {
	return &RequestError{Field: field, Message: fmt.Sprintf(format, args...)}
}

// HubError is a failed hub request with what the hub said.
type HubError struct {
	Op     string
	Status int
	// Code is the hub's X-Error-Code, Message its X-Error-Message or body text (token-masked).
	Code    string
	Message string
	// RetryAfter is how long the hub asked to wait; zero when it did not say.
	RetryAfter time.Duration
	// Cause is the transport error behind ErrUnavailable.
	Cause error
	kind  error
}

func (e *HubError) Error() string {
	var b strings.Builder
	b.WriteString("hub " + e.Op)
	if e.Status != 0 {
		fmt.Fprintf(&b, ": status %d", e.Status)
	}
	if e.Code != "" {
		b.WriteString(" (" + e.Code + ")")
	}
	if e.Message != "" {
		b.WriteString(": " + e.Message)
	}
	if e.Cause != nil {
		b.WriteString(": " + e.Cause.Error())
	}
	return b.String()
}

func (e *HubError) Is(target error) bool { return target == e.kind }

func (e *HubError) Unwrap() error { return e.Cause }

// DiskError says how much space a download needs and how much there is.
type DiskError struct {
	NeedBytes, FreeBytes int64
}

func (e *DiskError) Error() string {
	return fmt.Sprintf("%v: %d bytes needed (including the reserve), %d free", ErrInsufficientDisk, e.NeedBytes, e.FreeBytes)
}

func (e *DiskError) Is(target error) bool { return target == ErrInsufficientDisk }

// VariantError lists the variants a repository offers.
type VariantError struct {
	Repo     string
	Variants []string
	// Unknown is the variant that was asked for; empty when none was.
	Unknown string
}

func (e *VariantError) Error() string {
	if e.Unknown != "" {
		return fmt.Sprintf("%v %q in %s: available %s", ErrUnknownVariant, e.Unknown, e.Repo, strings.Join(e.Variants, ", "))
	}
	return fmt.Sprintf("%v: %s offers %s", ErrVariantRequired, e.Repo, strings.Join(e.Variants, ", "))
}

func (e *VariantError) Is(target error) bool {
	if e.Unknown != "" {
		return target == ErrUnknownVariant
	}
	return target == ErrVariantRequired
}

// ConflictError is ErrInProgress or ErrTargetExists with the job or directory involved.
type ConflictError struct {
	Kind  error
	JobID string
	Name  string
}

func (e *ConflictError) Error() string {
	if e.JobID != "" {
		return fmt.Sprintf("%v (download %s)", e.Kind, e.JobID)
	}
	return fmt.Sprintf("%v: %q", e.Kind, e.Name)
}

func (e *ConflictError) Is(target error) bool { return target == e.Kind }
