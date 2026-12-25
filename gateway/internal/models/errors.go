// Package models owns the model registry, the lifecycle state machine and memory accounting.
package models

import (
	"errors"
	"fmt"
	"strings"
	"time"
)

var (
	ErrUnknownModel       = errors.New("unknown model")
	ErrModelTooLarge      = errors.New("model does not fit the memory limit")
	ErrInsufficientMemory = errors.New("insufficient memory")
	ErrQueueFull          = errors.New("request queue is full")
	ErrLoadFailed         = errors.New("model failed to load")
	ErrLoadBackoff        = errors.New("model load is held off after repeated failures")
	ErrShuttingDown       = errors.New("model manager is shutting down")
	ErrConflict           = errors.New("operation conflicts with the model state")
	ErrUnavailable        = errors.New("model is unavailable")
	ErrKindMismatch       = errors.New("engine reported another model kind than the probe")
	ErrSwapLimitExceeded  = errors.New("engine stopped: swap limit exceeded")
)

// LoadBackoffError is returned while the circuit of a repeatedly failing model is open. It matches both
// ErrLoadBackoff and ErrLoadFailed, so callers that skip a model that cannot load skip this one too.
type LoadBackoffError struct {
	Model string
	// RetryAfter is how long the hold-off still lasts.
	RetryAfter time.Duration
	// Failures is the number of consecutive failed loads.
	Failures int
	// Cause is the error of the last failed load.
	Cause error
}

func (e *LoadBackoffError) Error() string {
	return fmt.Sprintf("model %s failed to load %d times in a row, not retrying for %s: %v", e.Model, e.Failures, e.RetryAfter.Round(time.Second), e.Cause)
}

func (e *LoadBackoffError) Is(target error) bool {
	return target == ErrLoadBackoff || target == ErrLoadFailed
}

func (e *LoadBackoffError) Unwrap() error { return e.Cause }

// pathPlaceholder replaces the model folder in text that can reach API clients.
const pathPlaceholder = "<model dir>"

func redact(s, path string) string {
	if path == "" {
		return s
	}
	return strings.ReplaceAll(s, path, pathPlaceholder)
}

type redactedErr struct {
	msg string
	err error
}

func (r *redactedErr) Error() string { return r.msg }
func (r *redactedErr) Unwrap() error { return r.err }

// redactErr hides the model folder in err's text while keeping its chain for errors.Is.
func redactErr(err error, path string) error {
	if err == nil {
		return nil
	}
	if msg := redact(err.Error(), path); msg != err.Error() {
		return &redactedErr{msg: msg, err: err}
	}
	return err
}

// Causes of a MemoryError.
const (
	MemoryCausePinned = "pinned_models"
	MemoryCauseOthers = "other_applications"
)

// MemoryError is ErrInsufficientMemory with the true reason and the numbers behind it, in bytes.
type MemoryError struct {
	Model string
	Cause string
	// NeedBytes is the footprint of the model; AvailableBytes what could be given to it (the Mac's free memory
	// for other_applications, the limit left beside the pinned models for pinned_models); LimitBytes the
	// gateway's memory limit; PinnedBytes what the pinned models hold.
	NeedBytes, AvailableBytes, LimitBytes, PinnedBytes int64
	// OffloadMinimumBytes is, for other_applications, the smallest hard limit the model runs under with its
	// experts on disk, which the memory the Mac could give did not cover either; 0 when the model cannot keep
	// its experts on disk.
	OffloadMinimumBytes int64
}

func (e *MemoryError) Is(target error) bool { return target == ErrInsufficientMemory }

func (e *MemoryError) Error() string {
	switch e.Cause {
	case MemoryCausePinned:
		return fmt.Sprintf("insufficient memory: %s needs %s, but pinned models hold %s of the %s memory limit",
			e.Model, GiB(e.NeedBytes), GiB(e.PinnedBytes), GiB(e.LimitBytes))
	default:
		msg := fmt.Sprintf("insufficient memory: %s needs %s, the Mac has %s available right now; other applications are using the rest and no loaded model can be unloaded to make room",
			e.Model, GiB(e.NeedBytes), GiB(e.AvailableBytes))
		if e.OffloadMinimumBytes > 0 {
			msg += fmt.Sprintf("; with its experts on disk it needs at least %s, which is not available either", GiB(e.OffloadMinimumBytes))
		}
		return msg
	}
}

// GiB formats a byte count as GiB with one decimal.
func GiB(b int64) string { return fmt.Sprintf("%.1f GiB", float64(b)/(1<<30)) }
