// Package engine supervises engine processes and speaks the wire protocol with them.
package engine

import (
	"errors"
	"fmt"
	"syscall"
)

var (
	// ErrEngineCrashed means the engine process or its connection went away.
	ErrEngineCrashed = errors.New("engine crashed")
	// ErrSlowConsumer means a sequence buffer overflowed and the sequence was cancelled.
	ErrSlowConsumer = errors.New("consumer too slow, sequence cancelled")
	// ErrClosed means the sequence or client was closed by the caller.
	ErrClosed = errors.New("engine client closed")
	// ErrLoadTimeout means the engine did not become ready in time.
	ErrLoadTimeout = errors.New("engine load timed out")
	// ErrOpCancelled means the engine cancelled an op the caller still wanted (for example a forced unload).
	ErrOpCancelled = errors.New("engine cancelled the operation")
	// ErrUnexpectedReply means the engine answered an op with a frame of another kind.
	ErrUnexpectedReply = errors.New("unexpected engine reply")
	// ErrKernelKilled means the kernel killed the engine at its memory limit.
	ErrKernelKilled = errors.New("engine killed by the kernel at its memory limit")
)

// SignalExit is the exit error of a process that was terminated by a signal the gateway did not send.
type SignalExit struct {
	Signal syscall.Signal
	Err    error
}

func (e *SignalExit) Error() string {
	if e.Err != nil {
		return e.Err.Error()
	}
	return "terminated by signal: " + e.Signal.String()
}

func (e *SignalExit) Unwrap() error { return e.Err }

// KernelKillError describes an engine that died from a SIGKILL the gateway did not send: on macOS
// that is the kernel enforcing the per-process footprint limit installed at spawn time.
type KernelKillError struct {
	HardLimitBytes int64
	Err            error
}

func (e *KernelKillError) Error() string {
	return fmt.Sprintf("%s (hard limit %d bytes): %v", ErrKernelKilled.Error(), e.HardLimitBytes, e.Err)
}

func (e *KernelKillError) Unwrap() []error { return []error{ErrKernelKilled, e.Err} }

// classifyExit turns an unsolicited SIGKILL exit into a KernelKillError; other errors pass through.
func classifyExit(err error, hardLimit int64) error {
	var se *SignalExit
	if errors.As(err, &se) && se.Signal == syscall.SIGKILL {
		return &KernelKillError{HardLimitBytes: hardLimit, Err: err}
	}
	return err
}

// RequestError is a request-level error event reported by the engine.
type RequestError struct {
	Code    string
	Status  int
	Message string
}

func (e *RequestError) Error() string {
	return fmt.Sprintf("engine error %s (%d): %s", e.Code, e.Status, e.Message)
}
