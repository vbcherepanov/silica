package engine

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	engineModule       = "silica_engine"
	stderrMaxLineBytes = 1 << 20
	// stderrReadBufferBytes is the size of the stderr read buffer.
	stderrReadBufferBytes = 64 * 1024
	// stderrWaitDelay bounds how long the exit of the engine waits for a descendant that keeps stderr open.
	stderrWaitDelay = 2 * time.Second
	// stderrTruncatedMarker ends a line that was cut at stderrMaxLineBytes.
	stderrTruncatedMarker = "...[truncated]"
	logKeyTS              = "ts"
	logKeyLevel           = "level"
	logKeyEvent           = "event"
)

// errNoPython is the error of a load or probe with no interpreter to run.
const errNoPython = "engine python interpreter is not configured (--engine-python, engine.python or SILICA_ENGINE_PYTHON), and no bundled runtime was found next to the binary either"

// interpreterEnv is the environment for python: the process environment, plus extra when python is the default
// interpreter extra belongs to. nil lets exec inherit the environment untouched.
func interpreterEnv(python, def string, extra []string) []string {
	if len(extra) == 0 || python != def {
		return nil
	}
	return append(os.Environ(), extra...)
}

// Process is a running engine process.
type Process interface {
	// Done is closed once the process has exited and its output was drained.
	Done() <-chan struct{}
	// Err is the exit error; valid after Done is closed.
	Err() error
	Terminate() error
	Kill() error
}

// Starter launches engine processes; tests substitute a fake.
type Starter interface {
	Start(ctx context.Context, spec Spec) (Process, error)
}

// ExecStarter runs `PYTHON -m silica_engine` and relays its JSON stderr logs to slog.
type ExecStarter struct {
	Python string
	// Env is added to the environment of an engine that runs Python; it belongs to Python (the bundled runtime),
	// so an engine with an interpreter of its own does not get it.
	Env []string
	Log *slog.Logger
}

type execProcess struct {
	cmd  *exec.Cmd
	done chan struct{}
	err  error
	// killed is set when the gateway itself sent SIGKILL.
	killed atomic.Bool
	// model is the model id the engine logs are labelled with; a standby engine gets it when it loads.
	model atomic.Pointer[string]
	// tail is the end of the engine's stderr, for the error of a load that ended in its death.
	tail tailBuffer
}

// StderrTail implements StderrTailer; it is complete once Done is closed.
func (p *execProcess) StderrTail() []byte { return p.tail.bytes() }

// SetModel relabels the engine's log lines with the model it was given.
func (p *execProcess) SetModel(id string) { p.model.Store(&id) }

func (s ExecStarter) Start(ctx context.Context, spec Spec) (Process, error) {
	python := cmp.Or(spec.Python, s.Python)
	if python == "" {
		return nil, errors.New(errNoPython)
	}
	args := append([]string{"-m", engineModule}, spec.Args()...)
	cmd := exec.Command(python, args...)
	cmd.Env = interpreterEnv(python, s.Python, s.Env)
	// Own process group: a terminal Ctrl-C must not reach engines before the gateway stops them.
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	// Stderr is a writer, not a pipe read by us: Wait then bounds, by WaitDelay, the time a leftover
	// descendant holding the pipe open can delay the exit report.
	logs, logsW := io.Pipe()
	cmd.Stderr = logsW
	cmd.WaitDelay = stderrWaitDelay
	if err := cmd.Start(); err != nil {
		return nil, errors.Join(fmt.Errorf("start engine %q: %w", filepath.Base(python), err), logsW.Close(), logs.Close())
	}
	p := &execProcess{cmd: cmd, done: make(chan struct{})}
	p.model.Store(&spec.ModelID)
	relayed := make(chan struct{})
	go func() {
		defer close(relayed)
		relayLogs(ctx, s.Log, func() string { return *p.model.Load() }, io.TeeReader(logs, &p.tail))
	}()
	go func() {
		defer close(p.done)
		waitErr := cmd.Wait()
		if errors.Is(waitErr, exec.ErrWaitDelay) {
			waitErr = nil // the engine exited cleanly; a descendant kept the pipe open
		}
		if err := logsW.Close(); err != nil {
			s.Log.Debug("close engine log pipe", slog.String("error", err.Error()))
		}
		<-relayed
		p.err = markUnsolicitedKill(waitErr, p.killed.Load())
	}()
	return p, nil
}

func (p *execProcess) Done() <-chan struct{} { return p.done }
func (p *execProcess) Err() error            { return p.err }
func (p *execProcess) Terminate() error      { return p.cmd.Process.Signal(syscall.SIGTERM) }
func (p *execProcess) Kill() error {
	p.killed.Store(true)
	// The engine runs in its own process group: SIGKILL the whole group so worker processes it
	// spawned cannot outlive it holding GPU memory.
	if err := syscall.Kill(-p.cmd.Process.Pid, syscall.SIGKILL); err == nil || errors.Is(err, syscall.ESRCH) {
		return nil
	}
	return p.cmd.Process.Kill()
}

// markUnsolicitedKill wraps a wait error in SignalExit when the process died from SIGKILL that
// the gateway did not send.
func markUnsolicitedKill(err error, sentByGateway bool) error {
	var ee *exec.ExitError
	if sentByGateway || !errors.As(err, &ee) {
		return err
	}
	if ws, ok := ee.Sys().(syscall.WaitStatus); ok && ws.Signaled() && ws.Signal() == syscall.SIGKILL {
		return &SignalExit{Signal: syscall.SIGKILL, Err: err}
	}
	return err
}

// relayLogs re-logs every stderr line of the engine until the pipe closes. It never stops reading
// early: a pipe that is no longer drained would block the engine on its next write. Lines above
// stderrMaxLineBytes are cut and end with stderrTruncatedMarker.
func relayLogs(ctx context.Context, log *slog.Logger, model func() string, r io.Reader) {
	br := bufio.NewReaderSize(r, stderrReadBufferBytes)
	var line []byte
	truncated := false
	emit := func() {
		if truncated {
			line = append(line, stderrTruncatedMarker...)
		}
		RelayLine(ctx, log, model(), bytes.TrimRight(line, "\r\n"))
		line, truncated = line[:0], false
	}
	for {
		chunk, err := br.ReadSlice('\n')
		if room := stderrMaxLineBytes - len(line); len(chunk) > room {
			chunk, truncated = chunk[:max(room, 0)], true
		}
		line = append(line, chunk...)
		switch {
		case errors.Is(err, bufio.ErrBufferFull):
			continue
		case err == nil:
			emit()
		default:
			if len(line) > 0 {
				emit()
			}
			if !errors.Is(err, io.EOF) {
				log.LogAttrs(ctx, slog.LevelWarn, "engine stderr reader stopped",
					slog.String("model", model()), slog.String("error", err.Error()))
			}
			return
		}
	}
}

// RelayLine re-logs one engine JSON log line with a model field; non-JSON lines are kept as text.
func RelayLine(ctx context.Context, log *slog.Logger, model string, line []byte) {
	if len(line) == 0 {
		return
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(line, &fields); err != nil {
		log.LogAttrs(ctx, slog.LevelInfo, string(line),
			slog.String("model", model), slog.String("source", "engine"))
		return
	}
	level := parseLevel(rawString(fields[logKeyLevel]))
	msg := rawString(fields[logKeyEvent])
	keys := make([]string, 0, len(fields))
	for k := range fields {
		if k != logKeyTS && k != logKeyLevel && k != logKeyEvent {
			keys = append(keys, k)
		}
	}
	sort.Strings(keys)
	attrs := make([]slog.Attr, 0, len(keys)+2)
	attrs = append(attrs, slog.String("model", model), slog.String("source", "engine"))
	for _, k := range keys {
		attrs = append(attrs, slog.Any(k, fields[k]))
	}
	log.LogAttrs(ctx, level, msg, attrs...)
}

func rawString(raw json.RawMessage) string {
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return string(raw)
	}
	return s
}

func parseLevel(s string) slog.Level {
	switch strings.ToLower(s) {
	case "warning":
		return slog.LevelWarn
	case "critical", "fatal":
		return slog.LevelError
	}
	var lvl slog.Level
	if err := lvl.UnmarshalText([]byte(s)); err != nil {
		return slog.LevelInfo
	}
	return lvl
}
