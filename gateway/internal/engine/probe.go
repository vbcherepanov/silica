package engine

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	// DefaultProbeTimeout bounds one probe; the engine promises under a second, the rest is slack
	// for a cold Python start.
	DefaultProbeTimeout = 20 * time.Second
	// DefaultProbeConcurrency is how many probes run at once.
	DefaultProbeConcurrency = 4
	// maxProbeOutput caps what is read from a probe process.
	maxProbeOutput = 1 << 20
	// maxProbeStderr is how much of the probe's stderr goes into an error.
	maxProbeStderr = 512
)

// ErrProbeFailed means the probe process failed or timed out.
var ErrProbeFailed = errors.New("model probe failed")

// Prober runs `PYTHON -m silica_engine --probe PATH [--kind K]` and caches the answer per model
// folder until the folder changes.
type Prober struct {
	Python  string
	Timeout time.Duration
	Log     *slog.Logger
	// Env is added to the environment of a probe that runs Python itself, not one run by another interpreter.
	Env []string

	slots chan struct{}
	mu    sync.Mutex
	cache map[probeKey]wire.ProbeResult
}

type probeKey struct {
	path, kind, python string
	dirMod             int64
	configMod          int64
}

// NewProber builds a Prober with the given interpreter, timeout (0 = default) and concurrency (0 = default).
func NewProber(python string, timeout time.Duration, concurrency int, log *slog.Logger) *Prober {
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	if timeout <= 0 {
		timeout = DefaultProbeTimeout
	}
	if concurrency <= 0 {
		concurrency = DefaultProbeConcurrency
	}
	return &Prober{Python: python, Timeout: timeout, Log: log, slots: make(chan struct{}, concurrency), cache: make(map[probeKey]wire.ProbeResult)}
}

// Probe describes the model folder; kind, when not empty, is the operator's override.
func (p *Prober) Probe(ctx context.Context, path, kind string) (wire.ProbeResult, error) {
	key, err := keyOf(path, kind, p.pythonFor(ctx))
	if err != nil {
		return wire.ProbeResult{}, fmt.Errorf("%w: %w", ErrProbeFailed, err)
	}
	p.mu.Lock()
	cached, ok := p.cache[key]
	p.mu.Unlock()
	if ok {
		return cached, nil
	}
	select {
	case p.slots <- struct{}{}:
		defer func() { <-p.slots }()
	case <-ctx.Done():
		return wire.ProbeResult{}, ctx.Err()
	}
	res, err := p.run(ctx, path, kind)
	if err != nil {
		return wire.ProbeResult{}, err
	}
	p.mu.Lock()
	p.cache[key] = res
	p.mu.Unlock()
	return res, nil
}

func keyOf(path, kind, python string) (probeKey, error) {
	st, err := os.Stat(path)
	if err != nil {
		return probeKey{}, err
	}
	k := probeKey{path: path, kind: kind, python: python, dirMod: st.ModTime().UnixNano()}
	if cs, err := os.Stat(filepath.Join(path, "config.json")); err == nil {
		k.configMod = cs.ModTime().UnixNano()
	}
	return k, nil
}

type pythonKey struct{}

// WithPython makes Probe use this interpreter instead of the prober's own for the calls made with ctx.
func WithPython(ctx context.Context, python string) context.Context {
	return context.WithValue(ctx, pythonKey{}, python)
}

// PythonFrom is the interpreter WithPython put in ctx, "" when none.
func PythonFrom(ctx context.Context) string {
	py, _ := ctx.Value(pythonKey{}).(string)
	return py
}

func (p *Prober) pythonFor(ctx context.Context) string {
	if py, ok := ctx.Value(pythonKey{}).(string); ok && py != "" {
		return py
	}
	return p.Python
}

func (p *Prober) run(ctx context.Context, path, kind string) (wire.ProbeResult, error) {
	python := p.pythonFor(ctx)
	if python == "" {
		return wire.ProbeResult{}, fmt.Errorf("%w: %s", ErrProbeFailed, errNoPython)
	}
	args := []string{"-m", engineModule, "--probe", path}
	if kind != "" {
		args = append(args, "--kind", kind)
	}
	ctx, cancel := context.WithTimeout(ctx, p.Timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, python, args...)
	cmd.Env = interpreterEnv(python, p.Python, p.Env)
	var out, errOut bytes.Buffer
	cmd.Stdout = &limitedWriter{w: &out, left: maxProbeOutput}
	cmd.Stderr = &limitedWriter{w: &errOut, left: maxProbeStderr}
	cmd.WaitDelay = stderrWaitDelay
	if err := cmd.Run(); err != nil {
		if ctx.Err() != nil {
			return wire.ProbeResult{}, fmt.Errorf("%w: %s: timed out after %s", ErrProbeFailed, filepath.Base(path), p.Timeout)
		}
		return wire.ProbeResult{}, fmt.Errorf("%w: %s: %w: %s", ErrProbeFailed, filepath.Base(path), err, strings.TrimSpace(errOut.String()))
	}
	res, err := wire.DecodeProbe(out.Bytes())
	if err != nil {
		return wire.ProbeResult{}, fmt.Errorf("%w: %s: %w", ErrProbeFailed, filepath.Base(path), err)
	}
	p.Log.Debug("model probed", slog.String("path", path), slog.String("kind", res.Kind), slog.Bool("supported", res.Supported))
	return res, nil
}

// limitedWriter keeps the first left bytes and silently drops the rest.
type limitedWriter struct {
	w    *bytes.Buffer
	left int
}

func (l *limitedWriter) Write(b []byte) (int, error) {
	n := len(b)
	if l.left > 0 {
		take := min(len(b), l.left)
		l.w.Write(b[:take])
		l.left -= take
	}
	return n, nil
}
