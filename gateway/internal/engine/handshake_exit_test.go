package engine_test

import (
	"context"
	"errors"
	"net"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
)

// lateExitProcess is an engine that closes its socket first and is reaped only afterwards, as a process
// killed by the kernel while loading is.
type lateExitProcess struct {
	done   chan struct{}
	err    error
	stderr []byte
}

func (p *lateExitProcess) Done() <-chan struct{} { return p.done }
func (p *lateExitProcess) Err() error            { return p.err }
func (p *lateExitProcess) Terminate() error      { return nil }
func (p *lateExitProcess) Kill() error           { return nil }
func (p *lateExitProcess) StderrTail() []byte    { return p.stderr }

type lateExitStarter struct {
	reapDelay time.Duration
	proc      *lateExitProcess
}

func (s *lateExitStarter) Start(context.Context, engine.Spec) (engine.Process, error) {
	s.proc = &lateExitProcess{
		done:   make(chan struct{}),
		err:    &engine.SignalExit{Signal: syscall.SIGKILL, Err: errors.New("signal: killed")},
		stderr: []byte(`{"component": "modalities", "kind": "embedding", "event": "model_loaded", "level": "info"}` + "\n"),
	}
	go func() {
		time.Sleep(s.reapDelay)
		close(s.proc.done)
	}()
	return s.proc, nil
}

func TestLoadNamesTheExitOfAnEngineThatClosedTheSocketBeforeItWasReaped(t *testing.T) {
	starter := &lateExitStarter{reapDelay: 200 * time.Millisecond}
	dialer := func(context.Context, string) (net.Conn, error) {
		gateway, eng := net.Pipe()
		go func() { _ = eng.Close() }()
		return gateway, nil
	}
	sup := engine.NewSupervisor(engine.Options{Starter: starter, Dialer: dialer, SocketDir: t.TempDir()})
	_, err := sup.Launch(context.Background(), engine.Spec{ModelID: "m", HardLimitBytes: testHardLimit}, nil)
	if err == nil {
		t.Fatal("a load whose engine died must fail")
	}
	var kk *engine.KernelKillError
	if !errors.Is(err, engine.ErrKernelKilled) || !errors.As(err, &kk) || kk.HardLimitBytes != testHardLimit {
		t.Fatalf("the error does not name the signal and the limit: %v", err)
	}
	for _, want := range []string{"engine exited during load", "signal: killed", "model_loaded"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q lacks %q", err, want)
		}
	}
	if strings.Contains(err.Error(), "waiting for ready: EOF") {
		t.Errorf("the bare EOF hides the exit: %q", err)
	}
}

func TestSummarizeStderrFallsBackToRoutineLinesWhenTheEngineSaidNothingElse(t *testing.T) {
	raw := []byte(`{"event": "standby", "level": "info"}` + "\n" + `{"event": "model_loaded", "level": "info"}` + "\n")
	if got := engine.SummarizeStderr(raw); got != "standby | model_loaded" {
		t.Fatalf("detail %q", got)
	}
	withError := append(raw, []byte(`{"event": "engine_failed", "level": "error", "error": "boom"}`+"\n")...)
	if got := engine.SummarizeStderr(withError); got != "engine_failed: boom" {
		t.Fatalf("detail %q", got)
	}
}
