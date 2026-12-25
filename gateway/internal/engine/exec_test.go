package engine_test

import (
	"context"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
)

// fakePython writes an executable shell script that stands in for the interpreter; it records the
// pid of the child it leaves behind in a file.
func fakePython(t *testing.T, body string) (script, pidFile string) {
	t.Helper()
	dir := t.TempDir()
	pidFile = filepath.Join(dir, "child.pid")
	script = filepath.Join(dir, "python")
	text := "#!/bin/sh\nsleep 60 &\necho $! > '" + pidFile + "'\n" + body + "\n"
	if err := os.WriteFile(script, []byte(text), 0o700); err != nil { //nolint:gosec // a test script must be executable
		t.Fatal(err)
	}
	return script, pidFile
}

func childPID(t *testing.T, pidFile string) int {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if raw, err := os.ReadFile(pidFile); err == nil && strings.HasSuffix(string(raw), "\n") {
			pid, err := strconv.Atoi(strings.TrimSpace(string(raw)))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = syscall.Kill(pid, syscall.SIGKILL) })
			return pid
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("the fake interpreter did not start its child")
	return 0
}

func alive(pid int) bool { return syscall.Kill(pid, 0) == nil }

func TestExecKillTakesTheWholeProcessGroup(t *testing.T) {
	python, pidFile := fakePython(t, "wait")
	proc, err := engine.ExecStarter{Python: python}.Start(context.Background(), engine.Spec{ModelID: "m"})
	if err != nil {
		t.Fatal(err)
	}
	child := childPID(t, pidFile)
	if err := proc.Kill(); err != nil {
		t.Fatal(err)
	}
	select {
	case <-proc.Done():
	case <-time.After(5 * time.Second):
		t.Fatal("the process did not report its exit")
	}
	deadline := time.Now().Add(2 * time.Second)
	for alive(child) && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if alive(child) {
		t.Fatal("a worker the engine spawned outlived the kill and would keep its memory")
	}
}

func TestExecExitIsReportedEvenWhenADescendantKeepsStderrOpen(t *testing.T) {
	python, pidFile := fakePython(t, "exit 0")
	start := time.Now()
	proc, err := engine.ExecStarter{Python: python}.Start(context.Background(), engine.Spec{ModelID: "m"})
	if err != nil {
		t.Fatal(err)
	}
	childPID(t, pidFile)
	select {
	case <-proc.Done():
	case <-time.After(10 * time.Second):
		t.Fatal("a lingering descendant blocks the exit report forever")
	}
	if proc.Err() != nil {
		t.Fatalf("a clean exit must not become an error: %v", proc.Err())
	}
	if time.Since(start) > 8*time.Second {
		t.Fatalf("took %v", time.Since(start))
	}
}

func TestStopAndKillDoNotHangOnAProcessThatCannotBeKilled(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{IgnoreShutdown: true, IgnoreKill: true}
	})
	sup := enginetest.NewSupervisor(t, f, func(o *engine.Options) {
		o.ShutdownGrace, o.TermGrace, o.KillWait = 50*time.Millisecond, 50*time.Millisecond, 100*time.Millisecond
	})
	inst, err := sup.Launch(context.Background(), engine.Spec{ModelID: "m"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Last("m").Crash() })
	stopped := make(chan error, 1)
	go func() { stopped <- inst.Stop() }()
	select {
	case err := <-stopped:
		if err == nil || !strings.Contains(err.Error(), "did not exit") {
			t.Fatalf("want an error that names the surviving process, got %v", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("Stop hangs on a process that survives SIGKILL, the model would stay stopping forever")
	}
}

func envProbeScript(t *testing.T) (script, out string) {
	t.Helper()
	dir := t.TempDir()
	out = filepath.Join(dir, "env.out")
	script = filepath.Join(dir, "python")
	body := "#!/bin/sh\necho \"bytecode=$PYTHONDONTWRITEBYTECODE nousersite=$PYTHONNOUSERSITE\" > '" + out + "'\n"
	if err := os.WriteFile(script, []byte(body), 0o700); err != nil { //nolint:gosec // a test script must be executable
		t.Fatal(err)
	}
	return script, out
}

func waitFile(t *testing.T, path string) string {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if raw, err := os.ReadFile(path); err == nil && strings.HasSuffix(string(raw), "\n") {
			return strings.TrimSpace(string(raw))
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("%s was not written", path)
	return ""
}

func TestExecStarterEnvAppliesToTheDefaultInterpreterOnly(t *testing.T) {
	t.Setenv("PYTHONDONTWRITEBYTECODE", "")
	t.Setenv("PYTHONNOUSERSITE", "")
	env := []string{"PYTHONDONTWRITEBYTECODE=1", "PYTHONNOUSERSITE=1"}

	python, out := envProbeScript(t)
	proc, err := engine.ExecStarter{Python: python, Env: env}.Start(context.Background(), engine.Spec{ModelID: "m"})
	if err != nil {
		t.Fatal(err)
	}
	<-proc.Done()
	if got := waitFile(t, out); got != "bytecode=1 nousersite=1" {
		t.Fatalf("default interpreter env: %q", got)
	}

	own, ownOut := envProbeScript(t)
	proc, err = engine.ExecStarter{Python: python, Env: env}.Start(context.Background(), engine.Spec{ModelID: "m", Python: own})
	if err != nil {
		t.Fatal(err)
	}
	<-proc.Done()
	if got := waitFile(t, ownOut); got != "bytecode= nousersite=" {
		t.Fatalf("a model's own interpreter must not get the bundled env: %q", got)
	}

	plain, plainOut := envProbeScript(t)
	proc, err = engine.ExecStarter{Python: plain}.Start(context.Background(), engine.Spec{ModelID: "m"})
	if err != nil {
		t.Fatal(err)
	}
	<-proc.Done()
	if got := waitFile(t, plainOut); got != "bytecode= nousersite=" {
		t.Fatalf("a user interpreter must not get the bundled env: %q", got)
	}
}

func TestExecStarterWithoutInterpreterSaysSo(t *testing.T) {
	_, err := engine.ExecStarter{}.Start(context.Background(), engine.Spec{ModelID: "m"})
	if err == nil || !strings.Contains(err.Error(), "no bundled runtime was found next to the binary") {
		t.Fatalf("got %v", err)
	}
}
