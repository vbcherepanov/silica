package engine_test

import (
	"context"
	"errors"
	"os/exec"
	"strconv"
	"strings"
	"syscall"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
)

const testHardLimit = int64(7 << 30)

func TestSpecArgsCarryMemoryLimits(t *testing.T) {
	s := engine.Spec{ModelPath: "/m", Socket: "/s", HardLimitBytes: 300, MemoryLimitBytes: 200, SwapLimitBytes: 50}
	got := strings.Join(s.Args(), " ")
	for _, want := range []string{"--hard-limit-bytes 300", "--memory-limit-bytes 200", "--swap-limit-bytes 50"} {
		if !strings.Contains(got, want) {
			t.Errorf("args %q lack %q", got, want)
		}
	}
	none := strings.Join(engine.Spec{ModelPath: "/m", Socket: "/s"}.Args(), " ")
	if strings.Contains(none, "--hard-limit-bytes") {
		t.Errorf("zero hard limit must be omitted: %q", none)
	}
	if !strings.Contains(none, "--swap-limit-bytes 0") {
		t.Errorf("swap limit must be passed even when 0: %q", none)
	}
}

func TestLaunchKernelKillNamesHardLimit(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{NoSocket: true, ExitKernelKill: true}
	})
	sup := enginetest.NewSupervisor(t, f)
	_, err := sup.Launch(context.Background(), engine.Spec{ModelID: "m", HardLimitBytes: testHardLimit}, nil)
	var kk *engine.KernelKillError
	if !errors.Is(err, engine.ErrKernelKilled) || !errors.As(err, &kk) || kk.HardLimitBytes != testHardLimit {
		t.Fatalf("error %v", err)
	}
	if !strings.Contains(err.Error(), "hard limit "+strconv.FormatInt(testHardLimit, 10)+" bytes") {
		t.Fatalf("error text lacks the hard limit: %q", err)
	}
}

func TestInstanceKernelKillOnlyForUnsolicitedKill(t *testing.T) {
	f := enginetest.New(nil)
	sup := enginetest.NewSupervisor(t, f)
	inst, err := sup.Launch(context.Background(), engine.Spec{ModelID: "m", HardLimitBytes: testHardLimit}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if inst.KernelKill() != nil {
		t.Fatal("running engine reported as kernel-killed")
	}
	f.Last("m").KernelKill()
	<-inst.Exited()
	var kk *engine.KernelKillError
	if err := inst.KernelKill(); !errors.As(err, &kk) || kk.HardLimitBytes != testHardLimit {
		t.Fatalf("kernel kill: %v", err)
	}
	inst.Kill()

	plain, err := sup.Launch(context.Background(), engine.Spec{ModelID: "p", HardLimitBytes: testHardLimit}, nil)
	if err != nil {
		t.Fatal(err)
	}
	plain.Kill()
	if err := plain.KernelKill(); err != nil {
		t.Fatalf("gateway-sent kill reported as kernel kill: %v", err)
	}
}

func TestUnsolicitedSigkillIsMarkedOnRealProcess(t *testing.T) {
	waitErr := func() error {
		return exec.Command("sh", "-c", "kill -KILL $$").Run()
	}()
	var se *engine.SignalExit
	got := engine.MarkUnsolicitedKill(waitErr, false)
	if !errors.As(got, &se) || se.Signal != syscall.SIGKILL {
		t.Fatalf("SIGKILL not marked: %v", got)
	}
	if again := engine.MarkUnsolicitedKill(waitErr, true); errors.As(again, &se) {
		t.Fatal("gateway-sent SIGKILL must not be marked")
	}
	termErr := exec.Command("sh", "-c", "kill -TERM $$").Run()
	if marked := engine.MarkUnsolicitedKill(termErr, false); errors.As(marked, &se) {
		t.Fatal("SIGTERM must not be marked as a kernel kill")
	}
	if marked := engine.MarkUnsolicitedKill(exec.Command("sh", "-c", "exit 3").Run(), false); errors.As(marked, &se) {
		t.Fatal("plain exit status must not be marked")
	}
}
