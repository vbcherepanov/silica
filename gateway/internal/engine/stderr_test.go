package engine_test

import (
	"bytes"
	"context"
	"io"
	"log/slog"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
)

func TestRelayLogsKeepsDrainingAfterAnOverlongLine(t *testing.T) {
	var logs bytes.Buffer
	log := slog.New(slog.NewTextHandler(&logs, nil))
	pr, pw := io.Pipe()
	done := make(chan struct{})
	go func() {
		defer close(done)
		engine.RelayLogs(context.Background(), log, func() string { return "m" }, pr)
	}()
	huge := strings.Repeat("x", 3*engine.StderrMaxLineBytes)
	written := make(chan error, 1)
	go func() {
		// An undrained pipe blocks here forever: that is how a stuck engine would look.
		_, err := io.WriteString(pw, "first\n"+huge+"\nafter the long line\n"+huge)
		if err == nil {
			err = pw.Close()
		}
		written <- err
	}()
	select {
	case err := <-written:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the engine would block: stderr is no longer drained after a long line")
	}
	<-done
	out := logs.String()
	for _, want := range []string{"first", "after the long line", "[truncated]"} {
		if !strings.Contains(out, want) {
			t.Errorf("log lacks %q", want)
		}
	}
	if strings.Count(out, "[truncated]") != 2 {
		t.Fatalf("both over-long lines (the unterminated last one too) must carry the marker:\n%.300s", out)
	}
	if len(out) > 4*engine.StderrMaxLineBytes {
		t.Fatalf("over-long lines must be cut, log is %d bytes", len(out))
	}
}
