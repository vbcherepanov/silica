package engine_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
)

// The engine socket lives in a directory only the gateway's user can enter, so no other local user can talk to an engine.
func TestSocketDirectoryIsPrivate(t *testing.T) {
	var mode os.FileMode
	var dirErr error
	f := enginetest.New(func(spec engine.Spec) enginetest.Behavior {
		info, err := os.Stat(filepath.Dir(spec.Socket))
		if err != nil {
			dirErr = err
		} else {
			mode = info.Mode().Perm()
		}
		return enginetest.Behavior{}
	})
	inst, err := enginetest.NewSupervisor(t, f).Launch(context.Background(), engine.Spec{ModelID: "m"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := inst.Stop(); err != nil {
			t.Error(err)
		}
	}()
	if dirErr != nil || mode != 0o700 {
		t.Fatalf("socket directory mode %v (%v), want 0700", mode, dirErr)
	}
}
