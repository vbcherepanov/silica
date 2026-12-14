package enginetest

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/media"
)

// NewSupervisor builds a Supervisor wired to the fake with short timeouts. Unix socket paths are
// limited in length on macOS, so sockets live under /tmp instead of t.TempDir().
func NewSupervisor(tb testing.TB, f *Fake, mod ...func(*engine.Options)) *engine.Supervisor {
	tb.Helper()
	dir, err := os.MkdirTemp("/tmp", "silica-test-")
	if err != nil {
		tb.Fatal(err)
	}
	tb.Cleanup(func() {
		if err := os.RemoveAll(dir); err != nil {
			tb.Logf("cleanup: %v", err)
		}
	})
	store, err := media.NewStore(filepath.Join(tb.TempDir(), "media"), 0, nil)
	if err != nil {
		tb.Fatal(err)
	}
	o := engine.Options{
		Starter: f, SocketDir: dir, Media: store,
		LoadTimeout: 10 * time.Second, ShutdownGrace: 2 * time.Second, TermGrace: 200 * time.Millisecond,
		DialRetryInterval: 5 * time.Millisecond,
	}
	for _, m := range mod {
		m(&o)
	}
	sup := engine.NewSupervisor(o)
	tb.Cleanup(sup.Close)
	return sup
}
