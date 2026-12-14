package api

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

type stuckDir struct{ discardErr error }

func (stuckDir) Open(path string) (*os.File, error) { return os.Open(path) }

func (d stuckDir) Discard(string) error { return d.discardErr }

type recWarner struct{ msgs []string }

func (w *recWarner) Warn(msg string, args ...any) {
	w.msgs = append(w.msgs, msg+" "+strings.TrimSpace(strings.Join(argStrings(args), " ")))
}

func argStrings(args []any) []string {
	out := make([]string, 0, len(args))
	for _, a := range args {
		if s, ok := a.(string); ok {
			out = append(out, s)
		}
	}
	return out
}

func TestReadImagesReportsAFileThatCannotBeRemoved(t *testing.T) {
	path := filepath.Join(t.TempDir(), "img.png")
	if err := os.WriteFile(path, []byte("png"), 0o600); err != nil {
		t.Fatal(err)
	}
	log := &recWarner{}
	out, err := readImages(stuckDir{discardErr: errors.New("remove: busy")}, wire.Images{Images: []wire.ImageFile{{Path: path, Bytes: 3}}}, log)
	if err != nil || len(out) != 1 {
		t.Fatalf("%v %v", out, err)
	}
	if len(log.msgs) != 1 || !strings.Contains(log.msgs[0], "remove: busy") {
		t.Fatalf("a file left behind must be logged: %v", log.msgs)
	}
}
