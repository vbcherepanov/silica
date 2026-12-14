package api_test

import (
	"errors"
	"fmt"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/api"
	"github.com/vbcherepanov/silica/gateway/internal/models"
)

func TestScrubPathsHidesFilesystemPathsButKeepsURLsAndPlainText(t *testing.T) {
	for in, want := range map[string]string{
		"open /Volumes/Models/x/model.safetensors: no such file": "open <path>: no such file",
		`load "/var/folders/ab/cd/T/media/i-1/f.png" failed`:     `load "<path>" failed`,
		"path=/Users/x/Library/silica/admin.sock":                "path=<path>",
		"fetch https://example.com/a/b.png failed":               "fetch https://example.com/a/b.png failed",
		"model \"a/b\" is a chat model":                          "model \"a/b\" is a chat model",
		"1/2 done, 3 / 4":                                        "1/2 done, 3 / 4",
		"/tmp is a dir":                                          "/tmp is a dir",
	} {
		if got := api.ScrubPaths(in); got != want {
			t.Errorf("%q -> %q, want %q", in, got, want)
		}
	}
}

func TestToErrorNeverCarriesAFilesystemPath(t *testing.T) {
	err := fmt.Errorf("%w: m: load failed reading /Volumes/Models/m/weights.safetensors", models.ErrLoadFailed)
	oe := api.ToError(err)
	if oe.Message == err.Error() || containsPath(oe.Message) {
		t.Fatalf("%q", oe.Message)
	}
	if !errors.Is(err, models.ErrLoadFailed) || oe.Status != 503 {
		t.Fatalf("%d", oe.Status)
	}
}

func containsPath(s string) bool { return api.ScrubPaths(s) != s }
