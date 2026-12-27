package admin

import (
	"slices"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestEngineOptionsViewDecodeDefaults(t *testing.T) {
	v := newEngineOptionsView(models.EngineOptions{})
	if !v.FastPathDecode || v.DecodeEvalStride != wire.AutoDecodeEvalStride || !v.DecodeEvalStrideAuto {
		t.Fatalf("defaults: %+v", v)
	}
	if slices.Contains(v.Set, "fast-path-decode") || slices.Contains(v.Set, "decode-eval-stride") {
		t.Fatalf("set lists what was not set: %v", v.Set)
	}
}

func TestEngineOptionsViewDecodeSet(t *testing.T) {
	off := false
	v := newEngineOptionsView(models.EngineOptions{
		Vision: engine.VisionTuning{FastPathDecode: &off, DecodeEvalStride: 8},
	})
	if v.FastPathDecode || v.DecodeEvalStride != 8 || v.DecodeEvalStrideAuto {
		t.Fatalf("view: %+v", v)
	}
	if !slices.Contains(v.Set, "fast-path-decode") || !slices.Contains(v.Set, "decode-eval-stride") {
		t.Fatalf("set = %v", v.Set)
	}
}

func TestFastPathHyperView(t *testing.T) {
	if v := newEngineOptionsView(models.EngineOptions{}); !v.FastPathHyper || slices.Contains(v.Set, "fast-path-hyper") {
		t.Fatalf("default: %+v", v)
	}
	off := false
	v := newEngineOptionsView(models.EngineOptions{Vision: engine.VisionTuning{FastPathHyper: &off}})
	if v.FastPathHyper || !v.FastPathDecode || !slices.Contains(v.Set, "fast-path-hyper") {
		t.Fatalf("off: %+v", v)
	}
}
