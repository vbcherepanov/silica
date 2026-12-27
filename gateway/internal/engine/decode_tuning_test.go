package engine_test

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestDecodeTuningOptions(t *testing.T) {
	off := false
	base := engine.Spec{ModelPath: "/m", Socket: "/s"}
	set := base
	set.Vision = engine.VisionTuning{FastPathDecode: &off, DecodeEvalStride: 4}
	args := set.Args()
	if !slices.Contains(args, "--no-fast-path-decode") {
		t.Errorf("args %v lack --no-fast-path-decode", args)
	}
	if at := slices.Index(args, "--decode-eval-stride"); at < 0 || args[at+1] != "4" {
		t.Errorf("args %v lack --decode-eval-stride 4", args)
	}
	frame, err := set.LoadFrame()
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(frame, &got); err != nil {
		t.Fatal(err)
	}
	if got["fast_path_decode"] != false || got["decode_eval_stride"] != float64(4) {
		t.Errorf("load frame: %v", got)
	}
	for _, a := range base.Args() {
		if a == "--fast-path-decode" || a == "--no-fast-path-decode" || a == "--decode-eval-stride" {
			t.Errorf("unset spec passes %s", a)
		}
	}
	auto := base
	auto.Vision = engine.VisionTuning{DecodeEvalStride: wire.TokenStepAuto}
	if slices.Contains(auto.Args(), "--decode-eval-stride") {
		t.Errorf("auto is passed: %v", auto.Args())
	}
}

func TestDecodeTuningOver(t *testing.T) {
	on, off := true, false
	def := engine.VisionTuning{FastPathDecode: &on, DecodeEvalStride: 8}
	own := engine.VisionTuning{FastPathDecode: &off, DecodeEvalStride: wire.TokenStepAuto}
	got := own.Over(def)
	if got.FastPathDecode == nil || *got.FastPathDecode || got.DecodeEvalStride != wire.TokenStepAuto {
		t.Fatalf("merged: %+v", got)
	}
	if kept := (engine.VisionTuning{}).Over(def); kept.DecodeEvalStride != 8 || kept.FastPathDecode == nil || !*kept.FastPathDecode {
		t.Fatalf("defaults lost: %+v", kept)
	}
}

func TestFastPathHyperIsItsOwnOption(t *testing.T) {
	off := false
	base := engine.Spec{ModelPath: "/m", Socket: "/s"}
	set := base
	set.Vision = engine.VisionTuning{FastPathHyper: &off}
	args := set.Args()
	if !slices.Contains(args, "--no-fast-path-hyper") || slices.Contains(args, "--no-fast-path-decode") {
		t.Errorf("args %v", args)
	}
	frame, err := set.LoadFrame()
	if err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(frame, &got); err != nil {
		t.Fatal(err)
	}
	if got["fast_path_hyper"] != false {
		t.Errorf("load frame: %v", got)
	}
	if _, ok := got["fast_path_decode"]; ok {
		t.Errorf("fast_path_decode set by the hyper option: %v", got)
	}
	for _, a := range base.Args() {
		if a == "--fast-path-hyper" || a == "--no-fast-path-hyper" {
			t.Errorf("unset spec passes %s", a)
		}
	}
	on := true
	if got := (engine.VisionTuning{}).Over(engine.VisionTuning{FastPathHyper: &on}); got.FastPathHyper == nil || !*got.FastPathHyper {
		t.Errorf("default lost: %+v", got)
	}
}
