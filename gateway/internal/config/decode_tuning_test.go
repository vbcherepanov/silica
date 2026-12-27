package config

import (
	"errors"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestDecodeTuningConfigParses(t *testing.T) {
	dir := t.TempDir()
	yaml := `
modalities:
  engine: {fast_path_decode: false, decode_eval_stride: 4}
models:
  - {id: a, path: ` + dir + `, kind: vision, fast_path_decode: true, decode_eval_stride: auto}
`
	cfg, err := Load(writeFile(t, dir, "ok.yaml", yaml))
	if err != nil {
		t.Fatal(err)
	}
	if err := cfg.Validate(); err != nil {
		t.Fatal(err)
	}
	e := cfg.Modalities.Engine
	if e.FastPathDecode == nil || *e.FastPathDecode || e.DecodeEvalStride != 4 {
		t.Fatalf("modalities.engine: %+v", e.VisionTuning)
	}
	m := cfg.Models[0]
	if m.FastPathDecode == nil || !*m.FastPathDecode || m.DecodeEvalStride != wire.TokenStepAuto {
		t.Fatalf("model: %+v", m.VisionTuning)
	}
}

func TestDecodeTuningValidationNamesField(t *testing.T) {
	dir := t.TempDir()
	for name, yaml := range map[string]string{
		"zero":     "modalities: {engine: {decode_eval_stride: 0}}",
		"negative": "modalities: {engine: {decode_eval_stride: -3}}",
	} {
		cfg, err := Load(writeFile(t, dir, name+".yaml", yaml))
		if err == nil {
			err = cfg.Validate()
		}
		// A zero is "not set" (the engine decides) and is not an error; a negative number is.
		var fe *FieldError
		switch name {
		case "zero":
			if err != nil {
				t.Errorf("%s: %v", name, err)
			}
		default:
			if !errors.As(err, &fe) || fe.Field != "modalities.engine.decode_eval_stride" {
				t.Errorf("%s: got %v, want field modalities.engine.decode_eval_stride", name, err)
			}
		}
	}
}

func TestDecodeTuningFlags(t *testing.T) {
	cfg, err := resolve(t, "--fast-path-decode=false", "--decode-eval-stride", "8")
	if err != nil {
		t.Fatal(err)
	}
	e := cfg.Modalities.Engine
	if e.FastPathDecode == nil || *e.FastPathDecode || e.DecodeEvalStride != 8 {
		t.Fatalf("flags: %+v", e.VisionTuning)
	}
	cfg, err = resolve(t, "--decode-eval-stride", "auto", "--fast-path-decode")
	if err != nil {
		t.Fatal(err)
	}
	e = cfg.Modalities.Engine
	if e.FastPathDecode == nil || !*e.FastPathDecode || e.DecodeEvalStride != wire.TokenStepAuto {
		t.Fatalf("auto: %+v", e.VisionTuning)
	}
}

func TestDecodeTuningFlagValidation(t *testing.T) {
	_, err := resolve(t, "--decode-eval-stride", "-1")
	var fe *FieldError
	if !errors.As(err, &fe) || fe.Field != "modalities.engine.decode_eval_stride" {
		t.Errorf("got %v, want field modalities.engine.decode_eval_stride", err)
	}
}

func TestDecodeTuningFlagsUnsetNotApplied(t *testing.T) {
	cfg, err := resolve(t)
	if err != nil {
		t.Fatal(err)
	}
	e := cfg.Modalities.Engine
	if e.FastPathDecode != nil || e.DecodeEvalStride != 0 {
		t.Fatalf("flag defaults leaked into the config: %+v", e.VisionTuning)
	}
}

func TestFastPathHyperFlag(t *testing.T) {
	cfg, err := resolve(t, "--fast-path-hyper=false")
	if err != nil {
		t.Fatal(err)
	}
	e := cfg.Modalities.Engine
	if e.FastPathHyper == nil || *e.FastPathHyper || e.FastPathDecode != nil {
		t.Fatalf("flag: %+v", e.VisionTuning)
	}
}
