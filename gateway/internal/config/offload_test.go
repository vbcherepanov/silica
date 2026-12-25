package config

import (
	"errors"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestOffloadOptionsAreValidatedAndNameTheField(t *testing.T) {
	dir := t.TempDir()
	for _, tc := range []struct{ name, yaml, field string }{
		{"default mode", "engine: {defaults: {offload: sometimes}}", "engine.defaults.offload"},
		{"model mode", "models: [{id: x, path: " + dir + ", offload: paged}]", "models[0].offload"},
		{"on for an embedding model", "models: [{id: x, path: " + dir + ", kind: embedding, offload: on}]", "models[0].offload"},
		{"cache for a tts model", "models: [{id: x, path: " + dir + ", kind: tts, offload_cache: 1GiB}]", "models[0].offload"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := Load(writeFile(t, dir, "v.yaml", tc.yaml))
			if err == nil {
				err = cfg.Validate()
			}
			var fe *FieldError
			if !errors.As(err, &fe) || fe.Field != tc.field {
				t.Fatalf("got %v, want field %s", err, tc.field)
			}
		})
	}
}

func TestOffloadOptionsFromFileAndFlags(t *testing.T) {
	dir := t.TempDir()
	p := writeFile(t, dir, "ok.yaml", `
engine:
  defaults: {offload: off, offload_cache: 4GiB}
models:
  - {id: a, path: `+dir+`, offload: on, offload_cache: 6GiB}
  - {id: b, path: `+dir+`, kind: vision, offload: auto}
  - {id: c, path: `+dir+`, kind: embedding, offload: off}
`)
	cfg, err := resolve(t, "--config", p)
	if err != nil {
		t.Fatal(err)
	}
	if d := cfg.Engine.Defaults; d.Offload != wire.OffloadOff || d.OffloadCache != 4<<30 {
		t.Fatalf("defaults: offload %q cache %d", d.Offload, d.OffloadCache)
	}
	if a := cfg.Models[0]; a.Offload != wire.OffloadOn || a.OffloadCache != 6<<30 || cfg.Models[1].Offload != wire.OffloadAuto {
		t.Fatalf("models: %+v", cfg.Models)
	}
	cfg, err = resolve(t, "--config", p, "--offload", "on", "--offload-cache", "2GiB")
	if err != nil {
		t.Fatal(err)
	}
	if d := cfg.Engine.Defaults; d.Offload != wire.OffloadOn || d.OffloadCache != 2<<30 {
		t.Fatalf("flags: offload %q cache %d", d.Offload, d.OffloadCache)
	}
	if _, err := resolve(t, "--offload", "never"); err == nil {
		t.Fatal("an unknown mode was accepted")
	}
	plain, err := resolve(t)
	if err != nil {
		t.Fatal(err)
	}
	if d := plain.Engine.Defaults; d.Offload != "" || d.OffloadCache != 0 {
		t.Fatalf("unset: offload %q cache %d, want the automatic mode and a derived cache", d.Offload, d.OffloadCache)
	}
}
