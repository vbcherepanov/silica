package server_test

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestEngineOptionsFromConfigReachEngineAndAdmin(t *testing.T) {
	e := newEnv(t, envOptions{
		cfg: func(c *config.Config) {
			c.Engine.Defaults.ComputeDtype = "auto"
			c.Engine.Defaults.MoeRescale = "token-alpha"
			c.Models[0].ComputeDtype = "float16"
			c.Models[0].MoeActiveExperts = 6
			c.Engine.Defaults.Draft = "off"
			seeded := true
			c.Models[0].Draft, c.Models[0].DraftSeeded = "lookup", &seeded
			c.Models[0].Kind = "chat"
		},
	})
	if resp, body := e.post("/v1/chat/completions", chatBody("")); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	spec := e.fake.Last("m").Spec
	if spec.ComputeDtype != "float16" || spec.MoeActiveExperts != 6 || spec.MoeRescale != "token-alpha" || spec.VisionDtype != "" || spec.Draft != "lookup" || spec.DraftSeeded == nil || !*spec.DraftSeeded {
		t.Fatalf("engine spec: %+v", spec)
	}
	args := spec.Args()
	for _, pair := range [][2]string{{"--compute-dtype", "float16"}, {"--moe-active-experts", "6"}, {"--moe-rescale", "token-alpha"}, {"--draft", "lookup"}} {
		if at := slices.Index(args, pair[0]); at < 0 || args[at+1] != pair[1] {
			t.Errorf("args %v lack %v", args, pair)
		}
	}

	if !slices.Contains(args, "--draft-seeded") {
		t.Errorf("args %v lack --draft-seeded", args)
	}

	_, body := e.get("/admin/api/models")
	var list struct {
		Models []struct {
			ID      string `json:"id"`
			Options struct {
				ComputeDtype     string   `json:"compute_dtype"`
				VisionDtype      string   `json:"vision_dtype"`
				MoeActiveExperts *int     `json:"moe_active_experts"`
				MoeRescale       string   `json:"moe_rescale"`
				Draft            string   `json:"draft"`
				DraftSeeded      bool     `json:"draft_seeded"`
				Set              []string `json:"set"`
			} `json:"engine_options"`
		} `json:"models"`
	}
	if err := json.Unmarshal(body, &list); err != nil || len(list.Models) != 1 {
		t.Fatalf("%v: %s", err, body)
	}
	o := list.Models[0].Options
	if o.ComputeDtype != "float16" || o.VisionDtype != "auto" || o.MoeActiveExperts == nil || *o.MoeActiveExperts != 6 || o.MoeRescale != "token-alpha" || o.Draft != "lookup" || !o.DraftSeeded {
		t.Fatalf("admin options: %+v", o)
	}
	if want := []string{"compute-dtype", "moe-active-experts", "moe-rescale", "draft", "draft-seeded"}; !slices.Equal(o.Set, want) {
		t.Fatalf("set = %v, want %v", o.Set, want)
	}
}

func TestEngineOptionsUnsetShowEngineDefaultsAndPassNothing(t *testing.T) {
	e := newEnv(t, envOptions{})
	if resp, body := e.post("/v1/chat/completions", chatBody("")); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	args := e.fake.Last("m").Spec.Args()
	for _, flag := range []string{"--compute-dtype", "--vision-dtype", "--moe-active-experts", "--moe-rescale", "--draft", "--draft-seeded", "--no-draft-seeded", "--thinking-budget",
		"--fast-path", "--no-fast-path", "--mtp-sampling", "--mtp-draft-vocab", "--mtp-wide-verify", "--no-mtp-wide-verify", "--vision-prefill-tokens", "--vision-checkpoint-tokens", "--vision-prefill-rows", "--fast-path-decode", "--no-fast-path-decode", "--fast-path-hyper", "--no-fast-path-hyper", "--decode-eval-stride"} {
		if slices.Contains(args, flag) {
			t.Errorf("unset option passed: %s in %v", flag, args)
		}
	}
	_, body := e.get("/admin/api/models")
	want := map[string]any{"compute_dtype": "auto", "vision_dtype": "auto", "moe_active_experts": nil, "moe_rescale": "none", "draft": "lookup", "draft_seeded": false, "thinking_budget": nil, "set": []any{},
		"fast_path": true, "mtp_sampling": "speculative", "mtp_draft_vocab": "full", "mtp_wide_verify": true, "qsa_prealloc_index": true,
		"mtp_head_prefill": true, "mtp_cost_recovery": true, "mtp_warmup": true, "ngram_host_ids": true, "mtp_depth_cost": "per_width", "mtp_seeded": true, "ngram_scales_bytes": 0, "ngram_resident_scales_auto": false,
		"offload": "off", "offload_auto": false, "offload_available": false, "offload_cache_bytes": 0, "vision_prefill_plain": true, "ngram_readahead": true, "ngram_resident_scales": true,
		"vision_prefill_tokens": 2048, "vision_prefill_tokens_auto": true, "vision_checkpoint_tokens": 2048, "vision_checkpoint_tokens_auto": true, "vision_prefill_rows": 2, "fast_path_decode": true, "fast_path_hyper": true, "decode_eval_stride": 1, "decode_eval_stride_auto": true}
	var list struct {
		Models []struct {
			Options map[string]any `json:"engine_options"`
		} `json:"models"`
	}
	if err := json.Unmarshal(body, &list); err != nil || len(list.Models) != 1 {
		t.Fatalf("%v: %s", err, body)
	}
	got, _ := json.Marshal(list.Models[0].Options)
	exp, _ := json.Marshal(want)
	if string(got) != string(exp) {
		t.Fatalf("options %s, want %s", got, exp)
	}
}

func TestThinkingBudgetFromConfigReachesEngineAndAdmin(t *testing.T) {
	e := newEnv(t, envOptions{
		cfg: func(c *config.Config) {
			def, own := wire.ThinkingBudget(2048), wire.ThinkingBudget(0)
			c.Engine.Defaults.ThinkingBudget = &def
			c.Models[0].ThinkingBudget = &own
			c.Models[0].Kind = "chat"
		},
	})
	if resp, body := e.post("/v1/chat/completions", chatBody("")); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	spec := e.fake.Last("m").Spec
	if spec.ThinkingBudget == nil || *spec.ThinkingBudget != 0 {
		t.Fatalf("engine spec budget: %v", spec.ThinkingBudget)
	}
	args := spec.Args()
	if at := slices.Index(args, "--thinking-budget"); at < 0 || args[at+1] != "0" {
		t.Errorf("args %v lack --thinking-budget 0", args)
	}
	_, body := e.get("/admin/api/models")
	var list struct {
		Models []struct {
			Options struct {
				ThinkingBudget *int     `json:"thinking_budget"`
				Set            []string `json:"set"`
			} `json:"engine_options"`
		} `json:"models"`
	}
	if err := json.Unmarshal(body, &list); err != nil || len(list.Models) != 1 {
		t.Fatalf("%v: %s", err, body)
	}
	o := list.Models[0].Options
	if o.ThinkingBudget == nil || *o.ThinkingBudget != 0 || !slices.Contains(o.Set, "thinking-budget") {
		t.Fatalf("admin options: %+v", o)
	}
}

func TestVisionTuningFromConfigReachesEngine(t *testing.T) {
	off, on, zero := false, true, wire.TokenStep(0)
	e := newEnv(t, envOptions{
		cfg: func(c *config.Config) {
			c.Modalities.Engine.MtpSampling = "match"
			c.Modalities.Engine.NgramReadahead = &on
			c.Modalities.Engine.VisionPrefillTokens = 4096
			c.Models[0].MtpWideVerify = &off
			c.Models[0].VisionCheckpointTokens = &zero
			c.Models[0].FastPath = &off
		},
	})
	if resp, body := e.post("/v1/chat/completions", chatBody("")); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	args := e.fake.Last("m").Spec.Args()
	for _, pair := range [][2]string{{"--mtp-sampling", "match"}, {"--vision-prefill-tokens", "4096"}, {"--vision-checkpoint-tokens", "0"}} {
		if at := slices.Index(args, pair[0]); at < 0 || args[at+1] != pair[1] {
			t.Errorf("args %v lack %v", args, pair)
		}
	}
	for _, flag := range []string{"--ngram-readahead", "--no-mtp-wide-verify", "--no-fast-path"} {
		if !slices.Contains(args, flag) {
			t.Errorf("args %v lack %s", args, flag)
		}
	}
}
