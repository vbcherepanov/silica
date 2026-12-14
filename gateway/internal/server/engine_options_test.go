package server_test

import (
	"encoding/json"
	"slices"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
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
	for _, flag := range []string{"--compute-dtype", "--vision-dtype", "--moe-active-experts", "--moe-rescale", "--draft", "--draft-seeded", "--no-draft-seeded"} {
		if slices.Contains(args, flag) {
			t.Errorf("unset option passed: %s in %v", flag, args)
		}
	}
	_, body := e.get("/admin/api/models")
	want := map[string]any{"compute_dtype": "auto", "vision_dtype": "auto", "moe_active_experts": nil, "moe_rescale": "none", "draft": "lookup", "draft_seeded": false, "set": []any{}}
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
