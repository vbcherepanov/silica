package server_test

import (
	"bufio"
	"bytes"
	"context"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// metricValue returns the value of the series whose name+labels equal selector exactly
// (labels are written in the order the exposition format sorts them).
func metricValue(t *testing.T, body []byte, selector string) float64 {
	t.Helper()
	v, ok := lookupMetric(body, selector)
	if !ok {
		t.Fatalf("series %s not found in:\n%s", selector, body)
	}
	return v
}

func lookupMetric(body []byte, selector string) (float64, bool) {
	sc := bufio.NewScanner(bytes.NewReader(body))
	sc.Buffer(make([]byte, 0, 1<<20), 1<<20)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, selector+" ") {
			v, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimPrefix(line, selector)), 64)
			if err == nil {
				return v, true
			}
		}
	}
	return 0, false
}

func TestMetricsAfterScriptedRequest(t *testing.T) {
	e := newEnv(t, envOptions{behavior: func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			sc := enginetest.TextScript("a", "b", "c")
			for i := range sc.Steps {
				sc.Steps[i].Delay = 15 * time.Millisecond
			}
			sc.PromptTokens, sc.CachedTokens = 12, 8
			return sc
		}}
	}})
	if resp, body := e.post("/v1/chat/completions", chatBody("")); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	_, m := e.get("/metrics")
	checks := map[string]float64{
		`vllm:request_success_total{finished_reason="stop",model_name="m"}`:  1,
		`vllm:request_prompt_tokens_sum{model_name="m"}`:                     12,
		`vllm:request_prompt_tokens_count{model_name="m"}`:                   1,
		`vllm:request_generation_tokens_sum{model_name="m"}`:                 3,
		`vllm:e2e_request_latency_seconds_count{model_name="m"}`:             1,
		`vllm:time_to_first_token_seconds_count{model_name="m"}`:             1,
		`vllm:inter_token_latency_seconds_count{model_name="m"}`:             2,
		`vllm:request_queue_time_seconds_count{model_name="m"}`:              1,
		`vllm:request_prefill_time_seconds_count{model_name="m"}`:            1,
		`vllm:request_decode_time_seconds_count{model_name="m"}`:             1,
		`vllm:request_decode_time_seconds_sum{model_name="m"}`:               1,
		`vllm:request_queue_time_seconds_sum{model_name="m"}`:                0.003,
		`silica:model_state{model_name="m",state="ready"}`:                   1,
		`silica:model_state{model_name="m",state="unloaded"}`:                0,
		`silica:model_loads_total{model_name="m",result="ok"}`:               1,
		`silica:model_load_seconds_count{model_name="m"}`:                    1,
		`silica:memory_limit_bytes`:                                          float64(2*testFootprint + 1),
		`silica:memory_reserved_bytes`:                                       float64(testElastic),
		`silica:http_requests_total{code="200",route="chat"}`:                1,
		`silica:http_request_duration_seconds_count{route="chat"}`:           1,
		`vllm:num_requests_running{model_name="m"}`:                          0,
		`vllm:time_to_first_token_seconds_bucket{model_name="m",le="0.001"}`: 0,
		`vllm:time_to_first_token_seconds_bucket{model_name="m",le="80"}`:    1,
		`vllm:e2e_request_latency_seconds_bucket{model_name="m",le="0.3"}`:   1,
		`vllm:inter_token_latency_seconds_bucket{model_name="m",le="0.01"}`:  0,
	}
	for series, wantV := range checks {
		if got := metricValue(t, m, series); got != wantV {
			t.Errorf("%s = %v, want %v", series, got, wantV)
		}
	}
	for _, name := range []string{
		"vllm:kv_cache_usage_perc", "vllm:num_requests_waiting", "vllm:time_to_first_token_seconds_bucket",
	} {
		if !strings.Contains(string(m), name) {
			t.Errorf("metric %s missing", name)
		}
	}
}

func TestEngineStatsBecomeCounters(t *testing.T) {
	e := newEnv(t, envOptions{})
	e.post("/v1/chat/completions", chatBody(""))
	eng := e.fake.Last("m")
	send := func(s wire.Stats) {
		eng.SendStats(s)
		time.Sleep(30 * time.Millisecond)
	}
	read := func(series string) float64 {
		_, m := e.get("/metrics")
		v, _ := lookupMetric(m, series)
		return v
	}
	send(wire.Stats{PromptTokensTotal: 100, GenerationTokensTotal: 40, PrefixQueriesTotal: 10, PrefixHitsTotal: 6, PreemptionsTotal: 1, SpillsTotal: 2})
	waitFor(t, "first stats", func() bool { return read(`vllm:prompt_tokens_total{model_name="m"}`) == 100 })
	send(wire.Stats{PromptTokensTotal: 160, GenerationTokensTotal: 70, PrefixQueriesTotal: 20, PrefixHitsTotal: 12, PreemptionsTotal: 1, SpillsTotal: 5})
	waitFor(t, "delta applied", func() bool { return read(`vllm:prompt_tokens_total{model_name="m"}`) == 160 })
	// totals going backwards mean the engine restarted: the new total is all new work
	send(wire.Stats{PromptTokensTotal: 10, GenerationTokensTotal: 5})
	waitFor(t, "restart handled", func() bool { return read(`vllm:prompt_tokens_total{model_name="m"}`) == 170 })
	checks := map[string]float64{
		`vllm:generation_tokens_total{model_name="m"}`:     75,
		`vllm:prefix_cache_queries_total{model_name="m"}`:  20,
		`vllm:prefix_cache_hits_total{model_name="m"}`:     12,
		`vllm:num_preemptions_total{model_name="m"}`:       1,
		`silica:prefix_cache_spills_total{model_name="m"}`: 5,
	}
	for series, wantV := range checks {
		if got := read(series); got != wantV {
			t.Errorf("%s = %v, want %v", series, got, wantV)
		}
	}
}

func TestEngineGaugesFromStats(t *testing.T) {
	e := newEnv(t, envOptions{})
	e.post("/v1/chat/completions", chatBody(""))
	e.fake.Last("m").SendStats(wire.Stats{
		Running: 4, Waiting: 2, KVUsedBytes: 250, KVBudgetBytes: 1000, ActiveMemoryBytes: 777, PrefixRAMBytes: 11, PrefixDiskBytes: 22,
	})
	waitFor(t, "gauges", func() bool {
		_, m := e.get("/metrics")
		v, _ := lookupMetric(m, `vllm:num_requests_running{model_name="m"}`)
		return v == 4
	})
	_, m := e.get("/metrics")
	checks := map[string]float64{
		`vllm:num_requests_waiting{model_name="m"}`:             2,
		`vllm:kv_cache_usage_perc{model_name="m"}`:              0.25,
		`silica:engine_active_memory_bytes{model_name="m"}`:     777,
		`silica:prefix_cache_bytes{model_name="m",tier="ram"}`:  11,
		`silica:prefix_cache_bytes{model_name="m",tier="disk"}`: 22,
	}
	for series, wantV := range checks {
		if got := metricValue(t, m, series); got != wantV {
			t.Errorf("%s = %v, want %v", series, got, wantV)
		}
	}
}

func TestSwapAndFootprintMetrics(t *testing.T) {
	const swapLimit = 5000
	sys := enginetest.NewSystem(swapBase)
	e := newEnv(t, envOptions{sys: sys, cfg: func(c *config.Config) { c.Memory.SwapLimit = swapLimit; c.Memory.RequireAvailable = false }})
	e.post("/v1/chat/completions", chatBody(""))
	hold, err := e.srv.Manager.Acquire(context.Background(), "m")
	if err != nil {
		t.Fatal(err)
	}
	defer hold.Release()
	sys.SetSwapUsed(swapBase + 300)
	e.srv.Manager.PollSwap()
	e.fake.Last("m").SendStats(wire.Stats{FootprintBytes: 4000, SwappedBytes: 9})
	waitFor(t, "footprint gauge", func() bool {
		_, m := e.get("/metrics")
		v, _ := lookupMetric(m, `silica:engine_footprint_bytes{model_name="m"}`)
		return v == 4000
	})
	_, m := e.get("/metrics")
	checks := map[string]float64{
		`silica:engine_swapped_bytes{model_name="m"}`: 9,
		`silica:swap_limit_bytes`:                     swapLimit,
		`silica:swap_growth_bytes`:                    300,
	}
	for series, wantV := range checks {
		if got := metricValue(t, m, series); got != wantV {
			t.Errorf("%s = %v, want %v", series, got, wantV)
		}
	}
}

const swapBase = int64(1 << 20)

func TestSwapEvictionCounter(t *testing.T) {
	sys := enginetest.NewSystem(swapBase)
	e := newEnv(t, envOptions{sys: sys, cfg: func(c *config.Config) {
		c.Memory.SwapLimit = 1000
		c.Memory.RequireAvailable = false
	}})
	e.post("/v1/chat/completions", chatBody(""))
	hold, err := e.srv.Manager.Acquire(context.Background(), "m")
	if err != nil {
		t.Fatal(err)
	}
	defer hold.Release()
	sys.SetSwapUsed(swapBase + 1001)
	waitFor(t, "eviction counted", func() bool {
		_, m := e.get("/metrics")
		v, _ := lookupMetric(m, `silica:memory_evictions_total{reason="swap"}`)
		return v == 1
	})
	waitFor(t, "model unloaded", func() bool {
		_, m := e.get("/metrics")
		v, _ := lookupMetric(m, `silica:model_state{model_name="m",state="unloaded"}`)
		return v == 1
	})
}
