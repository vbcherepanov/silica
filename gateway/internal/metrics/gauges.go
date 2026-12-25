package metrics

import (
	"github.com/prometheus/client_golang/prometheus"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

type gauges struct {
	src                                                                      Source
	running, waiting, kvUsage, state, limit, reserved, active                *prometheus.Desc
	prefixBytes, footprint, swapped, swapLimit, swapGrowth, swapSystemGrowth *prometheus.Desc
	hardLimit, kind                                                          *prometheus.Desc
}

func newGauges(src Source) *gauges {
	d := func(name, help string, labels ...string) *prometheus.Desc {
		return prometheus.NewDesc(name, help, labels, nil)
	}
	return &gauges{
		src:              src,
		running:          d("vllm:num_requests_running", "Requests running in the engine.", labelModel),
		waiting:          d("vllm:num_requests_waiting", "Requests waiting (engine queue plus gateway queue).", labelModel),
		kvUsage:          d("vllm:kv_cache_usage_perc", "KV cache usage, 1 means full.", labelModel),
		state:            d("silica:model_state", "1 for the current lifecycle state of a model.", labelModel, labelState),
		limit:            d("silica:memory_limit_bytes", "Global engine memory limit."),
		reserved:         d("silica:memory_reserved_bytes", "Memory reserved by non-unloaded models."),
		active:           d("silica:engine_active_memory_bytes", "Active MLX memory reported by the engine.", labelModel),
		footprint:        d("silica:engine_footprint_bytes", "Whole-process footprint reported by the engine (resident + compressed + swapped).", labelModel),
		swapped:          d("silica:engine_swapped_bytes", "Engine bytes compressed or swapped out by the kernel.", labelModel),
		swapLimit:        d("silica:swap_limit_bytes", "Limit on the summed swapped bytes of all engines; 0 means disabled."),
		swapGrowth:       d("silica:swap_growth_bytes", "Swap growth counted against the engines since the gateway started or the last swap eviction: the smaller of the system growth and the growth of the memory the engines hold."),
		swapSystemGrowth: d("silica:swap_system_growth_bytes", "Growth of system swap usage since the gateway started or the last swap eviction, whoever caused it."),
		hardLimit:        d("silica:model_hard_limit_bytes", "Kernel hard limit of the model: the running engine's, or the one its next load gets.", labelModel),
		kind:             d("silica:model_kind", "1 for the kind of a model (unknown until known).", labelModel, labelKind),
		prefixBytes:      d("silica:prefix_cache_bytes", "Prefix cache size.", labelModel, labelTier),
	}
}

func (g *gauges) Describe(ch chan<- *prometheus.Desc) {
	for _, d := range []*prometheus.Desc{g.running, g.waiting, g.kvUsage, g.state, g.limit, g.reserved, g.active, g.prefixBytes, g.footprint, g.swapped, g.swapLimit, g.swapGrowth, g.swapSystemGrowth, g.hardLimit, g.kind} {
		ch <- d
	}
}

func (g *gauges) Collect(ch chan<- prometheus.Metric) {
	mem := g.src.Memory()
	ch <- prometheus.MustNewConstMetric(g.limit, prometheus.GaugeValue, float64(mem.LimitBytes))
	ch <- prometheus.MustNewConstMetric(g.reserved, prometheus.GaugeValue, float64(mem.ReservedBytes))
	ch <- prometheus.MustNewConstMetric(g.swapLimit, prometheus.GaugeValue, float64(mem.SwapLimitBytes))
	ch <- prometheus.MustNewConstMetric(g.swapGrowth, prometheus.GaugeValue, float64(mem.SwapGrowthBytes))
	ch <- prometheus.MustNewConstMetric(g.swapSystemGrowth, prometheus.GaugeValue, float64(mem.SwapSystemGrowthBytes))
	for _, info := range g.src.List() {
		for _, s := range models.AllStates {
			v := 0.0
			if info.State == s {
				v = 1
			}
			ch <- prometheus.MustNewConstMetric(g.state, prometheus.GaugeValue, v, info.ID, string(s))
		}
		ch <- prometheus.MustNewConstMetric(g.kind, prometheus.GaugeValue, 1, info.ID, kindLabel(info.Kind))
		ch <- prometheus.MustNewConstMetric(g.hardLimit, prometheus.GaugeValue, float64(info.FootprintBytes), info.ID)
		running, waiting, usage := 0.0, float64(info.Waiting), 0.0
		if st := info.Stats; st != nil {
			running += float64(st.Running)
			waiting += float64(st.Waiting)
			if st.Modality != nil {
				waiting += float64(st.Modality.Queued)
				if st.Modality.Busy {
					running++
				}
			}
			if st.KVBudgetBytes > 0 {
				usage = float64(st.KVUsedBytes) / float64(st.KVBudgetBytes)
			}
			ch <- prometheus.MustNewConstMetric(g.active, prometheus.GaugeValue, float64(st.ActiveMemoryBytes), info.ID)
			ch <- prometheus.MustNewConstMetric(g.footprint, prometheus.GaugeValue, float64(st.FootprintBytes), info.ID)
			ch <- prometheus.MustNewConstMetric(g.swapped, prometheus.GaugeValue, float64(st.SwappedBytes), info.ID)
			ch <- prometheus.MustNewConstMetric(g.prefixBytes, prometheus.GaugeValue, float64(st.PrefixRAMBytes), info.ID, tierRAM)
			ch <- prometheus.MustNewConstMetric(g.prefixBytes, prometheus.GaugeValue, float64(st.PrefixDiskBytes), info.ID, tierDisk)
		}
		ch <- prometheus.MustNewConstMetric(g.running, prometheus.GaugeValue, running, info.ID)
		ch <- prometheus.MustNewConstMetric(g.waiting, prometheus.GaugeValue, waiting, info.ID)
		ch <- prometheus.MustNewConstMetric(g.kvUsage, prometheus.GaugeValue, usage, info.ID)
	}
}

const kindUnknown = "unknown"

func kindLabel(kind string) string {
	if kind == "" {
		return kindUnknown
	}
	return kind
}
