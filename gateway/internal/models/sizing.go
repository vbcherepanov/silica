package models

// Shares of automatic sizing. The first six are shared with the engine (docs/sizing-vectors.json holds the same
// figures and the results both sides must compute from them); the rest belong to the gateway.
const (
	// SizingRuntimeGrowthFactor is how many times the measured runtime (the interpreter with its imports) is kept
	// outside the MLX limit: MLX limit = hard limit - 2 x runtime.
	SizingRuntimeGrowthFactor = 2
	// SizingFootprintMarginPercent and SizingActivationReservePercent are the shares of the hard limit, and
	// SizingBufferCachePercent the share of the MLX limit, that stay free of weights and KV.
	SizingFootprintMarginPercent   = 3
	SizingActivationReservePercent = 4
	SizingBufferCachePercent       = 5
	// SizingScratchReservePercent is the share of the MLX limit the engine keeps as scratch.
	SizingScratchReservePercent = 10
	// SizingStreamLayerCopies is how many layers of KV a streaming pass holds twice.
	SizingStreamLayerCopies = 2

	// PassReservePercent is the share of the hard limit one prompt pass may always use, until ready reports the
	// engine's own figure.
	PassReservePercent = 2
	// MinKVContextTokens is the context the smallest KV budget of a model holds for one sequence.
	MinKVContextTokens = 1024
	// UnknownKVReserveDivisor is the part of a model's KV budget a request reserves while its per-token cost is
	// unknown: 1/8.
	UnknownKVReserveDivisor = 8
	// ScratchGrowthPercent is the allowance over the measured working peak of a model without a KV cache.
	ScratchGrowthPercent = 125
	// WorkingFloorWidenPercent widens the working reserve after a kill at the limit while serving;
	// BaselineWidenPercent widens the expected idle footprint after a kill while loading.
	WorkingFloorWidenPercent = 150
	BaselineWidenPercent     = 105
	// LimitKillPercent is the share of the kernel limit the last reported footprint must reach for a kernel kill
	// to count as a kill at the limit; below it the kill is put down to memory pressure on the Mac.
	LimitKillPercent = 90

	// OffloadKVShareDivisor is the part of the room the resident weights leave that a derived KV budget may take
	// next to an expert cache: 1/4. The cache gets the rest. Shared with the engine (sizing.OFFLOAD_KV_SHARE).
	OffloadKVShareDivisor = 4

	sizingPercent       = 100
	sizingUnit    int64 = 1 << 20
	// planHardCeiling bounds the search of PlanHard: 2^44 bytes is beyond any Mac.
	planHardCeiling int64 = 1 << 44
)

// SizingMode is how the memory figures of a model are derived.
type SizingMode string

const (
	// SizingAuto derives them from the machine, the model and what was measured.
	SizingAuto SizingMode = "auto"
	// SizingFixed uses the fixed allowances of Footprint, MLXLimit and KVBudgetFor.
	SizingFixed SizingMode = "fixed"
)

// SizingInput is what the KV budget of an engine under a hard limit follows from. All sizes are bytes.
type SizingInput struct {
	// Hard is the kernel hard limit of the process.
	Hard int64
	// Weights is the size of the weights; Baseline the footprint of the loaded idle engine; Runtime the
	// footprint of the interpreter with its imports, before any weights.
	Weights, Baseline, Runtime int64
	// KVLayers is the number of layers that hold KV; 0 when unknown.
	KVLayers int
	// WorkingFloor is the calibrated floor of the working reserve; 0 when none.
	WorkingFloor int64
}

// floorDiv divides rounding towards minus infinity, as the engine's integer division does.
func floorDiv(a, b int64) int64 {
	q := a / b
	if a%b != 0 && (a < 0) != (b < 0) {
		q--
	}
	return q
}

// mlxLimit is the MLX memory limit under the hard limit: what the runtime may grow to stays outside it.
func (in SizingInput) mlxLimit() int64 {
	return in.Hard - SizingRuntimeGrowthFactor*in.Runtime
}

// Reserve is what stays free of weights and KV under the hard limit: the footprint margin, the activation reserve
// and the buffer cache, each rounded down on its own, and never less than the calibrated working floor.
func (in SizingInput) Reserve() int64 {
	return max(floorDiv(in.Hard*SizingFootprintMarginPercent, sizingPercent)+
		floorDiv(in.Hard*SizingActivationReservePercent, sizingPercent)+
		floorDiv(in.mlxLimit()*SizingBufferCachePercent, sizingPercent), in.WorkingFloor)
}

// grant is the KV budget the hard limit leaves, negative when the limit does not even hold the idle engine.
func (in SizingInput) grant() int64 {
	mlx := in.mlxLimit()
	underHard := in.Hard - in.Baseline - in.Reserve()
	if in.KVLayers > 0 {
		layers := int64(in.KVLayers)
		underHard = floorDiv(underHard*layers, layers+SizingStreamLayerCopies)
	}
	underMLX := mlx - in.Weights - floorDiv(mlx*SizingScratchReservePercent, sizingPercent)
	return min(underHard, underMLX)
}

// GrantedKV is the KV budget an engine grants itself under in.Hard: the smaller of what the hard limit leaves
// after the idle footprint and the reserve, and what the MLX limit leaves after the weights and the scratch. The
// engine computes the same figure with the same integer arithmetic.
func GrantedKV(in SizingInput) int64 {
	return max(in.grant(), 0)
}

// PlanHard is the smallest hard limit, in whole MiB, under which the engine grants at least kv; in.Hard is
// ignored. With kv 0 it is the smallest limit that holds the idle engine and its reserve.
func PlanHard(in SizingInput, kv int64) int64 {
	fits := func(units int64) bool {
		in.Hard = units * sizingUnit
		return in.grant() >= kv
	}
	hi := int64(1)
	for !fits(hi) {
		if hi*sizingUnit >= planHardCeiling {
			return planHardCeiling
		}
		hi *= 2
	}
	lo := hi / 2
	for lo+1 < hi {
		if mid := lo + (hi-lo)/2; fits(mid) {
			hi = mid
		} else {
			lo = mid
		}
	}
	return hi * sizingUnit
}

// Sizing derives the memory figures of one model: by the fixed allowances, or from measurements when Auto is
// set. The zero value is the fixed mode.
type Sizing struct {
	Auto bool
	// Runtime is the measured footprint of the interpreter with its imports.
	Runtime int64
	// Baseline is the measured footprint of the loaded idle engine, 0 before the first load; BaselineFloor is the
	// least the expected one may be (it grows with kills while loading).
	Baseline, BaselineFloor int64
	KVLayers                int
	// WorkingFloor is the calibrated floor of the working reserve.
	WorkingFloor int64
	// Cache is the expert cache of a model that runs with its experts on disk, 0 for any other. The weights the
	// methods take then are the resident ones plus this cache; Baseline and BaselineFloor are without it.
	Cache int64
	// LoadPeak is the highest footprint the engine was measured to have before it was ready, 0 before the first
	// load; LoadFloor is the least hard limit a kill while loading says it needs (see loadFloor).
	LoadPeak, LoadFloor int64
}

// Mode names the mode.
func (s Sizing) Mode() SizingMode {
	if s.Auto {
		return SizingAuto
	}
	return SizingFixed
}

// Calibrated reports whether the idle footprint was measured, as opposed to expected from the weights.
func (s Sizing) Calibrated() bool { return s.Auto && s.Baseline > 0 }

// baseline is the idle footprint of the model: measured, else weights x1.05 plus the runtime. An expert cache
// is held as it is, on top of either.
func (s Sizing) baseline(weights int64) int64 {
	b := s.Baseline
	if b <= 0 {
		b = (weights-s.Cache)*FootprintOverheadPercent/sizingPercent + s.Runtime
	}
	return max(b, s.BaselineFloor) + s.Cache
}

func (s Sizing) input(weights, hard int64) SizingInput {
	return SizingInput{Hard: hard, Weights: weights, Baseline: s.baseline(weights), Runtime: s.Runtime, KVLayers: s.KVLayers, WorkingFloor: s.WorkingFloor}
}

// loadFloor is the least hard limit under which the engine gets through its load. The baseline is the footprint of
// the idle engine after the load, and reading the weights, building the half-precision body and the like take more
// than that while the engine is not yet up: what was measured is the highest footprint the engine had before ready,
// kept the footprint margin of the plan (SizingFootprintMarginPercent of the limit) below the limit like any other
// footprint. After a kill while loading, LoadFloor is the limit that load died at, widened. Rounded up to whole MiB.
func (s Sizing) loadFloor() int64 {
	need := s.LoadFloor
	if s.LoadPeak > 0 {
		need = max(need, ceilDiv(s.LoadPeak*sizingPercent, sizingPercent-SizingFootprintMarginPercent))
	}
	return ceilDiv(need, sizingUnit) * sizingUnit
}

func ceilDiv(a, b int64) int64 { return -floorDiv(-a, b) }

// Hard is the kernel hard limit of a model with these weights and this KV (or scratch) budget; under automatic
// sizing never below what the load needs.
func (s Sizing) Hard(weights, kv int64) int64 {
	if !s.Auto {
		return Footprint(weights, kv)
	}
	return max(PlanHard(s.input(weights, 0), kv), s.loadFloor())
}

// AutoScratch is the working memory planned under automatic sizing for a model without a KV cache: probe is what the
// engine's probe says a request at the capability limits needs (0: none) and v what was measured. The engine's own
// measurement of its largest forward pass (PassBytes, when PassFit) covers the worst request, so it replaces the probe; the working
// peak alone only says how far the requests so far went, and the probe stays the least. Either measure is kept
// ScratchGrowthPercent above. known is false when there is neither a probe nor a measurement.
func AutoScratch(probe int64, v Variant) (scratch int64, known bool) {
	pass := v.PassBytes
	if !v.PassFit {
		pass = 0
	}
	grown := max(v.WorkingPeakBytes, pass) * ScratchGrowthPercent / sizingPercent
	if pass <= 0 {
		grown = max(grown, probe)
	}
	return grown, grown > 0
}

// Room is the KV budget a model with these weights can have under ceiling; negative or 0 when none.
func (s Sizing) Room(weights, ceiling int64) int64 {
	if !s.Auto {
		return ceiling - Footprint(weights, 0)
	}
	return GrantedKV(s.input(weights, ceiling/sizingUnit*sizingUnit))
}

// MinKV is the smallest KV budget the model can run with: MinKVBudget, or under automatic sizing the state of one
// sequence with MinKVContextTokens of context, 0 while the per-token cost is unknown.
func (s Sizing) MinKV(cost KVCost) int64 {
	switch {
	case !s.Auto:
		return MinKVBudget
	case cost.PerToken <= 0:
		return 0
	}
	return cost.PerSeq + MinKVContextTokens*cost.PerToken
}

// FitKV lowers kv so that a model with these weights stays within ceiling, down to MinKV; it reports whether kv
// was lowered.
func (s Sizing) FitKV(kv, weights, ceiling int64, cost KVCost) (int64, bool) {
	room := s.Room(weights, ceiling)
	if room >= kv {
		return kv, false
	}
	lowered := max(room, s.MinKV(cost))
	return min(lowered, kv), lowered < kv
}

// MLXLimit is the MLX memory limit the gateway sends for a hard limit; 0 under automatic sizing, where the engine
// derives it from the hard limit and the runtime it measured itself.
func (s Sizing) MLXLimit(hard int64) int64 {
	if s.Auto {
		return 0
	}
	return MLXLimit(hard)
}

// Idle is what a loaded model with no KV in use takes, and Headroom the allowance on top of a measured need.
func (s Sizing) Idle(weights int64) int64 {
	if !s.Auto {
		return Footprint(weights, 0)
	}
	return s.baseline(weights)
}

// Headroom is the allowance on top of the need of a model with this hard limit.
func (s Sizing) Headroom(hard int64) int64 {
	if !s.Auto {
		return ElasticHeadroomBytes
	}
	return hard * PassReservePercent / sizingPercent
}

// DerivedKV is the default KV budget of a chat model before it is fitted to the memory limit: the engine's
// formula under fixed sizing; under automatic sizing a quarter of the memory limit, whatever the context and the
// number of sequences, since only what requests lease is reserved.
func (s Sizing) DerivedKV(cost KVCost, seqs, modelLen int, limit int64) int64 {
	if !s.Auto {
		return KVBudgetFor(cost, seqs, modelLen, limit)
	}
	return DefaultKVBudget(limit)
}

// UnknownKVReserve is what one request reserves of a KV budget while the per-token cost of the model is unknown.
func (s Sizing) UnknownKVReserve(kvBudget int64) int64 {
	if !s.Auto {
		return min(kvBudget, UnknownKVReserveBytes)
	}
	return kvBudget / UnknownKVReserveDivisor
}

// ExpertShape is the experts of a mixture-of-experts model: ExpertBytes is one expert of one layer, Layers have
// Experts each and a token is routed to ExpertsPerToken of them. ExpertsBytes is all of them.
type ExpertShape struct {
	ExpertsBytes, ExpertBytes        int64
	Layers, Experts, ExpertsPerToken int
}

// ExpertCacheFloor is the smallest expert cache a model runs with: what one step of rows token rows touches in
// every layer, plus the experts of one whole layer for a prompt pass. The engine computes the same figure.
func ExpertCacheFloor(sh ExpertShape, rows int) int64 {
	perLayer := min(int64(sh.Experts), int64(sh.ExpertsPerToken)*int64(max(rows, 1)))
	return (int64(sh.Layers)*perLayer + int64(sh.Experts)) * sh.ExpertBytes
}

// ExpertCacheBytes is the largest expert cache under in.Hard that still leaves a KV budget of kv. in.Weights is
// the weights that stay in memory and in.Baseline the idle footprint without the cache: an engine with the
// result added to both grants at least kv by GrantedKV. Never more than expertsBytes and never below 0. The
// engine computes the same figure with the same integer arithmetic.
func ExpertCacheBytes(in SizingInput, kv, expertsBytes int64) int64 {
	mlx := in.mlxLimit()
	kvUnder := kv
	if in.KVLayers > 0 {
		layers := int64(in.KVLayers)
		kvUnder = -floorDiv(-kv*(layers+SizingStreamLayerCopies), layers)
	}
	underHard := in.Hard - in.Baseline - in.Reserve() - kvUnder
	underMLX := mlx - in.Weights - floorDiv(mlx*SizingScratchReservePercent, sizingPercent) - kv
	return max(min(underHard, underMLX, expertsBytes), 0)
}

// ExpertSlots is the experts per layer a cache holds when every layer gets the same share.
func ExpertSlots(cache int64, sh ExpertShape) int {
	if sh.ExpertBytes <= 0 || sh.Layers <= 0 {
		return 0
	}
	return int(min(int64(sh.Experts), cache/(int64(sh.Layers)*sh.ExpertBytes)))
}

// ExpertRows is how many of the wanted token rows one step may hold with this cache: every layer keeps the
// experts of that many rows next to one whole layer of experts. A cache that holds every expert takes any
// number; 0 means the cache is below the floor. The engine computes the same figure.
func ExpertRows(cache int64, sh ExpertShape, wanted int) int {
	if sh.ExpertBytes <= 0 || sh.Layers <= 0 || sh.ExpertsPerToken <= 0 {
		return 0
	}
	if cache >= int64(sh.Layers)*int64(sh.Experts)*sh.ExpertBytes {
		return wanted
	}
	perLayer := floorDiv(cache/sh.ExpertBytes-int64(sh.Experts), int64(sh.Layers))
	return int(min(int64(wanted), max(perLayer/int64(sh.ExpertsPerToken), 0)))
}

// OffloadKV is a derived KV budget next to an expert cache: its usual size, at most 1/OffloadKVShareDivisor of
// the room the resident weights leave, never below the smallest budget.
func OffloadKV(room, derived, minimum int64) int64 {
	return max(minimum, min(derived, floorDiv(max(room, 0), OffloadKVShareDivisor)))
}

// withCache is s for a model that holds an expert cache of this size.
func (s Sizing) withCache(cache int64) Sizing {
	s.Cache = cache
	return s
}

// ExpertCache is the largest expert cache of a model with these resident weights under ceiling next to kv.
func (s Sizing) ExpertCache(resident, ceiling, kv, expertsBytes int64) int64 {
	if !s.Auto {
		return 0
	}
	return ExpertCacheBytes(s.withCache(0).input(resident, ceiling/sizingUnit*sizingUnit), kv, expertsBytes)
}
