package models

import (
	"cmp"
	"fmt"
	"log/slog"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Reasons a model runs with all its experts in memory although its offload was asked for.
const (
	offloadNeedsAuto = "expert offload needs automatic sizing"
)

// Bases of an offload speed estimate.
const (
	// OffloadSpeedNone: nothing was measured yet. OffloadSpeedCold: only the read rate is known, the estimate is
	// the bound of an empty cache. OffloadSpeedCalibrated: from an earlier engine. OffloadSpeedLive: from the
	// running one.
	OffloadSpeedNone       = "none"
	OffloadSpeedCold       = "cold"
	OffloadSpeedCalibrated = "calibrated"
	OffloadSpeedLive       = "live"
)

// variantFlags are the resolved options a calibration variant of a model is keyed by: whether its n-gram scales
// are resident (nil for a model without scales) and whether its experts are on disk.
type variantFlags struct {
	ngram   *bool
	offload bool
}

// offloadPlan is how the experts of a mixture-of-experts model are held on its next load. The zero value is a
// model without experts that can stay on disk.
type offloadPlan struct {
	// known is true when the probe described the experts and the engine can page them.
	known bool
	shape ExpertShape
	// on: the experts stay on disk behind a cache. auto: the gateway decided, not the user.
	on, auto bool
	// cache is the expert cache, floor the smallest one the model runs with (one sequence) and resident the
	// weights that stay in memory besides it.
	cache, floor, resident int64
	// minimum is the smallest hard limit the model runs under with its experts on disk; short is true when the
	// ceiling is below it.
	minimum int64
	short   bool
	// reason says why the experts stay in memory although offload was asked for; empty otherwise.
	reason string
}

func shapeOf(l *wire.ExpertLayout) ExpertShape {
	return ExpertShape{ExpertsBytes: l.ExpertsBytes, ExpertBytes: l.ExpertBytes, Layers: l.Layers, Experts: l.Experts, ExpertsPerToken: l.ExpertsPerToken}
}

// offloadModeLocked is the offload setting of e: the model's own, else the default, else auto.
func (m *Manager) offloadModeLocked(e *entry) string {
	return cmp.Or(e.spec.Offload, m.cfg.Defaults.Offload, wire.DefaultOffload)
}

// ceilingLocked is the most the footprint of e may be: the memory limit, or the model's memory cap when lower, or
// the memory the Mac could give its current load when that is lower still (see offloadForAvailableLocked), or what
// the model could keep without swap after the swap limit stopped it (see noteSwapStopLocked).
func (m *Manager) ceilingLocked(e *entry) int64 {
	c := m.cfg.MemoryLimit
	if e.ov.MemoryCap != nil {
		c = min(c, *e.ov.MemoryCap)
	}
	if e.availCeiling > 0 {
		c = min(c, e.availCeiling)
	}
	if e.swapCeiling > 0 {
		c = min(c, e.swapCeiling)
	}
	return c
}

// dropAvailCeilingLocked forgets the available-memory ceiling of e and plans it afresh; it reports whether there
// was one. Only a model that holds no memory has one to drop.
func (m *Manager) dropAvailCeilingLocked(e *entry) bool {
	if e.availCeiling == 0 {
		return false
	}
	e.availCeiling, e.availWhole = 0, 0
	m.replanLocked(e)
	return true
}

// offloadForAvailableLocked is the last resort before a load is refused for lack of available memory: it plans the
// load of e with its experts on disk under a ceiling of what the Mac can really give it, the available memory plus
// gettable (what is being torn down or can still be evicted), never above the ceiling e has otherwise. It
// returns true when e now holds that plan, with its footprint and reservations following it, and false, leaving
// e as it was, when the model cannot keep its experts on disk or even its offload minimum does not fit; minimum
// is then that minimum, 0 when offload does not apply.
//
// There is no margin on top of avail: the admission check loads a model whose need (idle weights, the request's
// KV and the headroom of the sizing) is at most the available memory, and the hard limit it is planned under
// already carries the sizing's own margins, so a ceiling of avail keeps the same promise as a load of a whole model.
func (m *Manager) offloadForAvailableLocked(e *entry, avail, gettable int64) (ok bool, minimum int64) {
	if m.offloadModeLocked(e) != wire.OffloadAuto {
		return false, 0
	}
	b, applies := m.offloadBoundsLocked(e, m.ceilingLocked(e))
	if !applies {
		return false, 0
	}
	ceiling := avail + gettable
	if ceiling < b.MinimumBytes {
		return false, b.MinimumBytes
	}
	sw, _ := m.sizingLocked(e, variantFlags{ngram: m.ngramFlagLocked(e, true)})
	whole := sw.Hard(e.weights, sw.MinKV(e.kvCost))
	e.availCeiling, e.availWhole = ceiling, whole
	m.replanLocked(e)
	if !e.offloadPlan.on || e.offloadPlan.short || e.footprint > ceiling {
		m.dropAvailCeilingLocked(e)
		return false, b.MinimumBytes
	}
	m.log.Info("load planned with the experts on disk for lack of available memory", slog.String("model", e.spec.ID),
		slog.Int64("available_bytes", avail), slog.Int64("ceiling_bytes", ceiling), slog.Int64("cache_bytes", e.offloadPlan.cache),
		slog.Int64("resident_bytes", e.offloadPlan.resident), slog.Int64("full_resident_minimum_bytes", whole))
	return true, b.MinimumBytes
}

// resolveOffloadLocked decides whether the experts of e stay on disk and sizes their cache; p is the plan so
// far, with everything resident. Offload is on when the setting is on, or when it is auto and the model does
// not fit under its ceiling with the smallest KV budget. The resident weights then count as weights, a derived
// KV budget takes at most 1/OffloadKVShareDivisor of the room they leave and the cache takes the rest. With the
// mode on p is rewritten: its KV budget, weights, sizing and flags. The sequences of one step are fitted to the
// cache afterwards (see seqsLocked).
func (m *Manager) resolveOffloadLocked(e *entry, p *plan) offloadPlan {
	if e.offload == nil || !e.offloadFeature || !IsChatKind(kindLocked(e)) {
		return offloadPlan{}
	}
	mode := m.offloadModeLocked(e)
	o := offloadPlan{known: true, shape: shapeOf(e.offload), auto: mode == wire.OffloadAuto}
	if mode == wire.OffloadOff {
		return o
	}
	if !p.sizing.Auto {
		if !o.auto {
			o.reason = cmp.Or(m.fallbackLocked(e), offloadNeedsAuto)
		}
		return o
	}
	ceiling, minKV := m.ceilingLocked(e), p.sizing.MinKV(e.kvCost)
	if o.auto && p.sizing.Hard(p.weights, minKV) <= ceiling {
		return o
	}
	flags := p.flags
	flags.offload = true
	s, measured := m.sizingLocked(e, flags)
	o.on, o.resident, o.floor = true, p.weights-o.shape.ExpertsBytes, ExpertCacheFloor(o.shape, 1)
	o.minimum = s.withCache(o.floor).Hard(o.resident+o.floor, minKV)

	kv := p.kv
	if p.kvSource == SourceDefault {
		kv = OffloadKV(s.Room(o.resident, ceiling), p.kv, minKV)
	}
	cache := s.ExpertCache(o.resident, ceiling, kv, o.shape.ExpertsBytes)
	if cache < o.floor && (p.kvSource == SourceDefault || e.ov.MemoryCap != nil) {
		// The KV budget gives way to the smallest cache, down to the smallest budget.
		kv = min(kv, max(s.withCache(o.floor).Room(o.resident+o.floor, ceiling), minKV))
		cache = s.ExpertCache(o.resident, ceiling, kv, o.shape.ExpertsBytes)
	}
	if all := o.shape.ExpertsBytes; cache == all && p.kvSource == SourceDefault {
		// Every expert is held: what the cache cannot use goes back to the KV budget, up to its usual size.
		kv = max(kv, min(p.kv, s.withCache(all).Room(o.resident+all, ceiling)))
	}
	o.short = cache < o.floor
	if want := cmp.Or(e.spec.OffloadCache, m.cfg.Defaults.OffloadCache); want > 0 {
		cache = min(cache, want)
	}
	o.cache = max(cache, o.floor)
	if kv < p.kv {
		p.limited, p.shrunk = p.kvSource != SourceDefault, p.kvSource == SourceDefault
	}
	p.kv, p.weights, p.flags = kv, o.resident+o.cache, flags
	p.sizing, p.measured = s.withCache(o.cache), measured
	return o
}

// offloadBoundsLocked is what a memory cap of capBytes means for e with its experts on disk and the smallest
// cache; ok is false when e cannot run that way.
func (m *Manager) offloadBoundsLocked(e *entry, capBytes int64) (CapBounds, bool) {
	if e.offload == nil || !e.offloadFeature || !IsChatKind(kindLocked(e)) || m.offloadModeLocked(e) == wire.OffloadOff {
		return CapBounds{}, false
	}
	s, _ := m.sizingLocked(e, variantFlags{ngram: m.ngramFlagLocked(e, false), offload: true})
	if !s.Auto {
		return CapBounds{}, false
	}
	sh := shapeOf(e.offload)
	floor, minKV := ExpertCacheFloor(sh, 1), s.MinKV(e.kvCost)
	weights := e.weights - sh.ExpertsBytes + floor
	s = s.withCache(floor)
	return CapBounds{MinKV: minKV, MinimumBytes: s.Hard(weights, minKV), KVRoom: s.Room(weights, capBytes)}, true
}

// seqs is how many sequences the planned model decodes at once: the configured number, lowered to what the
// expert cache holds in one step, at least 1.
func (o offloadPlan) seqs(configured int) int {
	if !o.on {
		return configured
	}
	return max(ExpertRows(o.cache, o.shape, configured), 1)
}

// minimumHard is the smallest hard limit the planned model runs under: with its experts on disk when they are,
// the smallest cache; else all its weights.
func (p plan) minimumHard(cost KVCost) int64 {
	if p.offload.on {
		return p.offload.minimum
	}
	return p.sizing.Hard(p.weights, p.sizing.MinKV(cost))
}

// tooLargeLocked words why e does not fit the memory limit.
func (m *Manager) tooLargeLocked(e *entry) error {
	switch {
	case e.offloadPlan.short:
		return fmt.Errorf("%w: %s needs %d bytes even with its experts on disk (the offload minimum is %d), limit is %d",
			ErrModelTooLarge, e.spec.ID, e.footprint, e.offloadPlan.minimum, m.cfg.MemoryLimit)
	case e.limitKills > 0:
		return fmt.Errorf("%w: %s needs %d bytes, limit is %d (its memory reserve was widened after %d kernel kills at its limit)",
			ErrModelTooLarge, e.spec.ID, e.footprint, m.cfg.MemoryLimit, e.limitKills)
	}
	return fmt.Errorf("%w: %s needs %d bytes, limit is %d", ErrModelTooLarge, e.spec.ID, e.footprint, m.cfg.MemoryLimit)
}

// OffloadSpeed is what a model with its experts on disk is expected to generate. ColdTokensPerS is the bound of
// an empty cache, every expert of every paged layer read for every token: R / (layers x k x expert bytes).
// TokensPerS is the estimate from what was measured: 1 / (t_ram + layers x t_sync + (1 - h) x layers x k x
// expert bytes / R), with the time of a token besides reads and syncs, the sync time of one layer, the hit rate
// and the read rate. Either is 0 while its inputs are not measured.
type OffloadSpeed struct {
	ColdTokensPerS, TokensPerS float64
	Basis                      string
}

// OffloadMeasure is the measured inputs of OffloadSpeed.
type OffloadMeasure struct {
	// ReadRate is bytes per second, RAMS the seconds of a token besides reads and syncs, SyncS the seconds one
	// paged layer takes to bring its routing to the CPU and Hit the hit rate of the cache.
	ReadRate, RAMS, SyncS, Hit float64
	// Served is true when token steps were measured, as opposed to the read rate alone.
	Served bool
}

// MeasureOffload derives the inputs from the totals of an engine with paged layers; readRate is the rate it
// measured at load, used until its misses have read something.
func MeasureOffload(st wire.OffloadStats, paged int, readRate float64) OffloadMeasure {
	ms := OffloadMeasure{ReadRate: readRate}
	if st.ReadS > 0 && st.BytesRead > 0 {
		ms.ReadRate = float64(st.BytesRead) / st.ReadS
	}
	if lookups := st.Hits + st.Misses; lookups > 0 {
		ms.Hit = float64(st.Hits) / float64(lookups)
	}
	if st.Tokens <= 0 {
		return ms
	}
	tokens := float64(st.Tokens)
	ms.Served = true
	ms.RAMS = max(st.StepS-st.ReadS-st.SyncS, 0) / tokens
	if paged > 0 {
		ms.SyncS = st.SyncS / tokens / float64(paged)
	}
	return ms
}

// Speed is the expected generation speed of a model with this shape and this many paged layers.
func (ms OffloadMeasure) Speed(sh ExpertShape, paged int, basis string) OffloadSpeed {
	perToken := float64(paged) * float64(sh.ExpertsPerToken) * float64(sh.ExpertBytes)
	if ms.ReadRate <= 0 || perToken <= 0 {
		return OffloadSpeed{Basis: OffloadSpeedNone}
	}
	out := OffloadSpeed{ColdTokensPerS: ms.ReadRate / perToken, Basis: OffloadSpeedCold}
	if !ms.Served {
		return out
	}
	if seconds := ms.RAMS + float64(paged)*ms.SyncS + (1-ms.Hit)*perToken/ms.ReadRate; seconds > 0 {
		out.TokensPerS, out.Basis = 1/seconds, basis
	}
	return out
}

// OffloadLimits is the offload part of ModelLimits: how the experts of a mixture-of-experts model are held.
type OffloadLimits struct {
	// Setting is the configured mode (auto, on or off). On is the mode of the next load and Auto true when the
	// gateway chose it. Reason says why the experts stay in memory although the setting is on.
	Setting  string
	On, Auto bool
	Reason   string
	// CacheBytes is the expert cache of the next load, MinimumCacheBytes the smallest one, ResidentBytes the
	// weights that stay in memory and ExpertsBytes all experts. MinimumBytes is the smallest hard limit the
	// model runs under with its experts on disk (0 while the mode is off).
	CacheBytes, MinimumCacheBytes, ResidentBytes, ExpertsBytes, MinimumBytes int64
	// MaxNumSeqs is the sequences one step holds with the cache of the next load; the model's max_num_seqs is
	// lowered to it. 0 while the mode is off.
	MaxNumSeqs int
	// SlotsPerLayer of ExpertsPerLayer experts are held per layer; FullLayers hold all and PagedLayers read on a
	// miss. From the running engine when Active, else from the plan.
	SlotsPerLayer, ExpertsPerLayer, FullLayers, PagedLayers int
	// Active is true when the running engine has its experts on disk; ActiveCacheBytes is its cache.
	Active           bool
	ActiveCacheBytes int64
	// ForAvailable is true when the experts are on disk because the Mac had only AvailableCeilingBytes to give
	// this load, not because of the setting or the memory limit; WholeBytes is the smallest hard limit the model
	// needs with all its experts in memory. Both end with the load.
	ForAvailable                      bool
	AvailableCeilingBytes, WholeBytes int64
	// ForSwapStop is true when the experts are on disk because the swap limit stopped the model: its load is
	// planned under SwapCeilingBytes, the memory it held less the swap growth counted against it. It ends with
	// that load.
	ForSwapStop      bool
	SwapCeilingBytes int64
	// HitRate and BytesReadPerToken are those of the running engine, nil while it has served nothing.
	HitRate, BytesReadPerToken *float64
	// ReadBytesPerS is the measured read rate of the weight files, 0 while unknown.
	ReadBytesPerS float64
	Speed         OffloadSpeed
}

// offloadLimitsLocked is the offload view of e under plan p; nil for a model without experts that can stay on disk.
func (m *Manager) offloadLimitsLocked(e *entry, p plan) *OffloadLimits {
	o := p.offload
	if !o.known {
		return nil
	}
	l := &OffloadLimits{
		Setting: m.offloadModeLocked(e), On: o.on, Auto: o.auto, Reason: o.reason,
		CacheBytes: o.cache, MinimumCacheBytes: o.floor, ResidentBytes: o.resident, ExpertsBytes: o.shape.ExpertsBytes,
		ExpertsPerLayer: o.shape.Experts, Speed: OffloadSpeed{Basis: OffloadSpeedNone},
	}
	if e.availCeiling > 0 && o.on {
		l.ForAvailable, l.AvailableCeilingBytes, l.WholeBytes = true, e.availCeiling, e.availWhole
	}
	if e.swapCeiling > 0 && o.on {
		l.ForSwapStop, l.SwapCeilingBytes = true, e.swapCeiling
	}
	if o.on {
		l.MinimumBytes, l.MaxNumSeqs = o.minimum, p.numSeqs
		l.SlotsPerLayer = ExpertSlots(o.cache, o.shape)
		l.FullLayers, l.PagedLayers = splitLayers(o.shape, l.SlotsPerLayer, nil)
		ms := OffloadMeasure{ReadRate: p.measured.OffloadReadBytesPerS, RAMS: p.measured.OffloadRAMSPerToken,
			SyncS: p.measured.OffloadSyncSPerLayer, Hit: p.measured.OffloadHitRate(), Served: len(p.measured.OffloadHitSamples) > 0}
		l.ReadBytesPerS, l.Speed = ms.ReadRate, ms.Speed(o.shape, l.PagedLayers, OffloadSpeedCalibrated)
	}
	if e.run == nil || !e.run.offload.On() {
		return l
	}
	rep := e.run.offload
	l.Active, l.ActiveCacheBytes, l.SlotsPerLayer = true, rep.CacheBytes, rep.SlotsPerLayer
	l.FullLayers, l.PagedLayers = splitLayers(o.shape, rep.SlotsPerLayer, rep)
	ms := OffloadMeasure{ReadRate: rep.ReadBytesPerS}
	if e.stats != nil && e.stats.Offload != nil {
		st := *e.stats.Offload
		ms = MeasureOffload(st, l.PagedLayers, rep.ReadBytesPerS)
		if st.Hits+st.Misses > 0 {
			hit := ms.Hit
			l.HitRate = &hit
		}
		if st.Tokens > 0 {
			perToken := float64(st.BytesRead) / float64(st.Tokens)
			l.BytesReadPerToken = &perToken
		}
	}
	l.ReadBytesPerS, l.Speed = ms.ReadRate, ms.Speed(o.shape, l.PagedLayers, OffloadSpeedLive)
	return l
}

// splitLayers tells the layers that hold all their experts from those that read on a miss: as the engine
// reported them, else every layer the same by its slots.
func splitLayers(sh ExpertShape, slots int, rep *wire.OffloadReport) (full, paged int) {
	if rep != nil && rep.FullLayers != nil && rep.PagedLayers != nil {
		return *rep.FullLayers, *rep.PagedLayers
	}
	if slots >= sh.Experts {
		return sh.Layers, 0
	}
	return 0, sh.Layers
}
