package engine

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math/bits"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	// StandbyBoundPercent and StandbyBoundExtra bound how far above a model's own hard limit a standby's
	// ceiling may be: ceiling <= max(limit x 125%, limit + 1 GiB). macOS fixes the kernel limit of a process at
	// spawn and the engine cannot lower it, so this is how loose the model's kernel limit may get.
	StandbyBoundPercent       = 125
	StandbyBoundExtra   int64 = 1 << 30
	// StandbyBoundCap is the most a ceiling may exceed the model's limit by, however large the model is.
	StandbyBoundCap int64 = 2 << 30
	// StandbyGrid is the unit tier ceilings are rounded up to: it keeps them stable while a model's limit drifts,
	// and is a whole number of MiB, the unit the kernel takes.
	StandbyGrid int64 = 256 << 20
	// DefaultStandbyIdle is how long a tier nobody asked for keeps its warm engines.
	DefaultStandbyIdle = 10 * time.Minute
	// standbyRetryBackoff is how long a failed standby start keeps the pool of that tier from refilling,
	// so an engine without standby support is not started in a loop.
	standbyRetryBackoff = 30 * time.Second
	standbyModelID      = "standby"
	standbyMinSweep     = 100 * time.Millisecond
)

// Shares of the machine that replace the fixed standby allowances under automatic sizing.
const (
	// StandbyExtraDivisor and StandbyCapDivisor give the least and the most a ceiling may exceed a model's limit
	// by: physical memory / 64 and / 32 (1 GiB and 2 GiB on a 64 GiB machine).
	StandbyExtraDivisor = 64
	StandbyCapDivisor   = 32
	// StandbyGridDivisor gives the grid of a limit: the largest power of two not above the limit, / 64 (256 MiB
	// for limits from 16 GiB up to 32 GiB).
	StandbyGridDivisor       = 64
	mebibyte           int64 = 1 << 20
)

// StandbyRule is how loose a standby ceiling may be and what tier ceilings are rounded to. The zero value is
// the fixed rule (StandbyBoundExtra, StandbyBoundCap, StandbyGrid); with Physical set, the three follow the
// machine and the limit instead.
type StandbyRule struct {
	// Physical is the physical memory of the machine in bytes; 0 selects the fixed rule.
	Physical int64
}

// Bound is the highest ceiling a standby may have to serve a model with this hard limit: 25% above it, within
// the least and the most of the rule. The limit is taken in whole MiB, as the engine checks it, so a ceiling
// within this bound is never refused.
func (r StandbyRule) Bound(hardLimit int64) int64 {
	extra, limitCap := StandbyBoundExtra, StandbyBoundCap
	if r.Physical > 0 {
		extra, limitCap = roundUpTo(r.Physical/StandbyExtraDivisor, mebibyte), roundUpTo(r.Physical/StandbyCapDivisor, mebibyte)
	}
	l := hardLimit / mebibyte * mebibyte
	return min(max(l*StandbyBoundPercent/100, l+extra), l+limitCap)
}

// Grid is the unit the ceiling of a tier for this hard limit is rounded up to, a whole number of MiB.
func (r StandbyRule) Grid(hardLimit int64) int64 {
	if r.Physical <= 0 {
		return StandbyGrid
	}
	if hardLimit < 1 {
		return mebibyte
	}
	return max(int64(1)<<(bits.Len64(uint64(hardLimit))-1)/StandbyGridDivisor/mebibyte*mebibyte, mebibyte)
}

// ceiling is the tier ceiling of a hard limit: the limit on the grid, never above the bound.
func (r StandbyRule) ceiling(hardLimit int64) int64 {
	return min(roundUpTo(hardLimit, r.Grid(hardLimit)), max(r.Bound(hardLimit), roundUpTo(hardLimit, mebibyte)))
}

// StandbyBound is Bound of the fixed rule: 25% above the limit, at least 1 GiB and at most 2 GiB above it.
func StandbyBound(hardLimit int64) int64 { return StandbyRule{}.Bound(hardLimit) }

func roundUpTo(v, unit int64) int64 { return (v + unit - 1) / unit * unit }

// StandbyTiers is Tiers of the fixed rule.
func StandbyTiers(limits []int64, maxTiers int) []int64 { return StandbyRule{}.Tiers(limits, maxTiers) }

// Tiers clusters the hard limits of the models of one interpreter into at most maxTiers standby
// ceilings, ascending. Every model of a cluster satisfies Bound against its cluster's ceiling (the
// largest limit of the cluster, rounded up to its grid); clusters are as few as possible, and when more than
// maxTiers are needed the ones that serve the most models are kept; the other models start cold.
func (r StandbyRule) Tiers(limits []int64, maxTiers int) []int64 {
	sorted := slices.Clone(limits)
	slices.Sort(sorted)
	type cluster struct {
		ceiling int64
		members int
	}
	var clusters []cluster
	for i := 0; i < len(sorted); {
		if sorted[i] <= 0 {
			i++
			continue
		}
		bound := r.Bound(sorted[i])
		j := i + 1
		for j < len(sorted) && r.ceiling(sorted[j]) <= bound {
			j++
		}
		clusters = append(clusters, cluster{ceiling: r.ceiling(sorted[j-1]), members: j - i})
		i = j
	}
	if len(clusters) > maxTiers {
		slices.SortStableFunc(clusters, func(a, b cluster) int { return b.members - a.members })
		clusters = clusters[:max(maxTiers, 0)]
	}
	out := make([]int64, len(clusters))
	for i, c := range clusters {
		out[i] = c.ceiling
	}
	slices.Sort(out)
	return out
}

type standbyKey struct {
	python string
	tier   int64
}

// standbySlot is one pre-started engine: imports done, connected, waiting for its load op. Its kernel hard
// limit was fixed when it started, so it serves only models whose own hard limit is not above ceiling.
type standbySlot struct {
	key     standbyKey
	ceiling int64
	proc    Process
	dir     string
	conn    net.Conn
	// footprint is what the standby frame reported; 0 from an engine that predates the field.
	footprint int64
}

// standbyPool keeps up to `want` standby engines per interpreter and hands them to loads.
type standbyPool struct {
	sup  *Supervisor
	want int

	ctx    context.Context
	cancel context.CancelFunc
	wg     sync.WaitGroup

	mu      sync.Mutex
	closed  bool
	slots   map[standbyKey][]*standbySlot
	pending map[standbyKey]int
	retryAt map[standbyKey]time.Time
	// tiers are the ceilings of each interpreter; usedAt is when a tier was last asked for.
	tiers  map[string][]int64
	usedAt map[standbyKey]time.Time
	// stackAt is when a model that needs a heavy import stack was last loaded, per interpreter.
	stackAt map[string]map[string]time.Time
	// sizing is the --sizing value the standbys of an interpreter are started with; absent: not passed.
	sizing map[string]string
}

// PreimportStack maps a model kind to the stack a standby can import ahead of it; "" when the kind needs none.
func PreimportStack(kind string) string {
	switch kind {
	case wire.KindVisionModel:
		return "vision"
	case wire.KindTTSModel:
		return "tts"
	case wire.KindASRModel:
		return "speech"
	case wire.KindSeparationModel:
		return "separation"
	default:
		return ""
	}
}

// recentStacksLocked lists the stacks of the interpreter used within the idle window, in a stable order.
func (p *standbyPool) recentStacksLocked(python string) []string {
	var out []string
	for stack, at := range p.stackAt[python] {
		if time.Since(at) <= p.idle() {
			out = append(out, stack)
		}
	}
	slices.Sort(out)
	return out
}

func newStandbyPool(s *Supervisor, want int) *standbyPool {
	ctx, cancel := context.WithCancel(context.Background())
	p := &standbyPool{
		sup: s, want: want, ctx: ctx, cancel: cancel,
		slots: make(map[standbyKey][]*standbySlot), pending: make(map[standbyKey]int), retryAt: make(map[standbyKey]time.Time),
		tiers: make(map[string][]int64), usedAt: make(map[standbyKey]time.Time),
		stackAt: make(map[string]map[string]time.Time), sizing: make(map[string]string),
	}
	p.wg.Go(p.sweeper)
	return p
}

// tierFor is the smallest tier of the interpreter that covers a model with this hard limit within the bound.
func (p *standbyPool) tierFor(python string, hardLimit int64) (standbyKey, bool) {
	for _, c := range p.tiers[python] {
		if c >= hardLimit && c <= p.sup.o.StandbyRule.Bound(hardLimit) {
			return standbyKey{python, c}, true
		}
	}
	return standbyKey{}, false
}

// setTiers replaces the ceilings of an interpreter; standbys of a ceiling that is gone are ended.
func (p *standbyPool) setTiers(python string, ceilings []int64) {
	p.mu.Lock()
	if slices.Equal(p.tiers[python], ceilings) {
		p.mu.Unlock()
		return
	}
	p.tiers[python] = slices.Clone(ceilings)
	var drop []*standbySlot
	for key, list := range p.slots {
		if key.python == python && !slices.Contains(ceilings, key.tier) {
			drop = append(drop, list...)
			delete(p.slots, key)
		}
	}
	p.mu.Unlock()
	for _, slot := range drop {
		p.wg.Go(func() { p.discard(slot) }) // killing waits for the exit; the caller may hold the manager lock
	}
}

// setSizing sets the --sizing value of the standbys of an interpreter; standbys started with another value end.
func (p *standbyPool) setSizing(python, sizing string) {
	p.mu.Lock()
	if p.sizing[python] == sizing {
		p.mu.Unlock()
		return
	}
	p.sizing[python] = sizing
	var drop []*standbySlot
	var refill []standbyKey
	for key, list := range p.slots {
		if key.python == python {
			drop = append(drop, list...)
			refill = append(refill, key)
			delete(p.slots, key)
		}
	}
	p.mu.Unlock()
	for _, slot := range drop {
		p.wg.Go(func() { p.discard(slot) })
	}
	for _, key := range refill {
		p.fill(key)
	}
}

// prewarm starts the standbys of the tier a model of this limit would use, unless it is the largest tier of the
// interpreter, which holds the most memory and is only kept warm once somebody used it.
func (p *standbyPool) prewarm(python string, hardLimit int64) {
	p.mu.Lock()
	key, ok := p.tierFor(python, hardLimit)
	if !ok || key.tier == slices.Max(p.tiers[python]) {
		p.mu.Unlock()
		return
	}
	p.usedAt[key] = time.Now()
	p.mu.Unlock()
	p.fill(key)
}

// use records that a model of this limit was loaded and keeps its tier warm.
func (p *standbyPool) use(python string, hardLimit int64, kind string) {
	p.mu.Lock()
	if stack := PreimportStack(kind); stack != "" {
		if p.stackAt[python] == nil {
			p.stackAt[python] = make(map[string]time.Time)
		}
		p.stackAt[python][stack] = time.Now()
	}
	key, ok := p.tierFor(python, hardLimit)
	if !ok {
		p.mu.Unlock()
		return
	}
	p.usedAt[key] = time.Now()
	p.mu.Unlock()
	p.fill(key)
}

// fill starts standbys until the tier has `want`, when it was used within the idle window.
func (p *standbyPool) fill(key standbyKey) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.closed || time.Since(p.usedAt[key]) > p.idle() || time.Now().Before(p.retryAt[key]) {
		return
	}
	for len(p.slots[key])+p.pending[key] < p.want {
		p.pending[key]++
		p.wg.Go(func() { p.spawn(key) })
	}
}

func (p *standbyPool) idle() time.Duration {
	if p.sup.o.StandbyIdle > 0 {
		return p.sup.o.StandbyIdle
	}
	return DefaultStandbyIdle
}

// sweep ends the standbys of tiers nobody used within the idle window; run on a ticker.
func (p *standbyPool) sweep() {
	p.mu.Lock()
	var drop []*standbySlot
	for key, list := range p.slots {
		if time.Since(p.usedAt[key]) > p.idle() {
			drop = append(drop, list...)
			delete(p.slots, key)
		}
	}
	p.mu.Unlock()
	for _, slot := range drop {
		p.sup.o.Log.Info("standby engine idle, ending it", slog.Int64("hard_limit_bytes", slot.ceiling))
		p.discard(slot)
	}
}

func (p *standbyPool) sweeper() {
	t := time.NewTicker(max(p.idle()/4, standbyMinSweep))
	defer t.Stop()
	for {
		select {
		case <-t.C:
			p.sweep()
		case <-p.ctx.Done():
			return
		}
	}
}

func (p *standbyPool) spawn(key standbyKey) {
	slot, err := p.start(key)
	p.mu.Lock()
	p.pending[key]--
	if err != nil || p.closed {
		if err != nil {
			p.retryAt[key] = time.Now().Add(standbyRetryBackoff)
		}
		p.mu.Unlock()
		if err != nil && !errors.Is(err, context.Canceled) {
			p.sup.o.Log.Warn("standby engine did not start", slog.String("error", err.Error()))
		}
		if slot != nil {
			p.discard(slot)
		}
		return
	}
	p.slots[key] = append(p.slots[key], slot)
	p.mu.Unlock()
	p.wg.Go(func() { p.watch(slot) })
}

// start spawns a standby process and waits for its standby frame.
func (p *standbyPool) start(key standbyKey) (*standbySlot, error) {
	ctx, cancel := context.WithTimeoutCause(p.ctx, p.sup.o.LoadTimeout, ErrLoadTimeout)
	defer cancel()
	p.mu.Lock()
	preimport := p.recentStacksLocked(key.python)
	sizing := p.sizing[key.python]
	p.mu.Unlock()
	slot, frame, err := p.sup.startStandby(ctx, key, Spec{Preimport: preimport, Sizing: sizing})
	if err != nil {
		return slot, err
	}
	p.sup.o.Log.Info("standby engine ready", slog.Float64("imports_ms", frame.ImportsMS), slog.Int64("hard_limit_bytes", key.tier),
		slog.Int64("footprint_bytes", frame.FootprintBytes))
	return slot, nil
}

// startStandby spawns a standby process under the ceiling of key and waits for its standby frame. base carries
// the options of the standby command line (Preimport, Sizing). A slot returned with an error holds a process the
// caller must discard.
func (s *Supervisor) startStandby(ctx context.Context, key standbyKey, base Spec) (*standbySlot, wire.Standby, error) {
	dir, err := os.MkdirTemp(s.o.SocketDir, socketDirPrefix)
	if err != nil {
		return nil, wire.Standby{}, fmt.Errorf("create socket directory: %w", err)
	}
	spec := base
	spec.ModelID, spec.Python, spec.Standby, spec.HardLimitBytes = standbyModelID, key.python, true, key.tier
	spec.Socket, spec.ParentPID, spec.LogLevel = filepath.Join(dir, socketName), os.Getpid(), s.o.StandbyLogLevel
	proc, err := s.o.Starter.Start(ctx, spec)
	if err != nil {
		removeDir(s.o.Log, dir)
		return nil, wire.Standby{}, err
	}
	slot := &standbySlot{key: key, ceiling: key.tier, proc: proc, dir: dir}
	conn, err := s.dialUntilReady(ctx, proc, spec.Socket, key.tier)
	if err != nil {
		return slot, wire.Standby{}, err
	}
	slot.conn = conn
	stop := context.AfterFunc(ctx, func() { s.closeConn(conn) })
	defer stop()
	payload, err := wire.ReadFrame(conn)
	if err != nil {
		return slot, wire.Standby{}, s.handshakeFailure(ctx, proc, err, key.tier)
	}
	ev, err := wire.DecodeEvent(payload)
	if err != nil {
		return slot, wire.Standby{}, err
	}
	switch e := ev.(type) {
	case wire.Standby:
		if e.Protocol != wire.ProtocolVersion {
			return slot, wire.Standby{}, fmt.Errorf("unsupported engine protocol %d", e.Protocol)
		}
		slot.footprint = e.FootprintBytes
		return slot, e, nil
	case wire.Fatal:
		return slot, wire.Standby{}, fmt.Errorf("standby engine fatal: %s", cleanReason(e.Message))
	default:
		return slot, wire.Standby{}, errors.New("first standby engine frame was not standby")
	}
}

// ErrNoRuntimeFootprint means the engine's standby frame carries no footprint: it predates the field.
var ErrNoRuntimeFootprint = errors.New("the engine does not report the footprint of its runtime")

// Runtime is what one interpreter with the engine imported is: the version it reports and the memory it holds
// before any model.
type Runtime struct {
	EngineVersion  string
	FootprintBytes int64
}

// MeasureRuntime starts a short-lived standby of the interpreter ("" = the default one), reads its standby
// frame and ends it. The process is started without a kernel limit: it holds no model.
func (s *Supervisor) MeasureRuntime(ctx context.Context, python string) (Runtime, error) {
	ctx, cancel := context.WithTimeoutCause(ctx, s.o.LoadTimeout, ErrLoadTimeout)
	defer cancel()
	slot, frame, err := s.startStandby(ctx, standbyKey{python: python}, Spec{})
	if slot != nil {
		s.discardStandby(slot)
	}
	switch {
	case err != nil:
		return Runtime{}, fmt.Errorf("measure the engine runtime: %w", err)
	case frame.FootprintBytes <= 0:
		return Runtime{}, ErrNoRuntimeFootprint
	}
	return Runtime{EngineVersion: frame.EngineVersion, FootprintBytes: frame.FootprintBytes}, nil
}

// watch drops a slot whose process died before it was used and refills the pool.
func (p *standbyPool) watch(slot *standbySlot) {
	select {
	case <-slot.proc.Done():
	case <-p.ctx.Done():
		return
	}
	if p.remove(slot) {
		p.sup.o.Log.Warn("standby engine exited before it was used")
		p.discard(slot)
		p.fill(slot.key)
	}
}

func (p *standbyPool) remove(slot *standbySlot) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	list := p.slots[slot.key]
	for i, x := range list {
		if x == slot {
			p.slots[slot.key] = append(list[:i:i], list[i+1:]...)
			return true
		}
	}
	return false
}

func (p *standbyPool) ready() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := 0
	for _, list := range p.slots {
		n += len(list)
	}
	return n
}

// held is the number of standby processes that exist or are starting.
func (p *standbyPool) held() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := 0
	for _, list := range p.slots {
		n += len(list)
	}
	for _, c := range p.pending {
		n += c
	}
	return n
}

// restore puts a standby that declined a load back, first in line.
func (p *standbyPool) restore(slot *standbySlot) {
	p.mu.Lock()
	if p.closed {
		p.mu.Unlock()
		p.discard(slot)
		return
	}
	p.slots[slot.key] = append([]*standbySlot{slot}, p.slots[slot.key]...)
	p.mu.Unlock()
}

// take hands out a standby whose ceiling covers a model with this hard limit within the bound; the caller
// refills the pool afterwards (use).
func (p *standbyPool) take(python string, hardLimit int64) *standbySlot {
	p.mu.Lock()
	defer p.mu.Unlock()
	key, ok := p.tierFor(python, hardLimit)
	if !ok || len(p.slots[key]) == 0 {
		return nil
	}
	list := p.slots[key]
	p.slots[key] = list[1:]
	return list[0]
}

// TierStatus is the state of one standby tier.
type TierStatus struct {
	Python       string
	CeilingBytes int64
	Ready, Held  int
	LastUsed     time.Time
	Warm         bool
	// Footprints holds what each ready standby reported in its standby frame, 0 for one that reported nothing.
	Footprints []int64
}

func (p *standbyPool) status() []TierStatus {
	p.mu.Lock()
	defer p.mu.Unlock()
	var out []TierStatus
	for python, ceilings := range p.tiers {
		for _, c := range ceilings {
			key := standbyKey{python, c}
			used := p.usedAt[key]
			st := TierStatus{
				Python: python, CeilingBytes: c, Ready: len(p.slots[key]), Held: len(p.slots[key]) + p.pending[key],
				LastUsed: used, Warm: !used.IsZero() && time.Since(used) <= p.idle(),
			}
			for _, slot := range p.slots[key] {
				st.Footprints = append(st.Footprints, slot.footprint)
			}
			out = append(out, st)
		}
	}
	slices.SortFunc(out, func(a, b TierStatus) int {
		return cmp.Or(strings.Compare(a.Python, b.Python), cmp.Compare(a.CeilingBytes, b.CeilingBytes))
	})
	return out
}

// discard ends a standby that will not be used.
func (p *standbyPool) discard(slot *standbySlot) { p.sup.discardStandby(slot) }

func (s *Supervisor) discardStandby(slot *standbySlot) {
	if slot.conn != nil {
		if err := slot.conn.Close(); err != nil && !errors.Is(err, net.ErrClosed) {
			s.o.Log.Debug("close standby connection", slog.String("error", err.Error()))
		}
	}
	if err := slot.proc.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
		s.o.Log.Debug("kill standby engine", slog.String("error", err.Error()))
	}
	select {
	case <-slot.proc.Done():
	case <-time.After(s.o.KillWait):
		s.o.Log.Error("standby engine did not exit after SIGKILL")
	}
	removeDir(s.o.Log, slot.dir)
}

// close stops filling and ends every standby.
func (p *standbyPool) close() {
	p.mu.Lock()
	p.closed = true
	var all []*standbySlot
	for k, list := range p.slots {
		all = append(all, list...)
		delete(p.slots, k)
	}
	p.mu.Unlock()
	p.cancel()
	p.wg.Wait()
	for _, s := range all {
		p.discard(s)
	}
}

// launchStandby gives a standby the model: load op, then the ordinary ready.
func (s *Supervisor) launchStandby(ctx context.Context, slot *standbySlot, spec Spec, onStats StatsHandler, st *launchStages) (*Instance, error) {
	if r, ok := slot.proc.(interface{ SetModel(string) }); ok {
		r.SetModel(spec.ModelID)
	}
	frame, err := spec.LoadFrame()
	if err != nil {
		s.standby.discard(slot)
		return nil, fmt.Errorf("encode load: %w", err)
	}
	t := time.Now()
	if err := wire.WriteFrame(slot.conn, frame); err != nil {
		s.standby.discard(slot)
		return nil, errStandbyFallback
	}
	st.Send = time.Since(t)
	inst := &Instance{proc: slot.proc, sup: s, dir: slot.dir, hardLimit: slot.ceiling, done: make(chan struct{})}
	t = time.Now()
	ready, err := s.readReady(ctx, slot.proc, slot.conn, slot.ceiling)
	st.Wait = time.Since(t)
	var refused *RefusedError
	if errors.As(err, &refused) {
		s.o.Log.Warn("standby engine refused the load, starting cold", slog.String("model", spec.ModelID),
			slog.Int64("model_hard_limit_bytes", spec.HardLimitBytes), slog.Int64("standby_ceiling_bytes", slot.ceiling), slog.String("reason", refused.Reason))
		if r, ok := slot.proc.(interface{ SetModel(string) }); ok {
			r.SetModel(standbyModelID)
		}
		s.standby.restore(slot)
		return nil, errStandbyFallback
	}
	if err != nil {
		if kerr := inst.killProcess(); kerr != nil {
			s.o.Log.Error("engine survived the kill after a failed load", slog.String("model", spec.ModelID), slog.String("error", kerr.Error()))
		}
		s.closeConn(slot.conn)
		removeDir(s.o.Log, slot.dir)
		return nil, fmt.Errorf("load model %s: %w", spec.ModelID, err)
	}
	log := s.o.Log.With(slog.String("model", spec.ModelID))
	inst.Client = newClient(slot.conn, ready, log, onStats, s.o.StreamBuffer)
	go inst.watch()
	return inst, nil
}

// errStandbyFallback means the standby could not take the load and the engine must start cold.
var errStandbyFallback = errors.New("standby engine did not take the load")
