package limits

import (
	"cmp"
	"log/slog"
	"slices"
	"sync"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Manager is the part of models.Manager the service drives.
type Manager interface {
	GlobalLimits() models.GlobalLimits
	SetGlobalLimits(models.GlobalLimits) models.GlobalChange
	ModelLimits() []models.ModelLimits
	ModelLimit(id string) (models.ModelLimits, error)
	SetModelOverride(id string, ov models.ModelOverride) (models.ModelLimits, error)
	RequiredLimit() (bytes int64, model string)
	StandbyTiers() []models.StandbyTier
	CapBounds(id string, capBytes int64) (models.CapBounds, error)
	ResetCalibration()
}

// Base is the configuration layer the overrides sit on.
type Base struct {
	MemoryLimit      int64
	SwapLimit        int64
	RequireAvailable bool
	// AbsoluteLimit is true when the base memory limit is absolute (memory.limit / --memory-limit) rather than a utilization.
	AbsoluteLimit bool
	// SwapFromConfig is true when the swap limit is set in the configuration instead of derived; RequireFromConfig
	// when the base value differs from the built-in default.
	SwapFromConfig    bool
	RequireFromConfig bool
}

// BaseOf derives the base layer from the configuration and the Manager configuration built from it.
func BaseOf(cfg config.Config, mcfg models.Config) Base {
	return Base{
		MemoryLimit: mcfg.MemoryLimit, SwapLimit: mcfg.SwapLimit, RequireAvailable: mcfg.RequireAvailable,
		AbsoluteLimit:  cfg.Memory.Limit > 0,
		SwapFromConfig: cfg.Memory.SwapLimit != config.SizeAuto, RequireFromConfig: !cfg.Memory.RequireAvailable,
	}
}

// Deps are the constructor dependencies of Service.
type Deps struct {
	Models Manager
	Store  *Store
	// System reads the available memory for the view; nil leaves it null.
	System   sysinfo.System
	Physical int64
	Base     Base
	Log      *slog.Logger
}

// Service validates, persists and applies limit overrides.
type Service struct {
	d  Deps
	mu sync.Mutex
}

// NewService builds the service.
func NewService(d Deps) *Service {
	if d.Log == nil {
		d.Log = slog.New(slog.DiscardHandler)
	}
	return &Service{d: d}
}

// ApplyGlobal puts the persisted global override on a Manager configuration before the manager is
// built. Values that fail validation are skipped with a warning.
func ApplyGlobal(cfg models.Config, g GlobalOverride, physical int64, log *slog.Logger) models.Config {
	if errs := validateGlobal(g, globalCheck{physical: physical}); len(errs) > 0 {
		log.Warn("limits file: global override ignored", slog.String("error", (&ValidationError{Fields: errs}).Error()))
		return cfg
	}
	cfg.MemoryLimit = effectiveLimit(g, cfg.MemoryLimit, physical)
	if g.SwapLimit != nil {
		cfg.SwapLimit = *g.SwapLimit
	}
	if g.RequireAvailable != nil {
		cfg.RequireAvailable = *g.RequireAvailable
	}
	return cfg
}

// Restore applies the persisted per-model overrides to a freshly built manager.
func (s *Service) Restore() { s.restore(nil) }

// RestoreFor applies the persisted overrides of models that appeared after the start (a rescan of
// models_dir); other models keep what they have.
func (s *Service) RestoreFor(ids []string) {
	if len(ids) > 0 {
		s.restore(ids)
	}
}

func (s *Service) restore(only []string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for id, ov := range s.d.Store.Snapshot().Models {
		if only != nil && !slices.Contains(only, id) {
			continue
		}
		bounds, err := s.d.Models.CapBounds(id, capOf(ov))
		if err != nil {
			s.d.Log.Warn("limits file: override of an unknown model skipped", slog.String("model", id))
			continue
		}
		if errs := validateModel(ov, modelCheck{bounds: bounds, memoryLimit: s.d.Models.GlobalLimits().MemoryLimit}); len(errs) > 0 {
			s.d.Log.Warn("limits file: override skipped", slog.String("model", id), slog.String("error", (&ValidationError{Fields: errs}).Error()))
			continue
		}
		if _, err := s.d.Models.SetModelOverride(id, ov); err != nil {
			s.d.Log.Warn("limits file: override skipped", slog.String("model", id), slog.String("error", err.Error()))
		}
	}
}

// View is the answer of GET /admin/api/limits.
func (s *Service) View() View {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.viewLocked()
}

func (s *Service) viewLocked() View {
	mls := s.d.Models.ModelLimits()
	v := View{Global: s.globalView(), Models: make([]ModelView, 0, len(mls))}
	for _, ml := range mls {
		v.Models = append(v.Models, modelView(ml))
	}
	return v
}

func (s *Service) globalView() GlobalView {
	g := s.d.Models.GlobalLimits()
	ov := s.d.Store.Snapshot().Global
	need, _ := s.d.Models.RequiredLimit()
	v := GlobalView{
		MemoryLimitBytes: g.MemoryLimit, PhysicalMemoryBytes: s.d.Physical, MinimumMemoryLimitBytes: need,
		SwapLimitBytes: g.SwapLimit, SwapGrowthBytes: g.SwapGrowth, SwapSystemGrowthBytes: g.SwapSystemGrowth, SwapEnforcing: g.SwapEnforcing, SwapLimitNote: SwapLimitNote, RequireAvailable: g.RequireAvailable,
		Source:                 models.SourceOverride,
		SwapLimitSource:        models.OriginOf(ov.SwapLimit != nil, s.d.Base.SwapFromConfig),
		RequireAvailableSource: models.OriginOf(ov.RequireAvailable != nil, s.d.Base.RequireFromConfig),
	}
	if ov.MemoryLimit == nil && ov.Utilization == nil {
		v.Source = "utilization"
		if s.d.Base.AbsoluteLimit {
			v.Source = "absolute"
		}
	}
	v.StandbyTiers = standbyViews(s.d.Models.StandbyTiers())
	if s.d.Physical > 0 {
		v.Utilization = float64(g.MemoryLimit) / float64(s.d.Physical)
	}
	if s.d.System != nil {
		if avail, err := s.d.System.AvailableMemoryBytes(); err == nil {
			v.AvailableMemoryBytes = &avail
		}
	}
	return v
}

// positive is v, or nil for a figure that is not measured.
func positive(v float64) *float64 {
	if v <= 0 {
		return nil
	}
	return &v
}

func offloadView(o *models.OffloadLimits) *OffloadView {
	if o == nil {
		return nil
	}
	mode := wire.OffloadOff
	if o.On {
		mode = wire.OffloadOn
	}
	return &OffloadView{
		Setting: o.Setting, Mode: mode, Auto: o.Auto, Reason: o.Reason,
		CacheBytes: o.CacheBytes, MinimumCacheBytes: o.MinimumCacheBytes, ResidentBytes: o.ResidentBytes, ExpertsBytes: o.ExpertsBytes, MinimumBytes: o.MinimumBytes,
		MaxNumSeqs: o.MaxNumSeqs, SlotsPerLayer: o.SlotsPerLayer, ExpertsPerLayer: o.ExpertsPerLayer, FullLayers: o.FullLayers, PagedLayers: o.PagedLayers,
		Active: o.Active, ActiveCacheBytes: o.ActiveCacheBytes,
		ForAvailable: o.ForAvailable, AvailableCeilingBytes: o.AvailableCeilingBytes, WholeBytes: o.WholeBytes, ForSwapStop: o.ForSwapStop, SwapCeilingBytes: o.SwapCeilingBytes, HitRate: o.HitRate, BytesReadPerToken: o.BytesReadPerToken,
		ReadBytesPerS: positive(o.ReadBytesPerS), TokensPerSecondCold: positive(o.Speed.ColdTokensPerS), TokensPerSecond: positive(o.Speed.TokensPerS),
		SpeedBasis: o.Speed.Basis,
	}
}

func modelView(l models.ModelLimits) ModelView {
	v := ModelView{
		ID: l.ID, State: string(l.State), Loaded: l.Loaded, WeightsBytes: l.WeightsBytes,
		Kind: cmp.Or(l.Kind, models.KindUnknown), KVBudgetIsScratch: l.Scratch,
		KVBudgetBytes: l.KVBudget, KVBudgetSource: l.KVSource, KVBudgetBasis: l.KVBasis, KVLimitedByCap: l.KVLimitedByCap, KVShrunkToFit: l.KVShrunkToFit,
		MaxNumSeqs: l.MaxNumSeqs, MaxNumSeqsSource: l.MaxNumSeqsSource, MaxModelLen: l.MaxModelLen, MaxModelLenSource: l.MaxModelLenSource,
		MemoryCapBytes: l.MemoryCap, MemoryCapSource: models.SourceDefault, HardLimitBytes: l.HardLimit, MinimumBytes: l.MinimumBytes,
		FootprintActualBytes: l.FootprintActual, ReloadRequired: l.ReloadRequired,
		ActiveKVBudgetBytes: l.ActiveKVBudget, ActiveHardLimitBytes: l.ActiveHardLimit, KernelLimitBytes: l.KernelLimit,
		MinimumKVBudgetBytes: l.MinimumKV, Sizing: string(l.Sizing), SizingBasis: l.SizingBasis, LimitKills: l.LimitKills, PressureKills: l.PressureKills,
	}
	if l.MemoryCap != nil {
		v.MemoryCapSource = models.SourceOverride
	}
	v.Offload = offloadView(l.Offload)
	return v
}

// SetGlobal merges the patch into the global override, validates, persists and applies it.
func (s *Service) SetGlobal(p GlobalPatch) (GlobalResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	cur := s.d.Store.Snapshot().Global
	next := cloneGlobal(cur)
	memSet, utilSet := p.MemoryLimitBytes.Set, p.Utilization.Set
	next.MemoryLimit, next.Utilization = apply(next.MemoryLimit, p.MemoryLimitBytes), apply(next.Utilization, p.Utilization)
	switch {
	case p.MemoryLimitBytes.Val != nil && p.Utilization.Val != nil:
	case p.MemoryLimitBytes.Val != nil:
		next.Utilization = nil
	case p.Utilization.Val != nil:
		next.MemoryLimit = nil
	}
	next.SwapLimit, next.RequireAvailable = apply(next.SwapLimit, p.SwapLimitBytes), apply(next.RequireAvailable, p.RequireAvailable)

	target := models.GlobalLimits{
		MemoryLimit: effectiveLimit(next, s.d.Base.MemoryLimit, s.d.Physical), SwapLimit: s.d.Base.SwapLimit, RequireAvailable: s.d.Base.RequireAvailable,
	}
	if next.SwapLimit != nil {
		target.SwapLimit = *next.SwapLimit
	}
	if next.RequireAvailable != nil {
		target.RequireAvailable = *next.RequireAvailable
	}
	need, by := s.d.Models.RequiredLimit()
	path := "memory_limit_bytes"
	if utilSet && !memSet {
		path = "utilization"
	}
	if errs := validateGlobal(next, globalCheck{
		physical: s.d.Physical, checkRequired: memSet || utilSet, target: target.MemoryLimit, requiredPath: path,
		required: need, requiredBy: by, force: p.Force,
	}); len(errs) > 0 {
		return GlobalResult{}, &ValidationError{Fields: errs}
	}
	return s.commitGlobal(next, target)
}

// ResetGlobal removes every global override.
func (s *Service) ResetGlobal() (GlobalResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	b := s.d.Base
	return s.commitGlobal(GlobalOverride{}, models.GlobalLimits{MemoryLimit: b.MemoryLimit, SwapLimit: b.SwapLimit, RequireAvailable: b.RequireAvailable})
}

func (s *Service) commitGlobal(next GlobalOverride, target models.GlobalLimits) (GlobalResult, error) {
	old := s.globalView()
	if err := s.d.Store.SetGlobal(next); err != nil {
		return GlobalResult{}, err
	}
	change := s.d.Models.SetGlobalLimits(target)
	res := GlobalResult{Limits: s.globalView(), Applies: AppliesImmediate, PendingUntilIdle: change.PendingUntilIdle, Evicting: change.Evicting}
	if res.Evicting == nil {
		res.Evicting = []string{}
	}
	s.d.Log.Info("limits changed", slog.String("scope", "global"), slog.Any("old", old), slog.Any("new", res.Limits),
		slog.String("applies", res.Applies), slog.Bool("pending_until_idle", res.PendingUntilIdle), slog.Any("evicting", res.Evicting))
	return res, nil
}

// SetModel merges the patch into the model's override, validates, persists and applies it.
func (s *Service) SetModel(id string, p ModelPatch) (ModelResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	cur, err := s.d.Models.ModelLimit(id)
	if err != nil {
		return ModelResult{}, err
	}
	next := cloneModel(cur.Override)
	next.KVBudget, next.MaxNumSeqs = apply(next.KVBudget, p.KVBudgetBytes), apply(next.MaxNumSeqs, p.MaxNumSeqs)
	next.MaxModelLen, next.MemoryCap = apply(next.MaxModelLen, p.MaxModelLen), apply(next.MemoryCap, p.MemoryCapBytes)
	bounds, err := s.d.Models.CapBounds(id, capOf(next))
	if err != nil {
		return ModelResult{}, err
	}
	c := modelCheck{bounds: bounds, kvInPatch: p.KVBudgetBytes.Val != nil}
	if p.MemoryCapBytes.Val != nil {
		c.memoryLimit = s.d.Models.GlobalLimits().MemoryLimit
	}
	if errs := validateModel(next, c); len(errs) > 0 {
		return ModelResult{}, &ValidationError{Fields: errs}
	}
	return s.commitModel(id, cur, next)
}

func capOf(o models.ModelOverride) int64 {
	if o.MemoryCap == nil {
		return 0
	}
	return *o.MemoryCap
}

// ResetCalibration forgets what the engines measured: every model is planned from its weights again until it
// is loaded. Models that are loaded keep running as they are.
func (s *Service) ResetCalibration() View {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.d.Models.ResetCalibration()
	s.d.Log.Info("calibration reset")
	return s.viewLocked()
}

// ResetModel removes every override of one model.
func (s *Service) ResetModel(id string) (ModelResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	cur, err := s.d.Models.ModelLimit(id)
	if err != nil {
		return ModelResult{}, err
	}
	return s.commitModel(id, cur, models.ModelOverride{})
}

func (s *Service) commitModel(id string, old models.ModelLimits, next models.ModelOverride) (ModelResult, error) {
	if err := s.d.Store.SetModel(id, next); err != nil {
		return ModelResult{}, err
	}
	now, err := s.d.Models.SetModelOverride(id, next)
	if err != nil {
		return ModelResult{}, err
	}
	res := ModelResult{Limits: modelView(now), Applies: AppliesNextLoad, ReloadRequired: now.ReloadRequired}
	s.d.Log.Info("limits changed", slog.String("scope", "model"), slog.String("model", id), slog.Any("old", modelView(old)), slog.Any("new", res.Limits),
		slog.String("applies", res.Applies), slog.Bool("reload_required", res.ReloadRequired))
	return res, nil
}
