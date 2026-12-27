package routing

import (
	"context"
	"errors"
	"log/slog"
	"slices"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

// Fallthrough reasons reported to the observer.
const (
	ReasonNoMatch      = "no_match"
	ReasonInsufficient = "insufficient_memory"
	ReasonLoadFailed   = "load_failed"
	ReasonDwell        = "dwell"
	ReasonLoadedOnly   = "loaded_only"
	ReasonExhausted    = "exhausted"
	ReasonWrongKind    = "wrong_kind"
	ReasonUnavailable  = "unavailable"
	ReasonUnsupported  = "unsupported_feature"
)

// Observer receives routing measurements (implemented by the metrics package).
type Observer interface {
	RoutingMatch(rule string)
	RoutingFallthrough(reason string)
}

type nopObserver struct{}

func (nopObserver) RoutingMatch(string)       {}
func (nopObserver) RoutingFallthrough(string) {}

// ModelPort is the part of the model manager the router uses.
type ModelPort interface {
	Acquire(ctx context.Context, name string) (*models.Lease, error)
	Admission(name string) (models.Admission, error)
	ReadyIDs() []string
	Resolve(name string) (id string, fellBack bool, err error)
	Select(name string, need models.Need, allow func(string) bool) (string, error)
}

// MemoryReader reports the memory available to a new process.
type MemoryReader interface {
	AvailableMemoryBytes() (int64, error)
}

// Deps are the constructor dependencies of Service.
type Deps struct {
	Models   ModelPort
	Store    *Store
	Memory   MemoryReader
	Observer Observer
	Log      *slog.Logger
	// Active returns the requests in flight; used by the dry run.
	Active func() int
}

// Service chooses and acquires the model of a request.
type Service struct {
	models ModelPort
	store  *Store
	mem    MemoryReader
	obs    Observer
	log    *slog.Logger
	active func() int
	now    func() time.Time
}

// NewService builds the router.
func NewService(d Deps) *Service {
	s := &Service{models: d.Models, store: d.Store, mem: d.Memory, obs: d.Observer, log: d.Log, active: d.Active, now: time.Now}
	if s.obs == nil {
		s.obs = nopObserver{}
	}
	if s.log == nil {
		s.log = slog.New(slog.DiscardHandler)
	}
	if s.active == nil {
		s.active = func() int { return 0 }
	}
	return s
}

// Store exposes the rule store to the admin API.
func (s *Service) Store() *Store { return s.store }

// ErrNotAllowed means the model the request would be served by is outside the caller's scope.
var ErrNotAllowed = errors.New("model not allowed")

// Request is one generation request to route.
type Request struct {
	Facts Facts
	// Active is the number of other requests in flight.
	Active int
	// Allow, when set, tells whether the caller may use a canonical model id. A model it refuses is never
	// loaded: rules skip such candidates and the normal path fails with ErrNotAllowed.
	Allow func(id string) bool
	// Need is the kind of model the request can be served by; the zero value accepts every kind. Rules skip
	// candidates whose kind is known to be wrong, and the normal path refuses or replaces the model.
	Need models.Need
	// Check refuses a request the leased model cannot serve (an unsupported decoding constraint); nil means
	// nothing to check. Rules skip candidates that fail it, and the normal path answers its error before loading.
	Check func(*models.Lease) error
	// Intercept, when set, is asked about every model that has passed the scope, kind and capability checks and is
	// about to be leased. A non-nil answer is the result of the request: no lease is taken and the model is not
	// loaded (the response cache answers a repeated request this way). An error fails the request.
	Intercept func(Candidate) (any, error)
}

// Candidate is a model the router is about to lease.
type Candidate struct {
	// ModelID is the canonical model id; FellBack is true when fallback_to_default chose it.
	ModelID  string
	FellBack bool
	// Rule is the id of the rule that chose the model; empty on the normal path.
	Rule string
	// Cache is the response cache override of that rule.
	Cache CacheOverride
}

// Result tells who served the request.
type Result struct {
	// Rule is the id of the rule that chose the model; empty on the normal path.
	Rule string
	// Cached is the answer Request.Intercept gave; when set, no lease was taken.
	Cached any
}

func (s *Service) env(active int) Env {
	e := Env{Now: s.now(), Active: active, Loaded: s.models.ReadyIDs}
	if s.mem != nil {
		e.Available = func() (int64, bool) {
			v, err := s.mem.AvailableMemoryBytes()
			return v, err == nil
		}
	}
	return e
}

// Acquire returns a lease on the model that serves the request: a rule's choice, or the normal path.
func (s *Service) Acquire(ctx context.Context, in Request) (*models.Lease, Result, error) {
	snap := s.store.Snapshot()
	if snap.Active() {
		ec := newEvalCtx(in.Facts, s.env(in.Active))
		matched := false
		for _, r := range snap.rules {
			if !r.enabled {
				continue
			}
			if ok, _ := r.match(ec); !ok {
				continue
			}
			matched = true
			lease, cached, err := s.tryRule(ctx, r, ec, in)
			if err != nil {
				return nil, Result{}, err
			}
			if lease != nil || cached != nil {
				r.stats.hit(s.now())
				s.obs.RoutingMatch(r.id)
				return lease, Result{Rule: r.id, Cached: cached}, nil
			}
		}
		if matched {
			s.obs.RoutingFallthrough(ReasonExhausted)
		} else {
			s.obs.RoutingFallthrough(ReasonNoMatch)
		}
	}
	name, err := s.models.Select(in.Facts.RequestedModel, in.Need, in.Allow)
	if err != nil {
		return nil, Result{}, err
	}
	if err := s.preflight(name, in); err != nil {
		return nil, Result{}, err
	}
	id, fellBack, resolveErr := s.models.Resolve(name)
	if in.Allow != nil && resolveErr == nil && !in.Allow(id) {
		return nil, Result{}, ErrNotAllowed
	}
	if in.Intercept != nil && resolveErr == nil {
		cached, err := in.Intercept(Candidate{ModelID: id, FellBack: fellBack})
		if err != nil || cached != nil {
			return nil, Result{Cached: cached}, err
		}
	}
	lease, err := s.models.Acquire(ctx, name)
	return lease, Result{}, err
}

// match evaluates the conditions in order and names the first that fails.
func (c *compiled) match(ec *evalCtx) (bool, failure) {
	for _, cond := range c.conds {
		if ok, detail := cond.test(ec); !ok {
			return false, failure{Condition: cond.name, Detail: detail}
		}
	}
	return true, failure{}
}

type failure struct {
	Condition string
	Detail    string
}

// candidates orders the models of a rule for its mode; nil means the rule cannot be tried.
func (c *compiled) candidates(ready map[string]bool, resolve func(string) string) []string {
	isReady := func(name string) bool { return ready[resolve(name)] }
	switch c.mode {
	case ModeLoadedOnly:
		return slices.DeleteFunc(slices.Clone(c.def.Use), func(n string) bool { return !isReady(n) })
	case ModePreferLoaded:
		out := slices.DeleteFunc(slices.Clone(c.def.Use), func(n string) bool { return !isReady(n) })
		return append(out, slices.DeleteFunc(slices.Clone(c.def.Use), isReady)...)
	default:
		return c.def.Use
	}
}

func (s *Service) tryRule(ctx context.Context, r *compiled, ec *evalCtx, in Request) (*models.Lease, any, error) {
	allow := in.Allow
	cands := r.candidates(ec.loaded(), s.canonical)
	if len(cands) == 0 {
		s.obs.RoutingFallthrough(ReasonLoadedOnly)
		return nil, nil, nil
	}
	for _, name := range cands {
		adm, err := s.models.Admission(name)
		if err != nil {
			continue // not configured: skipped by contract
		}
		if !in.Need.Accepts(adm.Kind) {
			s.obs.RoutingFallthrough(ReasonWrongKind)
			continue
		}
		if !adm.Ready {
			if r.mode == ModeLoadedOnly {
				continue
			}
			if reason := s.blocked(adm, s.now()); reason != "" {
				s.obs.RoutingFallthrough(reason)
				continue
			}
		}
		if allow != nil && !allow(adm.ID) {
			continue // outside the caller's scope: never loaded, the next candidate or rule is tried
		}
		if s.unsupported(adm, in) != nil {
			s.obs.RoutingFallthrough(ReasonUnsupported)
			continue // known not to serve the request: loading it would evict models for a refusal
		}
		if in.Intercept != nil {
			cached, err := in.Intercept(Candidate{ModelID: adm.ID, Rule: r.id, Cache: r.cache})
			if err != nil || cached != nil {
				return nil, cached, err
			}
		}
		lease, err := s.models.Acquire(ctx, adm.ID)
		if err == nil {
			// The kind and capabilities of a model not seen before are only known now.
			if reason := s.refuse(lease, in); reason != "" {
				lease.Release()
				s.obs.RoutingFallthrough(reason)
				continue
			}
			return lease, nil, nil
		}
		reason, skippable := skipReason(err)
		if !skippable {
			return nil, nil, err
		}
		if reason != "" {
			s.obs.RoutingFallthrough(reason)
		}
	}
	return nil, nil, nil
}

// unsupported is the refusal of a model whose capabilities are already known and do not serve the request.
func (s *Service) unsupported(adm models.Admission, in Request) error {
	if in.Check == nil || adm.Caps == nil {
		return nil
	}
	return in.Check(&models.Lease{ModelID: adm.ID, Kind: adm.Kind, Caps: adm.Caps})
}

// refuse names why a leased model cannot serve the request ("" when it can).
func (s *Service) refuse(l *models.Lease, in Request) string {
	if err := in.Need.CheckKind(l.ModelID, l.Kind); err != nil {
		return ReasonWrongKind
	}
	if in.Check != nil && in.Check(l) != nil {
		return ReasonUnsupported
	}
	return ""
}

// preflight answers, before the normal path loads anything, the refusal of a model whose capabilities are known.
func (s *Service) preflight(name string, in Request) error {
	if in.Check == nil {
		return nil
	}
	id, _, err := s.models.Resolve(name)
	if err != nil {
		return nil // the acquire answers it
	}
	adm, err := s.models.Admission(id)
	if err != nil {
		return nil
	}
	return s.unsupported(adm, in)
}

// canonical maps an id or alias to the canonical model id; unknown names map to themselves.
func (s *Service) canonical(name string) string {
	if adm, err := s.models.Admission(name); err == nil {
		return adm.ID
	}
	return name
}

// blocked says why a not-ready model must not be loaded now ("" when it may be).
func (s *Service) blocked(adm models.Admission, now time.Time) string {
	if errors.Is(adm.FitsErr, models.ErrUnavailable) {
		return ReasonUnavailable
	}
	if adm.FitsErr != nil {
		return ReasonInsufficient
	}
	if s.protected(adm.Victims, now) {
		return ReasonDwell
	}
	return ""
}

// protected reports whether loading would evict a model that is inside its dwell window.
func (s *Service) protected(victims []models.Victim, now time.Time) bool {
	if s.store.minDwell <= 0 {
		return false
	}
	return slices.ContainsFunc(victims, func(v models.Victim) bool {
		return v.Served > 0 && now.Sub(v.Since) < s.store.minDwell
	})
}

// skipReason classifies an Acquire error. Skippable errors only rule out this candidate (an empty
// reason means "not configured, nothing to report"); any other error must fail the request.
func skipReason(err error) (reason string, skippable bool) {
	switch {
	case errors.Is(err, models.ErrModelTooLarge), errors.Is(err, models.ErrInsufficientMemory):
		return ReasonInsufficient, true
	case errors.Is(err, models.ErrUnavailable):
		return ReasonUnavailable, true
	case errors.Is(err, models.ErrLoadFailed):
		return ReasonLoadFailed, true
	case errors.Is(err, models.ErrUnknownModel):
		return "", true
	}
	return "", false
}
