package admin

import (
	"context"
	"errors"
	"net/http"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/limits"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
	"github.com/vbcherepanov/silica/gateway/internal/tokens"
)

// ModelManager is the part of models.Manager the admin API uses.
type ModelManager interface {
	List() []models.Info
	Get(id string) (models.Info, error)
	DefaultID() string
	Memory() models.MemoryStats
	QueueDepth() int
	Load(id string) error
	Unload(id string, force bool) error
	SetPinned(id string, pinned bool) (models.Info, error)
	SetDefault(id string) (models.Info, error)
	Activate(id string) error
	Rescan() (added, removed []string, err error)
	Subscribe() (<-chan models.Info, func())
}

// Service builds admin views and executes admin commands.
type Service struct {
	models  ModelManager
	journal *Journal
	host    sysinfo.Host
	version string
	started time.Time
	authed  bool
	now     func() time.Time
	// liveSessions is the number of open live transcription sessions of a model; nil counts none.
	liveSessions func(model string) int
}

// ServiceDeps are the constructor dependencies of Service.
type ServiceDeps struct {
	Models       ModelManager
	Journal      *Journal
	Host         sysinfo.Host
	Version      string
	AuthRequired bool
	// LiveSessions reports the open live transcription sessions of a model; nil counts none.
	LiveSessions func(model string) int
}

func NewService(d ServiceDeps) *Service {
	return &Service{models: d.Models, journal: d.Journal, host: d.Host, version: d.Version, started: time.Now(), authed: d.AuthRequired, now: time.Now, liveSessions: d.LiveSessions}
}

// Overview aggregates the gateway-wide numbers.
func (s *Service) Overview() Overview {
	return s.overviewOf(s.models.List())
}

func (s *Service) overviewOf(infos []models.Info) Overview {
	mem := s.models.Memory()
	t := s.journal.Totals()
	totals := TotalsView{
		RequestsTotal: t.Requests, ErrorsTotal: t.Errors, PromptTokensTotal: t.PromptTokens, GenerationTokensTotal: t.CompletionTokens,
		RequestsPerSecond: s.journal.RequestsPerSecond(), Waiting: s.models.QueueDepth(),
	}
	for _, i := range infos {
		totals.TokensPerSecond += i.TokensPerSecond
		if i.Stats != nil {
			totals.Running += i.Stats.Running
			totals.Waiting += i.Stats.Waiting
		}
	}
	return Overview{
		Version: s.version, StartedAt: s.started, UptimeMS: s.now().Sub(s.started).Milliseconds(), Host: s.host,
		Memory: MemoryView{LimitBytes: mem.LimitBytes, ReservedBytes: mem.ReservedBytes, EngineActiveBytes: mem.EngineActiveBytes,
			SwapLimitBytes: mem.SwapLimitBytes, EngineFootprintBytes: mem.EngineFootprintBytes, EngineSwappedBytes: mem.SwapGrowthBytes},
		Totals: totals, DefaultModel: s.models.DefaultID(), AuthRequired: s.authed,
	}
}

// Models lists every model.
func (s *Service) Models() []ModelView {
	return s.viewsOf(s.models.List())
}

func (s *Service) viewsOf(infos []models.Info) []ModelView {
	out := make([]ModelView, len(infos))
	for i, info := range infos {
		out[i] = s.ModelView(info)
	}
	return out
}

// ModelView converts a manager snapshot and adds the live sessions the gateway holds open for the model.
func (s *Service) ModelView(info models.Info) ModelView {
	v := NewModelView(info)
	if s.liveSessions != nil {
		v.LiveSessions = s.liveSessions(info.ID)
	}
	return v
}

// Snapshot is the SSE snapshot payload.
func (s *Service) Snapshot() Snapshot {
	infos := s.models.List()
	return Snapshot{Overview: s.overviewOf(infos), Models: s.viewsOf(infos)}
}

// Load starts an asynchronous load.
func (s *Service) Load(id string) (StateResponse, error) {
	if err := s.models.Load(id); err != nil {
		return StateResponse{}, err
	}
	return StateResponse{State: string(models.StateLoading)}, nil
}

// Unload drains or force-stops a model and reports the resulting state.
func (s *Service) Unload(id string, force bool) (StateResponse, error) {
	if err := s.models.Unload(id, force); err != nil {
		return StateResponse{}, err
	}
	info, err := s.models.Get(id)
	if err != nil {
		return StateResponse{}, err
	}
	return StateResponse{State: string(info.State)}, nil
}

// Activate makes the model the default and loads it, unloading the others once idle.
func (s *Service) Activate(id string) (StateResponse, error) {
	if err := s.models.Activate(id); err != nil {
		return StateResponse{}, err
	}
	return StateResponse{State: string(models.StateLoading)}, nil
}

func (s *Service) Pin(id string, pinned bool) (ModelView, error) {
	info, err := s.models.SetPinned(id, pinned)
	return s.ModelView(info), err
}

func (s *Service) SetDefault(id string) (ModelView, error) {
	info, err := s.models.SetDefault(id)
	return s.ModelView(info), err
}

func (s *Service) Rescan() (RescanResponse, error) {
	added, removed, err := s.models.Rescan()
	if added == nil {
		added = []string{}
	}
	if removed == nil {
		removed = []string{}
	}
	return RescanResponse{Added: added, Removed: removed}, err
}

// Requests returns the journal.
func (s *Service) Requests(limit int) []RequestView { return s.journal.List(limit) }

// Subscribe passes through model state changes.
func (s *Service) Subscribe() (changes <-chan models.Info, cancel func()) {
	return s.models.Subscribe()
}

// httpError maps domain errors to the admin error body.
func httpError(err error) (int, ErrorBody) {
	if status, body, ok := hubError(err); ok {
		return status, body
	}
	code, status := CodeInternal, http.StatusInternalServerError
	var invalid *routing.ValidationError
	if errors.As(err, &invalid) {
		return http.StatusBadRequest, ErrorBody{Error: ErrorDetail{Code: CodeInvalidRule, Message: invalid.Error(), Fields: invalid.Fields}}
	}
	var spec *tokens.ValidationError
	if errors.As(err, &spec) {
		fields := make([]routing.FieldError, 0, len(spec.Fields))
		for _, f := range spec.Fields {
			fields = append(fields, routing.FieldError{Path: f.Path, Message: f.Message})
		}
		return http.StatusBadRequest, ErrorBody{Error: ErrorDetail{Code: CodeInvalidTokenSpec, Message: spec.Error(), Fields: fields}}
	}
	var lim *limits.ValidationError
	if errors.As(err, &lim) {
		fields := make([]routing.FieldError, 0, len(lim.Fields))
		for _, f := range lim.Fields {
			fields = append(fields, routing.FieldError{Path: f.Path, Message: f.Message})
		}
		return http.StatusBadRequest, ErrorBody{Error: ErrorDetail{Code: CodeInvalidLimits, Message: lim.Error(), Fields: fields}}
	}
	switch {
	case errors.Is(err, tokens.ErrNotFound):
		code, status = CodeTokenNotFound, http.StatusNotFound
	case errors.Is(err, tokens.ErrRevoked):
		code, status = CodeTokenRevoked, http.StatusConflict
	case errors.Is(err, errTokenReadOnly):
		code, status = CodeTokenReadOnly, http.StatusConflict
	case errors.Is(err, tokens.ErrTooMany):
		code, status = CodeConflict, http.StatusConflict
	case errors.Is(err, tokens.ErrOverlap):
		code, status = CodeBadRequest, http.StatusBadRequest
	case errors.Is(err, routing.ErrNotFound):
		code, status = CodeNotFound, http.StatusNotFound
	case errors.Is(err, routing.ErrReadOnly), errors.Is(err, routing.ErrTooMany):
		code, status = CodeConflict, http.StatusConflict
	case errors.Is(err, models.ErrUnknownModel):
		code, status = CodeNotFound, http.StatusNotFound
	case errors.Is(err, models.ErrModelTooLarge), errors.Is(err, models.ErrUnavailable):
		code, status = CodeBadRequest, http.StatusBadRequest
	case errors.Is(err, models.ErrInsufficientMemory):
		code, status = CodeInsufficient, http.StatusConflict
	case errors.Is(err, models.ErrConflict), errors.Is(err, models.ErrShuttingDown):
		code, status = CodeConflict, http.StatusConflict
	case errors.Is(err, context.Canceled):
		code, status = CodeConflict, http.StatusConflict
	}
	msg := err.Error()
	if status == http.StatusInternalServerError {
		msg = "internal error"
	}
	return status, ErrorBody{Error: ErrorDetail{Code: code, Message: msg}}
}
