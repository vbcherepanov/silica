package routing

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
)

// Paths of a dry run.
const (
	PathRule      = "rule"
	PathDefault   = "default"
	PathRequested = "requested"
)

// Candidate statuses of a dry run.
const (
	StatusSelected     = "selected"
	StatusUnknown      = "skipped_unknown_model"
	StatusInsufficient = "skipped_insufficient_memory"
	StatusDwell        = "skipped_dwell"
	StatusNotReady     = "skipped_not_ready"
	StatusNotReached   = "not_reached"
)

// Overrides replace parts of the environment in a dry run.
type Overrides struct {
	Time                 *time.Time `json:"time,omitempty"`
	ActiveRequests       *int       `json:"active_requests,omitempty"`
	AvailableMemoryBytes *int64     `json:"available_memory_bytes,omitempty"`
	LoadedModels         *[]string  `json:"loaded_models,omitempty"`
}

// DryRunRequest is POST /admin/api/routing/test.
type DryRunRequest struct {
	Route     string          `json:"route"`
	Client    string          `json:"client"`
	Request   json.RawMessage `json:"request"`
	Overrides Overrides       `json:"overrides"`
}

// EnvView is the environment a dry run was evaluated against.
type EnvView struct {
	Time                 time.Time `json:"time"`
	ActiveRequests       int       `json:"active_requests"`
	AvailableMemoryBytes *int64    `json:"available_memory_bytes"`
	LoadedModels         []string  `json:"loaded_models"`
}

// FactsView is the request as the rules see it.
type FactsView struct {
	Facts
	EnvView
}

// CandidateView explains what happens to one model of a rule.
type CandidateView struct {
	Model  string  `json:"model"`
	Status string  `json:"status"`
	Detail *string `json:"detail"`
}

// RuleView explains one rule of a dry run.
type RuleView struct {
	ID              string          `json:"id"`
	Name            string          `json:"name"`
	Enabled         bool            `json:"enabled"`
	Matched         bool            `json:"matched"`
	FailedCondition *string         `json:"failed_condition"`
	Detail          *string         `json:"detail"`
	Candidates      []CandidateView `json:"candidates"`
}

// DryRunResponse is the answer of the dry run.
type DryRunResponse struct {
	Enabled     bool       `json:"enabled"`
	MatchedRule *string    `json:"matched_rule"`
	Model       *string    `json:"model"`
	Path        string     `json:"path"`
	Facts       FactsView  `json:"facts"`
	Rules       []RuleView `json:"rules"`
}

// DryRun evaluates a request against the rules without loading anything or touching counters.
func (s *Service) DryRun(_ context.Context, in DryRunRequest) (DryRunResponse, error) {
	facts, err := factsFromBody(in)
	if err != nil {
		return DryRunResponse{}, err
	}
	env := s.env(s.active())
	ov := in.Overrides
	if ov.Time != nil {
		env.Now = *ov.Time
	}
	if ov.ActiveRequests != nil {
		env.Active = *ov.ActiveRequests
	}
	if ov.AvailableMemoryBytes != nil {
		v := *ov.AvailableMemoryBytes
		env.Available = func() (int64, bool) { return v, true }
	}
	if ov.LoadedModels != nil {
		ids := *ov.LoadedModels
		env.Loaded = func() []string { return ids }
	}
	ec := newEvalCtx(facts, env)
	snap := s.store.Snapshot()
	resp := DryRunResponse{Enabled: snap.Enabled, Path: PathRequested, Rules: make([]RuleView, 0, len(snap.rules))}
	selected := false
	for _, r := range snap.rules {
		view := RuleView{ID: r.id, Name: r.def.Name, Enabled: r.enabled, Candidates: []CandidateView{}}
		switch ok, fail := r.match(ec); {
		case !snap.Enabled:
			view.fail(CondRoutingEnabled, "routing is switched off")
		case !r.enabled:
			view.fail(CondEnabled, "the rule is disabled")
		case !ok:
			view.fail(fail.Condition, fail.Detail)
		default:
			view.Matched = true
			var model string
			view.Candidates, model = s.simulate(r, ec, ov.LoadedModels != nil, selected)
			if model != "" && !selected {
				selected = true
				id := r.id
				resp.MatchedRule, resp.Model, resp.Path = &id, &model, PathRule
			}
		}
		resp.Rules = append(resp.Rules, view)
	}
	if !selected {
		s.normalPath(&resp, facts.RequestedModel)
	}
	resp.Facts = s.factsView(facts, ec)
	return resp, nil
}

func (v *RuleView) fail(cond, detail string) {
	v.FailedCondition, v.Detail = &cond, &detail
}

func (s *Service) normalPath(resp *DryRunResponse, requested string) {
	resp.Path = PathRequested
	if requested == models.AutoModel {
		resp.Path = PathDefault
	}
	if id, _, err := s.models.Resolve(requested); err == nil {
		resp.Model = &id
	}
}

func (s *Service) factsView(f Facts, ec *evalCtx) FactsView {
	env := EnvView{Time: ec.env.Now, ActiveRequests: ec.env.Active, LoadedModels: []string{}}
	if v, ok := ec.available(); ok {
		env.AvailableMemoryBytes = &v
	}
	for id := range ec.loaded() {
		env.LoadedModels = append(env.LoadedModels, id)
	}
	sort.Strings(env.LoadedModels)
	return FactsView{Facts: f, EnvView: env}
}

// simulate mirrors tryRule without side effects. It returns the candidate views and the model that would serve.
func (s *Service) simulate(r *compiled, ec *evalCtx, loadedOverridden, alreadySelected bool) (views []CandidateView, chosen string) {
	cands := r.candidates(ec.loaded(), s.canonical)
	views = make([]CandidateView, 0, len(r.def.Use))
	listed := make(map[string]bool, len(cands))
	for _, name := range cands {
		listed[name] = true
		cv := CandidateView{Model: name}
		switch {
		case alreadySelected || chosen != "":
			cv.Status = StatusNotReached
		default:
			cv.Status, cv.Detail = s.judge(name, r.mode, ec, loadedOverridden)
			if cv.Status == StatusSelected {
				chosen = name
			}
		}
		views = append(views, cv)
	}
	for _, name := range r.def.Use {
		if !listed[name] {
			d := "the rule is loaded_only and this model is not ready"
			views = append(views, CandidateView{Model: name, Status: StatusNotReady, Detail: &d})
		}
	}
	return views, chosen
}

func (s *Service) judge(name, mode string, ec *evalCtx, loadedOverridden bool) (status string, detail *string) {
	adm, err := s.models.Admission(name)
	if err != nil {
		return StatusUnknown, text("the model is not configured")
	}
	if loadedOverridden {
		adm.Ready = ec.loaded()[adm.ID]
		adm.Victims = nil
	}
	switch {
	case adm.Ready:
		return StatusSelected, text("already loaded")
	case mode == ModeLoadedOnly:
		return StatusNotReady, text("not ready and the rule is loaded_only")
	case adm.FitsErr != nil:
		return StatusInsufficient, text(adm.FitsErr.Error())
	case s.protected(adm.Victims, ec.env.Now):
		return StatusDwell, text("loading it would evict " + victimList(adm.Victims) + ", which is inside the min_dwell window")
	case len(adm.Victims) > 0:
		return StatusSelected, text("would load, evicting " + victimList(adm.Victims))
	}
	return StatusSelected, text("would load")
}

func text(s string) *string { return &s }

func victimList(v []models.Victim) string {
	ids := make([]string, len(v))
	for i, x := range v {
		ids[i] = x.ID
	}
	return strings.Join(ids, ", ")
}

func factsFromBody(in DryRunRequest) (Facts, error) {
	route := in.Route
	if route == "" {
		route = RouteChat
	}
	if len(in.Request) == 0 {
		return Facts{}, &ValidationError{Fields: []FieldError{{Path: "request", Message: "is required"}}}
	}
	switch route {
	case RouteChat:
		var req openai.ChatRequest
		if err := json.Unmarshal(in.Request, &req); err != nil {
			return Facts{}, &ValidationError{Fields: []FieldError{{Path: "request", Message: fmt.Sprintf("not a chat request: %v", err)}}}
		}
		return ChatFacts(&req, in.Client), nil
	case RouteCompletion:
		var req openai.CompletionRequest
		if err := json.Unmarshal(in.Request, &req); err != nil {
			return Facts{}, &ValidationError{Fields: []FieldError{{Path: "request", Message: fmt.Sprintf("not a completions request: %v", err)}}}
		}
		return CompletionFacts(&req, in.Client), nil
	}
	return Facts{}, &ValidationError{Fields: []FieldError{{Path: "route", Message: "must be \"chat\" or \"completion\""}}}
}
