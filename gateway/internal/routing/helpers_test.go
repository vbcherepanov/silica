package routing

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func ptr[T any](v T) *T { return &v }

func rng(minV, maxV int64) *Range {
	r := &Range{}
	if minV >= 0 {
		r.Min = &minV
	}
	if maxV >= 0 {
		r.Max = &maxV
	}
	return r
}

// leaseInfo is what a loaded fake model reports.
type leaseInfo struct {
	kind string
	caps *wire.Capabilities
}

type fakePort struct {
	mu         sync.Mutex
	ready      map[string]bool
	adm        map[string]models.Admission
	acquireErr map[string]error
	acquired   []string
	// leased overrides the lease Acquire returns (kind and capabilities known only once loaded).
	leased    map[string]leaseInfo
	defaultID string
	known     map[string]bool
}

func newPort(known ...string) *fakePort {
	p := &fakePort{ready: map[string]bool{}, adm: map[string]models.Admission{}, acquireErr: map[string]error{}, leased: map[string]leaseInfo{}, known: map[string]bool{}, defaultID: "default"}
	for _, k := range known {
		p.known[k] = true
	}
	return p
}

func (p *fakePort) Acquire(_ context.Context, name string) (*models.Lease, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if err := p.acquireErr[name]; err != nil {
		return nil, err
	}
	p.acquired = append(p.acquired, name)
	if li, ok := p.leased[name]; ok {
		return &models.Lease{ModelID: name, Kind: li.kind, Caps: li.caps}, nil
	}
	return &models.Lease{ModelID: name}, nil
}

func (p *fakePort) Admission(name string) (models.Admission, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.known[name] {
		return models.Admission{}, models.ErrUnknownModel
	}
	a := p.adm[name]
	a.ID = name
	a.Ready = p.ready[name]
	return a, nil
}

func (p *fakePort) ReadyIDs() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	var ids []string
	for id, ok := range p.ready {
		if ok {
			ids = append(ids, id)
		}
	}
	return ids
}

func (p *fakePort) Resolve(name string) (string, bool, error) {
	if name == models.AutoModel {
		return p.defaultID, false, nil
	}
	if p.known[name] {
		return name, false, nil
	}
	return "", false, models.ErrUnknownModel
}

func (p *fakePort) Select(name string, _ models.Need, _ func(string) bool) (string, error) {
	return name, nil
}

func (p *fakePort) last() string {
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.acquired) == 0 {
		return ""
	}
	return p.acquired[len(p.acquired)-1]
}

type countObs struct {
	mu      sync.Mutex
	matches map[string]int
	falls   map[string]int
}

func newObs() *countObs { return &countObs{matches: map[string]int{}, falls: map[string]int{}} }

func (o *countObs) RoutingMatch(r string) {
	o.mu.Lock()
	o.matches[r]++
	o.mu.Unlock()
}

func (o *countObs) RoutingFallthrough(r string) {
	o.mu.Lock()
	o.falls[r]++
	o.mu.Unlock()
}

func (o *countObs) fall(r string) int {
	o.mu.Lock()
	defer o.mu.Unlock()
	return o.falls[r]
}

type memFixed int64

func (m memFixed) AvailableMemoryBytes() (int64, error) { return int64(m), nil }

func newService(t *testing.T, port *fakePort, set Settings, obs Observer) *Service {
	t.Helper()
	st, err := OpenStore(set, nil)
	if err != nil {
		t.Fatal(err)
	}
	return NewService(Deps{Models: port, Store: st, Memory: memFixed(1 << 30), Observer: obs, Active: func() int { return 2 }})
}

func settings(rules ...Definition) Settings {
	s := DefaultSettings()
	s.Rules = rules
	return s
}

func def(name string, w When, mode string, use ...string) Definition {
	return Definition{Name: name, When: w, Use: use, IfNotLoaded: mode}
}

func facts(model string) Facts {
	return Facts{Route: RouteChat, RequestedModel: model, PromptChars: 100, PromptTokens: 25, PromptTokensEstimate: true}
}

var epoch = time.Date(2026, 12, 11, 10, 0, 0, 0, time.UTC) // a Friday
