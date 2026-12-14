package models

import (
	"fmt"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Victim is a ready model that loading another one would evict.
type Victim struct {
	ID string
	// Since is when the current engine became ready; Served counts requests admitted to it since.
	Since  time.Time
	Served int64
}

// Admission is a read-only forecast of what serving a request on one model needs.
type Admission struct {
	ID    string
	State State
	Ready bool
	// Kind is the model kind, empty while unknown.
	Kind string
	// Caps are the capabilities the probe or the last ready event reported; nil while unknown.
	Caps *wire.Capabilities
	// FitsErr is non-nil when the model cannot be loaded now (too large, or pinned models leave no room).
	FitsErr error
	// Victims are the ready unpinned models the manager would evict, least recently used first.
	Victims []Victim
}

// Admission forecasts loading the model with the given id or alias. It changes nothing.
func (m *Manager) Admission(name string) (Admission, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, ok := m.byName[name]
	if !ok {
		return Admission{}, fmt.Errorf("%w: %q", ErrUnknownModel, name)
	}
	a := Admission{ID: e.spec.ID, State: e.state, Ready: e.state == StateReady, Kind: kindLocked(e), Caps: e.modal}
	if e.state != StateUnloaded && e.state != StateFailed {
		return a, nil
	}
	need := needOf(e, 0)
	if err := m.checkFitsLocked(e, need); err != nil {
		a.FitsErr = err
		return a, nil
	}
	short, checked := m.shortLocked(need)
	if !checked {
		short -= m.tearingDownLocked()
	}
	if short <= 0 {
		return a, nil
	}
	for _, v := range m.victimsLocked(e) {
		if short <= 0 {
			break
		}
		short -= reserveOf(v)
		a.Victims = append(a.Victims, Victim{ID: v.spec.ID, Since: v.run.since, Served: v.run.served})
	}
	return a, nil
}

// ReadyIDs lists the models that can serve a request right now, in registration order.
func (m *Manager) ReadyIDs() []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	var ids []string
	for _, e := range m.entries {
		if e.state == StateReady {
			ids = append(ids, e.spec.ID)
		}
	}
	return ids
}
