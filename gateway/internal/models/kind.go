package models

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// KindAuto in a model's configuration lets the engine detect the kind.
const KindAuto = "auto"

// KindUnknown is how views name a model whose kind has not been learned yet.
const KindUnknown = "unknown"

// NonChatScratchBytes is the scratch memory reserved for a non-chat model beyond its weights and the
// process overhead; it is passed to the engine as its KV (scratch) budget, which the wire protocol
// defines as "the budget left after the weights" for these kinds.
const NonChatScratchBytes int64 = 1 << 30

// ErrWrongKind means a request needs another kind of model than the one it named.
var ErrWrongKind = errors.New("wrong model kind")

// WrongKindError says which model, of which kind, was asked for what.
type WrongKindError struct {
	Model string
	// Kind is the kind of the model; empty only when the model is unknown to be of another kind.
	Kind string
	Want []string
}

func (e *WrongKindError) Error() string {
	return fmt.Sprintf("model %q is a %s model, but this endpoint needs a %s model", e.Model, e.Kind, strings.Join(e.Want, " or "))
}

func (e *WrongKindError) Is(target error) bool { return target == ErrWrongKind }

// Need is the set of model kinds a request can be served by.
type Need struct {
	Kinds []string
	// Live asks for a model that serves live transcription (asr.live in its capabilities). A model whose
	// capabilities are not known yet is accepted: they are checked again when the engine reports them.
	Live bool
}

// Needs of the routes.
var (
	NeedChat       = Need{Kinds: []string{wire.KindChatModel, wire.KindVisionModel}}
	NeedVision     = Need{Kinds: []string{wire.KindVisionModel}}
	NeedEmbedding  = Need{Kinds: []string{wire.KindEmbeddingModel}}
	NeedRerank     = Need{Kinds: []string{wire.KindRerankModel}}
	NeedASR        = Need{Kinds: []string{wire.KindASRModel}}
	NeedLiveASR    = Need{Kinds: []string{wire.KindASRModel}, Live: true}
	NeedTTS        = Need{Kinds: []string{wire.KindTTSModel}}
	NeedImage      = Need{Kinds: []string{wire.KindImageModel}}
	NeedSeparation = Need{Kinds: []string{wire.KindSeparationModel}}
)

// Accepts reports whether a model of this kind can serve the request. A model whose kind is not known
// yet (empty) is accepted: the kind is checked again when the engine reports it.
func (n Need) Accepts(kind string) bool {
	return kind == "" || len(n.Kinds) == 0 || slices.Contains(n.Kinds, kind)
}

// Describe names the wanted kinds for messages.
func (n Need) Describe() string { return strings.Join(n.Kinds, " or ") }

// IsChatKind reports whether the kind runs the generate op (chat and vision).
func IsChatKind(kind string) bool {
	return kind == "" || kind == wire.KindChatModel || kind == wire.KindVisionModel
}

// kindLocked is what is known about the kind of a model: the engine's report, else the configured one.
func kindLocked(e *entry) string {
	switch {
	case e.kind != "":
		return e.kind
	case e.spec.Kind != "" && e.spec.Kind != KindAuto:
		return e.spec.Kind
	}
	return ""
}

// CheckKind verifies the kind a running engine reported against the need.
func (n Need) CheckKind(model, kind string) error {
	if n.Accepts(kind) {
		return nil
	}
	return &WrongKindError{Model: model, Kind: kind, Want: n.Kinds}
}

// Select picks the model that serves a request of the given need. A named model is used as it is (or
// refused when its kind is known to be wrong). "auto", an empty name, and an unknown name under
// fallback_to_default pick the default model when it fits the need, else a loaded model that does, else
// the first configured one that does; only chat and vision models are ever picked for chat. allow, when
// not nil, restricts the replacement models (not the default and not a named model: the caller refuses
// those itself) to the ones the caller may use.
func (m *Manager) Select(name string, need Need, allow func(string) bool) (string, error) {
	pick, err := m.shortlist(name, need)
	if err != nil || pick.explicit {
		return pick.name, err
	}
	// allow may call back into the manager, so it runs after the lock is released
	if pick.defaultFits && (allow == nil || allow(pick.defaultID)) {
		if name == "" {
			return AutoModel, nil
		}
		return name, nil
	}
	for _, id := range pick.ranked {
		if allow == nil || allow(id) {
			return id, nil
		}
	}
	if len(pick.ranked) > 0 {
		// something fits but the caller may not use it: hand it back so the scope check answers 403
		return pick.ranked[0], nil
	}
	return "", fmt.Errorf("%w: no model of kind %s is configured", ErrUnknownModel, need.Describe())
}

type shortlist struct {
	name        string
	explicit    bool
	defaultFits bool
	defaultID   string
	ranked      []string
}

func (m *Manager) shortlist(name string, need Need) (shortlist, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if name == "" {
		name = AutoModel
	}
	e, fellBack, rerr := m.resolveLocked(name)
	if rerr == nil && name != AutoModel && !fellBack {
		if e.unavailable != "" {
			return shortlist{name: name, explicit: true}, nil // the load attempt answers model_unavailable with the reason
		}
		return shortlist{name: name, explicit: true}, need.CheckKind(e.spec.ID, kindLocked(e))
	}
	if rerr != nil && name != AutoModel && !m.cfg.FallbackToDefault {
		return shortlist{}, rerr
	}
	out := shortlist{}
	if rerr == nil && need.Accepts(kindLocked(e)) && (kindLocked(e) != "" || !need.strict()) && !need.Live {
		out.defaultFits, out.defaultID = true, e.spec.ID
	}
	out.ranked = m.rankedLocked(need)
	if d := m.needDefaultLocked(need); d != "" && !need.Live {
		out.ranked = slices.Insert(slices.DeleteFunc(out.ranked, func(id string) bool { return id == d }), 0, d)
	}
	return out, nil
}

// strict is true for needs that chat models cannot serve: a model of unknown kind is only taken for them
// when no model is known to fit, because the default model of a gateway is nearly always a chat model.
func (n Need) strict() bool { return !slices.Contains(n.Kinds, wire.KindChatModel) }

// rankedLocked lists the ids of the models that can serve need: ready ones of a known kind first, then
// the other known ones, then those whose kind is not known yet.
func (m *Manager) rankedLocked(need Need) []string {
	if need.Live {
		return m.rankedLiveLocked(need)
	}
	var ready, known, unknown []string
	for _, e := range m.entries {
		k := kindLocked(e)
		switch {
		case !need.Accepts(k) || e.unavailable != "":
		case k == "":
			unknown = append(unknown, e.spec.ID)
		case e.state == StateReady:
			ready = append(ready, e.spec.ID)
		default:
			known = append(known, e.spec.ID)
		}
	}
	return slices.Concat(ready, known, unknown)
}

// needDefaultLocked is the default model for a route: the default of the first kind the route accepts that has one.
func (m *Manager) needDefaultLocked(need Need) string {
	for _, kind := range need.Kinds {
		if id := m.defaultForKindLocked(kind); id != "" {
			return id
		}
	}
	return ""
}

// liveFits reports whether the entry may serve a live request: its capabilities say so or are not known yet.
func (n Need) liveFits(e *entry) bool {
	return !n.Live || e.modal == nil || e.modal.ServesLive()
}

// rankedLiveLocked lists the models that can serve a live need: a ready streaming model first, then a ready
// model that re-transcribes, then the ones that are not ready in the same order, then the ones whose
// capabilities are not known yet. Ties are broken by id so the choice is stable.
func (m *Manager) rankedLiveLocked(need Need) []string {
	const (
		unknownCaps = 4
		unknownKind = 5
	)
	type ranked struct {
		id   string
		rank int
	}
	var out []ranked
	for _, e := range m.entries {
		if !need.Accepts(kindLocked(e)) || e.unavailable != "" || !need.liveFits(e) {
			continue
		}
		rank := unknownCaps
		if kindLocked(e) == "" {
			rank = unknownKind
		} else if e.modal != nil {
			rank = 0
			if !e.modal.ASR.Live.Incremental {
				rank++
			}
			if e.state != StateReady {
				rank += 2
			}
		}
		out = append(out, ranked{e.spec.ID, rank})
	}
	slices.SortFunc(out, func(a, b ranked) int {
		if a.rank != b.rank {
			return a.rank - b.rank
		}
		return strings.Compare(a.id, b.id)
	})
	ids := make([]string, len(out))
	for i, r := range out {
		ids[i] = r.id
	}
	return ids
}
