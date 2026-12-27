package routing

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Errors of the store; the admin API maps them to HTTP statuses.
var (
	ErrNotFound = errors.New("routing rule not found")
	ErrReadOnly = errors.New("routing rule comes from the config file and is read-only")
	ErrTooMany  = errors.New("too many routing rules")
)

// Snapshot is an immutable rule set; readers never lock.
type Snapshot struct {
	Enabled bool
	rules   []*compiled
	byID    map[string]*compiled
	anyOn   bool
}

func newSnapshot(enabled bool, rules []*compiled) *Snapshot {
	s := &Snapshot{Enabled: enabled, rules: rules, byID: make(map[string]*compiled, len(rules))}
	for _, r := range rules {
		s.byID[r.id] = r
		s.anyOn = s.anyOn || r.enabled
	}
	return s
}

// Active reports whether any rule can fire.
func (s *Snapshot) Active() bool { return s.Enabled && s.anyOn }

// Store holds the rules, persists the API-created ones and swaps the set atomically.
type Store struct {
	path     string
	minDwell time.Duration
	log      *slog.Logger
	now      func() time.Time

	snap atomic.Pointer[Snapshot]

	mu    sync.Mutex // serializes writers
	stats map[string]*stats
}

type storedRule struct {
	ID string `json:"id"`
	Definition
}

type stateFile struct {
	Version int          `json:"version"`
	Enabled *bool        `json:"enabled"`
	Order   []string     `json:"order"`
	Rules   []storedRule `json:"rules"`
}

// OpenStore compiles the config rules and loads the state file. An invalid config rule is an
// error; a corrupt state file is set aside and ignored.
func OpenStore(set Settings, log *slog.Logger) (*Store, error) {
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	s := &Store{path: set.StateFile, minDwell: set.MinDwell, log: log, now: time.Now, stats: make(map[string]*stats)}
	var rules []*compiled
	for i, d := range set.Rules {
		id := s.uniqueSeedID(rules, d.Name)
		c, err := compile(id, SourceConfig, d, s.statsFor(id))
		if err != nil {
			return nil, prefixed(fmt.Sprintf("routing.rules[%d]", i), err)
		}
		rules = append(rules, c)
	}
	enabled := set.Enabled
	if st, ok := s.readState(rules); ok {
		for _, sr := range st.Rules {
			c, err := compile(sr.ID, SourceAPI, sr.Definition, s.statsFor(sr.ID))
			if err != nil {
				return nil, fmt.Errorf("compile stored rule %s: %w", sr.ID, err)
			}
			rules = append(rules, c)
		}
		rules = applyOrder(rules, st.Order)
		if st.Enabled != nil {
			enabled = *st.Enabled
		}
	}
	s.snap.Store(newSnapshot(enabled, rules))
	return s, nil
}

func prefixed(prefix string, err error) error {
	var ve *ValidationError
	if !errors.As(err, &ve) {
		return fmt.Errorf("%s: %w", prefix, err)
	}
	out := &ValidationError{}
	for _, f := range ve.Fields {
		out.Fields = append(out.Fields, FieldError{Path: prefix + "." + f.Path, Message: f.Message})
	}
	return out
}

func (s *Store) statsFor(id string) *stats {
	if st, ok := s.stats[id]; ok {
		return st
	}
	st := &stats{}
	s.stats[id] = st
	return st
}

func (s *Store) uniqueSeedID(existing []*compiled, name string) string {
	base := configIDPrefix + slug(name)
	id := base
	for n := 2; slices.ContainsFunc(existing, func(c *compiled) bool { return c.id == id }); n++ {
		id = fmt.Sprintf("%s-%d", base, n)
	}
	return id
}

func slug(name string) string {
	var b strings.Builder
	dash := true
	for _, r := range strings.ToLower(name) {
		switch {
		case r >= 'a' && r <= 'z', r >= '0' && r <= '9':
			b.WriteRune(r)
			dash = false
		case !dash:
			b.WriteByte('-')
			dash = true
		}
	}
	out := strings.Trim(b.String(), "-")
	if len(out) > maxSlugLen {
		out = strings.Trim(out[:maxSlugLen], "-")
	}
	if out == "" {
		return "rule"
	}
	return out
}

// readState loads the state file; false means "use the config alone".
func (s *Store) readState(seeds []*compiled) (stateFile, bool) {
	if s.path == "" {
		return stateFile{}, false
	}
	raw, err := os.ReadFile(s.path)
	if errors.Is(err, fs.ErrNotExist) {
		return stateFile{}, false
	}
	if err == nil {
		var st stateFile
		if err = decodeStrict(raw, &st); err == nil {
			err = checkState(st, seeds)
		}
		if err == nil {
			return st, true
		}
	}
	s.setAside(err)
	return stateFile{}, false
}

func decodeStrict(raw []byte, v any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return err
	}
	if dec.More() {
		return errors.New("trailing data after the JSON document")
	}
	return nil
}

func checkState(st stateFile, seeds []*compiled) error {
	if st.Version != stateVersion {
		return fmt.Errorf("unsupported state version %d", st.Version)
	}
	seen := make(map[string]bool)
	for _, c := range seeds {
		seen[c.id] = true
	}
	for _, r := range st.Rules {
		if r.ID == "" || seen[r.ID] {
			return fmt.Errorf("rule id %q is empty or duplicated", r.ID)
		}
		seen[r.ID] = true
		if _, err := compile(r.ID, SourceAPI, r.Definition, nil); err != nil {
			return fmt.Errorf("rule %s: %w", r.ID, err)
		}
	}
	if len(st.Rules)+len(seeds) > MaxRules {
		return ErrTooMany
	}
	return nil
}

func (s *Store) setAside(cause error) {
	aside := s.path + ".corrupt-" + s.now().UTC().Format(corruptTimeLayout)
	if err := os.Rename(s.path, aside); err != nil {
		s.log.Error("routing state file is unusable and could not be set aside, using the config rules only",
			slog.String("file", s.path), slog.String("cause", cause.Error()), slog.String("error", err.Error()))
		return
	}
	s.log.Error("routing state file is unusable, kept aside, using the config rules only",
		slog.String("file", s.path), slog.String("kept_as", aside), slog.String("cause", cause.Error()))
}

func applyOrder(rules []*compiled, order []string) []*compiled {
	byID := make(map[string]*compiled, len(rules))
	for _, r := range rules {
		byID[r.id] = r
	}
	out := make([]*compiled, 0, len(rules))
	for _, id := range order {
		if r, ok := byID[id]; ok {
			out = append(out, r)
			delete(byID, id)
		}
	}
	for _, r := range rules {
		if _, left := byID[r.id]; left {
			out = append(out, r)
		}
	}
	return out
}

// Snapshot returns the current rule set.
func (s *Store) Snapshot() *Snapshot { return s.snap.Load() }

// MinDwell is the anti-thrash window.
func (s *Store) MinDwell() time.Duration { return s.minDwell }

// View is the admin representation of the rules and their counters.
func (s *Store) View() RuleSet {
	snap := s.Snapshot()
	set := RuleSet{Enabled: snap.Enabled, MinDwellMS: s.minDwell.Milliseconds(), Rules: make([]Rule, 0, len(snap.rules))}
	for i, c := range snap.rules {
		set.Rules = append(set.Rules, c.view(i+1))
	}
	return set
}

func (c *compiled) view(priority int) Rule {
	r := Rule{
		ID: c.id, Name: c.def.Name, Enabled: c.enabled, Priority: priority, Source: c.source, When: c.def.When,
		Use: slices.Clone(c.def.Use), IfNotLoaded: c.mode, ResponseCache: c.def.ResponseCache, Matches: c.stats.matches.Load(),
	}
	if ns := c.stats.lastAt.Load(); ns != 0 {
		t := time.Unix(0, ns).UTC()
		r.LastMatchedAt = &t
	}
	return r
}

// Create appends a new API rule.
func (s *Store) Create(d Definition) (Rule, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	cur := s.Snapshot()
	if len(cur.rules) >= MaxRules {
		return Rule{}, fmt.Errorf("%w: the limit is %d", ErrTooMany, MaxRules)
	}
	id, err := s.newID(cur)
	if err != nil {
		return Rule{}, err
	}
	c, err := compile(id, SourceAPI, d, nil)
	if err != nil {
		return Rule{}, err
	}
	next := newSnapshot(cur.Enabled, append(slices.Clone(cur.rules), c))
	if err := s.commitLocked(next); err != nil {
		return Rule{}, err
	}
	s.stats[id] = c.stats
	return c.view(len(next.rules)), nil
}

func (s *Store) newID(cur *Snapshot) (string, error) {
	for range idCollisionTries {
		var b [idRandomBytes]byte
		if _, err := rand.Read(b[:]); err != nil {
			return "", fmt.Errorf("generate rule id: %w", err)
		}
		id := idPrefix + hex.EncodeToString(b[:])
		if _, taken := cur.byID[id]; !taken {
			return id, nil
		}
	}
	return "", errors.New("generate rule id: too many collisions")
}

// Update replaces an API rule.
func (s *Store) Update(id string, d Definition) (Rule, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	cur := s.Snapshot()
	old, err := s.editable(cur, id)
	if err != nil {
		return Rule{}, err
	}
	c, err := compile(id, SourceAPI, d, old.stats)
	if err != nil {
		return Rule{}, err
	}
	rules := slices.Clone(cur.rules)
	pos := slices.Index(rules, old)
	rules[pos] = c
	if err := s.commitLocked(newSnapshot(cur.Enabled, rules)); err != nil {
		return Rule{}, err
	}
	return c.view(pos + 1), nil
}

// Delete removes an API rule.
func (s *Store) Delete(id string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	cur := s.Snapshot()
	old, err := s.editable(cur, id)
	if err != nil {
		return err
	}
	rules := slices.DeleteFunc(slices.Clone(cur.rules), func(c *compiled) bool { return c == old })
	if err := s.commitLocked(newSnapshot(cur.Enabled, rules)); err != nil {
		return err
	}
	delete(s.stats, id)
	return nil
}

func (s *Store) editable(cur *Snapshot, id string) (*compiled, error) {
	c, ok := cur.byID[id]
	switch {
	case !ok:
		return nil, fmt.Errorf("%w: %q", ErrNotFound, id)
	case c.source == SourceConfig:
		return nil, fmt.Errorf("%w: %q", ErrReadOnly, id)
	}
	return c, nil
}

// Reorder sets the priority order; ids must list every rule exactly once.
func (s *Store) Reorder(ids []string) ([]Rule, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	cur := s.Snapshot()
	var ve ValidationError
	seen := make(map[string]bool, len(ids))
	rules := make([]*compiled, 0, len(ids))
	for i, id := range ids {
		c, ok := cur.byID[id]
		switch {
		case !ok:
			ve.Fields = append(ve.Fields, FieldError{Path: fmt.Sprintf("order[%d]", i), Message: fmt.Sprintf("unknown rule %q", id)})
		case seen[id]:
			ve.Fields = append(ve.Fields, FieldError{Path: fmt.Sprintf("order[%d]", i), Message: fmt.Sprintf("%q is listed twice", id)})
		default:
			rules = append(rules, c)
		}
		seen[id] = true
	}
	if len(ve.Fields) == 0 && len(rules) != len(cur.rules) {
		ve.Fields = append(ve.Fields, FieldError{Path: "order", Message: fmt.Sprintf("must list all %d rules, got %d", len(cur.rules), len(rules))})
	}
	if len(ve.Fields) > 0 {
		return nil, &ve
	}
	next := newSnapshot(cur.Enabled, rules)
	if err := s.commitLocked(next); err != nil {
		return nil, err
	}
	return s.View().Rules, nil
}

// SetEnabled flips the master switch.
func (s *Store) SetEnabled(on bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	cur := s.Snapshot()
	return s.commitLocked(newSnapshot(on, cur.rules))
}

// commitLocked persists the state of next and then publishes it.
func (s *Store) commitLocked(next *Snapshot) error {
	if err := s.persist(next); err != nil {
		return err
	}
	s.snap.Store(next)
	return nil
}

func (s *Store) persist(next *Snapshot) error {
	if s.path == "" {
		return nil
	}
	enabled := next.Enabled
	st := stateFile{Version: stateVersion, Enabled: &enabled, Order: make([]string, 0, len(next.rules)), Rules: []storedRule{}}
	for _, c := range next.rules {
		st.Order = append(st.Order, c.id)
		if c.source == SourceAPI {
			st.Rules = append(st.Rules, storedRule{ID: c.id, Definition: c.def})
		}
	}
	raw, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return fmt.Errorf("encode routing state: %w", err)
	}
	return writeFileAtomic(s.path, raw)
}

// writeFileAtomic writes through a temp file in the same directory and renames it into place.
func writeFileAtomic(path string, data []byte) (err error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, stateDirMode); err != nil {
		return fmt.Errorf("create routing state directory: %w", err)
	}
	tmp, err := os.CreateTemp(dir, ".routing-*.tmp")
	if err != nil {
		return fmt.Errorf("create routing state temp file: %w", err)
	}
	defer func() {
		if err != nil {
			if rmErr := os.Remove(tmp.Name()); rmErr != nil && !errors.Is(rmErr, fs.ErrNotExist) {
				err = errors.Join(err, rmErr)
			}
		}
	}()
	if err = tmp.Chmod(stateFileMode); err != nil {
		return errors.Join(fmt.Errorf("restrict routing state file: %w", err), tmp.Close())
	}
	if _, err = tmp.Write(data); err != nil {
		return errors.Join(fmt.Errorf("write routing state: %w", err), tmp.Close())
	}
	if err = tmp.Sync(); err != nil {
		return errors.Join(fmt.Errorf("sync routing state: %w", err), tmp.Close())
	}
	if err = tmp.Close(); err != nil {
		return fmt.Errorf("close routing state: %w", err)
	}
	if err = os.Rename(tmp.Name(), path); err != nil {
		return fmt.Errorf("replace routing state: %w", err)
	}
	return nil
}
