package tokens

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"net/netip"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"
)

const (
	stateVersion     = 1
	idPrefix         = "tk_"
	idBytes          = 5
	lastUsedInterval = time.Minute
	stateDirMode     = 0o700
	stateFileMode    = 0o600
	corruptTimeFmt   = "20060102T150405Z"

	// FileName is the state file inside the state directory.
	FileName = "tokens.json"

	// Token states shown by the admin API.
	StateActive  = "active"
	StateExpired = "expired"
	StateRevoked = "revoked"
)

// Errors of the store; the admin API maps them to HTTP statuses.
var (
	ErrNotFound = errors.New("token not found")
	ErrRevoked  = errors.New("token is revoked")
	ErrTooMany  = errors.New("too many tokens")
	ErrOverlap  = errors.New("overlap is longer than 24h or negative")
)

// Token is the persisted form of a managed token. Only the SHA-256 of the secret is kept.
type Token struct {
	ID             string     `json:"id"`
	Label          string     `json:"label"`
	SecretSHA256   string     `json:"secret_sha256"`
	Models         []string   `json:"models"`
	RatePerMin     int        `json:"rate_per_min"`
	MaxParallel    int        `json:"max_parallel"`
	CIDRs          []string   `json:"cidrs"`
	CreatedAt      time.Time  `json:"created_at"`
	ExpiresAt      *time.Time `json:"expires_at"`
	LastUsedAt     *time.Time `json:"last_used_at"`
	Revoked        bool       `json:"revoked"`
	PreviousSHA256 string     `json:"previous_sha256,omitempty"`
	PreviousUntil  *time.Time `json:"previous_until,omitempty"`
}

// Info is the admin representation of a token: no secret, no hash.
type Info struct {
	ID                 string     `json:"id"`
	Label              string     `json:"label"`
	Source             string     `json:"source"`
	Models             []string   `json:"models"`
	RatePerMin         int        `json:"rate_per_min"`
	MaxParallel        int        `json:"max_parallel"`
	CIDRs              []string   `json:"cidrs"`
	CreatedAt          time.Time  `json:"created_at"`
	ExpiresAt          *time.Time `json:"expires_at"`
	LastUsedAt         *time.Time `json:"last_used_at"`
	Revoked            bool       `json:"revoked"`
	State              string     `json:"state"`
	PreviousValidUntil *time.Time `json:"previous_valid_until"`
}

// SourceManaged marks tokens created at run time.
const SourceManaged = "managed"

type stateFile struct {
	Version int     `json:"version"`
	Tokens  []Token `json:"tokens"`
}

type record struct {
	Token
	prefixes []netip.Prefix
	hash     Digest
	prevHash Digest
	hasPrev  bool
}

type hit struct {
	rec      *record
	previous bool
}

// Match is what a successful lookup of a secret returns.
type Match struct {
	ID          string
	Label       string
	Models      []string
	RatePerMin  int
	MaxParallel int
	Prefixes    []netip.Prefix
	ExpiresAt   *time.Time
	Revoked     bool
}

// Store holds the managed tokens and persists them.
type Store struct {
	path string
	log  *slog.Logger
	now  func() time.Time

	mu          sync.Mutex
	list        []*record
	byID        map[string]*record
	byHash      map[Digest]hit
	lastPersist time.Time
	dirty       bool
}

// OpenStore loads path ("" keeps the tokens in memory only). A file that cannot be read as a
// valid token set is moved aside and the store starts empty.
func OpenStore(path string, log *slog.Logger) *Store {
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	s := &Store{path: path, log: log, now: time.Now, byID: map[string]*record{}, byHash: map[Digest]hit{}}
	s.lastPersist = s.now()
	if path == "" {
		return s
	}
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return s
	}
	if err == nil {
		err = s.load(raw)
	}
	if err != nil {
		s.setAside(err)
		s.list, s.byID, s.byHash = nil, map[string]*record{}, map[Digest]hit{}
	}
	return s
}

func (s *Store) load(raw []byte) error {
	var st stateFile
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&st); err != nil {
		return err
	}
	if dec.More() {
		return errors.New("trailing data after the JSON document")
	}
	if st.Version != stateVersion {
		return fmt.Errorf("unsupported state version %d", st.Version)
	}
	if len(st.Tokens) > MaxTokens {
		return ErrTooMany
	}
	for _, t := range st.Tokens {
		rec, err := newRecord(t)
		if err != nil {
			return fmt.Errorf("token %q: %w", t.ID, err)
		}
		if _, dup := s.byID[rec.ID]; dup {
			return fmt.Errorf("token id %q is duplicated", rec.ID)
		}
		if err := s.index(rec); err != nil {
			return err
		}
	}
	return nil
}

func newRecord(t Token) (*record, error) {
	rec := &record{Token: t}
	if t.ID == "" || strings.TrimSpace(t.Label) == "" || len(t.Label) > MaxLabelLen {
		return nil, errors.New("id or label is empty or too long")
	}
	h, err := parseDigest(t.SecretSHA256)
	if err != nil {
		return nil, fmt.Errorf("secret_sha256: %w", err)
	}
	rec.hash = h
	if t.PreviousSHA256 != "" {
		if rec.prevHash, err = parseDigest(t.PreviousSHA256); err != nil {
			return nil, fmt.Errorf("previous_sha256: %w", err)
		}
		rec.hasPrev = true
	}
	for _, c := range t.CIDRs {
		p, err := ParseCIDR(c)
		if err != nil {
			return nil, err
		}
		rec.prefixes = append(rec.prefixes, p)
	}
	if t.RatePerMin < 0 || t.MaxParallel < 0 {
		return nil, errors.New("limits must not be negative")
	}
	return rec, nil
}

func parseDigest(s string) (Digest, error) {
	var d Digest
	raw, err := hex.DecodeString(s)
	if err != nil || len(raw) != len(d) {
		return d, errors.New("must be 64 hex characters")
	}
	copy(d[:], raw)
	return d, nil
}

// index adds rec to every lookup table; the caller holds mu (or is the constructor).
func (s *Store) index(rec *record) error {
	if _, dup := s.byHash[rec.hash]; dup {
		return fmt.Errorf("token %s: secret hash is not unique", rec.ID)
	}
	s.byHash[rec.hash] = hit{rec: rec}
	if rec.hasPrev {
		if _, dup := s.byHash[rec.prevHash]; dup {
			return fmt.Errorf("token %s: previous secret hash is not unique", rec.ID)
		}
		s.byHash[rec.prevHash] = hit{rec: rec, previous: true}
	}
	s.list = append(s.list, rec)
	s.byID[rec.ID] = rec
	return nil
}

func (s *Store) setAside(cause error) {
	aside := s.path + ".corrupt-" + s.now().UTC().Format(corruptTimeFmt)
	if err := os.Rename(s.path, aside); err != nil {
		s.log.Error("token file is unusable and could not be set aside, starting without managed tokens",
			slog.String("file", s.path), slog.String("cause", cause.Error()), slog.String("error", err.Error()))
		return
	}
	s.log.Error("token file is unusable, kept aside, starting without managed tokens",
		slog.String("file", s.path), slog.String("kept_as", aside), slog.String("cause", cause.Error()))
}

func newID() (string, error) {
	var b [idBytes]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", fmt.Errorf("%w: %w", errEntropy, err)
	}
	return idPrefix + hex.EncodeToString(b[:]), nil
}

// Create adds a token and returns its secret, which is never available again.
func (s *Store) Create(spec Spec) (secret string, info Info, err error) {
	if err := spec.Validate(nil); err != nil {
		return "", Info{}, err
	}
	secret, err = Generate()
	if err != nil {
		return "", Info{}, err
	}
	id, err := newID()
	if err != nil {
		return "", Info{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.list) >= MaxTokens {
		return "", Info{}, ErrTooMany
	}
	now := s.now()
	digest := Hash(secret)
	t := Token{
		ID: id, Label: strings.TrimSpace(spec.Label), SecretSHA256: hex.EncodeToString(digest[:]),
		Models: nonNil(spec.Models), RatePerMin: spec.RatePerMin, MaxParallel: spec.MaxParallel,
		CIDRs: nonNil(spec.CIDRs), CreatedAt: now.UTC(),
	}
	if spec.ExpiresIn != "" {
		d, _ := ParseDuration(spec.ExpiresIn) // validated above
		exp := now.Add(d).UTC()
		t.ExpiresAt = &exp
	}
	rec, err := newRecord(t)
	if err != nil {
		return "", Info{}, err
	}
	if err := s.index(rec); err != nil {
		return "", Info{}, err
	}
	if err := s.persistLocked(now); err != nil {
		s.unindex(rec)
		return "", Info{}, err
	}
	return secret, s.infoLocked(rec, now), nil
}

func nonNil(in []string) []string {
	if in == nil {
		return []string{}
	}
	return slices.Clone(in)
}

func (s *Store) unindex(rec *record) {
	delete(s.byHash, rec.hash)
	if rec.hasPrev {
		delete(s.byHash, rec.prevHash)
	}
	delete(s.byID, rec.ID)
	s.list = slices.DeleteFunc(s.list, func(r *record) bool { return r == rec })
}

// Revoke disables a token for good; revoking twice is not an error.
func (s *Store) Revoke(id string) (Info, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rec, ok := s.byID[id]
	if !ok {
		return Info{}, ErrNotFound
	}
	now := s.now()
	if !rec.Revoked {
		prev := rec.Token
		rec.Revoked = true
		if err := s.persistLocked(now); err != nil {
			rec.Token = prev
			return Info{}, err
		}
	}
	return s.infoLocked(rec, now), nil
}

// Rotate replaces the secret of a token. The old secret keeps working for overlap (0 = not at all).
func (s *Store) Rotate(id string, overlap time.Duration) (secret string, info Info, err error) {
	if overlap < 0 || overlap > MaxOverlap {
		return "", Info{}, ErrOverlap
	}
	secret, err = Generate()
	if err != nil {
		return "", Info{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	rec, ok := s.byID[id]
	if !ok {
		return "", Info{}, ErrNotFound
	}
	if rec.Revoked {
		return "", Info{}, ErrRevoked
	}
	now := s.now()
	saved, savedHash, savedPrev, savedHas := rec.Token, rec.hash, rec.prevHash, rec.hasPrev
	s.dropHashes(rec)
	digest := Hash(secret)
	rec.hash, rec.SecretSHA256 = digest, hex.EncodeToString(digest[:])
	rec.hasPrev, rec.PreviousSHA256, rec.PreviousUntil = false, "", nil
	if overlap > 0 {
		until := now.Add(overlap)
		if rec.ExpiresAt != nil && rec.ExpiresAt.Before(until) {
			until = *rec.ExpiresAt
		}
		u := until.UTC()
		rec.prevHash, rec.hasPrev, rec.PreviousSHA256, rec.PreviousUntil = savedHash, true, saved.SecretSHA256, &u
	}
	s.byHash[rec.hash] = hit{rec: rec}
	if rec.hasPrev {
		s.byHash[rec.prevHash] = hit{rec: rec, previous: true}
	}
	if err := s.persistLocked(now); err != nil {
		s.dropHashes(rec)
		rec.Token, rec.hash, rec.prevHash, rec.hasPrev = saved, savedHash, savedPrev, savedHas
		s.byHash[rec.hash] = hit{rec: rec}
		if rec.hasPrev {
			s.byHash[rec.prevHash] = hit{rec: rec, previous: true}
		}
		return "", Info{}, err
	}
	return secret, s.infoLocked(rec, now), nil
}

func (s *Store) dropHashes(rec *record) {
	delete(s.byHash, rec.hash)
	if rec.hasPrev {
		delete(s.byHash, rec.prevHash)
	}
}

// Lookup finds the token a secret digest belongs to. A secret that was replaced by a rotation is
// found only while its overlap lasts.
func (s *Store) Lookup(d Digest) (Match, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	h, ok := s.byHash[d]
	if !ok {
		return Match{}, false
	}
	rec := h.rec
	if h.previous && (rec.PreviousUntil == nil || !s.now().Before(*rec.PreviousUntil)) {
		return Match{}, false
	}
	return Match{
		ID: rec.ID, Label: rec.Label, Models: rec.Models, RatePerMin: rec.RatePerMin, MaxParallel: rec.MaxParallel,
		Prefixes: rec.prefixes, ExpiresAt: rec.ExpiresAt, Revoked: rec.Revoked,
	}, true
}

// Touch records a use of the token; the file is rewritten at most once a minute.
func (s *Store) Touch(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rec, ok := s.byID[id]
	if !ok {
		return
	}
	now := s.now().UTC()
	rec.LastUsedAt = &now
	s.dirty = true
	if now.Sub(s.lastPersist) >= lastUsedInterval {
		if err := s.persistLocked(now); err != nil {
			s.log.Warn("persist token last-used times", slog.String("error", err.Error()))
		}
	}
}

// Close writes pending last-used times.
func (s *Store) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.dirty {
		return nil
	}
	return s.persistLocked(s.now())
}

// List returns every managed token, oldest first.
func (s *Store) List() []Info {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	out := make([]Info, 0, len(s.list))
	for _, r := range s.list {
		out = append(out, s.infoLocked(r, now))
	}
	return out
}

// Get returns one token.
func (s *Store) Get(id string) (Info, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rec, ok := s.byID[id]
	if !ok {
		return Info{}, ErrNotFound
	}
	return s.infoLocked(rec, s.now()), nil
}

// Counts returns the number of managed tokens and how many of them can authenticate now.
func (s *Store) Counts() (total, usable int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	for _, r := range s.list {
		if stateOf(r, now) == StateActive {
			usable++
		}
	}
	return len(s.list), usable
}

func stateOf(r *record, now time.Time) string {
	switch {
	case r.Revoked:
		return StateRevoked
	case r.ExpiresAt != nil && !now.Before(*r.ExpiresAt):
		return StateExpired
	}
	return StateActive
}

func (s *Store) infoLocked(r *record, now time.Time) Info {
	info := Info{
		ID: r.ID, Label: r.Label, Source: SourceManaged, Models: slices.Clone(r.Models), RatePerMin: r.RatePerMin,
		MaxParallel: r.MaxParallel, CIDRs: slices.Clone(r.CIDRs), CreatedAt: r.CreatedAt, ExpiresAt: r.ExpiresAt,
		LastUsedAt: r.LastUsedAt, Revoked: r.Revoked, State: stateOf(r, now),
	}
	if r.hasPrev && r.PreviousUntil != nil && now.Before(*r.PreviousUntil) {
		info.PreviousValidUntil = r.PreviousUntil
	}
	return info
}

func (s *Store) persistLocked(now time.Time) error {
	if s.path == "" {
		s.dirty, s.lastPersist = false, now
		return nil
	}
	st := stateFile{Version: stateVersion, Tokens: make([]Token, 0, len(s.list))}
	for _, r := range s.list {
		st.Tokens = append(st.Tokens, r.Token)
	}
	raw, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return fmt.Errorf("encode tokens: %w", err)
	}
	if err := writeFileAtomic(s.path, raw); err != nil {
		return err
	}
	s.dirty, s.lastPersist = false, now
	return nil
}

func writeFileAtomic(path string, data []byte) (err error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, stateDirMode); err != nil {
		return fmt.Errorf("create token state directory: %w", err)
	}
	tmp, err := os.CreateTemp(dir, ".tokens-*.tmp")
	if err != nil {
		return fmt.Errorf("create token temp file: %w", err)
	}
	defer func() {
		if err != nil {
			if rmErr := os.Remove(tmp.Name()); rmErr != nil && !errors.Is(rmErr, fs.ErrNotExist) {
				err = errors.Join(err, rmErr)
			}
		}
	}()
	if err = tmp.Chmod(stateFileMode); err != nil {
		return errors.Join(fmt.Errorf("restrict token file: %w", err), tmp.Close())
	}
	if _, err = tmp.Write(data); err != nil {
		return errors.Join(fmt.Errorf("write tokens: %w", err), tmp.Close())
	}
	if err = tmp.Sync(); err != nil {
		return errors.Join(fmt.Errorf("sync tokens: %w", err), tmp.Close())
	}
	if err = tmp.Close(); err != nil {
		return fmt.Errorf("close token temp file: %w", err)
	}
	if err = os.Rename(tmp.Name(), path); err != nil {
		return fmt.Errorf("replace token file: %w", err)
	}
	return nil
}
