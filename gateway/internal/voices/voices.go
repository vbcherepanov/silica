// Package voices stores the reference samples of cloned voices: files in a private directory, an index
// that says who owns which, and the quotas that keep one token from filling the disk.
package voices

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sync"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/media"
)

const (
	dirMode   = 0o700
	fileMode  = 0o600
	indexName = "index.json"
	idPrefix  = "voice_"
	idBytes   = 12
	// MaxNameLen is the longest voice name.
	MaxNameLen = 64
	// MaxReferenceTextChars is the longest transcript of a sample.
	MaxReferenceTextChars = 2000
)

var (
	nameRe = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)
	fileRe = regexp.MustCompile(`^v-[0-9a-f]{32}\.[a-z0-9]{1,5}$`)
)

// Errors of the store; every one maps to a precise HTTP answer.
var (
	ErrBadName     = errors.New("voice names use letters, digits, dot, dash and underscore, at most 64 characters")
	ErrExists      = errors.New("a voice with this name already exists")
	ErrNotFound    = errors.New("voice not found")
	ErrQuotaCount  = errors.New("too many stored voices for this token")
	ErrQuotaBytes  = errors.New("the stored voices of this token would exceed their size quota")
	ErrSampleBig   = errors.New("the sample is larger than the sample size limit")
	ErrSampleLong  = errors.New("the sample is longer than the sample duration limit")
	ErrNotAudio    = errors.New("the sample is not a recognised audio file")
	ErrEmptySample = errors.New("the sample is empty")
	ErrRefText     = errors.New("reference text is too long")
)

// Limits are the quotas of the store.
type Limits struct {
	// MaxPerOwner is how many voices one token may keep; 0 means no limit.
	MaxPerOwner int
	// MaxBytesPerOwner caps the sample bytes one token may keep; 0 means no limit.
	MaxBytesPerOwner int64
	// MaxSampleBytes caps one sample; 0 means no limit.
	MaxSampleBytes int64
	// MaxSampleSeconds caps a sample whose duration the header states; 0 means no limit.
	MaxSampleSeconds float64
}

// Voice is a stored reference sample. Owner is the id of the token that created it; empty means shared
// (created through the admin socket) and visible to everyone.
type Voice struct {
	ID            string    `json:"id"`
	Name          string    `json:"name"`
	Owner         string    `json:"owner"`
	OwnerLabel    string    `json:"owner_label"`
	Format        string    `json:"format"`
	Bytes         int64     `json:"bytes"`
	Seconds       float64   `json:"seconds"`
	ReferenceText string    `json:"reference_text"`
	CreatedAt     time.Time `json:"created_at"`
	File          string    `json:"file"`
}

// Shared reports whether every token may use the voice.
func (v Voice) Shared() bool { return v.Owner == "" }

// Store keeps voices on disk.
type Store struct {
	dir string
	lim Limits
	log *slog.Logger
	now func() time.Time

	mu     sync.Mutex
	voices []Voice
}

// Open creates dir (0700) and loads the index. Files the index does not know are removed, so a crash
// between writing a sample and recording it leaves nothing behind.
func Open(dir string, lim Limits, log *slog.Logger) (*Store, error) {
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	if err := os.MkdirAll(dir, dirMode); err != nil {
		return nil, fmt.Errorf("create voices directory: %w", err)
	}
	if err := os.Chmod(dir, dirMode); err != nil {
		return nil, fmt.Errorf("secure voices directory: %w", err)
	}
	s := &Store{dir: dir, lim: lim, log: log, now: time.Now}
	if err := s.load(); err != nil {
		return nil, err
	}
	s.sweep()
	return s, nil
}

func (s *Store) load() error {
	data, err := os.ReadFile(filepath.Join(s.dir, indexName))
	switch {
	case errors.Is(err, os.ErrNotExist):
		return nil
	case err != nil:
		return fmt.Errorf("read voices index: %w", err)
	}
	if err := json.Unmarshal(data, &s.voices); err != nil {
		return fmt.Errorf("voices index is corrupt: %w", err)
	}
	s.voices = slices.DeleteFunc(s.voices, func(v Voice) bool { return !fileRe.MatchString(v.File) })
	return nil
}

func (s *Store) sweep() {
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return
	}
	known := map[string]bool{indexName: true}
	for _, v := range s.voices {
		known[v.File] = true
	}
	for _, e := range entries {
		if !known[e.Name()] && fileRe.MatchString(e.Name()) {
			if err := os.Remove(filepath.Join(s.dir, e.Name())); err != nil {
				s.log.Warn("remove orphan voice sample", slog.String("error", err.Error()))
			}
		}
	}
}

func (s *Store) saveLocked() error {
	data, err := json.MarshalIndent(s.voices, "", " ")
	if err != nil {
		return fmt.Errorf("encode voices index: %w", err)
	}
	tmp, err := os.CreateTemp(s.dir, ".index-*")
	if err != nil {
		return fmt.Errorf("write voices index: %w", err)
	}
	defer func() { _ = os.Remove(tmp.Name()) }() // gone after a successful rename; a leftover otherwise
	if err := tmp.Chmod(fileMode); err != nil {
		return errors.Join(err, tmp.Close())
	}
	if _, err := tmp.Write(data); err != nil {
		return errors.Join(err, tmp.Close())
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), filepath.Join(s.dir, indexName))
}

// Create stores a sample for owner (empty = shared). label is the token label, for the audit log.
func (s *Store) Create(owner, label, name string, sample []byte, refText string) (Voice, error) {
	if name == "" || len(name) > MaxNameLen || !nameRe.MatchString(name) {
		return Voice{}, ErrBadName
	}
	if len([]rune(refText)) > MaxReferenceTextChars {
		return Voice{}, ErrRefText
	}
	format, seconds, err := Inspect(sample)
	if err != nil {
		return Voice{}, err
	}
	if s.lim.MaxSampleBytes > 0 && int64(len(sample)) > s.lim.MaxSampleBytes {
		return Voice{}, ErrSampleBig
	}
	if s.lim.MaxSampleSeconds > 0 && seconds > s.lim.MaxSampleSeconds {
		return Voice{}, ErrSampleLong
	}
	file, err := randomName(format)
	if err != nil {
		return Voice{}, err
	}
	id, err := randomID()
	if err != nil {
		return Voice{}, err
	}
	v := Voice{ID: id, Name: name, Owner: owner, OwnerLabel: label, Format: format, Bytes: int64(len(sample)), Seconds: seconds,
		ReferenceText: refText, CreatedAt: s.now().UTC(), File: file}

	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.admitLocked(v); err != nil {
		return Voice{}, err
	}
	if err := writeSample(filepath.Join(s.dir, file), sample); err != nil {
		return Voice{}, err
	}
	s.voices = append(s.voices, v)
	if err := s.saveLocked(); err != nil {
		s.voices = s.voices[:len(s.voices)-1]
		return Voice{}, errors.Join(err, os.Remove(filepath.Join(s.dir, file)))
	}
	s.log.Info("voice created", slog.String("voice", v.Name), slog.String("voice_id", v.ID), slog.String("token", label),
		slog.String("token_id", owner), slog.Bool("shared", v.Shared()), slog.Int64("bytes", v.Bytes), slog.Float64("seconds", v.Seconds))
	return v, nil
}

func (s *Store) admitLocked(v Voice) error {
	var count int
	var bytes int64
	for _, o := range s.voices {
		if o.Owner != v.Owner {
			continue
		}
		if o.Name == v.Name {
			return ErrExists
		}
		count++
		bytes += o.Bytes
	}
	switch {
	case s.lim.MaxPerOwner > 0 && count >= s.lim.MaxPerOwner:
		return ErrQuotaCount
	case s.lim.MaxBytesPerOwner > 0 && bytes+v.Bytes > s.lim.MaxBytesPerOwner:
		return ErrQuotaBytes
	}
	return nil
}

func writeSample(path string, data []byte) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, fileMode)
	if err != nil {
		return fmt.Errorf("store voice sample: %w", err)
	}
	if _, err := f.Write(data); err != nil {
		return errors.Join(fmt.Errorf("store voice sample: %w", err), f.Close(), os.Remove(path))
	}
	return f.Close()
}

// Inspect validates a sample by its content and returns its container and, when the header states it,
// its duration in seconds (0 otherwise).
func Inspect(sample []byte) (format string, seconds float64, err error) {
	if len(sample) == 0 {
		return "", 0, ErrEmptySample
	}
	format, err = media.SniffAudio(sample)
	if err != nil {
		return "", 0, ErrNotAudio
	}
	seconds, _ = media.AudioSeconds(sample, format)
	return format, seconds, nil
}

// List returns the voices viewer may use: its own and the shared ones. all lists every voice (admin).
func (s *Store) List(viewer string, all bool) []Voice {
	s.mu.Lock()
	defer s.mu.Unlock()
	var out []Voice
	for _, v := range s.voices {
		if all || v.Owner == viewer || v.Shared() {
			out = append(out, v)
		}
	}
	return out
}

// Resolve finds the voice a request names (by name or id) among those viewer may use; the viewer's own
// voices win over shared ones of the same name.
func (s *Store) Resolve(viewer, ref string) (Voice, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	var shared *Voice
	for i, v := range s.voices {
		if v.Name != ref && v.ID != ref {
			continue
		}
		switch {
		case v.Owner == viewer && viewer != "":
			return v, true
		case v.Shared():
			shared = &s.voices[i]
		}
	}
	if shared != nil {
		return *shared, true
	}
	return Voice{}, false
}

// Get returns one voice by id or name when viewer may see it; an id wins over a name, the viewer's own
// voice over a shared one of the same name.
func (s *Store) Get(viewer, ref string, all bool) (Voice, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if i := s.findLocked(viewer, ref, all, false); i >= 0 {
		return s.voices[i], nil
	}
	return Voice{}, ErrNotFound
}

// findLocked is the index of the voice ref (id or name) names among those viewer may see (all: every voice;
// ownOnly: only the viewer's own, unless all), or -1.
func (s *Store) findLocked(viewer, ref string, all, ownOnly bool) int {
	visible := func(v Voice) bool {
		switch {
		case all:
			return true
		case ownOnly:
			return v.Owner == viewer
		}
		return v.Owner == viewer || v.Shared()
	}
	if i := slices.IndexFunc(s.voices, func(v Voice) bool { return v.ID == ref && visible(v) }); i >= 0 {
		return i
	}
	named := func(v Voice) bool { return v.Name == ref && visible(v) }
	if i := slices.IndexFunc(s.voices, func(v Voice) bool { return named(v) && v.Owner == viewer && viewer != "" }); i >= 0 {
		return i
	}
	return slices.IndexFunc(s.voices, named)
}

// Read returns the sample bytes of a voice of the store.
func (s *Store) Read(v Voice) ([]byte, error) {
	if !fileRe.MatchString(v.File) {
		return nil, ErrNotFound
	}
	data, err := os.ReadFile(filepath.Join(s.dir, v.File))
	if err != nil {
		return nil, fmt.Errorf("read voice sample: %w", err)
	}
	return data, nil
}

// Delete removes a voice by id or name. A token deletes its own voices only; admin (the admin socket) any.
func (s *Store) Delete(viewer, ref string, admin bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	i := s.findLocked(viewer, ref, admin, true)
	if i < 0 {
		return ErrNotFound
	}
	v := s.voices[i]
	s.voices = slices.Delete(slices.Clone(s.voices), i, i+1)
	if err := s.saveLocked(); err != nil {
		s.voices = slices.Insert(s.voices, i, v)
		return err
	}
	if err := os.Remove(filepath.Join(s.dir, v.File)); err != nil && !errors.Is(err, os.ErrNotExist) {
		s.log.Warn("remove voice sample", slog.String("error", err.Error()))
	}
	s.log.Info("voice deleted", slog.String("voice", v.Name), slog.String("voice_id", v.ID), slog.String("token_id", viewer), slog.Bool("admin", admin))
	return nil
}

func randomName(format string) (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", fmt.Errorf("random voice file name: %w", err)
	}
	return "v-" + hex.EncodeToString(b[:]) + "." + format, nil
}

func randomID() (string, error) {
	var b [idBytes]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", fmt.Errorf("random voice id: %w", err)
	}
	return idPrefix + hex.EncodeToString(b[:]), nil
}
