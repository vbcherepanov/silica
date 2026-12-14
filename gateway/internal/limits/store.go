// Package limits keeps the runtime override layer of memory and per-model limits: its store
// (limits.json), validation and the service that applies changes to the model manager.
package limits

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

const (
	// FileName is the state file next to the admin socket.
	FileName       = "limits.json"
	stateVersion   = 1
	stateDirMode   = 0o700
	stateFileMode  = 0o600
	corruptTimeFmt = "20060102T150405Z"
)

// GlobalOverride is the runtime layer above memory.* ; nil means "not overridden".
type GlobalOverride struct {
	MemoryLimit      *int64   `json:"memory_limit_bytes,omitempty"`
	Utilization      *float64 `json:"utilization,omitempty"`
	SwapLimit        *int64   `json:"swap_limit_bytes,omitempty"`
	RequireAvailable *bool    `json:"require_available,omitempty"`
}

// Empty reports whether nothing is overridden.
func (g GlobalOverride) Empty() bool {
	return g.MemoryLimit == nil && g.Utilization == nil && g.SwapLimit == nil && g.RequireAvailable == nil
}

// Overrides is the content of limits.json.
type Overrides struct {
	Global GlobalOverride                  `json:"global"`
	Models map[string]models.ModelOverride `json:"models"`
}

type stateFile struct {
	Version int                             `json:"version"`
	Global  GlobalOverride                  `json:"global"`
	Models  map[string]models.ModelOverride `json:"models"`
}

// Store persists Overrides; it is safe for concurrent use.
type Store struct {
	path string
	log  *slog.Logger
	now  func() time.Time

	mu  sync.Mutex
	cur Overrides
}

// OpenStore loads path ("" keeps the overrides in memory only). A file that cannot be decoded
// strictly is moved aside and the store starts empty.
func OpenStore(path string, log *slog.Logger) *Store {
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	s := &Store{path: path, log: log, now: time.Now, cur: Overrides{Models: map[string]models.ModelOverride{}}}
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
		s.cur = Overrides{Models: map[string]models.ModelOverride{}}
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
		return errors.New("unexpected data after the JSON document")
	}
	if st.Version != stateVersion {
		return fmt.Errorf("unsupported state version %d", st.Version)
	}
	if st.Models == nil {
		st.Models = map[string]models.ModelOverride{}
	}
	s.cur = Overrides{Global: st.Global, Models: st.Models}
	return nil
}

func (s *Store) setAside(cause error) {
	aside := s.path + ".corrupt-" + s.now().UTC().Format(corruptTimeFmt)
	if err := os.Rename(s.path, aside); err != nil {
		s.log.Error("limits file is unusable and could not be set aside, starting without overrides",
			slog.String("file", s.path), slog.String("cause", cause.Error()), slog.String("error", err.Error()))
		return
	}
	s.log.Error("limits file is unusable, kept aside, starting without overrides",
		slog.String("file", s.path), slog.String("kept_as", aside), slog.String("cause", cause.Error()))
}

// Snapshot returns a deep copy of the current overrides.
func (s *Store) Snapshot() Overrides {
	s.mu.Lock()
	defer s.mu.Unlock()
	return clone(s.cur)
}

func clone(o Overrides) Overrides {
	out := Overrides{Global: cloneGlobal(o.Global), Models: make(map[string]models.ModelOverride, len(o.Models))}
	for id, m := range o.Models {
		out.Models[id] = cloneModel(m)
	}
	return out
}

func cloneGlobal(g GlobalOverride) GlobalOverride {
	return GlobalOverride{MemoryLimit: copyPtr(g.MemoryLimit), Utilization: copyPtr(g.Utilization), SwapLimit: copyPtr(g.SwapLimit), RequireAvailable: copyPtr(g.RequireAvailable)}
}

func cloneModel(m models.ModelOverride) models.ModelOverride {
	return models.ModelOverride{KVBudget: copyPtr(m.KVBudget), MaxNumSeqs: copyPtr(m.MaxNumSeqs), MaxModelLen: copyPtr(m.MaxModelLen), MemoryCap: copyPtr(m.MemoryCap)}
}

func copyPtr[T any](p *T) *T {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}

// SetGlobal replaces the global override and persists it; on a write error nothing changes.
func (s *Store) SetGlobal(g GlobalOverride) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	next := clone(s.cur)
	next.Global = cloneGlobal(g)
	return s.commitLocked(next)
}

// SetModel replaces the override of one model (an empty one removes it) and persists it.
func (s *Store) SetModel(id string, m models.ModelOverride) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	next := clone(s.cur)
	if m.Empty() {
		delete(next.Models, id)
	} else {
		next.Models[id] = cloneModel(m)
	}
	return s.commitLocked(next)
}

func (s *Store) commitLocked(next Overrides) error {
	if err := s.persist(next); err != nil {
		return err
	}
	s.cur = next
	return nil
}

func (s *Store) persist(o Overrides) error {
	if s.path == "" {
		return nil
	}
	raw, err := json.MarshalIndent(stateFile{Version: stateVersion, Global: o.Global, Models: o.Models}, "", "  ")
	if err != nil {
		return fmt.Errorf("encode limits: %w", err)
	}
	return writeFileAtomic(s.path, raw)
}

func writeFileAtomic(path string, data []byte) (err error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, stateDirMode); err != nil {
		return fmt.Errorf("create limits state directory: %w", err)
	}
	tmp, err := os.CreateTemp(dir, ".limits-*.tmp")
	if err != nil {
		return fmt.Errorf("create limits temp file: %w", err)
	}
	defer func() {
		if err != nil {
			if rmErr := os.Remove(tmp.Name()); rmErr != nil && !errors.Is(rmErr, fs.ErrNotExist) {
				err = errors.Join(err, rmErr)
			}
		}
	}()
	if err = tmp.Chmod(stateFileMode); err != nil {
		return errors.Join(fmt.Errorf("restrict limits file: %w", err), tmp.Close())
	}
	if _, err = tmp.Write(data); err != nil {
		return errors.Join(fmt.Errorf("write limits: %w", err), tmp.Close())
	}
	if err = tmp.Sync(); err != nil {
		return errors.Join(fmt.Errorf("sync limits: %w", err), tmp.Close())
	}
	if err = tmp.Close(); err != nil {
		return fmt.Errorf("close limits: %w", err)
	}
	if err = os.Rename(tmp.Name(), path); err != nil {
		return fmt.Errorf("replace limits: %w", err)
	}
	return nil
}
