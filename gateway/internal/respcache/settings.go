package respcache

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"strings"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
)

// StateFileName is the file next to the admin socket that keeps the settings changed through the admin API.
const StateFileName = "response_cache.json"

// Settings are the live settings of the cache.
type Settings struct {
	Enabled bool
	// Scope is config.ResponseCacheScopeShared or config.ResponseCacheScopeToken.
	Scope string
	// AllowSampled caches text requests that are not deterministic.
	AllowSampled  bool
	TTL           time.Duration
	MaxEntryBytes int64
	// MaxBytes is the cap of the cache; AutoBytes derives it from the free space of the volume.
	MaxBytes int64
	Kinds    map[Kind]bool
}

// KindEnabled reports whether the kind may be cached.
func (s Settings) KindEnabled(k Kind) bool { return s.Kinds[k] }

func (s Settings) clone() Settings {
	out := s
	out.Kinds = make(map[Kind]bool, len(s.Kinds))
	for k, v := range s.Kinds {
		out.Kinds[k] = v
	}
	return out
}

// Validate checks the invariants of the settings.
func (s Settings) Validate() error {
	switch {
	case s.Scope != config.ResponseCacheScopeShared && s.Scope != config.ResponseCacheScopeToken:
		return fmt.Errorf("scope must be %q or %q", config.ResponseCacheScopeShared, config.ResponseCacheScopeToken)
	case s.TTL <= 0:
		return errors.New("ttl must be positive")
	case s.MaxEntryBytes < 0:
		return errors.New("max_entry_bytes must not be negative")
	case s.MaxBytes == 0 || s.MaxBytes < AutoBytes:
		return errors.New("max_bytes must be a positive size or auto")
	}
	return nil
}

// AutoBytes is the max_bytes value that derives the cap from the free space of the volume.
const AutoBytes int64 = -1

// FromConfig builds the settings of a configuration.
func FromConfig(c config.ResponseCache) Settings {
	s := Settings{
		Enabled: c.Enabled, Scope: c.Scope, AllowSampled: c.AllowSampled, TTL: c.TTL, MaxEntryBytes: int64(c.MaxEntryBytes),
		MaxBytes: int64(c.MaxBytes),
		Kinds: map[Kind]bool{
			KindChat: c.Kinds.Chat, KindCompletions: c.Kinds.Completions, KindEmbeddings: c.Kinds.Embeddings, KindRerank: c.Kinds.Rerank,
			KindTranscriptions: c.Kinds.Transcriptions, KindSpeech: c.Kinds.Speech, KindImages: c.Kinds.Images, KindSeparations: c.Kinds.Separations,
		},
	}
	if c.MaxBytes == config.SizeAuto {
		s.MaxBytes = AutoBytes
	}
	return s
}

// Bytes is a size in a JSON body: a number of bytes, a size such as "10GiB", or "auto".
type Bytes int64

// UnmarshalJSON reads the three forms.
func (b *Bytes) UnmarshalJSON(raw []byte) error {
	raw = bytes.TrimSpace(raw)
	if len(raw) > 0 && raw[0] == '"' {
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			return err
		}
		if strings.EqualFold(strings.TrimSpace(s), config.AutoWord) {
			*b = Bytes(AutoBytes)
			return nil
		}
		v, err := config.ParseSize(s)
		if err != nil {
			return err
		}
		*b = Bytes(v)
		return nil
	}
	var n int64
	if err := json.Unmarshal(raw, &n); err != nil {
		return errors.New("a size is a number of bytes, a string such as \"10GiB\", or \"auto\"")
	}
	*b = Bytes(n)
	return nil
}

// MarshalJSON writes the number of bytes, or "auto".
func (b Bytes) MarshalJSON() ([]byte, error) {
	if int64(b) == AutoBytes {
		return json.Marshal(config.AutoWord)
	}
	return json.Marshal(int64(b))
}

// Patch is a change of the settings; a field that is absent keeps its value.
type Patch struct {
	Enabled       *bool           `json:"enabled,omitempty"`
	Scope         *string         `json:"scope,omitempty"`
	AllowSampled  *bool           `json:"allow_sampled,omitempty"`
	TTL           *string         `json:"ttl,omitempty"`
	MaxBytes      *Bytes          `json:"max_bytes,omitempty"`
	MaxEntryBytes *Bytes          `json:"max_entry_bytes,omitempty"`
	Kinds         map[string]bool `json:"kinds,omitempty"`
}

// Empty reports whether the patch changes nothing.
func (p Patch) Empty() bool {
	return p.Enabled == nil && p.Scope == nil && p.AllowSampled == nil && p.TTL == nil && p.MaxBytes == nil && p.MaxEntryBytes == nil && len(p.Kinds) == 0
}

// ParsePatch reads a request body strictly: unknown fields are an error.
func ParsePatch(raw []byte) (Patch, error) {
	var p Patch
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&p); err != nil {
		return p, fmt.Errorf("invalid settings: %w", err)
	}
	if dec.More() {
		return p, errors.New("invalid settings: unexpected data after the JSON document")
	}
	if p.Empty() {
		return p, errors.New("invalid settings: the body changes nothing")
	}
	return p, nil
}

// Apply returns the settings with the patch applied, validated.
func (s Settings) Apply(p Patch) (Settings, error) {
	out := s.clone()
	if p.Enabled != nil {
		out.Enabled = *p.Enabled
	}
	if p.Scope != nil {
		out.Scope = *p.Scope
	}
	if p.AllowSampled != nil {
		out.AllowSampled = *p.AllowSampled
	}
	if p.TTL != nil {
		d, err := time.ParseDuration(*p.TTL)
		if err != nil {
			return s, fmt.Errorf("ttl: %w", err)
		}
		out.TTL = d
	}
	if p.MaxBytes != nil {
		out.MaxBytes = int64(*p.MaxBytes)
	}
	if p.MaxEntryBytes != nil {
		out.MaxEntryBytes = int64(*p.MaxEntryBytes)
	}
	for name, on := range p.Kinds {
		k, ok := ParseKind(name)
		if !ok {
			return s, fmt.Errorf("kinds: %q is not a kind of response; use one of %v", name, AllKinds)
		}
		out.Kinds[k] = on
	}
	if err := out.Validate(); err != nil {
		return s, err
	}
	return out, nil
}

// merge overlays q on p: the later setting of a field wins.
func (p Patch) merge(q Patch) Patch {
	out := p
	if q.Enabled != nil {
		out.Enabled = q.Enabled
	}
	if q.Scope != nil {
		out.Scope = q.Scope
	}
	if q.AllowSampled != nil {
		out.AllowSampled = q.AllowSampled
	}
	if q.TTL != nil {
		out.TTL = q.TTL
	}
	if q.MaxBytes != nil {
		out.MaxBytes = q.MaxBytes
	}
	if q.MaxEntryBytes != nil {
		out.MaxEntryBytes = q.MaxEntryBytes
	}
	out.Kinds = make(map[string]bool, len(p.Kinds)+len(q.Kinds))
	for k, v := range p.Kinds {
		out.Kinds[k] = v
	}
	for k, v := range q.Kinds {
		out.Kinds[k] = v
	}
	return out
}

type stateFile struct {
	Version  int   `json:"version"`
	Settings Patch `json:"settings"`
}

const stateVersion = 1

// loadPatch reads the persisted overrides; a missing file is none, an unusable one is an error.
func loadPatch(path string) (Patch, error) {
	var st stateFile
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return Patch{}, nil
	}
	if err != nil {
		return Patch{}, err
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&st); err != nil {
		return Patch{}, err
	}
	if st.Version != stateVersion {
		return Patch{}, fmt.Errorf("unsupported state version %d", st.Version)
	}
	return st.Settings, nil
}

func savePatch(path string, p Patch) error {
	raw, err := json.MarshalIndent(stateFile{Version: stateVersion, Settings: p}, "", "  ")
	if err != nil {
		return fmt.Errorf("encode the response cache settings: %w", err)
	}
	return writeAtomic(path, raw)
}
