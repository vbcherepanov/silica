// Package respcache is the gateway-side response cache: an exact repeat of a request is answered from disk
// without loading the model. It holds the canonical key, the disk store, the service with its in-flight
// de-duplication and the model fingerprint; the API layer decides what is cacheable and replays the results.
package respcache

import (
	"errors"
	"fmt"
	"strings"
)

// Kind is the kind of endpoint a cached answer belongs to.
type Kind string

// The endpoint kinds. Translations share the transcriptions switch.
const (
	KindChat           Kind = "chat"
	KindCompletions    Kind = "completions"
	KindEmbeddings     Kind = "embeddings"
	KindRerank         Kind = "rerank"
	KindTranscriptions Kind = "transcriptions"
	KindSpeech         Kind = "speech"
	KindImages         Kind = "images"
	KindSeparations    Kind = "separations"
)

// AllKinds lists every kind in a stable order.
var AllKinds = []Kind{KindChat, KindCompletions, KindEmbeddings, KindRerank, KindTranscriptions, KindSpeech, KindImages, KindSeparations}

// Valid reports whether k is a known kind.
func (k Kind) Valid() bool {
	for _, v := range AllKinds {
		if v == k {
			return true
		}
	}
	return false
}

// ParseKind reads a kind name.
func ParseKind(s string) (Kind, bool) {
	k := Kind(strings.ToLower(strings.TrimSpace(s)))
	return k, k.Valid()
}

// Results of a lookup, as the metric and the stats name them.
const (
	ResultHit            = "hit"
	ResultMiss           = "miss"
	ResultStored         = "stored"
	ResultBypass         = "bypass"
	ResultInflightShared = "inflight_shared"
)

// Reasons an entry leaves the cache.
const (
	EvictSize    = "size"
	EvictTTL     = "ttl"
	EvictSpace   = "space"
	EvictCleared = "cleared"
	EvictCorrupt = "corrupt"
)

// Mode is what the X-Silica-Cache request header asks for.
type Mode int

// Request modes.
const (
	ModeDefault Mode = iota
	// ModeNoStore neither reads nor writes the cache.
	ModeNoStore
	// ModeRefresh skips the lookup and stores the new answer.
	ModeRefresh
)

// Header is the request and response header of the cache.
const Header = "X-Silica-Cache"

// Values of the header.
const (
	HeaderHit     = "hit"
	HeaderStored  = "stored"
	HeaderNoStore = "no-store"
	HeaderRefresh = "refresh"
)

// ErrUnknownMode is a request header value that is not one of the modes.
var ErrUnknownMode = errors.New("unknown cache mode")

// ParseMode reads the request header value: empty is the default mode, an unknown value is an error naming the
// allowed ones.
func ParseMode(v string) (Mode, error) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "":
		return ModeDefault, nil
	case HeaderNoStore:
		return ModeNoStore, nil
	case HeaderRefresh:
		return ModeRefresh, nil
	}
	return ModeDefault, fmt.Errorf("%w %q: use %s or %s, or omit the header", ErrUnknownMode, v, HeaderNoStore, HeaderRefresh)
}
