package respcache

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"hash"
	"math"
)

// KeySchemaVersion is hashed into every key; raising it orphans every stored answer.
const KeySchemaVersion = 1

// Key is the SHA-256 identity of a request; it is the only thing that appears in file names.
type Key [sha256.Size]byte

// String is the lower-case hex form.
func (k Key) String() string { return hex.EncodeToString(k[:]) }

// ParseKey reads the hex form.
func ParseKey(s string) (Key, bool) {
	var k Key
	raw, err := hex.DecodeString(s)
	if err != nil || len(raw) != len(k) {
		return k, false
	}
	copy(k[:], raw)
	return k, true
}

// Digest is the hash of the model-independent part of a request.
type Digest [sha256.Size]byte

// Field type tags of the canonical encoding.
const (
	tagString byte = 's'
	tagInt    byte = 'i'
	tagFloat  byte = 'f'
	tagBool   byte = 'b'
	tagNil    byte = 'n'
	tagJSON   byte = 'j'
	tagDigest byte = 'd'
)

// Builder writes the canonical encoding of a request: every field is name, type tag and length-prefixed value, in
// the order the caller adds them, hashed with SHA-256. The raw request body is never hashed: only normalised values.
type Builder struct {
	h   hash.Hash
	err error
	buf [binary.MaxVarintLen64]byte
}

// NewBuilder starts the encoding of a request of the given kind.
func NewBuilder(kind Kind) *Builder {
	b := &Builder{h: sha256.New()}
	b.Int("schema", KeySchemaVersion)
	b.Str("kind", string(kind))
	return b
}

func (b *Builder) uvarint(n uint64) {
	b.h.Write(b.buf[:binary.PutUvarint(b.buf[:], n)])
}

func (b *Builder) field(name string, tag byte) {
	b.uvarint(uint64(len(name)))
	b.h.Write([]byte(name))
	b.h.Write([]byte{tag})
}

func (b *Builder) value(p []byte) {
	b.uvarint(uint64(len(p)))
	b.h.Write(p)
}

// Str adds a string.
func (b *Builder) Str(name, v string) *Builder {
	b.field(name, tagString)
	b.uvarint(uint64(len(v)))
	b.h.Write([]byte(v))
	return b
}

// Strs adds a list of strings; the order is part of the key.
func (b *Builder) Strs(name string, v []string) *Builder {
	b.Int(name+"#", int64(len(v)))
	for _, s := range v {
		b.Str(name, s)
	}
	return b
}

// Int adds an integer.
func (b *Builder) Int(name string, v int64) *Builder {
	b.field(name, tagInt)
	b.uvarint(uint64(v))
	return b
}

// OptInt adds an integer that may be absent; absent and 0 differ.
func (b *Builder) OptInt(name string, v *int) *Builder {
	if v == nil {
		b.field(name, tagNil)
		return b
	}
	return b.Int(name, int64(*v))
}

// OptInt64 adds a 64-bit integer that may be absent.
func (b *Builder) OptInt64(name string, v *int64) *Builder {
	if v == nil {
		b.field(name, tagNil)
		return b
	}
	return b.Int(name, *v)
}

// Float adds a float by its bits.
func (b *Builder) Float(name string, v float64) *Builder {
	b.field(name, tagFloat)
	b.uvarint(math.Float64bits(v))
	return b
}

// OptFloat adds a float that may be absent.
func (b *Builder) OptFloat(name string, v *float64) *Builder {
	if v == nil {
		b.field(name, tagNil)
		return b
	}
	return b.Float(name, *v)
}

// Bool adds a boolean.
func (b *Builder) Bool(name string, v bool) *Builder {
	b.field(name, tagBool)
	if v {
		b.uvarint(1)
	} else {
		b.uvarint(0)
	}
	return b
}

// OptBool adds a boolean that may be absent.
func (b *Builder) OptBool(name string, v *bool) *Builder {
	if v == nil {
		b.field(name, tagNil)
		return b
	}
	return b.Bool(name, *v)
}

// Content adds the SHA-256 of a media file or any other large value; the bytes themselves are not kept.
func (b *Builder) Content(name string, data []byte) *Builder {
	sum := sha256.Sum256(data)
	b.field(name, tagDigest)
	b.value(sum[:])
	return b
}

// Digest adds a digest computed elsewhere.
func (b *Builder) Digest(name string, d Digest) *Builder {
	b.field(name, tagDigest)
	b.value(d[:])
	return b
}

// JSON adds a JSON document in canonical form (object keys sorted, insignificant white space dropped, numbers
// kept as written). An empty document counts as absent.
func (b *Builder) JSON(name string, raw []byte) *Builder {
	if len(bytes.TrimSpace(raw)) == 0 {
		b.field(name, tagNil)
		return b
	}
	canon, err := CanonicalJSON(raw)
	if err != nil {
		b.fail(fmt.Errorf("respcache: field %s: %w", name, err))
		return b
	}
	b.field(name, tagJSON)
	b.value(canon)
	return b
}

// Value adds any value that encodes to JSON, in canonical form; nil is absent.
func (b *Builder) Value(name string, v any) *Builder {
	raw, err := json.Marshal(v)
	if err != nil {
		b.fail(fmt.Errorf("respcache: field %s: %w", name, err))
		return b
	}
	if string(raw) == "null" {
		b.field(name, tagNil)
		return b
	}
	return b.JSON(name, raw)
}

func (b *Builder) fail(err error) {
	if b.err == nil {
		b.err = err
	}
}

// Sum finishes the encoding of the model-independent part of a request.
func (b *Builder) Sum() (Digest, error) {
	var d Digest
	if b.err != nil {
		return d, b.err
	}
	copy(d[:], b.h.Sum(nil))
	return d, nil
}

// CanonicalJSON re-encodes a JSON document with sorted object keys and no insignificant white space.
func CanonicalJSON(raw []byte) ([]byte, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	if dec.More() {
		return nil, fmt.Errorf("unexpected data after the JSON document")
	}
	var out bytes.Buffer
	enc := json.NewEncoder(&out)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(out.Bytes(), "\n"), nil
}

// ModelIdentity is what pins an answer to the model that produced it.
type ModelIdentity struct {
	// ID is the canonical model id.
	ID string
	// Fingerprint covers the model files, the gateway version and the engine version when known.
	Fingerprint string
	// Options is the canonical JSON of the per-model options that change the output.
	Options string
}

// Compose is the key of a request answered by one model; tokenID is hashed in only for the per-token scope.
func Compose(kind Kind, req Digest, m ModelIdentity, tokenID string) Key {
	h := sha256.New()
	b := &Builder{h: h}
	b.Int("schema", KeySchemaVersion)
	b.Str("kind", string(kind))
	b.Str("model", m.ID)
	b.Str("fingerprint", m.Fingerprint)
	b.Str("options", m.Options)
	b.Digest("request", req)
	b.Str("token", tokenID)
	var k Key
	copy(k[:], h.Sum(nil))
	return k
}
