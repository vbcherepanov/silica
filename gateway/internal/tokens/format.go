// Package tokens implements the credentials of the model API: the token format, the persistent
// store of managed tokens and the per-token enforcement.
package tokens

import (
	"crypto/rand"
	"crypto/sha256"
	"errors"
	"fmt"
	"hash/crc32"
	"math/big"
	"strings"
)

const (
	// Prefix starts every managed token.
	Prefix = "sk-silica-"

	secretBytes = 32
	bodyLen     = 43
	crcLen      = 6
	// Length is the length of a well-formed token.
	Length = len(Prefix) + bodyLen + crcLen

	base62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
)

var errEntropy = errors.New("read random bytes")

// Generate returns a new random token: the prefix, the base62 secret and a CRC-32 suffix.
func Generate() (string, error) {
	raw := make([]byte, secretBytes)
	if _, err := rand.Read(raw); err != nil {
		return "", fmt.Errorf("%w: %w", errEntropy, err)
	}
	body := encodeBase62(new(big.Int).SetBytes(raw), bodyLen)
	payload := Prefix + body
	return payload + encodeBase62(new(big.Int).SetUint64(uint64(crc32.ChecksumIEEE([]byte(payload)))), crcLen), nil
}

func encodeBase62(n *big.Int, width int) string {
	out := make([]byte, width)
	for i := range out {
		out[i] = base62[0]
	}
	base, rem := big.NewInt(int64(len(base62))), new(big.Int)
	for i := width - 1; i >= 0 && n.Sign() > 0; i-- {
		n.DivMod(n, base, rem)
		out[i] = base62[rem.Int64()]
	}
	return string(out)
}

// WellFormed reports whether s has the length, alphabet and checksum of a token. It does no lookup.
func WellFormed(s string) bool {
	if len(s) != Length || !strings.HasPrefix(s, Prefix) {
		return false
	}
	for i := len(Prefix); i < len(s); i++ {
		if strings.IndexByte(base62, s[i]) < 0 {
			return false
		}
	}
	payload := s[:len(s)-crcLen]
	want := encodeBase62(new(big.Int).SetUint64(uint64(crc32.ChecksumIEEE([]byte(payload)))), crcLen)
	return s[len(payload):] == want
}

// HasPrefix reports whether s claims to be a managed token.
func HasPrefix(s string) bool { return strings.HasPrefix(s, Prefix) }

// Digest is the SHA-256 of a secret, the only form in which it is stored.
type Digest = [sha256.Size]byte

// Hash returns the digest of a secret.
func Hash(secret string) Digest { return sha256.Sum256([]byte(secret)) }
