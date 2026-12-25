package wire

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// TokenStepAutoWord is the spelling of a token count the engine derives itself.
const TokenStepAutoWord = "auto"

// TokenStep is a token count of the vision options vision_prefill_tokens and vision_checkpoint_tokens: a number
// the engine uses as given, or TokenStepAuto. The zero value (and a nil pointer) is "not set here": a default
// from another layer of the configuration applies, and with none the engine derives the value.
type TokenStep int

// TokenStepAuto asks for the engine's own value although another layer of the configuration names a number.
// Nothing is passed to the engine for it: an engine reads a missing option as auto, and one that predates the
// word keeps its fixed default.
const TokenStepAuto TokenStep = math.MinInt

// Explicit reports whether t is a number the user set (0 included only where 0 is a value, which the caller
// tells by the pointer it holds).
func (t TokenStep) Explicit() bool { return t != 0 && t != TokenStepAuto }

// ParseTokenStep parses `auto` or a whole number; the range is the caller's to check.
func ParseTokenStep(s string) (TokenStep, error) {
	v := strings.TrimSpace(s)
	if strings.EqualFold(v, TokenStepAutoWord) {
		return TokenStepAuto, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil || TokenStep(n) == TokenStepAuto {
		return 0, fmt.Errorf("invalid token count %q: want %s or a whole number", s, TokenStepAutoWord)
	}
	return TokenStep(n), nil
}

// UnmarshalText reads the YAML and flag spelling.
func (t *TokenStep) UnmarshalText(text []byte) error {
	v, err := ParseTokenStep(string(text))
	if err != nil {
		return err
	}
	*t = v
	return nil
}

// Set implements flag.Value.
func (t *TokenStep) Set(v string) error { return t.UnmarshalText([]byte(v)) }

func (t *TokenStep) String() string {
	switch {
	case t == nil:
		return ""
	case *t == TokenStepAuto:
		return TokenStepAutoWord
	}
	return strconv.Itoa(int(*t))
}
