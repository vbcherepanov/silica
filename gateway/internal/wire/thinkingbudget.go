package wire

import (
	"bytes"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// The words a thinking budget takes in place of a number of tokens.
const (
	ThinkingBudgetAutoWord = "auto"
	ThinkingBudgetOffWord  = "off"
)

// ThinkingBudget is the reasoning budget of a request or of a model: a number of tokens (0 closes the thinking
// block at once), ThinkingBudgetAuto or ThinkingBudgetOff. A nil pointer is "not set here": another layer of
// the configuration applies, and with none the engine's default (auto) does.
type ThinkingBudget int

const (
	// ThinkingBudgetAuto lets the engine derive the budget from what the request may generate.
	ThinkingBudgetAuto ThinkingBudget = math.MinInt
	// ThinkingBudgetOff lifts the budget: the model reasons for as long as it wants.
	ThinkingBudgetOff ThinkingBudget = math.MinInt + 1
)

// Word returns the spelling of a budget that is not a number, "" for a number.
func (b ThinkingBudget) Word() string {
	switch b {
	case ThinkingBudgetAuto:
		return ThinkingBudgetAutoWord
	case ThinkingBudgetOff:
		return ThinkingBudgetOffWord
	}
	return ""
}

// Valid reports whether b is a word or a number of tokens that is not negative.
func (b ThinkingBudget) Valid() bool { return b.Word() != "" || b >= 0 }

func (b ThinkingBudget) String() string {
	if w := b.Word(); w != "" {
		return w
	}
	return strconv.Itoa(int(b))
}

// ParseThinkingBudget parses auto, off or a whole number; a negative number is the caller's to refuse, so that
// it can name the field.
func ParseThinkingBudget(s string) (ThinkingBudget, error) {
	v := strings.TrimSpace(s)
	switch {
	case strings.EqualFold(v, ThinkingBudgetAutoWord):
		return ThinkingBudgetAuto, nil
	case strings.EqualFold(v, ThinkingBudgetOffWord):
		return ThinkingBudgetOff, nil
	}
	n, err := strconv.Atoi(v)
	if err != nil || ThinkingBudget(n).Word() != "" {
		return 0, fmt.Errorf("invalid thinking budget %q: want %s, %s or a whole number of tokens", s, ThinkingBudgetAutoWord, ThinkingBudgetOffWord)
	}
	return ThinkingBudget(n), nil
}

// UnmarshalText reads the YAML and flag spelling.
func (b *ThinkingBudget) UnmarshalText(text []byte) error {
	v, err := ParseThinkingBudget(string(text))
	if err != nil {
		return err
	}
	*b = v
	return nil
}

// Set implements flag.Value.
func (b *ThinkingBudget) Set(v string) error { return b.UnmarshalText([]byte(v)) }

// MarshalJSON writes a number of tokens as a JSON number and a word as a JSON string, as the engine reads them.
func (b ThinkingBudget) MarshalJSON() ([]byte, error) {
	if w := b.Word(); w != "" {
		return strconv.AppendQuote(nil, w), nil
	}
	return strconv.AppendInt(nil, int64(b), 10), nil
}

// UnmarshalJSON reads a JSON integer or one of the words as a JSON string; a number in a string is refused.
func (b *ThinkingBudget) UnmarshalJSON(raw []byte) error {
	raw = bytes.TrimSpace(raw)
	if len(raw) > 0 && raw[0] == '"' {
		word, err := strconv.Unquote(string(raw))
		if err != nil {
			return fmt.Errorf("invalid thinking budget %s", raw)
		}
		v, err := ParseThinkingBudget(word)
		if err != nil || v.Word() == "" {
			return fmt.Errorf("invalid thinking budget %s: a string must be %s or %s", raw, ThinkingBudgetAutoWord, ThinkingBudgetOffWord)
		}
		*b = v
		return nil
	}
	if len(raw) > 0 && raw[0] == '+' {
		return fmt.Errorf("invalid thinking budget %s", raw)
	}
	n, err := strconv.Atoi(string(raw))
	if err != nil || ThinkingBudget(n).Word() != "" {
		return fmt.Errorf("invalid thinking budget %s: want a whole number of tokens", raw)
	}
	*b = ThinkingBudget(n)
	return nil
}
