package openai

import (
	"bytes"
	"encoding/json"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Accepted reasoning_effort values, lower case. "off" is accepted as an alias of "none".
const (
	EffortNone    = "none"
	EffortMinimal = "minimal"
	EffortLow     = "low"
	EffortMedium  = "medium"
	EffortHigh    = "high"
	EffortXHigh   = "xhigh"
	effortOff     = "off"
)

// reasoningEffortValues lists the accepted values for error messages.
const reasoningEffortValues = "none, minimal, low, medium, high, xhigh (off is an alias of none)"

// Reasoning is the object form of the reasoning effort: {"reasoning": {"effort": "high"}}.
type Reasoning struct {
	Effort *string `json:"effort"`
	// MaxTokens is the raw reasoning.max_tokens, an alternative spelling of thinking_budget.
	MaxTokens json.RawMessage `json:"max_tokens"`
}

// NormalizeReasoningEffort validates the top-level reasoning_effort and the reasoning.effort alternative and
// returns the lower-case value to forward, "" when neither is set. Both set to different values is an error.
func NormalizeReasoningEffort(top *string, obj *Reasoning) (string, *Error) {
	var fromTop, fromObj string
	var err *Error
	if top != nil {
		if fromTop, err = normalizeEffort("reasoning_effort", *top); err != nil {
			return "", err
		}
	}
	if obj != nil && obj.Effort != nil {
		if fromObj, err = normalizeEffort("reasoning.effort", *obj.Effort); err != nil {
			return "", err
		}
	}
	if fromTop != "" && fromObj != "" && fromTop != fromObj {
		return "", BadRequest("reasoning_effort", "reasoning_effort %q and reasoning.effort %q disagree; send only one", fromTop, fromObj)
	}
	if fromTop != "" {
		return fromTop, nil
	}
	return fromObj, nil
}

func normalizeEffort(param, raw string) (string, *Error) {
	v := strings.ToLower(strings.TrimSpace(raw))
	switch v {
	case effortOff:
		return EffortNone, nil
	case EffortNone, EffortMinimal, EffortLow, EffortMedium, EffortHigh, EffortXHigh:
		return v, nil
	}
	return "", BadRequest(param, "%s %q is not supported; allowed values: %s", param, raw, reasoningEffortValues)
}

// NormalizeThinkingBudget validates the top-level thinking_budget and the reasoning.max_tokens alternative and
// returns the budget to forward, nil when neither is set. 0 is a valid budget. Both set to different values is
// an error.
func NormalizeThinkingBudget(top json.RawMessage, obj *Reasoning) (*wire.ThinkingBudget, *Error) {
	fromTop, err := parseBudget("thinking_budget", top)
	if err != nil {
		return nil, err
	}
	var fromObj *wire.ThinkingBudget
	if obj != nil {
		if fromObj, err = parseBudget("reasoning.max_tokens", obj.MaxTokens); err != nil {
			return nil, err
		}
	}
	if fromTop != nil && fromObj != nil && *fromTop != *fromObj {
		return nil, BadRequest("thinking_budget", "thinking_budget %s and reasoning.max_tokens %s disagree; send only one", *fromTop, *fromObj)
	}
	if fromTop != nil {
		return fromTop, nil
	}
	return fromObj, nil
}

// parseBudget reads one budget value: absent or null is unset; a non-negative JSON integer, "auto" or "off" is a
// budget; anything else is 400.
func parseBudget(param string, raw json.RawMessage) (*wire.ThinkingBudget, *Error) {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var v wire.ThinkingBudget
	if err := v.UnmarshalJSON(raw); err != nil {
		return nil, BadRequest(param, "%s must be a non-negative integer number of tokens, %q or %q", param, wire.ThinkingBudgetAutoWord, wire.ThinkingBudgetOffWord)
	}
	if !v.Valid() {
		return nil, BadRequest(param, "%s must not be negative", param)
	}
	return &v, nil
}
