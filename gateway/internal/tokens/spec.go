package tokens

import (
	"fmt"
	"net/netip"
	"strconv"
	"strings"
	"time"
)

const (
	// MaxLabelLen is the longest accepted label.
	MaxLabelLen = 64
	// MaxTokens caps the managed tokens.
	MaxTokens = 1000
	// MaxOverlap is the longest rotation overlap.
	MaxOverlap = 24 * time.Hour

	hoursPerDay = 24
	// MaxDays bounds a duration given in days; far below the overflow of time.Duration (about 106751 days).
	MaxDays = 36500
)

// Spec is what a client asks for when creating a token.
type Spec struct {
	Label       string   `json:"label"`
	Models      []string `json:"models"`
	ExpiresIn   string   `json:"expires_in"`
	RatePerMin  int      `json:"rate_per_min"`
	MaxParallel int      `json:"max_parallel"`
	CIDRs       []string `json:"cidrs"`
}

// FieldError names one invalid field.
type FieldError struct {
	Path    string `json:"path"`
	Message string `json:"message"`
}

// ValidationError lists every invalid field of a Spec.
type ValidationError struct{ Fields []FieldError }

func (e *ValidationError) Error() string {
	parts := make([]string, 0, len(e.Fields))
	for _, f := range e.Fields {
		parts = append(parts, f.Path+": "+f.Message)
	}
	return "invalid token: " + strings.Join(parts, "; ")
}

// ParseDuration reads a Go duration or a number of days ("90d").
func ParseDuration(s string) (time.Duration, error) {
	if days, ok := strings.CutSuffix(s, "d"); ok {
		n, err := strconv.Atoi(days)
		if err != nil || n < 0 {
			return 0, fmt.Errorf("%q is not a number of days", s)
		}
		if n > MaxDays {
			return 0, fmt.Errorf("%q is too long: at most %d days", s, MaxDays)
		}
		return time.Duration(n) * hoursPerDay * time.Hour, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil {
		return 0, fmt.Errorf("%q is not a duration such as 90d, 12h or 30m", s)
	}
	return d, nil
}

// Validate checks the spec; known, when not nil, tells whether a model id or alias exists.
func (s Spec) Validate(known func(model string) bool) error {
	var ve ValidationError
	add := func(path, msg string, args ...any) {
		ve.Fields = append(ve.Fields, FieldError{Path: path, Message: fmt.Sprintf(msg, args...)})
	}
	if l := strings.TrimSpace(s.Label); l == "" || len(l) > MaxLabelLen {
		add("label", "must be 1 to %d characters", MaxLabelLen)
	}
	for i, m := range s.Models {
		if m == "" || (known != nil && !known(m)) {
			add(fmt.Sprintf("models[%d]", i), "%q is not a known model id or alias", m)
		}
	}
	if s.ExpiresIn != "" {
		if d, err := ParseDuration(s.ExpiresIn); err != nil {
			add("expires_in", "%v", err)
		} else if d <= 0 {
			add("expires_in", "must be positive")
		}
	}
	if s.RatePerMin < 0 {
		add("rate_per_min", "must not be negative")
	}
	if s.MaxParallel < 0 {
		add("max_parallel", "must not be negative")
	}
	for i, c := range s.CIDRs {
		if _, err := ParseCIDR(c); err != nil {
			add(fmt.Sprintf("cidrs[%d]", i), "%v", err)
		}
	}
	if len(ve.Fields) > 0 {
		return &ve
	}
	return nil
}

// ParseCIDR reads a CIDR block or a single address.
func ParseCIDR(raw string) (netip.Prefix, error) {
	raw = strings.TrimSpace(raw)
	if p, err := netip.ParsePrefix(raw); err == nil {
		return p.Masked(), nil
	}
	a, err := netip.ParseAddr(raw)
	if err != nil {
		return netip.Prefix{}, fmt.Errorf("%q is not a CIDR block or an IP address", raw)
	}
	a = a.Unmap()
	return netip.PrefixFrom(a, a.BitLen()), nil
}
