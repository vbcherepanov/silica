// Package spec holds the declarative form of routing rules shared by the configuration and the router.
package spec

import (
	"fmt"
	"time"
)

// DefaultMinDwell is the default anti-thrash window.
const DefaultMinDwell = time.Minute

// Range is an inclusive numeric interval; either bound may be absent.
type Range struct {
	Min *int64 `json:"min,omitempty" yaml:"min,omitempty"`
	Max *int64 `json:"max,omitempty" yaml:"max,omitempty"`
}

// TimeWindow limits a rule to weekdays and a daily window in one time zone.
type TimeWindow struct {
	Weekdays []string `json:"weekdays,omitempty" yaml:"weekdays,omitempty"`
	From     string   `json:"from,omitempty" yaml:"from,omitempty"`
	To       string   `json:"to,omitempty" yaml:"to,omitempty"`
	Timezone string   `json:"timezone,omitempty" yaml:"timezone,omitempty"`
}

// When lists the conditions of a rule; every present condition must hold.
type When struct {
	RequestedModel       []string    `json:"requested_model,omitempty" yaml:"requested_model,omitempty"`
	Route                string      `json:"route,omitempty" yaml:"route,omitempty"`
	Client               []string    `json:"client,omitempty" yaml:"client,omitempty"`
	PromptChars          *Range      `json:"prompt_chars,omitempty" yaml:"prompt_chars,omitempty"`
	PromptTokens         *Range      `json:"prompt_tokens,omitempty" yaml:"prompt_tokens,omitempty"`
	MaxTokens            *Range      `json:"max_tokens,omitempty" yaml:"max_tokens,omitempty"`
	HasTools             *bool       `json:"has_tools,omitempty" yaml:"has_tools,omitempty"`
	HasImages            *bool       `json:"has_images,omitempty" yaml:"has_images,omitempty"`
	JSONOutput           *bool       `json:"json_output,omitempty" yaml:"json_output,omitempty"`
	Stream               *bool       `json:"stream,omitempty" yaml:"stream,omitempty"`
	TextMatches          string      `json:"text_matches,omitempty" yaml:"text_matches,omitempty"`
	Time                 *TimeWindow `json:"time,omitempty" yaml:"time,omitempty"`
	ActiveRequests       *Range      `json:"active_requests,omitempty" yaml:"active_requests,omitempty"`
	AvailableMemoryBytes *Range      `json:"available_memory_bytes,omitempty" yaml:"available_memory_bytes,omitempty"`
	LoadedModel          []string    `json:"loaded_model,omitempty" yaml:"loaded_model,omitempty"`
}

// ResponseCache overrides the response cache settings for the requests a rule matched; an absent field keeps the
// global value.
type ResponseCache struct {
	Enabled      *bool `json:"enabled,omitempty" yaml:"enabled,omitempty"`
	AllowSampled *bool `json:"allow_sampled,omitempty" yaml:"allow_sampled,omitempty"`
	// TTL is a Go duration such as "24h".
	TTL string `json:"ttl,omitempty" yaml:"ttl,omitempty"`
}

// Definition is the editable part of a rule (request body, config seed, stored form).
type Definition struct {
	Name          string         `json:"name" yaml:"name"`
	Enabled       *bool          `json:"enabled,omitempty" yaml:"enabled,omitempty"`
	When          When           `json:"when" yaml:"when"`
	Use           []string       `json:"use" yaml:"use"`
	IfNotLoaded   string         `json:"if_not_loaded,omitempty" yaml:"if_not_loaded,omitempty"`
	ResponseCache *ResponseCache `json:"response_cache,omitempty" yaml:"response_cache,omitempty"`
}

// Settings is the routing: section of the configuration.
type Settings struct {
	Enabled   bool          `yaml:"enabled"`
	MinDwell  time.Duration `yaml:"min_dwell"`
	StateFile string        `yaml:"state_file"`
	Rules     []Definition  `yaml:"rules"`
}

// DefaultSettings are the settings of a configuration that has no routing: section.
func DefaultSettings() Settings { return Settings{Enabled: true, MinDwell: DefaultMinDwell} }

// Contains reports whether v is inside the bounds.
func (r Range) Contains(v int64) bool {
	return (r.Min == nil || v >= *r.Min) && (r.Max == nil || v <= *r.Max)
}

// String is the human form of the bounds.
func (r Range) String() string {
	switch {
	case r.Min != nil && r.Max != nil:
		return fmt.Sprintf("%d..%d", *r.Min, *r.Max)
	case r.Min != nil:
		return fmt.Sprintf(">= %d", *r.Min)
	default:
		return fmt.Sprintf("<= %d", *r.Max)
	}
}
