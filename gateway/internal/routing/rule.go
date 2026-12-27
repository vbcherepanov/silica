// Package routing picks the model of a generation request from user-defined rules.
package routing

import (
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/routing/spec"
)

// Rule sources.
const (
	SourceConfig = "config"
	SourceAPI    = "api"
)

// Behaviour of a rule when its candidates are not loaded.
const (
	ModeLoad         = "load"
	ModePreferLoaded = "prefer_loaded"
	ModeLoadedOnly   = "loaded_only"
)

// Routes a rule can be limited to.
const (
	RouteChat       = "chat"
	RouteCompletion = "completion"
)

// Limits of a rule definition.
const (
	MaxRules          = 100
	MaxNameLen        = 80
	MaxUse            = 16
	MaxNameListLen    = 64
	MaxModelNameLen   = 256
	MaxLabelLen       = 64
	MaxPatternBytes   = 512
	MaxMatchChars     = 8192
	CharsPerToken     = 4
	DefaultMinDwell   = spec.DefaultMinDwell
	idRandomBytes     = 3
	idPrefix          = "r-"
	configIDPrefix    = "cfg-"
	stateVersion      = 1
	stateFileMode     = 0o600
	stateDirMode      = 0o700
	timeLayoutClock   = "15:04"
	minutesPerHour    = 60
	maxSlugLen        = 40
	idCollisionTries  = 16
	corruptTimeLayout = "20060102T150405Z"
)

// Aliases of the declarative types, see package spec.
type (
	Range      = spec.Range
	TimeWindow = spec.TimeWindow
	When       = spec.When
	Definition = spec.Definition
	// ResponseCache is the response cache override of a rule.
	ResponseCache = spec.ResponseCache
	Settings      = spec.Settings
)

// DefaultSettings are the settings of a configuration that has no routing: section.
func DefaultSettings() Settings { return spec.DefaultSettings() }

// Input is a Definition as sent to the admin API; the read-only fields of a Rule may be echoed back.
type Input struct {
	Definition
	ID            string     `json:"id,omitempty"`
	Priority      int        `json:"priority,omitempty"`
	Source        string     `json:"source,omitempty"`
	Matches       int64      `json:"matches,omitempty"`
	LastMatchedAt *time.Time `json:"last_matched_at,omitempty"`
}

// Rule is a rule as shown by the admin API.
type Rule struct {
	ID          string   `json:"id"`
	Name        string   `json:"name"`
	Enabled     bool     `json:"enabled"`
	Priority    int      `json:"priority"`
	Source      string   `json:"source"`
	When        When     `json:"when"`
	Use         []string `json:"use"`
	IfNotLoaded string   `json:"if_not_loaded"`
	// ResponseCache is the rule's override of the response cache settings; nil when it has none.
	ResponseCache *ResponseCache `json:"response_cache,omitempty"`
	Matches       int64          `json:"matches"`
	LastMatchedAt *time.Time     `json:"last_matched_at"`
}

// RuleSet is GET /admin/api/routing.
type RuleSet struct {
	Enabled    bool   `json:"enabled"`
	MinDwellMS int64  `json:"min_dwell_ms"`
	Rules      []Rule `json:"rules"`
}

// FieldError is one validation problem with the path of the offending field.
type FieldError struct {
	Path    string `json:"path"`
	Message string `json:"message"`
}

// ValidationError lists every problem found in a definition.
type ValidationError struct {
	Fields []FieldError
}

func (e *ValidationError) Error() string {
	if len(e.Fields) == 0 {
		return "invalid routing rule"
	}
	msg := e.Fields[0].Path + ": " + e.Fields[0].Message
	if n := len(e.Fields) - 1; n > 0 {
		msg += " (and more problems)"
	}
	return msg
}
