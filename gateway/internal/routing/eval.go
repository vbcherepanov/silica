package routing

import (
	"fmt"
	"regexp"
	"slices"
	"time"
)

// Condition names, in the order the explainer reports the first failure.
const (
	CondEnabled        = "enabled"
	CondRoutingEnabled = "routing_enabled"
	CondRequestedModel = "requested_model"
	CondRoute          = "route"
	CondClient         = "client"
	CondPromptChars    = "prompt_chars"
	CondPromptTokens   = "prompt_tokens"
	CondMaxTokens      = "max_tokens"
	CondHasTools       = "has_tools"
	CondHasImages      = "has_images"
	CondJSONOutput     = "json_output"
	CondStream         = "stream"
	CondTextMatches    = "text_matches"
	CondTime           = "time"
	CondActive         = "active_requests"
	CondAvailable      = "available_memory_bytes"
	CondLoadedModel    = "loaded_model"
)

// Env is what the rules may look at besides the request. Functions are called at most once per
// evaluation and only when some rule needs them.
type Env struct {
	Now time.Time
	// Active is the number of other requests in flight.
	Active int
	// Available returns the memory a new process could get; ok is false when it cannot be read.
	Available func() (bytes int64, ok bool)
	// Loaded returns the ids of ready models.
	Loaded func() []string
}

// evalCtx caches the lazy parts of Env for one evaluation.
type evalCtx struct {
	facts Facts
	env   Env

	availDone bool
	avail     int64
	availOK   bool
	loadedSet map[string]bool
}

func newEvalCtx(f Facts, e Env) *evalCtx { return &evalCtx{facts: f, env: e} }

func (c *evalCtx) available() (int64, bool) {
	if !c.availDone {
		c.availDone = true
		if c.env.Available != nil {
			c.avail, c.availOK = c.env.Available()
		}
	}
	return c.avail, c.availOK
}

func (c *evalCtx) loaded() map[string]bool {
	if c.loadedSet == nil {
		c.loadedSet = make(map[string]bool)
		if c.env.Loaded != nil {
			for _, id := range c.env.Loaded() {
				c.loadedSet[id] = true
			}
		}
	}
	return c.loadedSet
}

type condition struct {
	name string
	test func(*evalCtx) (bool, string)
}

func rangeCond(name string, r Range, value func(*evalCtx) (int64, bool, string)) condition {
	return condition{name: name, test: func(c *evalCtx) (bool, string) {
		v, ok, note := value(c)
		if !ok {
			return false, name + " is unknown" + note
		}
		if r.Contains(v) {
			return true, ""
		}
		return false, fmt.Sprintf("%s %d%s is outside %s", name, v, note, r)
	}}
}

func boolCond(name string, want bool, got func(Facts) bool) condition {
	return condition{name: name, test: func(c *evalCtx) (bool, string) {
		if g := got(c.facts); g != want {
			return false, fmt.Sprintf("%s is %t, the rule needs %t", name, g, want)
		}
		return true, ""
	}}
}

func anyOf(name string, want []string, got func(*evalCtx) []string, match func(pattern, value string) bool) condition {
	return condition{name: name, test: func(c *evalCtx) (bool, string) {
		vals := got(c)
		for _, w := range want {
			for _, v := range vals {
				if match(w, v) {
					return true, ""
				}
			}
		}
		return false, fmt.Sprintf("%s %q is not in %v", name, vals, want)
	}}
}

func exact(a, b string) bool { return a == b }

func compileConditions(w When, re *regexp.Regexp, tw *timeCond) []condition {
	var out []condition
	if len(w.RequestedModel) > 0 {
		out = append(out, anyOf(CondRequestedModel, w.RequestedModel, func(c *evalCtx) []string { return []string{c.facts.RequestedModel} }, globMatch))
	}
	if w.Route != "" {
		out = append(out, anyOf(CondRoute, []string{w.Route}, func(c *evalCtx) []string { return []string{c.facts.Route} }, exact))
	}
	if len(w.Client) > 0 {
		out = append(out, anyOf(CondClient, w.Client, func(c *evalCtx) []string {
			if c.facts.Client == "" {
				return nil
			}
			return []string{c.facts.Client}
		}, exact))
	}
	if w.PromptChars != nil {
		out = append(out, rangeCond(CondPromptChars, *w.PromptChars, func(c *evalCtx) (int64, bool, string) { return int64(c.facts.PromptChars), true, "" }))
	}
	if w.PromptTokens != nil {
		out = append(out, rangeCond(CondPromptTokens, *w.PromptTokens, func(c *evalCtx) (int64, bool, string) {
			note := ""
			if c.facts.PromptTokensEstimate {
				note = " (estimated)"
			}
			return int64(c.facts.PromptTokens), true, note
		}))
	}
	if w.MaxTokens != nil {
		out = append(out, rangeCond(CondMaxTokens, *w.MaxTokens, func(c *evalCtx) (int64, bool, string) {
			if c.facts.MaxTokens == nil {
				return 0, false, " (the request sets no limit)"
			}
			return int64(*c.facts.MaxTokens), true, ""
		}))
	}
	out = appendBool(out, CondHasTools, w.HasTools, func(f Facts) bool { return f.HasTools })
	out = appendBool(out, CondHasImages, w.HasImages, func(f Facts) bool { return f.HasImages })
	out = appendBool(out, CondJSONOutput, w.JSONOutput, func(f Facts) bool { return f.JSONOutput })
	out = appendBool(out, CondStream, w.Stream, func(f Facts) bool { return f.Stream })
	if re != nil {
		out = append(out, condition{name: CondTextMatches, test: func(c *evalCtx) (bool, string) {
			if re.MatchString(capText(c.facts.LastText)) {
				return true, ""
			}
			return false, "the last user message does not match " + re.String()
		}})
	}
	if tw != nil {
		out = append(out, condition{name: CondTime, test: func(c *evalCtx) (bool, string) { return tw.test(c.env.Now) }})
	}
	if w.ActiveRequests != nil {
		out = append(out, rangeCond(CondActive, *w.ActiveRequests, func(c *evalCtx) (int64, bool, string) { return int64(c.env.Active), true, "" }))
	}
	if w.AvailableMemoryBytes != nil {
		out = append(out, rangeCond(CondAvailable, *w.AvailableMemoryBytes, func(c *evalCtx) (int64, bool, string) {
			v, ok := c.available()
			return v, ok, ""
		}))
	}
	if len(w.LoadedModel) > 0 {
		out = append(out, condition{name: CondLoadedModel, test: func(c *evalCtx) (bool, string) {
			set := c.loaded()
			for _, id := range w.LoadedModel {
				if set[id] {
					return true, ""
				}
			}
			return false, fmt.Sprintf("none of %v is loaded", w.LoadedModel)
		}})
	}
	return out
}

func appendBool(out []condition, name string, want *bool, got func(Facts) bool) []condition {
	if want == nil {
		return out
	}
	return append(out, boolCond(name, *want, got))
}

func capText(s string) string {
	if len(s) <= MaxMatchChars {
		return s
	}
	n := 0
	for i := range s {
		if n == MaxMatchChars {
			return s[:i]
		}
		n++
	}
	return s
}

// timeCond is a compiled time window.
type timeCond struct {
	loc      *time.Location
	weekdays []time.Weekday
	window   bool
	from, to int
}

func (t *timeCond) test(now time.Time) (ok bool, detail string) {
	lt := now.In(t.loc)
	day := lt.Weekday()
	if t.window {
		mins := lt.Hour()*minutesPerHour + lt.Minute()
		var in bool
		if t.from < t.to {
			in = mins >= t.from && mins < t.to
		} else {
			in = mins >= t.from || mins < t.to
			if mins < t.to {
				day = (day + 6) % 7
			}
		}
		if !in {
			return false, fmt.Sprintf("local time %s is outside the window", lt.Format(timeLayoutClock))
		}
	}
	if len(t.weekdays) > 0 && !slices.Contains(t.weekdays, day) {
		return false, fmt.Sprintf("%s is not one of the rule's weekdays", day)
	}
	return true, ""
}
