package routing

import (
	"fmt"
	"regexp"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"
)

var weekdayNames = map[string]time.Weekday{
	"sun": time.Sunday, "mon": time.Monday, "tue": time.Tuesday, "wed": time.Wednesday,
	"thu": time.Thursday, "fri": time.Friday, "sat": time.Saturday,
}

// stats are the live counters of a rule; they survive edits of the rule.
type stats struct {
	matches atomic.Int64
	lastAt  atomic.Int64
}

func (s *stats) hit(now time.Time) {
	s.matches.Add(1)
	s.lastAt.Store(now.UnixNano())
}

// compiled is an immutable, ready to evaluate rule.
type compiled struct {
	id      string
	source  string
	def     Definition
	enabled bool
	mode    string
	conds   []condition
	cache   CacheOverride
	stats   *stats
}

type collector struct{ fields []FieldError }

func (c *collector) add(path, format string, args ...any) {
	c.fields = append(c.fields, FieldError{Path: path, Message: fmt.Sprintf(format, args...)})
}

func (c *collector) err() error {
	if len(c.fields) == 0 {
		return nil
	}
	return &ValidationError{Fields: c.fields}
}

// compile validates a definition and prepares it for evaluation; every problem is reported.
func compile(id, source string, d Definition, st *stats) (*compiled, error) {
	var c collector
	d.Name = strings.TrimSpace(d.Name)
	switch n := utf8.RuneCountInString(d.Name); {
	case n == 0:
		c.add("name", "must not be empty")
	case n > MaxNameLen:
		c.add("name", "must be at most %d characters", MaxNameLen)
	}
	if d.IfNotLoaded == "" {
		d.IfNotLoaded = ModeLoad
	}
	switch d.IfNotLoaded {
	case ModeLoad, ModePreferLoaded, ModeLoadedOnly:
	default:
		c.add("if_not_loaded", "must be %q, %q or %q", ModeLoad, ModePreferLoaded, ModeLoadedOnly)
	}
	validateUse(&c, d.Use)
	cache := validateResponseCache(&c, d.ResponseCache)
	re, tw := validateWhen(&c, d.When)
	if err := c.err(); err != nil {
		return nil, err
	}
	enabled := d.Enabled == nil || *d.Enabled
	d.Enabled = &enabled
	if st == nil {
		st = &stats{}
	}
	return &compiled{
		id: id, source: source, def: d, enabled: enabled, mode: d.IfNotLoaded,
		conds: compileConditions(d.When, re, tw), cache: cache, stats: st,
	}, nil
}

// CacheOverride is the parsed response cache override of a rule: absent fields keep the global setting.
type CacheOverride struct {
	Enabled      *bool
	AllowSampled *bool
	TTL          time.Duration
}

func validateResponseCache(c *collector, rc *ResponseCache) CacheOverride {
	if rc == nil {
		return CacheOverride{}
	}
	out := CacheOverride{Enabled: rc.Enabled, AllowSampled: rc.AllowSampled}
	if rc.TTL == "" {
		return out
	}
	d, err := time.ParseDuration(rc.TTL)
	if err != nil || d <= 0 {
		c.add("response_cache.ttl", "must be a positive duration such as 24h")
		return out
	}
	out.TTL = d
	return out
}

func validateUse(c *collector, use []string) {
	switch {
	case len(use) == 0:
		c.add("use", "must list at least one model")
	case len(use) > MaxUse:
		c.add("use", "must list at most %d models", MaxUse)
	}
	seen := make(map[string]bool, len(use))
	for i, id := range use {
		path := fmt.Sprintf("use[%d]", i)
		switch {
		case id == "":
			c.add(path, "must not be empty")
		case len(id) > MaxModelNameLen:
			c.add(path, "must be at most %d bytes", MaxModelNameLen)
		case seen[id]:
			c.add(path, "%q is listed twice", id)
		}
		seen[id] = true
	}
}

func validateWhen(c *collector, w When) (*regexp.Regexp, *timeCond) {
	validateNames(c, "when.requested_model", w.RequestedModel, MaxModelNameLen)
	validateNames(c, "when.client", w.Client, MaxLabelLen)
	validateNames(c, "when.loaded_model", w.LoadedModel, MaxModelNameLen)
	switch w.Route {
	case "", RouteChat, RouteCompletion:
	default:
		c.add("when.route", "must be %q or %q", RouteChat, RouteCompletion)
	}
	for _, r := range []struct {
		path string
		r    *Range
	}{
		{"when.prompt_chars", w.PromptChars}, {"when.prompt_tokens", w.PromptTokens}, {"when.max_tokens", w.MaxTokens},
		{"when.active_requests", w.ActiveRequests}, {"when.available_memory_bytes", w.AvailableMemoryBytes},
	} {
		validateRange(c, r.path, r.r)
	}
	var re *regexp.Regexp
	if w.TextMatches != "" {
		switch {
		case len(w.TextMatches) > MaxPatternBytes:
			c.add("when.text_matches", "must be at most %d bytes", MaxPatternBytes)
		default:
			var err error
			if re, err = regexp.Compile(w.TextMatches); err != nil {
				c.add("when.text_matches", "invalid RE2 pattern: %v", err)
			}
		}
	}
	return re, validateTime(c, w.Time)
}

func validateNames(c *collector, path string, names []string, limit int) {
	if len(names) > MaxNameListLen {
		c.add(path, "must list at most %d entries", MaxNameListLen)
	}
	for i, n := range names {
		switch {
		case n == "":
			c.add(fmt.Sprintf("%s[%d]", path, i), "must not be empty")
		case len(n) > limit:
			c.add(fmt.Sprintf("%s[%d]", path, i), "must be at most %d bytes", limit)
		}
	}
}

func validateRange(c *collector, path string, r *Range) {
	if r == nil {
		return
	}
	switch {
	case r.Min == nil && r.Max == nil:
		c.add(path, "needs min, max or both")
	case r.Min != nil && *r.Min < 0:
		c.add(path+".min", "must not be negative")
	case r.Max != nil && *r.Max < 0:
		c.add(path+".max", "must not be negative")
	case r.Min != nil && r.Max != nil && *r.Min > *r.Max:
		c.add(path, "min %d is greater than max %d", *r.Min, *r.Max)
	}
}

func validateTime(c *collector, t *TimeWindow) *timeCond {
	if t == nil {
		return nil
	}
	tc := &timeCond{loc: time.Local}
	if t.Timezone != "" {
		loc, err := time.LoadLocation(t.Timezone)
		if err != nil {
			c.add("when.time.timezone", "unknown time zone %q", t.Timezone)
		} else {
			tc.loc = loc
		}
	}
	seen := make(map[time.Weekday]bool)
	for i, name := range t.Weekdays {
		day, ok := weekdayNames[strings.ToLower(name)]
		switch {
		case !ok:
			c.add(fmt.Sprintf("when.time.weekdays[%d]", i), "must be one of mon, tue, wed, thu, fri, sat, sun")
		case seen[day]:
			c.add(fmt.Sprintf("when.time.weekdays[%d]", i), "%q is listed twice", name)
		default:
			seen[day] = true
			tc.weekdays = append(tc.weekdays, day)
		}
	}
	switch {
	case t.From == "" && t.To == "":
		if len(t.Weekdays) == 0 {
			c.add("when.time", "needs weekdays, from/to or both")
		}
	case t.From == "" || t.To == "":
		c.add("when.time", "from and to must be given together")
	default:
		from, errFrom := parseClock(t.From)
		to, errTo := parseClock(t.To)
		if errFrom != nil {
			c.add("when.time.from", "must be HH:MM")
		}
		if errTo != nil {
			c.add("when.time.to", "must be HH:MM")
		}
		if errFrom == nil && errTo == nil {
			if from == to {
				c.add("when.time", "from and to must differ")
			}
			tc.window, tc.from, tc.to = true, from, to
		}
	}
	return tc
}

func parseClock(s string) (int, error) {
	t, err := time.Parse(timeLayoutClock, s)
	if err != nil {
		return 0, err
	}
	return t.Hour()*minutesPerHour + t.Minute(), nil
}
