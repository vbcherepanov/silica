package engine

import (
	"bytes"
	"encoding/json"
	"regexp"
	"strings"
	"sync"
	"unicode"
)

const (
	// maxExitDetailBytes bounds the engine's own words in a load error: the cause is at the end of a traceback.
	maxExitDetailBytes = 512
	// stderrTailBytes is how much of the end of the engine's stderr is kept for a load error.
	stderrTailBytes = 8 << 10
	// exitDetailLines is how many of the last meaningful stderr lines go into a load error.
	exitDetailLines = 6
	exitDetailJoin  = " | "
)

var (
	ansiRe = regexp.MustCompile(`\x1b\[[0-9;?]*[A-Za-z]`)
	// pathRe matches an absolute path of at least two components.
	pathRe = regexp.MustCompile(`(?:/[A-Za-z0-9_.@+~-]+){2,}`)
)

// StderrTailer is implemented by processes that keep the end of their stderr.
type StderrTailer interface {
	StderrTail() []byte
}

// ExitDetailError is a process exit together with what the engine said before it died.
type ExitDetailError struct {
	Err    error
	Detail string
}

func (e *ExitDetailError) Error() string { return e.Err.Error() + ": " + e.Detail }

func (e *ExitDetailError) Unwrap() error { return e.Err }

// withExitDetail adds the end of the engine's stderr to an exit error, when it has said anything.
func withExitDetail(err error, p Process) error {
	t, ok := p.(StderrTailer)
	if !ok {
		return err
	}
	if detail := summarizeStderr(t.StderrTail()); detail != "" {
		return &ExitDetailError{Err: err, Detail: detail}
	}
	return err
}

// plainText removes terminal escapes and control characters and collapses white space.
func plainText(s string) string {
	s = ansiRe.ReplaceAllString(s, "")
	s = strings.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return ' '
		}
		return r
	}, s)
	return strings.Join(strings.Fields(s), " ")
}

// scrubPaths shortens every absolute path to its last component: where the engine lives on this Mac is not
// for API clients.
func scrubPaths(s string) string {
	return pathRe.ReplaceAllStringFunc(s, func(p string) string {
		return "…" + p[strings.LastIndex(p, "/"):]
	})
}

// cleanReason is a reason the engine gave, fit for an error: plain text without paths, cut at the start.
func cleanReason(s string) string {
	s = scrubPaths(plainText(s))
	if len(s) > maxExitDetailBytes {
		s = strings.ToValidUTF8(s[:maxExitDetailBytes], "") + "…"
	}
	return s
}

// summarizeStderr reduces the end of the engine's stderr to its last few meaningful lines (JSON log lines
// become "event: error"; routine info and debug logs are dropped), plain, without paths and bounded; the cause
// of a crash is at the end, so it is the end that is kept. An engine that died without a word of its own (the
// kernel's SIGKILL leaves no traceback) is described by the routine lines it did write: the last of them says
// how far it got.
func summarizeStderr(raw []byte) string {
	lines := stderrLines(raw, false)
	if len(lines) == 0 {
		lines = stderrLines(raw, true)
	}
	lines = lines[max(len(lines)-exitDetailLines, 0):]
	s := scrubPaths(strings.Join(lines, exitDetailJoin))
	if len(s) > maxExitDetailBytes {
		s = "…" + strings.ToValidUTF8(s[len(s)-maxExitDetailBytes:], "")
	}
	return s
}

func stderrLines(raw []byte, routine bool) []string {
	var lines []string
	for _, l := range bytes.Split(raw, []byte("\n")) {
		if line := stderrLine(l, routine); line != "" {
			lines = append(lines, line)
		}
	}
	return lines
}

func stderrLine(l []byte, routine bool) string {
	var f map[string]any
	if json.Unmarshal(l, &f) != nil {
		return plainText(string(l))
	}
	if lvl, _ := f["level"].(string); (lvl == "info" || lvl == "debug") && !routine {
		return ""
	}
	event, _ := f["event"].(string)
	detail, _ := f["error"].(string)
	if detail == "" {
		detail, _ = f["message"].(string)
	}
	return plainText(strings.TrimSuffix(event+": "+detail, ": "))
}

// tailBuffer keeps the last stderrTailBytes written to it.
type tailBuffer struct {
	mu  sync.Mutex
	buf []byte
}

func (t *tailBuffer) Write(p []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.buf = append(t.buf, p...)
	if len(t.buf) > stderrTailBytes {
		t.buf = append(t.buf[:0], t.buf[len(t.buf)-stderrTailBytes:]...)
	}
	return len(p), nil
}

func (t *tailBuffer) bytes() []byte {
	t.mu.Lock()
	defer t.mu.Unlock()
	return bytes.Clone(t.buf)
}
