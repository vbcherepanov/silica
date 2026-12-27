package live

import (
	"fmt"
	"slices"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	minLanguageLen = 2
	maxLanguageLen = 3
)

// OptionError says which option of a session the model cannot take.
type OptionError struct {
	Code    string
	Param   string
	Message string
}

func (e *OptionError) Error() string { return e.Message }

// NormalizeLanguage reduces a language option to the ISO 639-1 code the engine takes: "" and "auto" ask for
// detection (returned as ""), a BCP-47 tag loses its region. ok is false for a value that is no language.
func NormalizeLanguage(s string) (code string, ok bool) {
	s = strings.ToLower(strings.TrimSpace(s))
	if s == "" || s == LanguageAuto {
		return "", true
	}
	primary, _, _ := strings.Cut(strings.ReplaceAll(s, "_", "-"), "-")
	if len(primary) < minLanguageLen || len(primary) > maxLanguageLen {
		return "", false
	}
	for _, c := range primary {
		if c < 'a' || c > 'z' {
			return "", false
		}
	}
	return primary, true
}

// CheckOptions validates the language and the delay a client asks for against what the model offers.
func CheckOptions(caps *wire.ASRCaps, language string, delay *int) *OptionError {
	code, ok := NormalizeLanguage(language)
	if !ok {
		return &OptionError{Code: wire.CodeInvalidRequest, Param: "language", Message: fmt.Sprintf("language %q is not a language code", language)}
	}
	if code != "" && len(caps.Languages) > 0 && !slices.Contains(caps.Languages, code) {
		return &OptionError{Code: wire.CodeUnsupportedLanguage, Param: "language", Message: fmt.Sprintf("language %q is not supported by this model", code)}
	}
	if delay == nil {
		return nil
	}
	live := caps.Live
	switch {
	case len(live.DelaysMS) == 0:
		return &OptionError{Code: wire.CodeUnsupportedFeature, Param: "delay_ms", Message: "this model has no delay to choose"}
	case !slices.Contains(live.DelaysMS, *delay):
		return &OptionError{Code: wire.CodeUnsupportedFeature, Param: "delay_ms", Message: fmt.Sprintf("delay_ms must be one of %v", live.DelaysMS)}
	}
	return nil
}
