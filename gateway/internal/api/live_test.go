package api

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestOriginAllowed(t *testing.T) {
	patterns := originPatterns([]string{"app.example"})
	for name, tc := range map[string]struct {
		host, origin string
		ok           bool
	}{
		"not a browser":            {"127.0.0.1:8080", "", true},
		"the gateway's own page":   {"127.0.0.1:8080", "http://127.0.0.1:8080", true},
		"own origin, other case":   {"Gateway.Local:8443", "https://gateway.local:8443", true},
		"a page on another port":   {"127.0.0.1:8080", "http://127.0.0.1:3000", false},
		"a foreign page":           {"127.0.0.1:8080", "https://evil.example", false},
		"an allowed host":          {"127.0.0.1:8080", "https://app.example", true},
		"an allowed host and port": {"127.0.0.1:8080", "https://App.Example:9443", true},
		"a look-alike":             {"127.0.0.1:8080", "https://app.example.evil.test", false},
		"the opaque origin":        {"127.0.0.1:8080", "null", false},
		"garbage":                  {"127.0.0.1:8080", "http://%zz", false},
	} {
		r := httptest.NewRequest(http.MethodGet, "http://"+tc.host+"/", nil)
		r.Host = tc.host
		if tc.origin != "" {
			r.Header.Set("Origin", tc.origin)
		}
		if got := originAllowed(r, patterns); got != tc.ok {
			t.Errorf("%s: %v, want %v", name, got, tc.ok)
		}
	}
}
