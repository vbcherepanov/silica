package server_test

import (
	"bufio"
	"net"
	"net/http"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
)

const containerHost = "host.docker.internal"

func hostsEnv(t *testing.T, withKey bool) *env {
	t.Helper()
	return newEnv(t, envOptions{cfg: func(c *config.Config) {
		c.Server.AllowedHosts = []string{containerHost}
		c.Server.Auth.MaxFailures = 2
		if withKey {
			c.Server.APIKeys = []string{apiKey}
		}
	}})
}

func TestAllowedHostNeedsATokenEvenWhenNoTokenExists(t *testing.T) {
	tests := []struct {
		name    string
		withKey bool
		host    string
		token   bool
		want    int
		message string
	}{
		{"no tokens, localhost", false, "localhost:8000", false, 200, ""},
		{"no tokens, loopback ip", false, "127.0.0.1", false, 200, ""},
		{"no tokens, allowed name", false, containerHost + ":8082", false, 401, "silica token create --label NAME"},
		{"no tokens, allowed name, any token", false, containerHost, true, 401, ""},
		{"token exists, allowed name, valid token", true, containerHost, true, 200, ""},
		{"token exists, allowed name, no token", true, containerHost, false, 401, ""},
		{"token exists, localhost, no token", true, "localhost", false, 401, ""},
		{"host not allowed", false, "evil.example", false, 403, ""},
		{"port, case and trailing dot", false, "Host.Docker.Internal.:8082", false, 401, ""},
		{"port, case and trailing dot with token", true, "Host.Docker.Internal.:8082", true, 200, ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			e := hostsEnv(t, tc.withKey)
			opts := []reqOpt{hostHeader(tc.host)}
			if tc.token {
				opts = append(opts, bearer(apiKey))
			}
			resp, body := e.get("/v1/models", opts...)
			if resp.StatusCode != tc.want {
				t.Fatalf("status %d, want %d: %s", resp.StatusCode, tc.want, body)
			}
			if !strings.Contains(string(body), tc.message) {
				t.Fatalf("body %s lacks %q", body, tc.message)
			}
		})
	}
}

func TestMissingTokenOnAnAllowedHostDoesNotLockOutLocalClients(t *testing.T) {
	e := hostsEnv(t, false)
	for range 5 {
		if resp, _ := e.get("/v1/models", hostHeader(containerHost)); resp.StatusCode != 401 {
			t.Fatalf("status %d", resp.StatusCode)
		}
	}
	if resp, _ := e.get("/v1/models"); resp.StatusCode != 200 {
		t.Fatalf("the local user shares the peer address and must stay open: %d", resp.StatusCode)
	}
	for range 2 {
		e.get("/v1/models", hostHeader(containerHost), bearer("wrong"))
	}
	if resp, _ := e.get("/v1/models", hostHeader(containerHost), bearer("wrong")); resp.StatusCode != 429 {
		t.Fatalf("a wrong token is a failed attempt: %d", resp.StatusCode)
	}
}

func TestWrongTokenOnAnAllowedHostDoesNotLockOutOtherNames(t *testing.T) {
	tests := []struct {
		name    string
		withKey bool
		host    string
		token   bool
		want    int
	}{
		{"no tokens, default host", false, "", false, 200},
		{"no tokens, localhost", false, "localhost", false, 200},
		{"no tokens, allowed name stays locked", false, containerHost, true, 429},
		{"token exists, valid token on default host", true, "", true, 200},
		{"token exists, valid token on localhost", true, "localhost:8082", true, 200},
		{"token exists, allowed name stays locked", true, containerHost, true, 429},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			e := hostsEnv(t, tc.withKey)
			for range 3 {
				e.get("/v1/models", hostHeader(containerHost), bearer("wrong"))
			}
			if resp, _ := e.get("/v1/models", hostHeader(containerHost), bearer("wrong")); resp.StatusCode != 429 {
				t.Fatalf("the allowed name must be locked out: %d", resp.StatusCode)
			}
			opts := []reqOpt{}
			if tc.host != "" {
				opts = append(opts, hostHeader(tc.host))
			}
			if tc.token {
				opts = append(opts, bearer(apiKey))
			}
			if resp, body := e.get("/v1/models", opts...); resp.StatusCode != tc.want {
				t.Fatalf("status %d, want %d: %s", resp.StatusCode, tc.want, body)
			}
		})
	}
}

func TestHostHeaderForms(t *testing.T) {
	tests := []struct {
		host string
		want int
	}{
		{"LOCALHOST", 200},
		{"localhost.", 200},
		{"[::1]", 200},
		{"[::1]:8082", 200},
		{"::ffff:127.0.0.1", 403},
		{"[::ffff:127.0.0.1]", 403},
		{"127.0.0.2", 403},
		{"0.0.0.0", 403},
		{"[localhost]", 403},
		{"[localhost]:8082", 403},
		{"[" + containerHost + "]", 403},
		{"localhost.evil.com", 403},
	}
	for _, tc := range tests {
		t.Run(tc.host, func(t *testing.T) {
			e := hostsEnv(t, false)
			if resp, body := e.get("/v1/models", hostHeader(tc.host)); resp.StatusCode != tc.want {
				t.Fatalf("status %d, want %d: %s", resp.StatusCode, tc.want, body)
			}
		})
	}
}

// rawStatus sends a hand-written request to the TCP listener and returns the status code.
func rawStatus(t *testing.T, e *env, request string) int {
	t.Helper()
	conn, err := net.Dial("tcp", e.ts.Listener.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if _, err := conn.Write([]byte(request)); err != nil {
		t.Fatal(err)
	}
	resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	return resp.StatusCode
}

func TestEmptyAndAbsoluteFormHostsAreJudgedByOneName(t *testing.T) {
	tests := []struct {
		name    string
		request string
		want    int
	}{
		{"empty Host", "GET /v1/models HTTP/1.1\r\nHost:\r\nConnection: close\r\n\r\n", 403},
		{"absolute URI names the allowed name, Host says localhost",
			"GET http://" + containerHost + ":8082/v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", 401},
		{"absolute URI names localhost, Host says the allowed name",
			"GET http://localhost:8082/v1/models HTTP/1.1\r\nHost: " + containerHost + "\r\nConnection: close\r\n\r\n", 200},
		{"absolute URI names a foreign host, Host says localhost",
			"GET http://evil.example/v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", 403},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			e := hostsEnv(t, false)
			if got := rawStatus(t, e, tc.request); got != tc.want {
				t.Fatalf("status %d, want %d", got, tc.want)
			}
		})
	}
}

func TestAllowedHostNeedsATokenOnPostRoutesBeforeTheBodyIsRead(t *testing.T) {
	tests := []struct {
		name    string
		withKey bool
		token   bool
		want    int
	}{
		{"no tokens", false, false, 401},
		{"no tokens, any token", false, true, 401},
		{"token exists, none sent", true, false, 401},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			e := hostsEnv(t, tc.withKey)
			opts := []reqOpt{hostHeader(containerHost)}
			if tc.token {
				opts = append(opts, bearer("wrong"))
			}
			// The body is not JSON: a 400 would mean the handler read it before the token check.
			resp, body := e.post("/v1/chat/completions", "{", opts...)
			if resp.StatusCode != tc.want {
				t.Fatalf("status %d, want %d: %s", resp.StatusCode, tc.want, body)
			}
		})
	}
}

func TestHealthStaysPublicOnAnAllowedHost(t *testing.T) {
	e := hostsEnv(t, false)
	if resp, _ := e.get("/health", hostHeader(containerHost)); resp.StatusCode != 200 {
		t.Fatalf("%d", resp.StatusCode)
	}
}

func TestNetworkViewListsAllowedHosts(t *testing.T) {
	e := hostsEnv(t, false)
	_, body := e.get("/admin/api/network")
	if got := jget(t, body, "listen.allowed_hosts.0"); got != containerHost {
		t.Fatalf("allowed_hosts[0] = %v in %s", got, body)
	}
}

func TestNetworkViewSaysWhichNamesNeedAToken(t *testing.T) {
	tests := []struct {
		name     string
		hosts    []string
		withKey  bool
		required bool
		hostsReq bool
	}{
		{"loopback only, no tokens", nil, false, false, false},
		{"allowed name, no tokens", []string{containerHost}, false, false, true},
		{"loopback only, token exists", nil, true, true, true},
		{"allowed name, token exists", []string{containerHost}, true, true, true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			e := newEnv(t, envOptions{cfg: func(c *config.Config) {
				c.Server.AllowedHosts = tc.hosts
				if tc.withKey {
					c.Server.APIKeys = []string{apiKey}
				}
			}})
			_, body := e.get("/admin/api/network")
			want(t, body, "tokens.required", tc.required)
			want(t, body, "tokens.hosts_required", tc.hostsReq)
		})
	}
}
