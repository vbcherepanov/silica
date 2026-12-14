package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
)

const (
	adminAPIPrefix = "/admin/api/"
	adminDialTO    = 5 * time.Second
)

// adminCommand performs one request on the admin socket and prints the response body.
func adminCommand(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("admin", flag.ContinueOnError)
	fs.SetOutput(stderr)
	socket := fs.String("socket", config.DefaultAdminSocket, "admin socket path")
	method := fs.String("method", http.MethodGet, "HTTP method")
	data := fs.String("data", "", "JSON request body")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return exitOK
		}
		return exitUsage
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(stderr, "silica admin: exactly one ROUTE is required (for example: overview, models, /metrics)")
		return exitUsage
	}
	path, err := config.ExpandHome(*socket)
	if err != nil {
		fmt.Fprintf(stderr, "silica admin: %v\n", err)
		return exitUsage
	}
	status, err := adminRequest(context.Background(), path, *method, adminRoute(fs.Arg(0)), *data, stdout)
	if err != nil {
		fmt.Fprintf(stderr, "silica admin: %v\n", err)
		return exitFailure
	}
	if status >= http.StatusBadRequest {
		fmt.Fprintf(stderr, "silica admin: status %d\n", status)
		return exitFailure
	}
	return exitOK
}

// adminRoute maps a short name such as "overview" to its path under /admin/api/.
func adminRoute(arg string) string {
	if strings.HasPrefix(arg, "/") {
		return arg
	}
	return adminAPIPrefix + arg
}

// adminRequest sends one request over the Unix socket and copies the body to w as it arrives, so
// the event stream can be followed.
func adminRequest(ctx context.Context, socket, method, route, body string, w io.Writer) (int, error) {
	client := &http.Client{Transport: &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			d := net.Dialer{Timeout: adminDialTO}
			return d.DialContext(ctx, "unix", socket)
		},
	}}
	defer client.CloseIdleConnections()
	var rd io.Reader
	if body != "" {
		rd = strings.NewReader(body)
	}
	req, err := http.NewRequestWithContext(ctx, method, "http://silica"+route, rd)
	if err != nil {
		return 0, fmt.Errorf("build request: %w", err)
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := client.Do(req)
	if err != nil {
		return 0, fmt.Errorf("request on %s: %w", socket, err)
	}
	defer resp.Body.Close()
	if _, err := io.Copy(w, resp.Body); err != nil {
		return resp.StatusCode, fmt.Errorf("read response: %w", err)
	}
	return resp.StatusCode, nil
}
