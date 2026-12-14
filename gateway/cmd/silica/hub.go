package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/admin"
	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/hub"
)

const (
	hubRoute            = "/admin/api/hub"
	pullPollInterval    = time.Second
	pullPlainInterval   = 5 * time.Second
	maxTokenInputBytes  = 4096
	byteUnit            = 1024
	percent             = 100
	downloadsUsage      = "usage:\n  silica downloads [list] [--socket PATH] [--json]\n  silica downloads pause|resume|cancel|remove ID\n  silica downloads clear\n"
	hubUsage            = "usage:\n  silica hub status\n  silica hub token set [--token-file FILE]   (reads the token from FILE or stdin, never from arguments)\n  silica hub token delete\n  silica hub token status\n"
	searchUsage         = "usage: silica search [--kind K] [--format mlx|gguf] [--author A] [--sort S] [--limit N] [--cursor C] [--json] QUERY\n"
	pullUsage           = "usage: silica pull [--revision REV] [--variant V] [--file PATTERN]... [--name DIR] [--detach] REPO\n"
	downloadActionClear = "clear"
)

// hubSession is a connection to the admin socket of a running gateway.
type hubSession struct {
	backend socketBackend
	stdout  io.Writer
	stderr  io.Writer
	cmd     string
}

func newHubSession(cmd, socket string, stdout, stderr io.Writer) (*hubSession, error) {
	path, err := config.ExpandHome(socket)
	if err != nil {
		return nil, err
	}
	return &hubSession{backend: socketBackend{socket: path}, stdout: stdout, stderr: stderr, cmd: cmd}, nil
}

func (s *hubSession) fail(err error) int {
	fmt.Fprintf(s.stderr, "silica %s: %v\n", s.cmd, err)
	return exitFailure
}

// parseInterspersed parses flags that may appear before, between or after the positional arguments.
func parseInterspersed(fs *flag.FlagSet, args []string) ([]string, error) {
	var pos []string
	for {
		if err := fs.Parse(args); err != nil {
			return nil, err
		}
		args = fs.Args()
		if len(args) == 0 {
			return pos, nil
		}
		pos = append(pos, args[0])
		args = args[1:]
	}
}

func hubFlagSet(name string, stderr io.Writer) (fs *flag.FlagSet, socket *string) {
	fs = flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	socket = fs.String("socket", config.DefaultAdminSocket, "admin socket path")
	return fs, socket
}

// parseFailure maps a flag parsing error to an exit code; -h is a success.
func parseFailure(err error) int {
	if errors.Is(err, flag.ErrHelp) {
		return exitOK
	}
	return exitUsage
}

// searchCommand is `silica search`.
func searchCommand(args []string, stdout, stderr io.Writer) int {
	fs, socket := hubFlagSet("search", stderr)
	kind := fs.String("kind", "", "model kind: chat, vision, embedding, rerank, asr, tts, image")
	format := fs.String("format", "", "model format: mlx or gguf")
	author := fs.String("author", "", "only models of this author or organization")
	sortBy := fs.String("sort", "", "downloads (default), likes, updated, created or trending")
	limit := fs.Int("limit", 0, "results per page (default and maximum are set by the gateway)")
	cursor := fs.String("cursor", "", "continue from the cursor printed by a previous search")
	asJSON := fs.Bool("json", false, "print the raw JSON answer")
	pos, err := parseInterspersed(fs, args)
	if err != nil {
		return parseFailure(err)
	}
	if len(pos) > 1 {
		fmt.Fprint(stderr, searchUsage)
		return exitUsage
	}
	q := url.Values{}
	if len(pos) == 1 {
		q.Set("q", pos[0])
	}
	for k, v := range map[string]string{"kind": *kind, "format": *format, "author": *author, "sort": *sortBy, "cursor": *cursor} {
		if v != "" {
			q.Set(k, v)
		}
	}
	if *limit != 0 {
		q.Set("limit", strconv.Itoa(*limit))
	}
	s, err := newHubSession("search", *socket, stdout, stderr)
	if err != nil {
		fmt.Fprintf(stderr, "silica search: %v\n", err)
		return exitFailure
	}
	var res hub.SearchResponse
	if err := s.backend.call(http.MethodGet, hubRoute+"/search?"+q.Encode(), nil, &res); err != nil {
		return s.fail(err)
	}
	if *asJSON {
		return s.printJSON(res)
	}
	printSearch(stdout, res)
	return exitOK
}

func printSearch(w io.Writer, res hub.SearchResponse) {
	if len(res.Results) == 0 {
		fmt.Fprintln(w, "nothing found")
		return
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "MODEL\tKIND\tFORMAT\tQUANT\tSIZE\tFIT\tDOWNLOADS\tNOTES")
	for _, e := range res.Results {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%d\t%s\n", e.ID, e.Kind, e.Format, strOr(e.Quantization, "-"), entrySize(e), e.Fit.Verdict, e.Downloads, entryNotes(e))
	}
	if err := tw.Flush(); err != nil {
		fmt.Fprintf(w, "warning: %v\n", err)
	}
	if !res.SizesComplete {
		fmt.Fprintln(w, "some sizes could not be looked up; the fit may be unknown")
	}
	if res.NextCursor != nil {
		fmt.Fprintf(w, "more results: --cursor %s\n", *res.NextCursor)
	}
}

func entrySize(e hub.Entry) string {
	switch {
	case e.SizeBytes != nil:
		return formatBytes(*e.SizeBytes)
	case e.VariantCount > 1:
		return fmt.Sprintf("%d variants", e.VariantCount)
	}
	return "?"
}

func entryNotes(e hub.Entry) string {
	var notes []string
	if e.Installed {
		notes = append(notes, "installed")
	}
	if e.Gated {
		notes = append(notes, "gated")
	}
	if len(notes) == 0 {
		return "-"
	}
	return strings.Join(notes, ",")
}

func strOr(s *string, none string) string {
	if s == nil || *s == "" {
		return none
	}
	return *s
}

func formatBytes(n int64) string {
	if n < byteUnit {
		return fmt.Sprintf("%d B", n)
	}
	v, unit := float64(n), -1
	for v >= byteUnit && unit < len("KMGT")-1 {
		v /= byteUnit
		unit++
	}
	return fmt.Sprintf("%.1f %ciB", v, "KMGT"[unit])
}

func (s *hubSession) printJSON(v any) int {
	raw, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return s.fail(err)
	}
	fmt.Fprintln(s.stdout, string(raw))
	return exitOK
}

// pullCommand is `silica pull`.
func pullCommand(args []string, stdout, stderr io.Writer) int {
	fs, socket := hubFlagSet("pull", stderr)
	revision := fs.String("revision", "", "branch, tag or commit (default: main)")
	variant := fs.String("variant", "", "GGUF variant such as Q4_K_M")
	name := fs.String("name", "", "directory name, and so model id, to install as (default: the repository name)")
	detach := fs.Bool("detach", false, "start the download and return")
	var files listFlag
	fs.Var(&files, "file", "file or glob to download instead of the whole repository (repeatable)")
	pos, err := parseInterspersed(fs, args)
	if err != nil {
		return parseFailure(err)
	}
	if len(pos) != 1 {
		fmt.Fprint(stderr, pullUsage)
		return exitUsage
	}
	s, err := newHubSession("pull", *socket, stdout, stderr)
	if err != nil {
		fmt.Fprintf(stderr, "silica pull: %v\n", err)
		return exitFailure
	}
	req := admin.DownloadRequest{Repo: pos[0], Revision: *revision, Variant: *variant, Files: files, Name: *name}
	var v hub.DownloadView
	if err := s.backend.call(http.MethodPost, hubRoute+"/downloads", req, &v); err != nil {
		return s.fail(err)
	}
	fmt.Fprintf(stdout, "download %s: %s@%s as %s, %s\n", v.ID, v.Repo, shortCommit(v.Commit), v.Name, formatBytes(v.TotalBytes))
	if *detach {
		return exitOK
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	return s.follow(ctx, v.ID)
}

func shortCommit(c string) string {
	const short = 12
	if len(c) > short {
		return c[:short]
	}
	return c
}

// follow prints the progress of a download until it ends; Ctrl-C leaves the download running.
func (s *hubSession) follow(ctx context.Context, id string) int {
	tty := isTerminal(s.stdout)
	interval := pullPollInterval
	if !tty {
		interval = pullPlainInterval
	}
	ticker := time.NewTicker(pullPollInterval)
	defer ticker.Stop()
	var last time.Time
	for {
		var v hub.DownloadView
		if err := s.backend.callContext(ctx, http.MethodGet, hubRoute+"/downloads/"+id, nil, &v); err != nil {
			if ctx.Err() != nil {
				return s.detached(id)
			}
			return s.fail(err)
		}
		ended := v.State != hub.StateRunning && v.State != hub.StateQueued
		if ended || tty || time.Since(last) >= interval {
			s.progress(v, tty)
			last = time.Now()
		}
		if ended {
			return s.finish(v)
		}
		select {
		case <-ctx.Done():
			return s.detached(id)
		case <-ticker.C:
		}
	}
}

// detached reports that watching stopped while the gateway keeps downloading.
func (s *hubSession) detached(id string) int {
	fmt.Fprintf(s.stdout, "\nstill downloading in the gateway; see: silica downloads (id %s)\n", id)
	return exitFailure
}

func (s *hubSession) progress(v hub.DownloadView, tty bool) {
	line := progressLine(v)
	if tty {
		fmt.Fprintf(s.stdout, "\r\033[K%s", line)
		return
	}
	fmt.Fprintln(s.stdout, line)
}

func (s *hubSession) finish(v hub.DownloadView) int {
	fmt.Fprintln(s.stdout)
	switch v.State {
	case hub.StateCompleted:
		fmt.Fprintf(s.stdout, "installed as %s\n", strOr(v.InstalledAs, v.Name))
		return exitOK
	case hub.StatePaused:
		fmt.Fprintf(s.stdout, "paused; continue with: silica downloads resume %s\n", v.ID)
		return exitFailure
	case hub.StateCancelled:
		fmt.Fprintln(s.stderr, "silica pull: cancelled")
		return exitFailure
	}
	msg := "failed"
	if v.Error != nil {
		msg = v.Error.Message
	}
	fmt.Fprintf(s.stderr, "silica pull: %s\nretry with: silica downloads resume %s\n", msg, v.ID)
	return exitFailure
}

// progressLine is one status line: state, percentage, bytes, speed and time left.
func progressLine(v hub.DownloadView) string {
	phase := v.State
	if v.Phase != nil {
		phase = *v.Phase
	}
	pct := 0
	if v.TotalBytes > 0 {
		pct = int(v.DoneBytes * percent / v.TotalBytes)
	}
	line := fmt.Sprintf("%s %3d%%  %s / %s", phase, pct, formatBytes(v.DoneBytes), formatBytes(v.TotalBytes))
	if v.SpeedBPS > 0 {
		line += "  " + formatBytes(v.SpeedBPS) + "/s"
	}
	if v.ETAMS != nil {
		line += "  eta " + (time.Duration(*v.ETAMS) * time.Millisecond).Round(time.Second).String()
	}
	if v.Attempt > 0 {
		line += fmt.Sprintf("  retry %d", v.Attempt)
	}
	return line
}

// downloadsCommand is `silica downloads`.
func downloadsCommand(args []string, stdout, stderr io.Writer) int {
	fs, socket := hubFlagSet("downloads", stderr)
	asJSON := fs.Bool("json", false, "print the raw JSON answer")
	pos, err := parseInterspersed(fs, args)
	if err != nil {
		return parseFailure(err)
	}
	action := "list"
	if len(pos) > 0 {
		action, pos = pos[0], pos[1:]
	}
	need := 1
	if action == "list" || action == downloadActionClear {
		need = 0
	}
	if len(pos) != need || !validDownloadAction(action) {
		fmt.Fprint(stderr, downloadsUsage)
		return exitUsage
	}
	s, err := newHubSession("downloads", *socket, stdout, stderr)
	if err != nil {
		fmt.Fprintf(stderr, "silica downloads: %v\n", err)
		return exitFailure
	}
	return s.downloadAction(action, pos, *asJSON)
}

func validDownloadAction(a string) bool {
	switch a {
	case "list", "pause", "resume", "cancel", "remove", downloadActionClear:
		return true
	}
	return false
}

func (s *hubSession) downloadAction(action string, pos []string, asJSON bool) int {
	switch action {
	case "list":
		var out admin.DownloadsResponse
		if err := s.backend.call(http.MethodGet, hubRoute+"/downloads", nil, &out); err != nil {
			return s.fail(err)
		}
		if asJSON {
			return s.printJSON(out)
		}
		printDownloads(s.stdout, out.Downloads)
	case downloadActionClear:
		var out admin.RemovedResponse
		if err := s.backend.call(http.MethodPost, hubRoute+"/downloads/clear", nil, &out); err != nil {
			return s.fail(err)
		}
		fmt.Fprintf(s.stdout, "removed %d finished downloads\n", out.Removed)
	case "remove":
		var out admin.RemovedResponse
		if err := s.backend.call(http.MethodDelete, hubRoute+"/downloads/"+url.PathEscape(pos[0]), nil, &out); err != nil {
			return s.fail(err)
		}
		fmt.Fprintf(s.stdout, "removed %s\n", pos[0])
	default:
		var v hub.DownloadView
		if err := s.backend.call(http.MethodPost, hubRoute+"/downloads/"+url.PathEscape(pos[0])+"/"+action, nil, &v); err != nil {
			return s.fail(err)
		}
		fmt.Fprintf(s.stdout, "%s: %s\n", v.ID, progressLine(v))
	}
	return exitOK
}

func printDownloads(w io.Writer, list []hub.DownloadView) {
	if len(list) == 0 {
		fmt.Fprintln(w, "no downloads")
		return
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "ID\tMODEL\tSTATE\tPROGRESS\tNOTE")
	for _, v := range list {
		note := "-"
		switch {
		case v.Error != nil:
			note = v.Error.Message
		case v.Interrupted:
			note = "interrupted by a restart"
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\n", v.ID, v.Repo, v.State, progressLine(v), note)
	}
	if err := tw.Flush(); err != nil {
		fmt.Fprintf(w, "warning: %v\n", err)
	}
}

// hubCommand is `silica hub`: the gateway's hub status and its access token.
func hubCommand(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 || (args[0] != "token" && args[0] != "status") {
		fmt.Fprint(stderr, hubUsage)
		return exitUsage
	}
	fs, socket := hubFlagSet("hub", stderr)
	tokenFile := fs.String("token-file", "", "file holding the token (token set; default: standard input)")
	pos, err := parseInterspersed(fs, args[1:])
	if err != nil {
		return parseFailure(err)
	}
	if args[0] == "status" && len(pos) == 0 {
		return hubStatus(*socket, stdout, stderr)
	}
	if args[0] != "token" || len(pos) != 1 {
		fmt.Fprint(stderr, hubUsage)
		return exitUsage
	}
	s, err := newHubSession("hub token", *socket, stdout, stderr)
	if err != nil {
		fmt.Fprintf(stderr, "silica hub token: %v\n", err)
		return exitFailure
	}
	var st hub.TokenStatus
	switch pos[0] {
	case "status":
		err = s.backend.call(http.MethodGet, hubRoute+"/token", nil, &st)
	case "delete":
		err = s.backend.call(http.MethodDelete, hubRoute+"/token", nil, &st)
	case "set":
		var token string
		if token, err = readToken(*tokenFile, os.Stdin); err != nil {
			fmt.Fprintf(stderr, "silica hub token: %v\n", err)
			return exitUsage
		}
		err = s.backend.call(http.MethodPut, hubRoute+"/token", admin.TokenRequest{Token: token}, &st)
	default:
		fmt.Fprint(stderr, hubUsage)
		return exitUsage
	}
	if err != nil {
		return s.fail(err)
	}
	fmt.Fprintln(stdout, tokenText(st))
	return exitOK
}

func hubStatus(socket string, stdout, stderr io.Writer) int {
	s, err := newHubSession("hub status", socket, stdout, stderr)
	if err != nil {
		fmt.Fprintf(stderr, "silica hub status: %v\n", err)
		return exitFailure
	}
	var info admin.HubInfo
	if err := s.backend.call(http.MethodGet, hubRoute, nil, &info); err != nil {
		return s.fail(err)
	}
	fmt.Fprintf(stdout, "hub:        %s\nmodels dir: %s\ntoken:      %s\n", info.BaseURL, strOr(info.ModelsDir, "none (downloads disabled)"), tokenText(info.Token))
	return exitOK
}

func tokenText(st hub.TokenStatus) string {
	if !st.Configured {
		return "no hub token configured"
	}
	return "hub token configured (" + st.Source + ")"
}

// readToken reads the token from a file or, when none is named, from a piped standard input. A terminal is
// refused: typing a token would echo it, and an argument would end up in the shell history.
func readToken(path string, stdin *os.File) (string, error) {
	var r io.Reader = stdin
	if path != "" {
		f, err := os.Open(path)
		if err != nil {
			return "", err
		}
		defer f.Close()
		r = f
	} else if isTerminal(stdin) {
		return "", errors.New("pipe the token on standard input or use --token-file, for example: pbpaste | silica hub token set")
	}
	line, err := bufio.NewReader(io.LimitReader(r, maxTokenInputBytes)).ReadString('\n')
	if err != nil && !errors.Is(err, io.EOF) {
		return "", err
	}
	token := strings.TrimSpace(line)
	if token == "" {
		return "", errors.New("no token given")
	}
	return token, nil
}

func isTerminal(w io.Writer) bool {
	f, ok := w.(*os.File)
	if !ok {
		return false
	}
	info, err := f.Stat()
	return err == nil && info.Mode()&os.ModeCharDevice != 0
}
