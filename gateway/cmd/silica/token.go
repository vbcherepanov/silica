package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/admin"
	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/tokens"
)

const tokenUsage = `usage:
  silica token create --label L [--models a,b] [--expires 90d] [--rate N/min] [--max-parallel N] [--cidr C ...]
  silica token list
  silica token revoke ID
  silica token rotate ID [--overlap 10m]
common flags: --socket PATH  --state-dir DIR
`

// tokenBackend is the admin socket of a running gateway, or the state file when none answers.
type tokenBackend interface {
	create(spec tokens.Spec) (admin.TokenCreated, error)
	list() (admin.TokenList, error)
	revoke(id string) (tokens.Info, error)
	rotate(id string, overlap string) (admin.TokenCreated, error)
}

type tokenFlags struct {
	socket, state string
	label, models string
	expires, rate string
	overlap       string
	maxParallel   int
	cidrs         listFlag
}

func tokenCommand(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, tokenUsage)
		return exitUsage
	}
	fs := flag.NewFlagSet("token "+args[0], flag.ContinueOnError)
	fs.SetOutput(stderr)
	var f tokenFlags
	state, err := defaultStateDir()
	if err != nil {
		fmt.Fprintf(stderr, "silica token: %v\n", err)
		return exitFailure
	}
	fs.StringVar(&f.socket, "socket", config.DefaultAdminSocket, "admin socket path")
	fs.StringVar(&f.state, "state-dir", state, "state directory, used when no gateway answers on the socket")
	switch args[0] {
	case "create":
		fs.StringVar(&f.label, "label", "", "name of the client (required)")
		fs.StringVar(&f.models, "models", "", "comma-separated model ids or aliases the token may use (default: all)")
		fs.StringVar(&f.expires, "expires", "", "lifetime, for example 90d or 12h (default: never)")
		fs.StringVar(&f.rate, "rate", "", "requests per minute, N or N/min (default: unlimited)")
		fs.IntVar(&f.maxParallel, "max-parallel", 0, "requests in flight at once (default: unlimited)")
		fs.Var(&f.cidrs, "cidr", "client network the token works from (repeatable)")
	case "rotate":
		fs.StringVar(&f.overlap, "overlap", "", "how long the old secret keeps working, up to 24h (default: not at all)")
	case "list", "revoke":
	default:
		fmt.Fprintf(stderr, "silica token: unknown command %q\n%s", args[0], tokenUsage)
		return exitUsage
	}
	if err := fs.Parse(reorderFlags(args[1:])); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return exitOK
		}
		return exitUsage
	}
	need := 0
	if args[0] == "revoke" || args[0] == "rotate" {
		need = 1
	}
	if fs.NArg() != need {
		fmt.Fprint(stderr, tokenUsage)
		return exitUsage
	}
	be, err := openBackend(f, stderr)
	if err != nil {
		fmt.Fprintf(stderr, "silica token: %v\n", err)
		return exitFailure
	}
	defer be.close()
	return runToken(args[0], fs.Arg(0), f, be.tokenBackend, stdout, stderr)
}

// reorderFlags moves the positional ID behind the flags so both orders work; every token flag takes a value.
func reorderFlags(args []string) []string {
	var flags, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		if strings.HasPrefix(a, "-") {
			flags = append(flags, a)
			if !strings.Contains(a, "=") && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
			continue
		}
		pos = append(pos, a)
	}
	return append(flags, pos...)
}

func runToken(cmd, id string, f tokenFlags, be tokenBackend, stdout, stderr io.Writer) int {
	switch cmd {
	case "create":
		spec, err := f.spec()
		if err != nil {
			fmt.Fprintf(stderr, "silica token create: %v\n", err)
			return exitUsage
		}
		created, err := be.create(spec)
		return printCreated(created, err, "create", stdout, stderr)
	case "rotate":
		created, err := be.rotate(id, f.overlap)
		return printCreated(created, err, "rotate", stdout, stderr)
	case "revoke":
		info, err := be.revoke(id)
		if err != nil {
			fmt.Fprintf(stderr, "silica token revoke: %v\n", err)
			return exitFailure
		}
		fmt.Fprintf(stdout, "revoked: %s (%s)\n", info.ID, info.Label)
		return exitOK
	default:
		return listTokens(be, stdout, stderr)
	}
}

func (f tokenFlags) spec() (tokens.Spec, error) {
	rate := 0
	if f.rate != "" {
		n, err := strconv.Atoi(strings.TrimSuffix(f.rate, "/min"))
		if err != nil {
			return tokens.Spec{}, fmt.Errorf("--rate %q must look like 60 or 60/min", f.rate)
		}
		rate = n
	}
	var models []string
	for _, m := range strings.Split(f.models, ",") {
		if m = strings.TrimSpace(m); m != "" {
			models = append(models, m)
		}
	}
	return tokens.Spec{Label: f.label, Models: models, ExpiresIn: f.expires, RatePerMin: rate, MaxParallel: f.maxParallel, CIDRs: f.cidrs}, nil
}

func printCreated(c admin.TokenCreated, err error, verb string, stdout, stderr io.Writer) int {
	if err != nil {
		fmt.Fprintf(stderr, "silica token %s: %v\n", verb, err)
		return exitFailure
	}
	fmt.Fprintln(stdout, c.Token)
	fmt.Fprintf(stdout, "id: %s\n", c.Info.ID)
	fmt.Fprintf(stderr, "label: %s\nThis token is shown only once; store it now.\n", c.Info.Label)
	if c.Info.ExpiresAt != nil {
		fmt.Fprintf(stderr, "expires: %s\n", c.Info.ExpiresAt.Format(time.RFC3339))
	}
	if c.Info.PreviousValidUntil != nil {
		fmt.Fprintf(stderr, "the previous secret works until %s\n", c.Info.PreviousValidUntil.Format(time.RFC3339))
	}
	return exitOK
}

func listTokens(be tokenBackend, stdout, stderr io.Writer) int {
	list, err := be.list()
	if err != nil {
		fmt.Fprintf(stderr, "silica token list: %v\n", err)
		return exitFailure
	}
	tw := tabwriter.NewWriter(stdout, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "ID\tLABEL\tSTATE\tEXPIRES\tLAST USED\tMODELS\tRATE\tPARALLEL\tCIDRS")
	for _, t := range list.Tokens {
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", t.ID, t.Label, t.State, when(t.ExpiresAt, "never"), when(t.LastUsedAt, "-"),
			orAll(t.Models), limit(t.RatePerMin, "/min"), limit(t.MaxParallel, ""), orAll(t.CIDRs))
	}
	for _, c := range list.ConfigTokens {
		fmt.Fprintf(tw, "%s\t%s\tconfig\tnever\t-\tall\t-\t-\tall\n", c.ID, c.Label)
	}
	if err := tw.Flush(); err != nil {
		fmt.Fprintf(stderr, "silica token list: %v\n", err)
		return exitFailure
	}
	return exitOK
}

func when(t *time.Time, none string) string {
	if t == nil {
		return none
	}
	return t.Local().Format("2006-01-02 15:04")
}

func orAll(in []string) string {
	if len(in) == 0 {
		return "all"
	}
	return strings.Join(in, ",")
}

func limit(n int, unit string) string {
	if n <= 0 {
		return "-"
	}
	return strconv.Itoa(n) + unit
}

// backend owns the chosen transport.
type backend struct {
	tokenBackend
	closeFn func() error
}

func (b backend) close() {
	if b.closeFn != nil {
		_ = b.closeFn() //nolint:errcheck // a failed final flush is reported by the store itself
	}
}

func openBackend(f tokenFlags, stderr io.Writer) (backend, error) {
	sock, err := config.ExpandHome(f.socket)
	if err != nil {
		return backend{}, err
	}
	conn, err := net.DialTimeout("unix", sock, adminDialTO)
	if err == nil {
		if cerr := conn.Close(); cerr != nil {
			return backend{}, cerr
		}
		return backend{tokenBackend: socketBackend{socket: sock}}, nil
	}
	dir, err := config.ExpandHome(f.state)
	if err != nil {
		return backend{}, err
	}
	path := filepath.Join(dir, tokens.FileName)
	fmt.Fprintf(stderr, "no gateway answers on %s; editing %s directly\n", sock, path)
	store := tokens.OpenStore(path, nil)
	return backend{tokenBackend: fileBackend{store: store}, closeFn: store.Close}, nil
}

type fileBackend struct{ store *tokens.Store }

func (b fileBackend) create(spec tokens.Spec) (admin.TokenCreated, error) {
	secret, info, err := b.store.Create(spec)
	return admin.TokenCreated{Token: secret, Info: info}, err
}

func (b fileBackend) list() (admin.TokenList, error) {
	return admin.TokenList{Tokens: b.store.List(), ConfigTokens: []tokens.ConfigInfo{}}, nil
}

func (b fileBackend) revoke(id string) (tokens.Info, error) { return b.store.Revoke(id) }

func (b fileBackend) rotate(id, overlap string) (admin.TokenCreated, error) {
	var d time.Duration
	if overlap != "" {
		var err error
		if d, err = tokens.ParseDuration(overlap); err != nil {
			return admin.TokenCreated{}, err
		}
	}
	secret, info, err := b.store.Rotate(id, d)
	return admin.TokenCreated{Token: secret, Info: info}, err
}

type socketBackend struct{ socket string }

func (b socketBackend) call(method, route string, in, out any) error {
	return b.callContext(context.Background(), method, route, in, out)
}

func (b socketBackend) callContext(ctx context.Context, method, route string, in, out any) error {
	body := ""
	if in != nil {
		raw, err := json.Marshal(in)
		if err != nil {
			return err
		}
		body = string(raw)
	}
	var buf bytes.Buffer
	status, err := adminRequest(ctx, b.socket, method, route, body, &buf)
	if err != nil {
		return err
	}
	if status >= http.StatusBadRequest {
		return apiError(status, buf.Bytes())
	}
	return json.Unmarshal(buf.Bytes(), out)
}

func apiError(status int, raw []byte) error {
	var eb admin.ErrorBody
	if json.Unmarshal(raw, &eb) != nil || eb.Error.Message == "" {
		return fmt.Errorf("gateway answered status %d", status)
	}
	msg := eb.Error.Message
	for _, f := range eb.Error.Fields {
		msg += fmt.Sprintf("\n  %s: %s", f.Path, f.Message)
	}
	if d := eb.Error.Details; d != nil && len(d.Variants) > 0 {
		msg += "\n  variants: " + strings.Join(d.Variants, ", ")
	}
	return errors.New(msg)
}

func (b socketBackend) create(spec tokens.Spec) (admin.TokenCreated, error) {
	var out admin.TokenCreated
	err := b.call(http.MethodPost, "/admin/api/tokens", spec, &out)
	return out, err
}

func (b socketBackend) list() (admin.TokenList, error) {
	var out admin.TokenList
	err := b.call(http.MethodGet, "/admin/api/tokens", nil, &out)
	return out, err
}

func (b socketBackend) revoke(id string) (tokens.Info, error) {
	var out tokens.Info
	err := b.call(http.MethodDelete, "/admin/api/tokens/"+id, nil, &out)
	return out, err
}

func (b socketBackend) rotate(id, overlap string) (admin.TokenCreated, error) {
	var out admin.TokenCreated
	var in any
	if overlap != "" {
		in = admin.RotateRequest{Overlap: overlap}
	}
	err := b.call(http.MethodPost, "/admin/api/tokens/"+id+"/rotate", in, &out)
	return out, err
}
