package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/security"
)

const tlsUsage = "usage:\n  silica tls init [--state-dir DIR] [--name NAME ...] [--ip IP ...]\n  silica tls ca [--state-dir DIR]\n  silica tls status [--state-dir DIR]\n"

// defaultStateDir is the directory of the default admin socket.
func defaultStateDir() (string, error) {
	sock, err := config.ExpandHome(config.DefaultAdminSocket)
	if err != nil {
		return "", err
	}
	return filepath.Dir(sock), nil
}

type listFlag []string

func (l *listFlag) String() string     { return strings.Join(*l, ",") }
func (l *listFlag) Set(v string) error { *l = append(*l, v); return nil }

func tlsCommand(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, tlsUsage)
		return exitUsage
	}
	fs := flag.NewFlagSet("tls "+args[0], flag.ContinueOnError)
	fs.SetOutput(stderr)
	def, err := defaultStateDir()
	if err != nil {
		fmt.Fprintf(stderr, "silica tls: %v\n", err)
		return exitFailure
	}
	state := fs.String("state-dir", def, "state directory (holds the tls/ directory)")
	var names, ips listFlag
	if args[0] == "init" {
		fs.Var(&names, "name", "DNS name the server certificate must cover (repeatable)")
		fs.Var(&ips, "ip", "IP address the server certificate must cover (repeatable)")
	}
	if err := fs.Parse(args[1:]); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return exitOK
		}
		return exitUsage
	}
	if fs.NArg() != 0 {
		fmt.Fprint(stderr, tlsUsage)
		return exitUsage
	}
	dir, err := config.ExpandHome(*state)
	if err != nil {
		fmt.Fprintf(stderr, "silica tls: %v\n", err)
		return exitUsage
	}
	var code int
	switch args[0] {
	case "init":
		code = tlsInit(dir, security.Names{DNS: names, IPs: ips}, stdout, stderr)
	case "ca":
		code = tlsCA(dir, stdout, stderr)
	case "status":
		code = tlsStatus(dir, time.Now(), stdout, stderr)
	default:
		fmt.Fprintf(stderr, "silica tls: unknown command %q\n%s", args[0], tlsUsage)
		return exitUsage
	}
	return code
}

func tlsInit(dir string, extra security.Names, stdout, stderr io.Writer) int {
	ca, err := security.InitCA(dir, extra, "", time.Now())
	if err != nil {
		fmt.Fprintf(stderr, "silica tls init: %v\n", err)
		return exitFailure
	}
	st, err := security.ReadStatus(dir)
	if err != nil {
		fmt.Fprintf(stderr, "silica tls init: %v\n", err)
		return exitFailure
	}
	fmt.Fprintf(stdout, "ca_certificate: %s\nca_sha256: %s\n", security.CACertPath(dir), security.Fingerprint(ca.Cert.Raw))
	printServer(stdout, st.Server)
	fmt.Fprintln(stderr, "Trust ca_certificate on every client machine; nothing else needs to be copied. Start the gateway with --host <address>.")
	return exitOK
}

func printServer(w io.Writer, s *security.CertInfo) {
	if s == nil {
		return
	}
	fmt.Fprintf(w, "server_certificate: %s\nserver_sha256: %s\nserver_valid_until: %s\nserver_names: %s\nserver_ips: %s\n",
		s.Path, s.FingerprintSHA256, s.NotAfter.Format(time.RFC3339), strings.Join(s.DNSNames, ", "), strings.Join(s.IPAddresses, ", "))
}

func tlsCA(dir string, stdout, stderr io.Writer) int {
	raw, err := os.ReadFile(security.CACertPath(dir))
	if err != nil {
		fmt.Fprintf(stderr, "silica tls ca: %v (run `silica tls init` first)\n", err)
		return exitFailure
	}
	if _, err := stdout.Write(raw); err != nil {
		fmt.Fprintf(stderr, "silica tls ca: %v\n", err)
		return exitFailure
	}
	return exitOK
}

func tlsStatus(dir string, now time.Time, stdout, stderr io.Writer) int {
	st, err := security.ReadStatus(dir)
	if err != nil {
		fmt.Fprintf(stderr, "silica tls status: %v\n", err)
		return exitFailure
	}
	fmt.Fprintf(stdout, "ca_certificate: %s\nca_sha256: %s\nca_valid_until: %s\n", st.CA.Path, st.CA.FingerprintSHA256, st.CA.NotAfter.Format(time.RFC3339))
	printServer(stdout, st.Server)
	warn := func(what string, until time.Time) {
		if now.Add(security.RenewBefore).After(until) {
			fmt.Fprintf(stdout, "warning: %s expires %s\n", what, until.Format(time.RFC3339))
		}
	}
	warn("the CA certificate", st.CA.NotAfter)
	if st.Server == nil {
		fmt.Fprintln(stdout, "warning: no server certificate yet; it is issued by `silica tls init` or at the next start")
		return exitOK
	}
	warn("the server certificate (renewed automatically at start)", st.Server.NotAfter)
	return exitOK
}
