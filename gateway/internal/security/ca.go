package security

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io/fs"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

// File names of the local CA inside <state dir>/tls.
const (
	TLSDirName   = "tls"
	CACertName   = "ca.crt"
	CAKeyName    = "ca.key"
	LeafCertName = "server.crt"
	LeafKeyName  = "server.key"
	NamesName    = "names.json"

	// CAValidity is the lifetime of the local CA certificate.
	CAValidity = 10 * 365 * 24 * time.Hour
	// LeafValidity is the lifetime of the server certificate; Apple clients reject longer ones.
	LeafValidity = 397 * 24 * time.Hour
	// RenewBefore is how long before expiry the server certificate is re-issued.
	RenewBefore = 30 * 24 * time.Hour

	backdate   = 5 * time.Minute
	serialBits = 128
	caName     = "silica local CA"
	leafName   = "silica server"
	localName  = "localhost"
	mdnsSuffix = ".local"
)

// ErrNoCA means the state directory has no local CA; it is never created implicitly by serve.
var ErrNoCA = errors.New("no local CA")

// Names are the names and addresses an operator asked the server certificate to cover.
type Names struct {
	DNS []string `json:"names"`
	IPs []string `json:"ips"`
}

// CA is a loaded local certificate authority.
type CA struct {
	Cert *x509.Certificate
	key  *ecdsa.PrivateKey
}

// TLSPath is the directory that holds the CA and the server certificate.
func TLSPath(stateDir string) string { return filepath.Join(stateDir, TLSDirName) }

// LeafPaths are the server certificate and key files.
func LeafPaths(stateDir string) (certFile, keyFile string) {
	return filepath.Join(TLSPath(stateDir), LeafCertName), filepath.Join(TLSPath(stateDir), LeafKeyName)
}

// CACertPath is the CA certificate file, the only thing clients need.
func CACertPath(stateDir string) string { return filepath.Join(TLSPath(stateDir), CACertName) }

// HasCA reports whether an initialised local CA exists.
func HasCA(stateDir string) bool {
	for _, n := range []string{CACertName, CAKeyName} {
		if _, err := os.Stat(filepath.Join(TLSPath(stateDir), n)); err != nil {
			return false
		}
	}
	return true
}

// InitCA creates the CA when it does not exist and issues the server certificate for the union of
// the remembered names, extra and the machine's own names. host is the configured listen host.
func InitCA(stateDir string, extra Names, host string, now time.Time) (*CA, error) {
	dir := TLSPath(stateDir)
	if _, err := EnsurePrivateDir(stateDir); err != nil {
		return nil, err
	}
	if _, err := EnsurePrivateDir(dir); err != nil {
		return nil, err
	}
	ca, err := LoadCA(stateDir)
	switch {
	case err == nil:
	case errors.Is(err, ErrNoCA):
		if ca, err = newCA(dir, now); err != nil {
			return nil, err
		}
	default:
		return nil, err
	}
	names, err := mergeNames(stateDir, extra)
	if err != nil {
		return nil, err
	}
	if err := writeNames(dir, names); err != nil {
		return nil, err
	}
	if err := ca.issueLeaf(stateDir, requiredHosts(names, host, nil), names, now); err != nil {
		return nil, err
	}
	return ca, nil
}

// EnsureLeaf re-issues the server certificate when it is missing, expires within RenewBefore or no
// longer covers the remembered names, host and extraHosts. It reports whether it issued one.
func EnsureLeaf(stateDir, host string, extraHosts []string, now time.Time) (bool, error) {
	ca, err := LoadCA(stateDir)
	if err != nil {
		return false, err
	}
	names, err := readNames(stateDir)
	if err != nil {
		return false, err
	}
	need := requiredHosts(names, host, extraHosts)
	certFile, keyFile := LeafPaths(stateDir)
	if cert, err := tls.LoadX509KeyPair(certFile, keyFile); err == nil {
		if leaf, perr := x509.ParseCertificate(cert.Certificate[0]); perr == nil &&
			now.Add(RenewBefore).Before(leaf.NotAfter) && !leaf.NotBefore.After(now) && coversAll(leaf, need) && leaf.CheckSignatureFrom(ca.Cert) == nil {
			return false, nil
		}
	}
	if err := ca.issueLeaf(stateDir, need, names, now); err != nil {
		return false, err
	}
	return true, nil
}

// restrictTLSFiles tightens a state directory restored from a backup or copied by hand: the TLS
// directory and the two private keys must not be readable by other users.
func restrictTLSFiles(stateDir string) error {
	dir := TLSPath(stateDir)
	if _, err := EnsurePrivateDir(dir); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	for _, name := range []string{CAKeyName, LeafKeyName} {
		if _, err := EnsurePrivateFile(filepath.Join(dir, name)); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
	}
	return nil
}

// LoadCA reads the CA certificate and key. Loose permissions on the TLS directory and on the key
// files are tightened first.
func LoadCA(stateDir string) (*CA, error) {
	dir := TLSPath(stateDir)
	if err := restrictTLSFiles(stateDir); err != nil {
		return nil, err
	}
	certPEM, err := os.ReadFile(filepath.Join(dir, CACertName))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, fmt.Errorf("%w in %s", ErrNoCA, dir)
	}
	if err != nil {
		return nil, fmt.Errorf("read CA certificate: %w", err)
	}
	keyPEM, err := os.ReadFile(filepath.Join(dir, CAKeyName))
	if errors.Is(err, fs.ErrNotExist) {
		return nil, fmt.Errorf("%w in %s: the CA key is missing", ErrNoCA, dir)
	}
	if err != nil {
		return nil, fmt.Errorf("read CA key: %w", err)
	}
	cert, err := parseCertPEM(certPEM)
	if err != nil {
		return nil, fmt.Errorf("CA certificate: %w", err)
	}
	blk, _ := pem.Decode(keyPEM)
	if blk == nil {
		return nil, errors.New("CA key: no PEM block")
	}
	key, err := x509.ParseECPrivateKey(blk.Bytes)
	if err != nil {
		return nil, fmt.Errorf("CA key: %w", err)
	}
	return &CA{Cert: cert, key: key}, nil
}

func parseCertPEM(raw []byte) (*x509.Certificate, error) {
	blk, _ := pem.Decode(raw)
	if blk == nil || blk.Type != "CERTIFICATE" {
		return nil, errors.New("no CERTIFICATE PEM block")
	}
	return x509.ParseCertificate(blk.Bytes)
}

func newCA(dir string, now time.Time) (*CA, error) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, fmt.Errorf("generate CA key: %w", err)
	}
	serial, err := randomSerial()
	if err != nil {
		return nil, err
	}
	tmpl := &x509.Certificate{
		SerialNumber: serial, Subject: pkix.Name{CommonName: caName, Organization: []string{"silica"}},
		NotBefore: now.Add(-backdate), NotAfter: now.Add(CAValidity),
		KeyUsage: x509.KeyUsageCertSign | x509.KeyUsageCRLSign, BasicConstraintsValid: true, IsCA: true, MaxPathLen: 0, MaxPathLenZero: true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		return nil, fmt.Errorf("create CA certificate: %w", err)
	}
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		return nil, fmt.Errorf("encode CA key: %w", err)
	}
	if err := writePrivate(filepath.Join(dir, CAKeyName), pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER})); err != nil {
		return nil, err
	}
	if err := writePrivate(filepath.Join(dir, CACertName), pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})); err != nil {
		return nil, err
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		return nil, fmt.Errorf("parse CA certificate: %w", err)
	}
	return &CA{Cert: cert, key: key}, nil
}

func (c *CA) issueLeaf(stateDir string, hosts []string, remembered Names, now time.Time) error {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return fmt.Errorf("generate server key: %w", err)
	}
	serial, err := randomSerial()
	if err != nil {
		return err
	}
	dns, ips := splitHosts(append(hosts, machineNames()...))
	dns, ips = mergeSAN(dns, ips, remembered)
	tmpl := &x509.Certificate{
		SerialNumber: serial, Subject: pkix.Name{CommonName: leafName, Organization: []string{"silica"}},
		NotBefore: now.Add(-backdate), NotAfter: now.Add(LeafValidity),
		KeyUsage: x509.KeyUsageDigitalSignature, ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		BasicConstraintsValid: true, DNSNames: dns, IPAddresses: ips,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, c.Cert, &key.PublicKey, c.key)
	if err != nil {
		return fmt.Errorf("create server certificate: %w", err)
	}
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		return fmt.Errorf("encode server key: %w", err)
	}
	certFile, keyFile := LeafPaths(stateDir)
	// the key first: a reader that sees the new certificate must find its key already in place
	if err := writePrivate(keyFile, pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER})); err != nil {
		return err
	}
	return writePrivate(certFile, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}))
}

func randomSerial() (*big.Int, error) {
	n, err := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), serialBits))
	if err != nil {
		return nil, fmt.Errorf("generate serial number: %w", err)
	}
	return n, nil
}

// writePrivate writes a 0600 file through a temp file and a rename.
func writePrivate(path string, data []byte) (err error) {
	tmp, err := os.CreateTemp(filepath.Dir(path), ".tls-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp file for %s: %w", path, err)
	}
	defer func() {
		if err != nil {
			if rmErr := os.Remove(tmp.Name()); rmErr != nil && !errors.Is(rmErr, fs.ErrNotExist) {
				err = errors.Join(err, rmErr)
			}
		}
	}()
	if err = tmp.Chmod(privateFileMode); err != nil {
		return errors.Join(fmt.Errorf("restrict %s: %w", path, err), tmp.Close())
	}
	if _, err = tmp.Write(data); err != nil {
		return errors.Join(fmt.Errorf("write %s: %w", path, err), tmp.Close())
	}
	if err = tmp.Sync(); err != nil {
		return errors.Join(fmt.Errorf("sync %s: %w", path, err), tmp.Close())
	}
	if err = tmp.Close(); err != nil {
		return fmt.Errorf("close %s: %w", path, err)
	}
	if err = os.Rename(tmp.Name(), path); err != nil {
		return fmt.Errorf("replace %s: %w", path, err)
	}
	return nil
}

func readNames(stateDir string) (Names, error) {
	raw, err := os.ReadFile(filepath.Join(TLSPath(stateDir), NamesName))
	if errors.Is(err, fs.ErrNotExist) {
		return Names{}, nil
	}
	if err != nil {
		return Names{}, fmt.Errorf("read %s: %w", NamesName, err)
	}
	var n Names
	if err := json.Unmarshal(raw, &n); err != nil {
		return Names{}, fmt.Errorf("parse %s: %w", NamesName, err)
	}
	return n, nil
}

func writeNames(dir string, n Names) error {
	raw, err := json.MarshalIndent(n, "", "  ")
	if err != nil {
		return fmt.Errorf("encode %s: %w", NamesName, err)
	}
	return writePrivate(filepath.Join(dir, NamesName), raw)
}

func mergeNames(stateDir string, extra Names) (Names, error) {
	old, err := readNames(stateDir)
	if err != nil {
		return Names{}, err
	}
	out := Names{DNS: dedupe(append(old.DNS, extra.DNS...)), IPs: dedupe(append(old.IPs, extra.IPs...))}
	for _, ip := range out.IPs {
		if net.ParseIP(ip) == nil {
			return Names{}, fmt.Errorf("%q is not an IP address", ip)
		}
	}
	for _, n := range out.DNS {
		if n == "" || strings.ContainsAny(n, " /") || net.ParseIP(n) != nil {
			return Names{}, fmt.Errorf("%q is not a DNS name (use --ip for addresses)", n)
		}
	}
	return out, nil
}

// requiredHosts is what the certificate must cover for the server to be reachable as configured.
func requiredHosts(n Names, host string, extra []string) []string {
	out := slices.Concat(n.DNS, n.IPs, extra)
	if host != "" && !isWildcard(host) {
		out = append(out, host)
	}
	return dedupe(out)
}

func isWildcard(h string) bool {
	ip := net.ParseIP(h)
	return ip != nil && ip.IsUnspecified()
}

func splitHosts(hosts []string) (dns []string, ips []net.IP) {
	for _, h := range hosts {
		h = strings.TrimSuffix(strings.ToLower(strings.TrimSpace(h)), ".")
		switch ip := net.ParseIP(h); {
		case h == "":
		case ip != nil:
			ips = append(ips, ip)
		default:
			dns = append(dns, h)
		}
	}
	return dns, ips
}

func mergeSAN(dns []string, ips []net.IP, n Names) ([]string, []net.IP) {
	d2, i2 := splitHosts(slices.Concat(n.DNS, n.IPs))
	dns = dedupe(append(dns, d2...))
	seen := map[string]bool{}
	var out []net.IP
	for _, ip := range append(ips, i2...) {
		if k := ip.String(); !seen[k] {
			seen[k] = true
			out = append(out, ip)
		}
	}
	return dns, out
}

// machineNames are the names and addresses of this machine that clients may use.
func machineNames() []string {
	out := []string{localName, "127.0.0.1", "::1"}
	if h, err := os.Hostname(); err == nil && h != "" {
		h = strings.ToLower(strings.TrimSuffix(h, "."))
		short, _, _ := strings.Cut(h, ".")
		out = append(out, h, short+mdnsSuffix)
	}
	if addrs, err := net.InterfaceAddrs(); err == nil {
		for _, a := range addrs {
			if ipn, ok := a.(*net.IPNet); ok && (ipn.IP.IsGlobalUnicast() || ipn.IP.IsLinkLocalUnicast() && ipn.IP.To4() != nil) {
				out = append(out, ipn.IP.String())
			}
		}
	}
	return out
}

func dedupe(in []string) []string {
	seen := make(map[string]bool, len(in))
	out := make([]string, 0, len(in))
	for _, s := range in {
		if s = strings.TrimSpace(s); s != "" && !seen[s] {
			seen[s] = true
			out = append(out, s)
		}
	}
	return out
}

func coversAll(leaf *x509.Certificate, hosts []string) bool {
	for _, h := range hosts {
		if leaf.VerifyHostname(strings.TrimSuffix(h, ".")) != nil {
			return false
		}
	}
	return true
}

// Fingerprint is the SHA-256 of a DER certificate as colon-separated upper-case hex.
func Fingerprint(der []byte) string {
	sum := sha256.Sum256(der)
	h := strings.ToUpper(hex.EncodeToString(sum[:]))
	parts := make([]string, 0, len(sum))
	for i := 0; i < len(h); i += 2 {
		parts = append(parts, h[i:i+2])
	}
	return strings.Join(parts, ":")
}

// CertInfo describes one certificate for `silica tls status` and the admin API.
type CertInfo struct {
	FingerprintSHA256 string    `json:"fingerprint_sha256"`
	NotBefore         time.Time `json:"not_before"`
	NotAfter          time.Time `json:"not_after"`
	DNSNames          []string  `json:"dns_names"`
	IPAddresses       []string  `json:"ip_addresses"`
	Path              string    `json:"path,omitempty"`
}

// InfoOf summarises a certificate.
func InfoOf(c *x509.Certificate, path string) CertInfo {
	ci := CertInfo{
		FingerprintSHA256: Fingerprint(c.Raw), NotBefore: c.NotBefore.UTC(), NotAfter: c.NotAfter.UTC(),
		DNSNames: slices.Clone(c.DNSNames), IPAddresses: make([]string, 0, len(c.IPAddresses)), Path: path,
	}
	for _, ip := range c.IPAddresses {
		ci.IPAddresses = append(ci.IPAddresses, ip.String())
	}
	return ci
}

// Status is the state of the local CA directory.
type Status struct {
	CA     CertInfo
	Server *CertInfo
}

// ReadStatus reads the CA and the server certificate without changing anything.
func ReadStatus(stateDir string) (Status, error) {
	ca, err := LoadCA(stateDir)
	if err != nil {
		return Status{}, err
	}
	st := Status{CA: InfoOf(ca.Cert, CACertPath(stateDir))}
	certFile, _ := LeafPaths(stateDir)
	if raw, err := os.ReadFile(certFile); err == nil {
		leaf, perr := parseCertPEM(raw)
		if perr != nil {
			return Status{}, fmt.Errorf("server certificate: %w", perr)
		}
		info := InfoOf(leaf, certFile)
		st.Server = &info
	}
	return st, nil
}
