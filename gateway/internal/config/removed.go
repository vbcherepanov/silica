package config

import (
	"flag"
	"fmt"
	"sort"

	"gopkg.in/yaml.v3"
)

const sshHint = "reach a remote Mac through an SSH tunnel or a VPN"

// removedServerKeys are server: settings that no longer exist, with what to do instead.
var removedServerKeys = map[string]string{
	"admin_remote":      "the admin API exists only on the local Unix socket (server.admin_socket); " + sshHint + ", ssh can forward the socket",
	"admin_key":         "the admin API is protected by the socket and its peer-uid check, there is no admin key",
	"admin_allow_cidrs": "the admin API exists only on the local Unix socket (server.admin_socket)",
	"metrics_key":       "GET /metrics exists only on the admin socket (server.admin_socket)",
	"cors_origins":      "the gateway never sends CORS headers; call it from a local process or through an SSH tunnel",
	"trusted_proxies":   "the client address is always the TCP peer; there is no reverse-proxy support",
	"insecure_http":     "there is no plain-HTTP network mode: a non-loopback server.host always uses TLS (silica tls init, or server.tls.cert_file)",
}

// removedFlags are serve flags that no longer exist.
var removedFlags = map[string]struct {
	boolean bool
	hint    string
}{
	"tls-self-signed": {true, "run 'silica tls init' to create a local CA and a server certificate, or use --tls-cert and --tls-key"},
	"admin-remote":    {true, removedServerKeys["admin_remote"]},
	"admin-key":       {false, removedServerKeys["admin_key"]},
	"insecure-http":   {true, removedServerKeys["insecure_http"]},
}

// rejectRemovedKeys fails when the YAML still uses a removed server: setting.
func rejectRemovedKeys(data []byte) error {
	var doc yaml.Node
	if err := yaml.Unmarshal(data, &doc); err != nil || len(doc.Content) == 0 {
		return nil // syntax errors are reported by the real decoder
	}
	root := doc.Content[0]
	if root.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(root.Content); i += 2 {
		if root.Content[i].Value != "server" || root.Content[i+1].Kind != yaml.MappingNode {
			continue
		}
		srv := root.Content[i+1]
		for j := 0; j+1 < len(srv.Content); j += 2 {
			key, val := srv.Content[j].Value, srv.Content[j+1]
			if hint, gone := removedServerKeys[key]; gone {
				return fieldErr("server."+key, "removed: %s", hint)
			}
			if key == "tls" && val.Kind == yaml.MappingNode {
				for k := 0; k+1 < len(val.Content); k += 2 {
					if val.Content[k].Value == "self_signed" {
						return fieldErr("server.tls.self_signed", "removed: %s", removedFlags["tls-self-signed"].hint)
					}
				}
			}
		}
	}
	return nil
}

// removedFlag accepts a removed flag so that using it produces a clear message instead of "not defined".
type removedFlag struct{ boolean bool }

func (removedFlag) String() string     { return "" }
func (removedFlag) Set(string) error   { return nil }
func (r removedFlag) IsBoolFlag() bool { return r.boolean }

func registerRemovedFlags(fs *flag.FlagSet) {
	names := make([]string, 0, len(removedFlags))
	for n := range removedFlags {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, n := range names {
		fs.Var(removedFlag{boolean: removedFlags[n].boolean}, n, "REMOVED: "+removedFlags[n].hint)
	}
}

// rejectRemovedFlags fails when a removed flag was given.
func rejectRemovedFlags(set map[string]bool) error {
	names := make([]string, 0, len(removedFlags))
	for n := range removedFlags {
		if set[n] {
			names = append(names, n)
		}
	}
	if len(names) == 0 {
		return nil
	}
	sort.Strings(names)
	return fmt.Errorf("config: flag --%s was removed: %s", names[0], removedFlags[names[0]].hint)
}
