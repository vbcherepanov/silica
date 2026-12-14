package security

import (
	"net"
	"net/http"
	"net/netip"
)

// Peer is the address of the TCP peer, the only client address the gateway trusts; the zero Addr
// when it cannot be parsed.
func Peer(r *http.Request) netip.Addr {
	host, _, err := net.SplitHostPort(r.RemoteAddr)
	if err != nil {
		host = r.RemoteAddr
	}
	a, err := netip.ParseAddr(host)
	if err != nil {
		return netip.Addr{}
	}
	return a.Unmap().WithZone("")
}
