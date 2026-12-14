package security

import (
	"errors"
	"fmt"
	"net"
	"net/netip"
)

// ErrNotLoopback means a listener ended up bound to an address other machines can reach.
var ErrNotLoopback = errors.New("listen address is not loopback")

// ListenLoopback listens on addr (host:port) and verifies that the address actually bound is
// loopback, so a host name that resolves to another interface cannot expose the gateway.
func ListenLoopback(addr string) (net.Listener, error) {
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return nil, fmt.Errorf("listen on %s: %w", addr, err)
	}
	if err := requireLoopback(ln.Addr()); err != nil {
		if cerr := ln.Close(); cerr != nil {
			err = errors.Join(err, cerr)
		}
		return nil, fmt.Errorf("listen on %s: %w", addr, err)
	}
	return ln, nil
}

func requireLoopback(a net.Addr) error {
	tcp, ok := a.(*net.TCPAddr)
	if !ok {
		return fmt.Errorf("%w: %s", ErrNotLoopback, a)
	}
	ip, ok := netip.AddrFromSlice(tcp.IP)
	if !ok || !ip.Unmap().IsLoopback() {
		return fmt.Errorf("%w: bound to %s, reach other machines through an SSH tunnel or a VPN", ErrNotLoopback, tcp)
	}
	return nil
}
