package security

import (
	"fmt"
	"net/netip"
	"strings"
)

// NetSet is a list of address prefixes.
type NetSet []netip.Prefix

// ParsePrefixes parses CIDR blocks; a bare address means a single host.
func ParsePrefixes(list []string) (NetSet, error) {
	set := make(NetSet, 0, len(list))
	for _, raw := range list {
		raw = strings.TrimSpace(raw)
		if p, err := netip.ParsePrefix(raw); err == nil {
			set = append(set, p.Masked())
			continue
		}
		a, err := netip.ParseAddr(raw)
		if err != nil {
			return nil, fmt.Errorf("%q is not a CIDR block or an IP address", raw)
		}
		a = a.Unmap()
		set = append(set, netip.PrefixFrom(a, a.BitLen()))
	}
	return set, nil
}

// Contains reports whether a is inside any prefix.
func (s NetSet) Contains(a netip.Addr) bool {
	a = a.Unmap()
	for _, p := range s {
		if p.Contains(a) {
			return true
		}
	}
	return false
}
