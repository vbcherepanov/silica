//go:build !darwin && !linux

package security

import (
	"errors"
	"net"
)

// PeerUID is not available on this platform, so the admin socket refuses every peer.
func PeerUID(net.Conn) (uint32, error) {
	return 0, errors.New("peer credentials are not supported on this platform")
}
