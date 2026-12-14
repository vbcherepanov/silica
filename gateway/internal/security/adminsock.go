package security

import (
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

const (
	// MaxSocketPath is the longest Unix socket path every supported OS accepts (macOS: 104 bytes with the terminator).
	MaxSocketPath = 103
	// AdminSocketMode is the file mode of the admin socket.
	AdminSocketMode os.FileMode = 0o600

	staleProbeTimeout = time.Second
)

// CredReader returns the effective uid of the process on the other end of a Unix connection.
type CredReader func(net.Conn) (uint32, error)

// ListenAdminSocket opens the admin socket at path: a private parent directory (0700), a stale
// socket of a dead process replaced, the socket itself 0600. Only peers whose uid equals uid
// (read with creds) are handed to the server; the others are closed and logged.
func ListenAdminSocket(path string, uid uint32, creds CredReader, log *slog.Logger) (net.Listener, error) {
	if len(path) > MaxSocketPath {
		return nil, fmt.Errorf("admin socket path is %d bytes, the limit is %d: %s", len(path), MaxSocketPath, path)
	}
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	dir := filepath.Dir(path)
	if tightened, err := EnsurePrivateDir(dir); err != nil {
		return nil, err
	} else if tightened {
		log.Warn("admin socket directory was accessible to other users, permissions restricted", slog.String("dir", dir))
	}
	if err := removeStaleSocket(path); err != nil {
		return nil, err
	}
	ln, err := net.Listen("unix", path)
	if err != nil {
		return nil, fmt.Errorf("listen on admin socket %s: %w", path, err)
	}
	if err := os.Chmod(path, AdminSocketMode); err != nil {
		if cerr := ln.Close(); cerr != nil {
			log.Warn("close admin socket", slog.String("error", cerr.Error()))
		}
		return nil, fmt.Errorf("restrict admin socket %s: %w", path, err)
	}
	return &peerListener{Listener: ln, uid: uid, creds: creds, log: log}, nil
}

// removeStaleSocket deletes a socket file only when nothing answers on it.
func removeStaleSocket(path string) error {
	info, err := os.Lstat(path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("inspect admin socket path %s: %w", path, err)
	}
	if info.Mode()&os.ModeSocket == 0 {
		return fmt.Errorf("admin socket path %s exists and is not a socket, refusing to replace it", path)
	}
	conn, err := net.DialTimeout("unix", path, staleProbeTimeout)
	if err == nil {
		if cerr := conn.Close(); cerr != nil {
			return fmt.Errorf("close probe connection: %w", cerr)
		}
		return fmt.Errorf("admin socket %s is in use by another process", path)
	}
	if !errors.Is(err, syscall.ECONNREFUSED) {
		return fmt.Errorf("probe admin socket %s: %w", path, err)
	}
	if err := os.Remove(path); err != nil {
		return fmt.Errorf("remove stale admin socket %s: %w", path, err)
	}
	return nil
}

type peerListener struct {
	net.Listener
	uid   uint32
	creds CredReader
	log   *slog.Logger
}

func (l *peerListener) Accept() (net.Conn, error) {
	for {
		conn, err := l.Listener.Accept()
		if err != nil {
			return nil, err
		}
		uid, err := l.creds(conn)
		switch {
		case err != nil:
			l.log.Warn("admin socket: cannot read peer credentials, connection refused", slog.String("error", err.Error()))
		case uid != l.uid:
			l.log.Warn("admin socket: connection from another user refused",
				slog.Uint64("peer_uid", uint64(uid)), slog.Uint64("gateway_uid", uint64(l.uid)))
		default:
			return conn, nil
		}
		if cerr := conn.Close(); cerr != nil {
			l.log.Debug("close refused admin connection", slog.String("error", cerr.Error()))
		}
	}
}
