//go:build unix

package respcache

import (
	"errors"
	"fmt"
	"os"
	"syscall"
)

// ErrLocked means another process holds the cache directory.
var ErrLocked = errors.New("response cache: the directory is in use by another process")

// lockFile takes an exclusive lock that lives as long as the returned file stays open (or the process lives).
func lockFile(path string) (*os.File, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_RDWR, fileMode)
	if err != nil {
		return nil, fmt.Errorf("response cache: open the lock file: %w", err)
	}
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		cerr := f.Close()
		if errors.Is(err, syscall.EWOULDBLOCK) {
			return nil, errors.Join(ErrLocked, cerr)
		}
		return nil, errors.Join(fmt.Errorf("response cache: lock the directory: %w", err), cerr)
	}
	return f, nil
}
