//go:build !unix

package respcache

import (
	"errors"
	"os"
)

// ErrLocked means another process holds the cache directory.
var ErrLocked = errors.New("response cache: the directory is in use by another process")

// lockFile is a no-op where the platform has no advisory file lock.
func lockFile(string) (*os.File, error) { return nil, nil }
