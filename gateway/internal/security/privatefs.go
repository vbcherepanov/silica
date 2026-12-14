package security

import (
	"errors"
	"fmt"
	"os"
)

const (
	privateDirMode  os.FileMode = 0o700
	privateFileMode os.FileMode = 0o600
	// groupOtherBits are the permission bits that must be clear on private paths.
	groupOtherBits os.FileMode = 0o077
)

// EnsurePrivateDir creates dir (0700) or tightens an existing one; it reports whether it had to tighten.
func EnsurePrivateDir(dir string) (tightened bool, err error) {
	if err := os.MkdirAll(dir, privateDirMode); err != nil {
		return false, fmt.Errorf("create directory %s: %w", dir, err)
	}
	return tighten(dir)
}

// EnsurePrivateFile removes group and other access from an existing file.
func EnsurePrivateFile(path string) (tightened bool, err error) {
	return tighten(path)
}

func tighten(path string) (bool, error) {
	info, err := os.Stat(path)
	if err != nil {
		return false, fmt.Errorf("stat %s: %w", path, err)
	}
	if info.Mode().Perm()&groupOtherBits == 0 {
		return false, nil
	}
	if err := os.Chmod(path, info.Mode().Perm()&^groupOtherBits); err != nil && !errors.Is(err, os.ErrNotExist) {
		return false, fmt.Errorf("restrict %s: %w", path, err)
	}
	return true, nil
}
