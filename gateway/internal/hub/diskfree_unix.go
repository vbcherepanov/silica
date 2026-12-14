//go:build unix

package hub

import (
	"fmt"
	"syscall"
)

// FreeBytes is the disk space available to an unprivileged process on the filesystem holding dir.
func FreeBytes(dir string) (int64, error) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return 0, fmt.Errorf("read free disk space of %s: %w", dir, err)
	}
	return int64(st.Bavail) * int64(st.Bsize), nil //nolint:gosec // block counts of a real filesystem fit int64
}
