//go:build unix

package sysinfo

import (
	"fmt"
	"syscall"
)

// Disk reads the size and free space of the filesystem holding dir; dir must exist.
func Disk(dir string) (DiskSpace, error) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(dir, &st); err != nil {
		return DiskSpace{}, fmt.Errorf("read disk space of %s: %w", dir, err)
	}
	bsize := int64(st.Bsize)
	return DiskSpace{ //nolint:gosec // block counts of a real filesystem fit int64
		TotalBytes: int64(st.Blocks) * bsize,
		FreeBytes:  int64(st.Bavail) * bsize,
	}, nil
}
