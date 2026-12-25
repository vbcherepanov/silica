//go:build !unix

package sysinfo

import "fmt"

// Disk is not available on this platform.
func Disk(string) (DiskSpace, error) {
	return DiskSpace{}, fmt.Errorf("disk space: %w", ErrUnsupported)
}
