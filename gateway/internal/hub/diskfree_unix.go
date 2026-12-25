//go:build unix

package hub

import "github.com/vbcherepanov/silica/gateway/internal/sysinfo"

// FreeBytes is the disk space available to an unprivileged process on the filesystem holding dir.
func FreeBytes(dir string) (int64, error) {
	space, err := sysinfo.Disk(dir)
	if err != nil {
		return 0, err
	}
	return space.FreeBytes, nil
}
