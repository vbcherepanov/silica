//go:build darwin

package sysinfo

import (
	"fmt"

	"golang.org/x/sys/unix"
)

const (
	sysctlMemSize  = "hw.memsize"
	sysctlCPUBrand = "machdep.cpu.brand_string"
)

// Detect reads the chip name and physical memory through sysctl.
func Detect() (Host, error) {
	mem, err := unix.SysctlUint64(sysctlMemSize)
	if err != nil {
		return Host{}, fmt.Errorf("sysctl %s: %w", sysctlMemSize, err)
	}
	chip, err := unix.Sysctl(sysctlCPUBrand)
	if err != nil {
		return Host{}, fmt.Errorf("sysctl %s: %w", sysctlCPUBrand, err)
	}
	return Host{Chip: chip, MemoryTotalBytes: int64(mem)}, nil
}
