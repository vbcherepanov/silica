//go:build darwin

package sysinfo

import (
	"encoding/binary"
	"fmt"

	"golang.org/x/sys/unix"
)

const (
	sysctlSwapUsage     = "vm.swapusage"
	sysctlPageSize      = "hw.pagesize"
	swapUsageUsedOffset = 16
	swapUsageMinSize    = swapUsageUsedOffset + 8
)

// availablePageCounters are the page counters whose sum is the memory a new process can get:
// free pages, purgeable pages and the file cache. Speculative pages are not listed because
// the file-cache counter already includes them.
var availablePageCounters = []string{
	"vm.page_free_count", "vm.page_purgeable_count", "vm.page_pageable_external_count",
}

type darwinSystem struct{}

// NewSystem returns the sysctl-backed reader.
func NewSystem() System { return darwinSystem{} }

// SwapUsedBytes parses struct xsw_usage {u64 total; u64 avail; u64 used; ...}.
func (darwinSystem) SwapUsedBytes() (int64, error) {
	raw, err := unix.SysctlRaw(sysctlSwapUsage)
	if err != nil {
		return 0, fmt.Errorf("sysctl %s: %w", sysctlSwapUsage, err)
	}
	if len(raw) < swapUsageMinSize {
		return 0, fmt.Errorf("sysctl %s: short answer of %d bytes", sysctlSwapUsage, len(raw))
	}
	return int64(binary.NativeEndian.Uint64(raw[swapUsageUsedOffset:])), nil
}

func (darwinSystem) AvailableMemoryBytes() (int64, error) {
	pageSize, err := sysctlInt(sysctlPageSize)
	if err != nil {
		return 0, err
	}
	var pages int64
	for _, name := range availablePageCounters {
		n, err := sysctlInt(name)
		if err != nil {
			return 0, err
		}
		pages += n
	}
	return pages * pageSize, nil
}

// sysctlInt reads an integer sysctl whose width (4 or 8 bytes) varies between counters.
func sysctlInt(name string) (int64, error) {
	raw, err := unix.SysctlRaw(name)
	if err != nil {
		return 0, fmt.Errorf("sysctl %s: %w", name, err)
	}
	switch len(raw) {
	case 4:
		return int64(binary.NativeEndian.Uint32(raw)), nil
	case 8:
		return int64(binary.NativeEndian.Uint64(raw)), nil
	default:
		return 0, fmt.Errorf("sysctl %s: unexpected size %d", name, len(raw))
	}
}
