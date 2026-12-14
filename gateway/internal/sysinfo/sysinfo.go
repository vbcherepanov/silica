// Package sysinfo reads host facts (chip name, physical memory).
package sysinfo

import "errors"

// ErrUnsupported means host facts are not available on this platform.
var ErrUnsupported = errors.New("host information is not supported on this platform")

// Host describes the machine the gateway runs on.
type Host struct {
	Chip             string `json:"chip"`
	MemoryTotalBytes int64  `json:"memory_total_bytes"`
}
