//go:build !darwin

package sysinfo

// Detect is only implemented for macOS.
func Detect() (Host, error) { return Host{}, ErrUnsupported }
