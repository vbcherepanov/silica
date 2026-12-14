//go:build !darwin

package sysinfo

type unsupportedSystem struct{}

// NewSystem returns a reader whose every call fails with ErrUnsupported.
func NewSystem() System { return unsupportedSystem{} }

func (unsupportedSystem) SwapUsedBytes() (int64, error)        { return 0, ErrUnsupported }
func (unsupportedSystem) AvailableMemoryBytes() (int64, error) { return 0, ErrUnsupported }
