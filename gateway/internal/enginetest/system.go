package enginetest

import (
	"sync"

	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
)

// System is a scriptable sysinfo.System.
type System struct {
	mu       sync.Mutex
	swapUsed int64
	avail    int64
	swapErr  error
	availErr error
	availFn  func() int64
}

var _ sysinfo.System = (*System)(nil)

// NewSystem returns a fake with the given swap in use and plenty of available memory.
func NewSystem(swapUsed int64) *System {
	return &System{swapUsed: swapUsed, avail: 1 << 50}
}

// SetSwapUsed changes the reported swap usage.
func (s *System) SetSwapUsed(v int64) {
	s.mu.Lock()
	s.swapUsed = v
	s.mu.Unlock()
}

// SetAvailable changes the reported available memory.
func (s *System) SetAvailable(v int64) {
	s.mu.Lock()
	s.avail = v
	s.mu.Unlock()
}

// SetAvailableFunc computes the reported available memory on every call (nil restores the fixed value).
func (s *System) SetAvailableFunc(f func() int64) {
	s.mu.Lock()
	s.availFn = f
	s.mu.Unlock()
}

// FailSwap makes SwapUsedBytes return err (nil restores it).
func (s *System) FailSwap(err error) {
	s.mu.Lock()
	s.swapErr = err
	s.mu.Unlock()
}

// FailAvailable makes AvailableMemoryBytes return err (nil restores it).
func (s *System) FailAvailable(err error) {
	s.mu.Lock()
	s.availErr = err
	s.mu.Unlock()
}

func (s *System) SwapUsedBytes() (int64, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.swapUsed, s.swapErr
}

func (s *System) AvailableMemoryBytes() (int64, error) {
	s.mu.Lock()
	fn, avail, err := s.availFn, s.avail, s.availErr
	s.mu.Unlock()
	if fn != nil && err == nil {
		return fn(), nil
	}
	return avail, err
}
