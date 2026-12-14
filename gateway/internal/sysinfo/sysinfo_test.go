package sysinfo

import (
	"errors"
	"runtime"
	"testing"
)

func TestDetect(t *testing.T) {
	h, err := Detect()
	if runtime.GOOS != "darwin" {
		if !errors.Is(err, ErrUnsupported) {
			t.Fatalf("got %v", err)
		}
		return
	}
	if err != nil || h.MemoryTotalBytes <= 0 || h.Chip == "" {
		t.Fatalf("%+v %v", h, err)
	}
}

func TestSystemReader(t *testing.T) {
	sys := NewSystem()
	swap, swapErr := sys.SwapUsedBytes()
	avail, availErr := sys.AvailableMemoryBytes()
	if runtime.GOOS != "darwin" {
		if !errors.Is(swapErr, ErrUnsupported) || !errors.Is(availErr, ErrUnsupported) {
			t.Fatalf("got %v %v", swapErr, availErr)
		}
		return
	}
	if swapErr != nil || swap < 0 {
		t.Fatalf("swap used %d: %v", swap, swapErr)
	}
	if availErr != nil || avail <= 0 {
		t.Fatalf("available %d: %v", avail, availErr)
	}
}
