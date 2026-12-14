//go:build !unix

package hub

import "errors"

// FreeBytes is not available on this platform.
func FreeBytes(string) (int64, error) {
	return 0, errors.New("free disk space cannot be read on this platform")
}
