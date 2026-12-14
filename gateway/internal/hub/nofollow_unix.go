//go:build unix

package hub

import "syscall"

// openNoFollow makes an open fail instead of following a symlink at the final path component.
const openNoFollow = syscall.O_NOFOLLOW
