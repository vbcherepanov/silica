//go:build !unix

package hub

// openNoFollow is unavailable here; openPartial's Lstat check still refuses a symlink.
const openNoFollow = 0
