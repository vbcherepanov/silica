package sysinfo

// DiskSpace is the size and free space of the filesystem that holds a directory.
type DiskSpace struct {
	// TotalBytes is the size of the filesystem.
	TotalBytes int64
	// FreeBytes is the space available to an unprivileged process.
	FreeBytes int64
}
