package sysinfo

// System reads live memory facts of the machine; tests inject a fake.
type System interface {
	// SwapUsedBytes is the system-wide swap in use (sysctl vm.swapusage, field used).
	SwapUsedBytes() (int64, error)
	// AvailableMemoryBytes is the memory that can be handed to a new process right now:
	// (free + purgeable + file-cache pages) x page size.
	AvailableMemoryBytes() (int64, error)
}
