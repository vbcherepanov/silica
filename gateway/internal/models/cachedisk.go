package models

import (
	"context"
	"errors"
	"io/fs"
	"log/slog"
	"path/filepath"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
)

// Parameters of the automatic disk budget of the prefix cache. The same formula sizes the cache of a
// standalone engine, so keep both in step.
const (
	// CacheDiskReservePercent is the share of the cache volume that is never given to the prefix cache.
	CacheDiskReservePercent = 10
	// CacheDiskShareDivisor splits the usable space: one model's cache gets 1/CacheDiskShareDivisor of it.
	CacheDiskShareDivisor = 2
	// cacheWalkTimeout bounds measuring how much a model's cache directory already uses.
	cacheWalkTimeout = 2 * time.Second
)

// CacheDiskBudget is the disk budget of one model's prefix cache on a volume of total bytes with free bytes
// left, of which used bytes already belong to this model's cache:
// max(0, (free + used - reserve) / 2) with reserve = 10% of total. 0 means the disk tier stays off.
func CacheDiskBudget(total, free, used int64) int64 {
	reserve := total * CacheDiskReservePercent / 100
	return max(0, (free+used-reserve)/CacheDiskShareDivisor)
}

// resolveCacheDisk sizes the disk tier of the model's cache in dir from the free space of its volume. It reads
// the disk, so it must not run under the manager mutex. When the volume cannot be read the tier is off for
// this load.
func (m *Manager) resolveCacheDisk(parent context.Context, model, dir string) int64 {
	space, err := m.diskSpaceOf(dir)
	if err != nil {
		m.log.Warn("cache disk budget unknown, disk tier off for this load",
			slog.String("model", model), slog.String("cache_dir", dir), slog.String("error", err.Error()))
		return 0
	}
	ctx, cancel := context.WithTimeout(parent, cacheWalkTimeout)
	defer cancel()
	used, err := dirBytes(ctx, dir)
	if err != nil {
		m.log.Warn("cache directory not fully measured, its usage is undercounted",
			slog.String("model", model), slog.String("cache_dir", dir), slog.String("error", err.Error()))
	}
	budget := CacheDiskBudget(space.TotalBytes, space.FreeBytes, used)
	m.log.Info("cache disk budget",
		slog.String("model", model), slog.Int64("budget_bytes", budget), slog.Int64("volume_total_bytes", space.TotalBytes),
		slog.Int64("volume_free_bytes", space.FreeBytes), slog.Int64("cache_used_bytes", used))
	return budget
}

// diskSpaceOf reads the volume holding dir; a directory that does not exist yet is measured by its nearest
// existing parent.
func (m *Manager) diskSpaceOf(dir string) (sysinfo.DiskSpace, error) {
	read := m.deps.Disk
	if read == nil {
		read = sysinfo.Disk
	}
	for d := dir; ; d = filepath.Dir(d) {
		space, err := read(d)
		if err == nil {
			return space, nil
		}
		if parent := filepath.Dir(d); !errors.Is(err, fs.ErrNotExist) || parent == d {
			return sysinfo.DiskSpace{}, err
		}
	}
}

// dirBytes is the total size of the regular files under dir; a missing directory is 0 bytes. On an error or
// when ctx ends it returns what it counted so far with the error.
func dirBytes(ctx context.Context, dir string) (int64, error) {
	var total int64
	err := filepath.WalkDir(dir, func(_ string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if cerr := ctx.Err(); cerr != nil {
			return cerr
		}
		if !d.Type().IsRegular() {
			return nil
		}
		info, ierr := d.Info()
		if ierr != nil {
			if errors.Is(ierr, fs.ErrNotExist) {
				return nil
			}
			return ierr
		}
		total += info.Size()
		return nil
	})
	if errors.Is(err, fs.ErrNotExist) {
		return total, nil
	}
	return total, err
}
