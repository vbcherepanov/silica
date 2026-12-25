package models_test

import (
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
)

func TestCacheDiskBudgetFormula(t *testing.T) {
	cases := []struct {
		name              string
		total, free, used int64
		want              int64
	}{
		{"256 GB nearly full", 256 * gib, 20 * gib, 0, 0},
		{"256 GB half free", 256 * gib, 128 * gib, 0, (128*gib - 256*gib/10) / 2},
		{"1 TB 600 GB free", 1024 * gib, 600 * gib, 0, (600*gib - 1024*gib/10) / 2},
		{"4 TB 3 TB free", 4096 * gib, 3072 * gib, 0, (3072*gib - 4096*gib/10) / 2},
		{"own usage counts back", 256 * gib, 20 * gib, 40 * gib, (60*gib - 256*gib/10) / 2},
		{"free below the reserve", 1024 * gib, 50 * gib, 0, 0},
		{"unknown volume size", 0, 10 * gib, 0, 5 * gib},
	}
	for _, c := range cases {
		if got := models.CacheDiskBudget(c.total, c.free, c.used); got != c.want {
			t.Errorf("%s: %d, want %d", c.name, got, c.want)
		}
	}
}

func cacheDiskRun(t *testing.T, cacheDisk int64, disk func(string) (sysinfo.DiskSpace, error), prepare func(cacheDir string)) engine.Spec {
	t.Helper()
	cacheDir := t.TempDir()
	if prepare != nil {
		prepare(cacheDir)
	}
	var got engine.Spec
	h := newHarness(t, options{
		ids: []string{"a"}, limit: twoFit(), disk: disk,
		cfg: func(c *models.Config) { c.CacheDir, c.CacheDisk = cacheDir, cacheDisk },
		behavior: func(s engine.Spec) enginetest.Behavior {
			got = s
			return enginetest.Behavior{}
		},
	})
	h.loadIdle("a")
	return got
}

func TestAutomaticCacheDiskBudget(t *testing.T) {
	const total, free = 512 * gib, 200 * gib
	disk := func(string) (sysinfo.DiskSpace, error) {
		return sysinfo.DiskSpace{TotalBytes: total, FreeBytes: free}, nil
	}
	t.Run("sized from the free space", func(t *testing.T) {
		if got := cacheDiskRun(t, -1, disk, nil); got.CacheDiskBytes != models.CacheDiskBudget(total, free, 0) || got.CacheDiskBytes <= 0 {
			t.Fatalf("budget %d", got.CacheDiskBytes)
		}
	})
	t.Run("what the model's cache already uses counts back", func(t *testing.T) {
		const used = 1 << 20
		got := cacheDiskRun(t, -1, disk, func(dir string) {
			sub := filepath.Join(dir, "a", "deep")
			if err := os.MkdirAll(sub, 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(sub, "blob"), make([]byte, used), 0o600); err != nil {
				t.Fatal(err)
			}
		})
		if want := models.CacheDiskBudget(total, free, used); got.CacheDiskBytes != want {
			t.Fatalf("budget %d, want %d", got.CacheDiskBytes, want)
		}
	})
	t.Run("an explicit size is untouched", func(t *testing.T) {
		if got := cacheDiskRun(t, 7*gib, disk, nil); got.CacheDiskBytes != 7*gib {
			t.Fatalf("budget %d", got.CacheDiskBytes)
		}
	})
	t.Run("explicit 0 keeps the disk tier off", func(t *testing.T) {
		if got := cacheDiskRun(t, 0, disk, nil); got.CacheDiskBytes != 0 {
			t.Fatalf("budget %d", got.CacheDiskBytes)
		}
	})
	t.Run("a disk read error turns the tier off for the load", func(t *testing.T) {
		failing := func(string) (sysinfo.DiskSpace, error) { return sysinfo.DiskSpace{}, errors.New("statfs failed") }
		if got := cacheDiskRun(t, -1, failing, nil); got.CacheDiskBytes != 0 {
			t.Fatalf("budget %d", got.CacheDiskBytes)
		}
	})
	t.Run("a cache dir that does not exist yet is measured by its parent", func(t *testing.T) {
		var asked []string
		missing := func(dir string) (sysinfo.DiskSpace, error) {
			asked = append(asked, dir)
			if filepath.Base(dir) == "a" {
				return sysinfo.DiskSpace{}, &os.PathError{Op: "statfs", Path: dir, Err: os.ErrNotExist}
			}
			return sysinfo.DiskSpace{TotalBytes: total, FreeBytes: free}, nil
		}
		if got := cacheDiskRun(t, -1, missing, nil); got.CacheDiskBytes != models.CacheDiskBudget(total, free, 0) || len(asked) != 2 {
			t.Fatalf("budget %d after %v", got.CacheDiskBytes, asked)
		}
	})
}
