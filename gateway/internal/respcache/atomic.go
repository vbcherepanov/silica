package respcache

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// writeAtomic replaces a file through a temporary file in the same directory, so a crash leaves the old content or
// the new one, never half of it.
func writeAtomic(target string, data []byte) (err error) {
	dir := filepath.Dir(target)
	if err := os.MkdirAll(dir, dirMode); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".state-*.tmp")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, os.Remove(tmp.Name()))
		}
	}()
	if err = tmp.Chmod(fileMode); err != nil {
		return errors.Join(err, tmp.Close())
	}
	if _, err = tmp.Write(data); err != nil {
		return errors.Join(err, tmp.Close())
	}
	if err = tmp.Sync(); err != nil {
		return errors.Join(err, tmp.Close())
	}
	if cerr := tmp.Close(); cerr != nil {
		return cerr
	}
	if err = os.Rename(tmp.Name(), target); err != nil {
		return fmt.Errorf("replace %s: %w", filepath.Base(target), err)
	}
	return nil
}
