package hub

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"time"
)

const (
	stateDirMode   os.FileMode = 0o700
	stateFileMode  os.FileMode = 0o600
	corruptTimeFmt             = "20060102T150405Z"
)

// writeFileAtomic replaces path with data through a temporary file in the same directory (mode 0600).
func writeFileAtomic(path string, data []byte) (err error) {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, stateDirMode); err != nil {
		return fmt.Errorf("create state directory: %w", err)
	}
	tmp, err := os.CreateTemp(dir, ".hub-*.tmp")
	if err != nil {
		return fmt.Errorf("create temp file: %w", err)
	}
	defer func() {
		if err != nil {
			if rmErr := os.Remove(tmp.Name()); rmErr != nil && !errors.Is(rmErr, fs.ErrNotExist) {
				err = errors.Join(err, rmErr)
			}
		}
	}()
	if err = tmp.Chmod(stateFileMode); err != nil {
		return errors.Join(fmt.Errorf("restrict temp file: %w", err), tmp.Close())
	}
	if _, err = tmp.Write(data); err != nil {
		return errors.Join(fmt.Errorf("write temp file: %w", err), tmp.Close())
	}
	if err = tmp.Sync(); err != nil {
		return errors.Join(fmt.Errorf("sync temp file: %w", err), tmp.Close())
	}
	if err = tmp.Close(); err != nil {
		return fmt.Errorf("close temp file: %w", err)
	}
	if err = os.Rename(tmp.Name(), path); err != nil {
		return fmt.Errorf("replace %s: %w", filepath.Base(path), err)
	}
	return nil
}

// decodeStrict decodes one JSON document with no unknown fields.
func decodeStrict(raw []byte, v any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return err
	}
	if dec.More() {
		return errors.New("unexpected data after the JSON document")
	}
	return nil
}

// setAside moves an unusable state file out of the way so the gateway can start without it.
func setAside(path string, cause error, now time.Time, log *slog.Logger) {
	aside := path + ".corrupt-" + now.UTC().Format(corruptTimeFmt)
	if err := os.Rename(path, aside); err != nil {
		log.Error("hub state file is unusable and could not be set aside",
			slog.String("file", path), slog.String("cause", cause.Error()), slog.String("error", err.Error()))
		return
	}
	log.Error("hub state file is unusable, kept aside", slog.String("file", path), slog.String("kept_as", aside), slog.String("cause", cause.Error()))
}

func marshalJSON(v any) ([]byte, error) {
	raw, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("encode state: %w", err)
	}
	return raw, nil
}
