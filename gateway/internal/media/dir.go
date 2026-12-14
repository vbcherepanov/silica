// Package media owns the files that carry binary payloads between the gateway and an engine:
// the per-engine media directory, image and audio sniffing and the SSRF-safe image fetcher.
package media

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"sync"
	"syscall"
)

const (
	dirMode  os.FileMode = 0o700
	fileMode os.FileMode = 0o600
	// nameBytes is the entropy of every generated name.
	nameBytes = 16
	dirPrefix = "i-"
)

var (
	// ErrFull means the total size cap of the media directory is reached.
	ErrFull = errors.New("media storage is full")
	// ErrClosed means the directory belongs to an engine that is gone.
	ErrClosed = errors.New("media directory is closed")
	// ErrOutside means a path is not a regular file directly inside the media directory.
	ErrOutside = errors.New("path is not a regular file inside the media directory")
	// ErrBadExt is a programming error: extensions come from sniffed formats, never from clients.
	ErrBadExt = errors.New("invalid file extension")

	instanceDirName = regexp.MustCompile(`^` + dirPrefix + `[0-9a-f]{32}$`)
	extPattern      = regexp.MustCompile(`^[a-z0-9]{1,5}$`)
)

// Store is the root of every per-engine media directory.
type Store struct {
	root     string
	maxBytes int64
	log      *slog.Logger
}

// NewStore creates the root (mode 0700) and sweeps the instance directories a previous gateway run left
// behind. maxBytes is the total size cap of each engine's directory; 0 means no cap.
func NewStore(root string, maxBytes int64, log *slog.Logger) (*Store, error) {
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	if err := os.MkdirAll(root, dirMode); err != nil {
		return nil, fmt.Errorf("create media root: %w", err)
	}
	resolved, err := filepath.EvalSymlinks(root)
	if err != nil {
		return nil, fmt.Errorf("resolve media root: %w", err)
	}
	if err := os.Chmod(resolved, dirMode); err != nil {
		return nil, fmt.Errorf("restrict media root: %w", err)
	}
	s := &Store{root: resolved, maxBytes: maxBytes, log: log}
	if err := s.sweep(); err != nil {
		return nil, err
	}
	return s, nil
}

// Root is the resolved root directory.
func (s *Store) Root() string { return s.root }

func (s *Store) sweep() error {
	entries, err := os.ReadDir(s.root)
	if err != nil {
		return fmt.Errorf("read media root: %w", err)
	}
	for _, e := range entries {
		if !instanceDirName.MatchString(e.Name()) {
			s.log.Warn("media root: leaving an unknown entry alone", slog.String("name", e.Name()))
			continue
		}
		if err := os.RemoveAll(filepath.Join(s.root, e.Name())); err != nil {
			return fmt.Errorf("sweep media root: %w", err)
		}
	}
	return nil
}

// NewDir creates the media directory of one engine instance.
func (s *Store) NewDir() (*Dir, error) {
	name, err := randomName()
	if err != nil {
		return nil, err
	}
	path := filepath.Join(s.root, dirPrefix+name)
	if err := os.Mkdir(path, dirMode); err != nil {
		return nil, fmt.Errorf("create media directory: %w", err)
	}
	return &Dir{path: path, max: s.maxBytes, log: s.log}, nil
}

func randomName() (string, error) {
	var b [nameBytes]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", fmt.Errorf("random file name: %w", err)
	}
	return hex.EncodeToString(b[:]), nil
}

// Dir is the media directory of one engine instance.
type Dir struct {
	path string
	max  int64
	log  *slog.Logger

	mu     sync.Mutex
	used   int64
	closed bool
}

// Path is the absolute, symlink-free directory path handed to the engine as --media-dir.
func (d *Dir) Path() string { return d.path }

// Used is the number of bytes of live gateway-written files.
func (d *Dir) Used() int64 {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.used
}

// File is a gateway-written file in a media directory.
type File struct {
	Path string

	d    *Dir
	size int64
	once sync.Once
}

// Put writes data to a new 0600 file with a random name and the given extension.
func (d *Dir) Put(data []byte, ext string) (*File, error) {
	if !extPattern.MatchString(ext) {
		return nil, fmt.Errorf("%w: %q", ErrBadExt, ext)
	}
	size := int64(len(data))
	if err := d.reserve(size); err != nil {
		return nil, err
	}
	name, err := randomName()
	if err != nil {
		d.release(size)
		return nil, err
	}
	path := filepath.Join(d.path, name+"."+ext)
	if err := writeNew(path, data); err != nil {
		d.release(size)
		return nil, err
	}
	return &File{Path: path, d: d, size: size}, nil
}

func writeNew(path string, data []byte) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL|syscall.O_NOFOLLOW, fileMode)
	if err != nil {
		return fmt.Errorf("create media file: %w", err)
	}
	_, werr := f.Write(data)
	cerr := f.Close()
	if err := errors.Join(werr, cerr); err != nil {
		if rerr := os.Remove(path); rerr != nil && !errors.Is(rerr, os.ErrNotExist) {
			err = errors.Join(err, rerr)
		}
		return fmt.Errorf("write media file: %w", err)
	}
	return nil
}

func (d *Dir) reserve(n int64) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	switch {
	case d.closed:
		return ErrClosed
	case d.max > 0 && d.used+n > d.max:
		return fmt.Errorf("%w: %d of %d bytes in use", ErrFull, d.used, d.max)
	}
	d.used += n
	return nil
}

func (d *Dir) release(n int64) {
	d.mu.Lock()
	d.used -= n
	d.mu.Unlock()
}

// Remove deletes the file and gives its size back to the cap; it is idempotent.
func (f *File) Remove() {
	f.once.Do(func() {
		if err := os.Remove(f.Path); err != nil && !errors.Is(err, os.ErrNotExist) {
			f.d.log.Warn("remove media file", slog.String("error", err.Error()))
		}
		f.d.release(f.size)
	})
}

// Open opens a file the engine reported. The path must be a regular file directly inside the directory,
// reached without following a symlink; anything else is ErrOutside.
func (d *Dir) Open(path string) (*os.File, error) {
	clean, err := d.check(path)
	if err != nil {
		return nil, err
	}
	f, err := os.OpenFile(clean, os.O_RDONLY|syscall.O_NOFOLLOW, 0)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", ErrOutside, err)
	}
	before, lerr := os.Lstat(clean)
	after, ferr := f.Stat()
	if lerr != nil || ferr != nil || !after.Mode().IsRegular() || !os.SameFile(before, after) {
		return nil, errors.Join(ErrOutside, f.Close())
	}
	return f, nil
}

// Discard deletes a file the engine reported (after the gateway read it, or when the request failed).
// A path outside the directory is refused and nothing is deleted.
func (d *Dir) Discard(path string) error {
	clean, err := d.check(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if err := os.Remove(clean); err != nil && !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("remove engine media file: %w", err)
	}
	return nil
}

// check validates the lexical and the real location of an engine-reported path.
func (d *Dir) check(path string) (string, error) {
	if path == "" || !filepath.IsAbs(path) {
		return "", ErrOutside
	}
	clean := filepath.Clean(path)
	base := filepath.Base(clean)
	if base == "." || base == ".." || base == string(filepath.Separator) {
		return "", ErrOutside
	}
	dir, err := filepath.EvalSymlinks(filepath.Dir(clean))
	if err != nil || dir != d.path {
		return "", ErrOutside
	}
	st, err := os.Lstat(clean)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return "", fmt.Errorf("%w: %w", ErrOutside, err)
		}
		return "", ErrOutside
	}
	if !st.Mode().IsRegular() {
		return "", ErrOutside
	}
	return filepath.Join(dir, base), nil
}

// Close removes the directory with everything in it; later writes fail with ErrClosed.
func (d *Dir) Close() error {
	d.mu.Lock()
	d.closed = true
	d.mu.Unlock()
	if err := os.RemoveAll(d.path); err != nil {
		return fmt.Errorf("remove media directory: %w", err)
	}
	return nil
}
