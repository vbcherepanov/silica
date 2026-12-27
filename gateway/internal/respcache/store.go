package respcache

import (
	"container/list"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"hash/crc32"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/sysinfo"
)

// On-disk layout. One file per answer: payload, then a JSON header, then a fixed trailer that locates the header.
// The file is written under tmp/ and renamed into place, so a file that exists is complete; the index is rebuilt
// from the trailers at start, which makes a separate index file (that could disagree with the entries) needless.
const (
	dirMode    = 0o700
	fileMode   = 0o600
	entryExt   = ".rce"
	partExt    = ".part"
	tmpDirName = "tmp"
	// entriesDirName is the directory of the cache inside the configured one: the cache owns it alone, so it never
	// changes the mode of, or deletes in, a directory the user pointed it at.
	entriesDirName = "entries-v1"
	lockFileName   = "lock"
	trailerMagic   = "SRCE0001"
	trailerSize    = 4 + 4 + len(trailerMagic)
	maxHeaderSize  = 1 << 20
	headerVersion  = 1
	shardLen       = 2
)

// Errors of the store.
var (
	// ErrScanning means the entries of the directory are still being indexed after the start.
	ErrScanning = errors.New("response cache: still indexing the directory")
	// ErrTooLarge means the answer is over max_entry_bytes (or over the cap of the whole cache).
	ErrTooLarge = errors.New("response cache: the answer is larger than an entry may be")
	// ErrNoSpace means no room can be made without going under the free-space reserve of the volume.
	ErrNoSpace = errors.New("response cache: no room on the volume")
)

// Meta is the self-describing header of a stored answer.
type Meta struct {
	Version int       `json:"version"`
	Kind    Kind      `json:"kind"`
	Model   string    `json:"model"`
	Created time.Time `json:"created"`
	// RuleTTL is the lifetime a routing rule gave the answer when it differs from the global one; the sweep keeps
	// such an answer that long. A lookup always judges the age against the settings in force at that moment.
	RuleTTL      time.Duration `json:"rule_ttl,omitempty"`
	PayloadBytes int64         `json:"payload_bytes"`
	// PayloadCRC is the CRC-32 of the payload, checked before an entry is served.
	PayloadCRC uint32          `json:"payload_crc"`
	Info       json.RawMessage `json:"info"`
}

// Limits are the size limits the store enforces; they may change while it runs.
type Limits struct {
	// TTL is the age after which an answer is no longer served.
	TTL time.Duration
	// MaxBytes caps the cache; 0 derives the cap from the free space of the volume (see models.CacheDiskBudget).
	MaxBytes int64
	// MaxEntryBytes caps one answer; 0 means no cap beyond the cache.
	MaxEntryBytes int64
}

// StoreObserver receives what changes in the store.
type StoreObserver interface {
	CacheEvicted(kind Kind, reason string)
	CacheSize(bytes int64, entries int)
}

type nopStoreObserver struct{}

func (nopStoreObserver) CacheEvicted(Kind, string) {}
func (nopStoreObserver) CacheSize(int64, int)      {}

// StoreOptions are the inputs of OpenStore.
type StoreOptions struct {
	Dir    string
	Limits func() Limits
	// Disk reads the size and free space of the volume of a directory; nil reads the real disk.
	Disk     func(dir string) (sysinfo.DiskSpace, error)
	Now      func() time.Time
	Log      *slog.Logger
	Observer StoreObserver
}

type item struct {
	key  Key
	meta Meta
	size int64
	path string
	el   *list.Element
}

// Store is the disk store of the cache; it is safe for concurrent use.
type Store struct {
	dir    string
	tmp    string
	lock   *os.File
	limits func() Limits
	disk   func(string) (sysinfo.DiskSpace, error)
	now    func() time.Time
	log    *slog.Logger
	obs    StoreObserver

	mu      sync.Mutex
	idx     map[Key]*item
	lru     *list.List // front is the most recently used
	bytes   int64
	corrupt int64
	// scanning is true until the entries on disk are indexed; lookups miss and nothing is stored meanwhile.
	scanning atomic.Bool
}

// OpenStore opens the directory. The entries already on disk are indexed in the background: until that is done
// lookups miss and nothing is stored (Scanning reports it), so a large cache never delays the start.
func OpenStore(o StoreOptions) (*Store, error) {
	dir := filepath.Join(o.Dir, entriesDirName)
	s := &Store{
		dir: dir, tmp: filepath.Join(dir, tmpDirName), limits: o.Limits, disk: o.Disk, now: o.Now, log: o.Log, obs: o.Observer,
		idx: make(map[Key]*item), lru: list.New(),
	}
	if s.now == nil {
		s.now = time.Now
	}
	if s.disk == nil {
		s.disk = sysinfo.Disk
	}
	if s.log == nil {
		s.log = slog.New(slog.DiscardHandler)
	}
	if s.obs == nil {
		s.obs = nopStoreObserver{}
	}
	if s.limits == nil {
		s.limits = func() Limits { return Limits{} }
	}
	if err := ensureDir(o.Dir); err != nil {
		return nil, err
	}
	if err := ensureDir(dir); err != nil {
		return nil, err
	}
	lock, err := lockFile(filepath.Join(dir, lockFileName))
	if err != nil {
		return nil, err
	}
	s.lock = lock
	if err := ensureDir(s.tmp); err != nil {
		return nil, errors.Join(err, s.Close())
	}
	s.clearTmp()
	s.scanning.Store(true)
	go func() {
		s.scan()
		s.scanning.Store(false)
	}()
	return s, nil
}

// ensureDir creates a directory with the cache's mode; a directory that exists is left as it is.
func ensureDir(path string) error {
	if _, err := os.Stat(path); err == nil {
		return nil
	}
	if err := os.MkdirAll(path, dirMode); err != nil {
		return fmt.Errorf("response cache directory: %w", err)
	}
	if err := os.Chmod(path, dirMode); err != nil {
		return fmt.Errorf("response cache directory: %w", err)
	}
	return nil
}

// Close releases the directory lock.
func (s *Store) Close() error {
	if s.lock == nil {
		return nil
	}
	err := s.lock.Close()
	s.lock = nil
	return err
}

// Scanning reports whether the entries on disk are still being indexed.
func (s *Store) Scanning() bool { return s.scanning.Load() }

// clearTmp removes the leftovers of writes that did not finish.
func (s *Store) clearTmp() {
	entries, err := os.ReadDir(s.tmp)
	if err != nil {
		s.log.Warn("response cache: cannot list the temporary directory", slog.String("error", err.Error()))
		return
	}
	for _, e := range entries {
		s.removeFile(filepath.Join(s.tmp, e.Name()))
	}
}

// scan rebuilds the index; the oldest files end up at the back of the LRU list.
func (s *Store) scan() {
	type found struct {
		it   *item
		used time.Time
	}
	var all []found
	shards, err := os.ReadDir(s.dir)
	if err != nil {
		s.log.Warn("response cache: cannot list the directory", slog.String("error", err.Error()))
		return
	}
	now := s.now()
	ttl := s.limits().TTL
	for _, sh := range shards {
		if !sh.IsDir() || sh.Name() == tmpDirName {
			continue
		}
		files, err := os.ReadDir(filepath.Join(s.dir, sh.Name()))
		if err != nil {
			s.log.Warn("response cache: cannot list a shard", slog.String("error", err.Error()))
			continue
		}
		for _, f := range files {
			path := filepath.Join(s.dir, sh.Name(), f.Name())
			key, ok := ParseKey(strings.TrimSuffix(f.Name(), entryExt))
			if !ok || !strings.HasSuffix(f.Name(), entryExt) {
				continue // not ours: left alone
			}
			info, err := f.Info()
			if err != nil {
				continue
			}
			meta, err := readMeta(path, info.Size())
			switch {
			case err != nil:
				s.dropCorrupt(path, err)
			case expired(meta, now, ttl):
				s.removeFile(path)
				s.obs.CacheEvicted(meta.Kind, EvictTTL)
			default:
				all = append(all, found{&item{key: key, meta: meta, size: info.Size(), path: path}, info.ModTime()})
			}
		}
	}
	slicesSortByUsed(all, func(f found) time.Time { return f.used })
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, f := range all { // newest first, each pushed to the back
		f.it.el = s.lru.PushBack(f.it)
		s.idx[f.it.key] = f.it
		s.bytes += f.it.size
	}
	s.obs.CacheSize(s.bytes, len(s.idx))
}

// expired reports whether an answer is older than its lifetime; ttl is the one in force, and an answer a routing
// rule gave a longer life is kept that long.
func expired(m Meta, now time.Time, ttl time.Duration) bool {
	return now.Sub(m.Created) >= max(ttl, m.RuleTTL)
}

func (s *Store) dropCorrupt(path string, cause error) {
	s.log.Warn("response cache: dropping an unreadable entry", slog.String("error", cause.Error()))
	s.removeFile(path)
	s.mu.Lock()
	s.corrupt++
	s.mu.Unlock()
	s.obs.CacheEvicted("", EvictCorrupt)
}

func (s *Store) removeFile(path string) {
	if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
		s.log.Warn("response cache: cannot remove a file", slog.String("error", err.Error()))
	}
}

// readMeta reads and validates the trailer and header of an entry file of the given size.
func readMeta(path string, size int64) (Meta, error) {
	var meta Meta
	f, err := os.Open(path)
	if err != nil {
		return meta, err
	}
	defer f.Close() // read-only
	if size < int64(trailerSize) {
		return meta, errors.New("entry shorter than its trailer")
	}
	tr := make([]byte, trailerSize)
	if _, err := f.ReadAt(tr, size-int64(trailerSize)); err != nil {
		return meta, fmt.Errorf("read trailer: %w", err)
	}
	if string(tr[8:]) != trailerMagic {
		return meta, errors.New("bad trailer magic")
	}
	hdrLen := int64(binary.LittleEndian.Uint32(tr[0:4]))
	sum := binary.LittleEndian.Uint32(tr[4:8])
	if hdrLen < 2 || hdrLen > maxHeaderSize || hdrLen+int64(trailerSize) > size {
		return meta, errors.New("bad header length")
	}
	hdr := make([]byte, hdrLen)
	if _, err := f.ReadAt(hdr, size-int64(trailerSize)-hdrLen); err != nil {
		return meta, fmt.Errorf("read header: %w", err)
	}
	if crc32.ChecksumIEEE(hdr) != sum {
		return meta, errors.New("header checksum mismatch")
	}
	if err := json.Unmarshal(hdr, &meta); err != nil {
		return meta, fmt.Errorf("decode header: %w", err)
	}
	switch {
	case meta.Version != headerVersion:
		return meta, fmt.Errorf("unsupported entry version %d", meta.Version)
	case !meta.Kind.Valid():
		return meta, fmt.Errorf("unknown kind %q", meta.Kind)
	case meta.PayloadBytes != size-int64(trailerSize)-hdrLen:
		return meta, errors.New("payload length does not match the file")
	}
	return meta, nil
}

func (s *Store) pathOf(k Key) string {
	name := k.String()
	return filepath.Join(s.dir, name[:shardLen], name+entryExt)
}

// Entry is an open stored answer; Close it.
type Entry struct {
	Meta Meta
	f    *os.File
}

// Payload reads the stored payload.
func (e *Entry) Payload() io.Reader { return io.NewSectionReader(e.f, 0, e.Meta.PayloadBytes) }

// Close releases the file.
func (e *Entry) Close() error { return e.f.Close() }

// Get opens the answer stored under k and checks its payload against the checksum in its header. An answer older
// than ttl (the store's own limit when ttl is 0), a missing file and a payload that does not match are dropped and
// reported as absent. The age is judged now, against the settings in force now, not against what they were when
// the answer was stored.
func (s *Store) Get(k Key, ttl time.Duration) (*Entry, bool) {
	if s.scanning.Load() {
		return nil, false
	}
	s.mu.Lock()
	it, ok := s.idx[k]
	if !ok {
		s.mu.Unlock()
		return nil, false
	}
	now := s.now()
	if ttl <= 0 {
		ttl = s.limits().TTL
	}
	if now.Sub(it.meta.Created) >= ttl {
		s.removeLocked(it, EvictTTL)
		s.mu.Unlock()
		return nil, false
	}
	s.lru.MoveToFront(it.el)
	s.mu.Unlock()

	f, err := os.Open(it.path)
	if err == nil {
		err = verifyPayload(f, it.meta)
		if err != nil {
			err = errors.Join(err, f.Close())
		}
	}
	if err != nil {
		s.log.Warn("response cache: an indexed entry is unusable and was dropped", slog.String("error", err.Error()))
		s.dropIf(it)
		return nil, false
	}
	if err := os.Chtimes(it.path, now, now); err != nil {
		s.log.Debug("response cache: cannot record the use of an entry", slog.String("error", err.Error()))
	}
	return &Entry{Meta: it.meta, f: f}, true
}

// verifyPayload reads the whole payload once and compares its CRC with the header's, so a truncated or damaged
// file is found before the first byte of a reply is sent.
func verifyPayload(f *os.File, m Meta) error {
	h := crc32.NewIEEE()
	n, err := io.Copy(h, io.NewSectionReader(f, 0, m.PayloadBytes))
	switch {
	case err != nil:
		return fmt.Errorf("read the payload: %w", err)
	case n != m.PayloadBytes:
		return errors.New("payload shorter than its header says")
	case h.Sum32() != m.PayloadCRC:
		return errors.New("payload checksum mismatch")
	}
	return nil
}

// dropIf drops an entry that turned out to be unusable, unless it was replaced meanwhile.
func (s *Store) dropIf(it *item) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if cur, ok := s.idx[it.key]; ok && cur == it {
		s.corrupt++
		s.removeLocked(it, EvictCorrupt)
	}
}

// Invalidate drops the answer under k, for an entry whose payload turned out to be unusable.
func (s *Store) Invalidate(k Key, reason string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if it, ok := s.idx[k]; ok {
		if reason == EvictCorrupt {
			s.corrupt++
		}
		s.removeLocked(it, reason)
	}
}

// removeLocked deletes an entry from the index and the disk.
func (s *Store) removeLocked(it *item, reason string) {
	s.lru.Remove(it.el)
	delete(s.idx, it.key)
	s.bytes -= it.size
	s.removeFile(it.path)
	s.obs.CacheEvicted(it.meta.Kind, reason)
	s.obs.CacheSize(s.bytes, len(s.idx))
}

// Writer streams one answer to a temporary file.
type Writer struct {
	s     *Store
	f     *os.File
	n     int64
	max   int64
	err   error
	crc   hash.Hash32
	kind  Kind
	model string
	done  bool
}

// Begin starts an answer of the kind for the model.
func (s *Store) Begin(kind Kind, model string) (*Writer, error) {
	if s.scanning.Load() {
		return nil, ErrScanning
	}
	f, err := os.CreateTemp(s.tmp, "*"+partExt)
	if err != nil {
		return nil, fmt.Errorf("response cache: create a temporary file: %w", err)
	}
	if err := f.Chmod(fileMode); err != nil {
		return nil, errors.Join(fmt.Errorf("response cache: restrict a temporary file: %w", err), f.Close(), os.Remove(f.Name()))
	}
	return &Writer{s: s, f: f, max: s.limits().MaxEntryBytes, crc: crc32.NewIEEE(), kind: kind, model: model}, nil
}

// Write appends payload bytes; once the answer is over the entry cap it fails for good.
func (w *Writer) Write(p []byte) (int, error) {
	if w.err != nil {
		return 0, w.err
	}
	if w.max > 0 && w.n+int64(len(p)) > w.max {
		w.err = ErrTooLarge
		return 0, w.err
	}
	n, err := w.f.Write(p)
	w.n += int64(n)
	w.crc.Write(p[:n])
	if err != nil {
		w.err = fmt.Errorf("response cache: write: %w", err)
	}
	return n, w.err
}

// Abort discards the answer.
func (w *Writer) Abort() {
	if w.done {
		return
	}
	w.done = true
	name := w.f.Name()
	if err := w.f.Close(); err != nil {
		w.s.log.Debug("response cache: close an abandoned file", slog.String("error", err.Error()))
	}
	w.s.removeFile(name)
}

// Commit finishes the answer: the header and trailer are appended, the file is synced and renamed into place,
// and room is made by evicting the least recently used entries. info is the small typed description of the result.
func (w *Writer) Commit(k Key, info any, ruleTTL time.Duration) error {
	if w.done {
		return errors.New("response cache: the answer is already finished")
	}
	if w.err != nil {
		w.Abort()
		return w.err
	}
	err := w.commit(k, info, ruleTTL)
	if err != nil {
		w.Abort()
	}
	return err
}

func (w *Writer) commit(k Key, info any, ruleTTL time.Duration) error {
	raw, err := json.Marshal(info)
	if err != nil {
		return fmt.Errorf("response cache: encode the result: %w", err)
	}
	now := w.s.now()
	meta := Meta{Version: headerVersion, Kind: w.kind, Model: w.model, Created: now, RuleTTL: ruleTTL, PayloadBytes: w.n, PayloadCRC: w.crc.Sum32(), Info: raw}
	hdr, err := json.Marshal(meta)
	if err != nil {
		return fmt.Errorf("response cache: encode the header: %w", err)
	}
	tr := make([]byte, trailerSize)
	binary.LittleEndian.PutUint32(tr[0:4], uint32(len(hdr)))
	binary.LittleEndian.PutUint32(tr[4:8], crc32.ChecksumIEEE(hdr))
	copy(tr[8:], trailerMagic)
	if _, err := w.f.Write(append(hdr, tr...)); err != nil {
		return fmt.Errorf("response cache: write the header: %w", err)
	}
	if err := w.f.Sync(); err != nil {
		return fmt.Errorf("response cache: sync: %w", err)
	}
	size := w.n + int64(len(hdr)) + int64(trailerSize)
	w.done = true
	name := w.f.Name()
	if err := w.f.Close(); err != nil {
		w.s.removeFile(name)
		return fmt.Errorf("response cache: close: %w", err)
	}
	if err := w.s.insert(k, name, size, meta); err != nil {
		w.s.removeFile(name)
		return err
	}
	return nil
}

// insert makes room for a finished temporary file and moves it into place.
func (s *Store) insert(k Key, tmp string, size int64, meta Meta) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.makeRoomLocked(k, size); err != nil {
		return err
	}
	path := s.pathOf(k)
	if err := os.MkdirAll(filepath.Dir(path), dirMode); err != nil {
		return fmt.Errorf("response cache: create a shard: %w", err)
	}
	if err := os.Rename(tmp, path); err != nil {
		return fmt.Errorf("response cache: move an entry into place: %w", err)
	}
	if old, ok := s.idx[k]; ok {
		s.lru.Remove(old.el)
		s.bytes -= old.size
	}
	it := &item{key: k, meta: meta, size: size, path: path}
	it.el = s.lru.PushFront(it)
	s.idx[k] = it
	s.bytes += size
	s.obs.CacheSize(s.bytes, len(s.idx))
	return nil
}

// makeRoomLocked evicts until the new entry fits the cap and the volume keeps its free-space reserve. The
// temporary file already counts against the free space of the volume. An entry under the same key is not touched
// here: it is replaced only once the new one is in place, so a refused replacement keeps the old answer.
func (s *Store) makeRoomLocked(k Key, size int64) error {
	lim := s.limits()
	space, err := s.disk(s.dir)
	if err != nil {
		return fmt.Errorf("response cache: read the volume: %w", err)
	}
	var replaced int64
	if old, ok := s.idx[k]; ok {
		replaced = old.size
	}
	held := s.bytes - replaced // what stays in the cache meanwhile
	free := space.FreeBytes + replaced
	capacity := lim.MaxBytes
	if capacity <= 0 {
		capacity = models.CacheDiskBudget(space.TotalBytes, free+size, held)
	}
	if size > capacity {
		return ErrTooLarge
	}
	reserve := space.TotalBytes * models.CacheDiskReservePercent / 100
	// When other files hold the volume below its reserve even with the whole cache gone, evicting cannot help and
	// would only empty the cache for nothing.
	if free+held < reserve {
		return ErrNoSpace
	}
	for held+size > capacity {
		it := s.oldestExceptLocked(k)
		if it == nil {
			break
		}
		held -= it.size
		free += it.size
		s.removeLocked(it, EvictSize)
	}
	for free < reserve {
		it := s.oldestExceptLocked(k)
		if it == nil {
			break
		}
		held -= it.size
		free += it.size
		s.removeLocked(it, EvictSpace)
	}
	if free < reserve {
		return ErrNoSpace
	}
	return nil
}

// oldestExceptLocked is the least recently used entry other than the one under k, nil when there is none.
func (s *Store) oldestExceptLocked(k Key) *item {
	for el := s.lru.Back(); el != nil; el = el.Prev() {
		if it, ok := el.Value.(*item); ok && it.key != k {
			return it
		}
	}
	return nil
}

// Sweep drops every expired entry and returns how many it dropped.
func (s *Store) Sweep() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	ttl := s.limits().TTL
	n := 0
	for el := s.lru.Back(); el != nil; {
		prev := el.Prev()
		if it, ok := el.Value.(*item); ok && expired(it.meta, now, ttl) {
			s.removeLocked(it, EvictTTL)
			n++
		}
		el = prev
	}
	return n
}

// Delete drops every entry the filter accepts and returns how many entries and bytes went.
func (s *Store) Delete(match func(Meta) bool) (entries int, bytes int64) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for el := s.lru.Back(); el != nil; {
		prev := el.Prev()
		if it, ok := el.Value.(*item); ok && match(it.meta) {
			entries++
			bytes += it.size
			s.removeLocked(it, EvictCleared)
		}
		el = prev
	}
	return entries, bytes
}

// StoreStats is the state of the store.
type StoreStats struct {
	// Scanning is true while the entries on disk are being indexed.
	Scanning bool
	Entries  int
	Bytes    int64
	// Oldest is the creation time of the oldest entry; zero when empty.
	Oldest  time.Time
	Corrupt int64
	// ByKind counts entries per kind.
	ByKind map[Kind]int
}

// Stats reads the state of the store.
func (s *Store) Stats() StoreStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	st := StoreStats{Scanning: s.scanning.Load(), Entries: len(s.idx), Bytes: s.bytes, Corrupt: s.corrupt, ByKind: make(map[Kind]int)}
	for _, it := range s.idx {
		st.ByKind[it.meta.Kind]++
		if st.Oldest.IsZero() || it.meta.Created.Before(st.Oldest) {
			st.Oldest = it.meta.Created
		}
	}
	return st
}

// Dir is the directory of the store.
func (s *Store) Dir() string { return s.dir }

// slicesSortByUsed orders found entries newest first.
func slicesSortByUsed[T any](v []T, used func(T) time.Time) {
	slices.SortStableFunc(v, func(a, b T) int { return used(b).Compare(used(a)) })
}
