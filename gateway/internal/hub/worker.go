package hub

import (
	"context"
	"crypto/sha1" //nolint:gosec // git blob ids are SHA-1; this only verifies non-LFS files against the id the hub lists
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

const (
	copyBufferSize = 256 << 10
	// jitterSpread is the relative width of the retry delay jitter (+-20%).
	jitterSpread = 0.4
	jitterBase   = 0.8
)

var (
	// errStalled marks an attempt abandoned because no bytes arrived for StallTimeout.
	errStalled = errors.New("transfer stalled")
	// errRestartFile marks a resumed file whose checksum failed: it is fetched again from byte 0.
	errRestartFile = errors.New("resumed file failed verification")
)

// execute downloads every file of a job and installs the result.
func (d *Downloads) execute(ctx context.Context, j *job) error {
	dir := d.jobDir(j.rec.ID)
	for _, sub := range []string{contentDir, partialDir} {
		if err := mkdirSafe(filepath.Join(dir, sub), d.opt.Root); err != nil {
			return err
		}
	}
	d.mu.Lock()
	err := d.checkDiskLocked(max(j.rec.total()-j.doneBytes.Load(), 0), j.rec.ID)
	d.mu.Unlock()
	if err != nil {
		return err
	}
	for i := range j.rec.Files {
		if err := d.fetchFile(ctx, j, i); err != nil {
			return err
		}
	}
	return d.install(ctx, j, dir)
}

// fetchFile gets one file into the content directory, retrying transient failures with backoff.
func (d *Downloads) fetchFile(ctx context.Context, j *job, idx int) error {
	d.mu.Lock()
	f := j.rec.Files[idx]
	d.mu.Unlock()
	if f.Done {
		return nil
	}
	dir := d.jobDir(j.rec.ID)
	final := filepath.Join(dir, contentDir, filepath.FromSlash(f.Path))
	part := filepath.Join(dir, partialDir, filepath.FromSlash(f.Path))
	for _, p := range []string{final, part} {
		if err := mkdirSafe(filepath.Dir(p), dir); err != nil {
			return err
		}
	}
	failures := 0
	for {
		progressed, err := d.attempt(ctx, j, idx, f, part)
		if err == nil {
			return d.commitFile(j, idx, f, part, final)
		}
		reason, retry := transientReason(err)
		if !retry || ctx.Err() != nil {
			return err
		}
		if progressed {
			failures = 0
		}
		failures++
		if failures >= d.opt.MaxRetries {
			return fmt.Errorf("%s: giving up after %d attempts: %w", f.Path, failures, err)
		}
		d.opt.Observer.HubDownloadRetry(reason)
		delay := d.retryDelay(failures, err)
		d.log.Warn("hub: retrying file", slog.String("download", j.rec.ID), slog.String("file", f.Path), slog.Int("attempt", failures),
			slog.Duration("in", delay), slog.String("reason", reason))
		if err := d.wait(ctx, j, failures, delay); err != nil {
			return err
		}
	}
}

// commitFile moves a verified partial file into place and remembers it as done.
func (d *Downloads) commitFile(j *job, idx int, f fileRecord, part, final string) error {
	if err := os.Rename(part, final); err != nil {
		return fmt.Errorf("move %s into place: %w", f.Path, err)
	}
	j.setFileProgress(idx, f.Size)
	d.mu.Lock()
	defer d.mu.Unlock()
	j.rec.Files[idx].Done = true
	j.attempt = 0
	if err := d.persistLocked(); err != nil {
		d.log.Error("hub: saving downloads failed", slog.String("error", err.Error()))
	}
	return nil
}

// transientReason says whether err is worth another attempt, and why it happened.
func transientReason(err error) (string, bool) {
	switch {
	case errors.Is(err, ErrRateLimited):
		return "rate_limited", true
	case errors.Is(err, errStalled):
		return "stalled", true
	case errors.Is(err, errRestartFile):
		return "checksum", true
	case errors.Is(err, ErrUnavailable):
		var he *HubError
		if errors.As(err, &he) && he.Status >= 500 {
			return "server", true
		}
		return "network", true
	case errors.Is(err, io.ErrUnexpectedEOF):
		return "network", true
	}
	return "", false
}

// retryDelay is the exponential backoff with jitter, raised to what the hub asked for (up to the cap).
func (d *Downloads) retryDelay(failures int, err error) time.Duration {
	delay := d.opt.Backoff
	for i := 1; i < failures && delay < d.opt.MaxBackoff; i++ {
		delay *= 2
	}
	delay = min(delay, d.opt.MaxBackoff)
	delay = time.Duration(float64(delay) * (jitterBase + jitterSpread*d.opt.Rand()))
	var he *HubError
	if errors.As(err, &he) && he.RetryAfter > 0 {
		delay = max(delay, min(he.RetryAfter, d.opt.RetryAfterCap))
	}
	return delay
}

// wait sleeps before a retry, showing the pause in the job's phase.
func (d *Downloads) wait(ctx context.Context, j *job, failures int, delay time.Duration) error {
	d.mu.Lock()
	j.phase, j.attempt, j.retryAt = PhaseWaiting, failures, d.opt.Now().Add(delay)
	d.mu.Unlock()
	t := time.NewTimer(delay)
	defer t.Stop()
	select {
	case <-t.C:
		d.mu.Lock()
		j.phase, j.retryAt = PhaseDownloading, time.Time{}
		d.mu.Unlock()
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

type verifier struct {
	h    hash.Hash
	want string
}

// newVerifier checks a file against its LFS sha256, or its git blob id for a file stored in git.
func newVerifier(f fileRecord) *verifier {
	if f.SHA256 != "" {
		return &verifier{h: sha256.New(), want: f.SHA256}
	}
	h := sha1.New() //nolint:gosec // see the import
	fmt.Fprintf(h, "blob %d\x00", f.Size)
	return &verifier{h: h, want: f.GitOID}
}

func (v *verifier) ok() bool { return hex.EncodeToString(v.h.Sum(nil)) == v.want }

// attempt makes one pass at a file: it continues the partial file if there is one, receives the rest and
// verifies the whole. progressed says whether any byte was received.
func (d *Downloads) attempt(ctx context.Context, j *job, idx int, f fileRecord, part string) (progressed bool, err error) {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	stall := time.AfterFunc(d.opt.StallTimeout, func() { cancel(errStalled) })
	defer stall.Stop()

	file, err := openPartial(part)
	if err != nil {
		return false, diskError(fmt.Errorf("open %s: %w", f.Path, err))
	}
	defer func() { err = errors.Join(err, closeFile(file)) }()

	off, err := d.prepareResume(j, idx, f, file)
	if err != nil {
		return false, stallAware(ctx, err)
	}
	v := newVerifier(f)
	if off > 0 {
		d.setPhase(j, PhaseVerifying)
		if err := hashPrefix(ctx, file, v.h, off); err != nil {
			return false, stallAware(ctx, err)
		}
	}
	resumed := off > 0
	if off < f.Size {
		d.setPhase(j, PhaseDownloading)
		n, err := d.receive(ctx, j, idx, f, file, v, off, stall)
		progressed = n > 0
		if err != nil {
			return progressed, stallAware(ctx, err)
		}
	}
	if err := file.Sync(); err != nil {
		return progressed, diskError(fmt.Errorf("sync %s: %w", f.Path, err))
	}
	if v.ok() {
		return progressed, nil
	}
	d.dropPartial(j, idx, file)
	if resumed {
		return progressed, fmt.Errorf("%s: %w", f.Path, errRestartFile)
	}
	return progressed, fmt.Errorf("%w: %s does not match the checksum listed by the hub", ErrChecksum, f.Path)
}

// prepareResume returns how many leading bytes of the partial file are kept.
func (d *Downloads) prepareResume(j *job, idx int, f fileRecord, file *os.File) (int64, error) {
	st, err := file.Stat()
	if err != nil {
		return 0, diskError(fmt.Errorf("stat %s: %w", f.Path, err))
	}
	off := st.Size()
	if off > f.Size {
		off = 0
		if err := file.Truncate(0); err != nil {
			return 0, diskError(fmt.Errorf("truncate %s: %w", f.Path, err))
		}
	}
	j.setFileProgress(idx, off)
	return off, nil
}

// hashPrefix feeds the first n bytes of file to h and leaves the file offset at n.
func hashPrefix(ctx context.Context, file *os.File, h hash.Hash, n int64) error {
	if _, err := file.Seek(0, io.SeekStart); err != nil {
		return diskError(err)
	}
	buf := make([]byte, copyBufferSize)
	for left := n; left > 0; {
		if err := ctx.Err(); err != nil {
			return context.Cause(ctx)
		}
		m, err := file.Read(buf[:min(int64(len(buf)), left)])
		h.Write(buf[:m])
		left -= int64(m)
		if err != nil && (!errors.Is(err, io.EOF) || left != 0) {
			return diskError(err)
		}
	}
	return nil
}

// receive downloads the bytes from off on into file, hashing them.
func (d *Downloads) receive(ctx context.Context, j *job, idx int, f fileRecord, file *os.File, v *verifier, off int64, stall *time.Timer) (int64, error) {
	tr, err := d.client.OpenFile(ctx, j.rec.Repo, j.rec.Commit, f.Path, off)
	if errors.Is(err, errRangeNotSatisfiable) {
		off = 0
		if err := d.restart(j, idx, f, file, v); err != nil {
			return 0, err
		}
		tr, err = d.client.OpenFile(ctx, j.rec.Repo, j.rec.Commit, f.Path, 0)
	}
	if err != nil {
		return 0, err
	}
	defer tr.Body.Close()
	if tr.Total >= 0 && tr.Total != f.Size {
		return 0, fmt.Errorf("%w: %s is %d bytes on the hub, the listing said %d", ErrBadResponse, f.Path, tr.Total, f.Size)
	}
	if tr.Start != off {
		if err := d.restart(j, idx, f, file, v); err != nil {
			return 0, err
		}
		off = 0
	}
	if _, err := file.Seek(off, io.SeekStart); err != nil {
		return 0, diskError(err)
	}
	stall.Reset(d.opt.StallTimeout)
	want := f.Size - off
	var got int64
	buf := make([]byte, copyBufferSize)
	body := io.LimitReader(tr.Body, want+1)
	for {
		n, rerr := body.Read(buf)
		if n > 0 {
			stall.Reset(d.opt.StallTimeout)
			if _, werr := file.Write(buf[:n]); werr != nil {
				return got, diskError(fmt.Errorf("write %s: %w", f.Path, werr))
			}
			v.h.Write(buf[:n])
			got += int64(n)
			j.addProgress(idx, int64(n), d.opt.Now())
			d.opt.Observer.HubDownloadBytes(int64(n))
		}
		if errors.Is(rerr, io.EOF) {
			break
		}
		if rerr != nil {
			return got, d.client.readError(ctx, rerr)
		}
	}
	switch {
	case got > want:
		return got, fmt.Errorf("%w: %s is longer than the %d bytes the hub listed", ErrBadResponse, f.Path, f.Size)
	case got < want:
		return got, fmt.Errorf("%s: received %d of %d bytes: %w", f.Path, got, want, io.ErrUnexpectedEOF)
	}
	return got, nil
}

// restart drops the partial content of a file: the server cannot continue it.
func (d *Downloads) restart(j *job, idx int, f fileRecord, file *os.File, v *verifier) error {
	if err := file.Truncate(0); err != nil {
		return diskError(fmt.Errorf("truncate %s: %w", f.Path, err))
	}
	*v = *newVerifier(f)
	j.setFileProgress(idx, 0)
	return nil
}

// dropPartial empties a partial file that failed verification.
func (d *Downloads) dropPartial(j *job, idx int, file *os.File) {
	if err := file.Truncate(0); err != nil {
		d.log.Warn("hub: truncating a corrupt partial file failed", slog.String("download", j.rec.ID), slog.String("error", err.Error()))
	}
	j.setFileProgress(idx, 0)
}

func closeFile(f *os.File) error {
	if err := f.Close(); err != nil && !errors.Is(err, os.ErrClosed) {
		return diskError(err)
	}
	return nil
}

// stallAware reports a stalled transfer as such instead of as the cancellation that ended it.
func stallAware(ctx context.Context, err error) error {
	if errors.Is(context.Cause(ctx), errStalled) && errors.Is(err, context.Canceled) {
		return fmt.Errorf("%w: %w", ErrUnavailable, errStalled)
	}
	return err
}

// diskError turns a full disk into the domain error; other I/O errors pass unchanged.
func diskError(err error) error {
	if errors.Is(err, syscall.ENOSPC) || errors.Is(err, syscall.EDQUOT) {
		return fmt.Errorf("%w: %w", ErrInsufficientDisk, err)
	}
	return err
}

// readError classifies a failed read of a response body.
func (c *Client) readError(ctx context.Context, err error) error {
	if cause := context.Cause(ctx); cause != nil {
		return cause
	}
	return &HubError{Op: "file", Cause: errors.New(c.scrub(unwrapURLError(err))), kind: ErrUnavailable}
}

// openPartial opens (creating it when new) the partial file of a download for reading and writing. It refuses a
// symlink or any file that is not a regular one: the partial area is ours, and whatever else is found there was
// not put there by this code.
func openPartial(path string) (*os.File, error) {
	if st, err := os.Lstat(path); err == nil && !st.Mode().IsRegular() {
		return nil, fmt.Errorf("%w: %s is not a regular file", ErrBadResponse, filepath.Base(path))
	} else if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, fmt.Errorf("check partial file: %w", err)
	}
	f, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE|openNoFollow, fileMode)
	if err != nil {
		return nil, fmt.Errorf("open partial file: %w", err)
	}
	return f, nil
}

// mkdirSafe creates dir (inside root) and refuses to walk through a symlink or a file.
func mkdirSafe(dir, root string) error {
	rel, err := filepath.Rel(root, dir)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return fmt.Errorf("%w: %s leaves the download directory", ErrBadResponse, dir)
	}
	cur := root
	for _, part := range strings.Split(rel, string(filepath.Separator)) {
		if part == "." {
			continue
		}
		cur = filepath.Join(cur, part)
		st, err := os.Lstat(cur)
		switch {
		case errors.Is(err, fs.ErrNotExist):
			if err := os.Mkdir(cur, dirMode); err != nil {
				return fmt.Errorf("create directory: %w", err)
			}
		case err != nil:
			return fmt.Errorf("check directory: %w", err)
		case !st.IsDir():
			return fmt.Errorf("%w: %s is not a directory", ErrBadResponse, cur)
		}
	}
	return nil
}

// install writes the origin marker and moves the finished content into the models directory.
func (d *Downloads) install(ctx context.Context, j *job, dir string) error {
	if err := ctx.Err(); err != nil {
		return context.Cause(ctx)
	}
	d.setPhase(j, PhaseInstalling)
	content := filepath.Join(dir, contentDir)
	marker := Marker{Repo: j.rec.Repo, Revision: j.rec.Revision, Commit: j.rec.Commit, Variant: j.rec.Variant, InstalledAt: d.opt.Now().UTC()}
	for _, f := range j.rec.Files {
		marker.Files = append(marker.Files, f.Path)
	}
	raw, err := json.MarshalIndent(marker, "", "  ")
	if err != nil {
		return fmt.Errorf("encode marker: %w", err)
	}
	if err := writeNewFile(filepath.Join(content, markerFileName), raw); err != nil {
		return diskError(fmt.Errorf("write marker: %w", err))
	}
	target := filepath.Join(d.opt.Root, j.rec.Name)
	if _, err := os.Lstat(target); err == nil {
		return &ConflictError{Kind: ErrTargetExists, Name: j.rec.Name}
	} else if !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("check target: %w", err)
	}
	if err := os.Rename(content, target); err != nil {
		return fmt.Errorf("move the model into %s: %w", d.opt.Root, err)
	}
	d.removeFiles(j.rec.ID)
	d.log.Info("hub: download installed", slog.String("download", j.rec.ID), slog.String("repo", j.rec.Repo), slog.String("model", j.rec.Name))
	if d.opt.Registry != nil {
		if err := d.opt.Registry.Rescan(); err != nil {
			d.log.Warn("hub: rescan after download failed; run a rescan to register the model", slog.String("model", j.rec.Name), slog.String("error", err.Error()))
		}
	}
	return nil
}

// writeNewFile creates a file that must not exist yet and writes data into it, never through a symlink.
func writeNewFile(path string, data []byte) (err error) {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL|openNoFollow, fileMode)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, closeFile(f)) }()
	_, err = f.Write(data)
	return err
}
