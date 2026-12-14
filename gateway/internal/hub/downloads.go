package hub

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	hiddenDir  = ".silica-hub"
	contentDir = "content"
	partialDir = "partial"
	dirMode    = 0o755
	fileMode   = 0o644
	// stopWait bounds how long pause and cancel wait for the worker to wind down.
	stopWait = 10 * time.Second
)

// Registry makes finished downloads usable.
type Registry interface {
	// Rescan re-reads the models directory so a new model directory becomes a registered model.
	Rescan() error
}

// DownloadOptions configure Downloads.
type DownloadOptions struct {
	// Root is the models directory downloads are installed into; "" refuses every download.
	Root string
	// StatePath is the persisted job list; "" keeps jobs in memory only.
	StatePath    string
	MaxDownloads int
	MaxRetries   int
	Backoff      time.Duration
	MaxBackoff   time.Duration
	// RetryAfterCap bounds a delay the hub asks for with Retry-After.
	RetryAfterCap time.Duration
	StallTimeout  time.Duration
	// CuratedKind returns the kind of a repository on the curated list, "" for any other; such repositories
	// are downloadable whatever their hub metadata says. Nil means no list.
	CuratedKind func(repo string) string
	// MinFree is the disk space that must remain free after all active downloads.
	MinFree int64
	// AutoResume continues downloads that were interrupted by a gateway stop when it starts again.
	AutoResume bool
	Free       func(dir string) (int64, error)
	// Rand returns a number in [0,1) for retry jitter.
	Rand     func() float64
	Now      func() time.Time
	Registry Registry
	Observer Observer
	Log      *slog.Logger
}

// StartRequest is a request to download a repository.
type StartRequest struct {
	Repo string
	// Revision is a branch, tag or commit; empty means main. It is resolved once to a commit.
	Revision string
	Variant  string
	Files    []string
	// Name is the directory (and model id) to install as; empty derives it from the repository.
	Name string
	// AllowUnsupported downloads a repository the engine cannot load (see SupportOf); without it such a
	// download is refused with ErrUnsupportedModel.
	AllowUnsupported bool
}

// Downloads is the download manager.
type Downloads struct {
	client *Client
	opt    DownloadOptions
	log    *slog.Logger
	store  jobStore

	mu      sync.Mutex
	jobs    map[string]*job
	order   []string
	closing bool
	ctx     context.Context
	cancel  context.CancelFunc
	wg      sync.WaitGroup
	version atomic.Uint64
}

// NewDownloads builds the manager and restores the persisted jobs. Nothing runs until Start.
func NewDownloads(client *Client, o DownloadOptions) *Downloads {
	if o.Log == nil {
		o.Log = slog.New(slog.DiscardHandler)
	}
	if o.Observer == nil {
		o.Observer = nopObserver{}
	}
	if o.Now == nil {
		o.Now = time.Now
	}
	if o.Free == nil {
		o.Free = FreeBytes
	}
	if o.Rand == nil {
		o.Rand = randFloat
	}
	d := &Downloads{client: client, opt: o, log: o.Log, store: jobStore{path: o.StatePath, log: o.Log, now: o.Now}, jobs: make(map[string]*job)}
	d.restore()
	return d
}

// restore loads the persisted jobs; those that were running or waiting come back paused and interrupted.
func (d *Downloads) restore() {
	for _, rec := range d.store.load() {
		if rec.State == StateRunning || rec.State == StateQueued {
			rec.State, rec.Interrupted = StatePaused, true
		}
		j := newJob(rec)
		if rec.State != StateCompleted && rec.State != StateCancelled {
			d.scanProgress(j)
		}
		d.jobs[rec.ID] = j
		d.order = append(d.order, rec.ID)
	}
}

// scanProgress counts what is already on disk for a job that is not finished.
func (d *Downloads) scanProgress(j *job) {
	dir := d.jobDir(j.rec.ID)
	for i, f := range j.rec.Files {
		switch {
		case f.Done:
			j.setFileProgress(i, f.Size)
		default:
			if st, err := os.Stat(filepath.Join(dir, partialDir, filepath.FromSlash(f.Path))); err == nil && st.Mode().IsRegular() {
				j.setFileProgress(i, min(st.Size(), f.Size))
			}
		}
	}
}

// Start lets downloads run: interrupted ones resume when AutoResume is set.
func (d *Downloads) Start() {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.ctx, d.cancel = context.WithCancel(context.Background())
	if d.opt.AutoResume {
		for _, id := range d.order {
			if j := d.jobs[id]; j.rec.State == StatePaused && j.rec.Interrupted {
				j.rec.State, j.rec.Interrupted = StateQueued, false
			}
		}
	}
	d.dispatchLocked()
}

// Close stops every running download (their partial files stay for the next start) and waits for the workers.
func (d *Downloads) Close(ctx context.Context) error {
	d.mu.Lock()
	d.closing = true
	for _, j := range d.jobs {
		if j.rec.State == StateRunning && j.stop == stopNone {
			j.stop = stopShutdown
		}
	}
	if d.cancel != nil {
		d.cancel()
	}
	d.mu.Unlock()
	done := make(chan struct{})
	go func() { d.wg.Wait(); close(done) }()
	select {
	case <-done:
	case <-ctx.Done():
		return fmt.Errorf("downloads did not stop in time: %w", ctx.Err())
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.persistLocked()
}

// Version changes whenever a download changes state; progress alone does not change it.
func (d *Downloads) Version() uint64 { return d.version.Load() }

func (d *Downloads) jobDir(id string) string { return filepath.Join(d.opt.Root, hiddenDir, id) }

func newJobID() (string, error) {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", fmt.Errorf("generate download id: %w", err)
	}
	return "dl_" + hex.EncodeToString(b[:]), nil
}

// StartDownload resolves the repository to a commit, plans the files, checks the disk and queues the download.
func (d *Downloads) StartDownload(ctx context.Context, req StartRequest) (DownloadView, error) {
	if d.opt.Root == "" {
		return DownloadView{}, ErrNoModelsDir
	}
	req, err := d.normalizeStart(req)
	if err != nil {
		return DownloadView{}, err
	}
	info, err := d.client.Repo(ctx, req.Repo, req.Revision)
	if err != nil {
		return DownloadView{}, fmt.Errorf("resolve %s@%s: %w", req.Repo, req.Revision, err)
	}
	if !commitRe.MatchString(info.SHA) {
		return DownloadView{}, fmt.Errorf("%w: %s@%s has no commit id", ErrBadResponse, req.Repo, req.Revision)
	}
	all, err := d.client.Tree(ctx, req.Repo, info.SHA)
	if err != nil {
		return DownloadView{}, fmt.Errorf("list files of %s: %w", req.Repo, err)
	}
	if err := checkPlan(all); err != nil {
		return DownloadView{}, err
	}
	if err := d.checkSupported(info, all, req); err != nil {
		return DownloadView{}, err
	}
	picked, variant, err := Select(req.Repo, all, Selection{Variant: req.Variant, Files: req.Files})
	if err != nil {
		return DownloadView{}, err
	}
	if info.Gated {
		if err := d.client.probe(ctx, req.Repo, info.SHA, picked[0].Path); err != nil {
			return DownloadView{}, fmt.Errorf("access to %s: %w", req.Repo, err)
		}
	}
	name := req.Name
	if name == "" {
		name = defaultName(req.Repo, variant)
	}
	if err := validTargetName(name); err != nil {
		return DownloadView{}, err
	}
	rec, err := d.newRecord(req, info.SHA, name, variant, picked)
	if err != nil {
		return DownloadView{}, err
	}
	return d.enqueue(rec) //nolint:contextcheck // a download outlives the request that started it and runs on the manager's own context
}

// checkSupported refuses a repository the engine cannot load unless the caller allowed it. The curated list
// is verified with silica and always passes.
func (d *Downloads) checkSupported(info RepoInfo, files []RepoFile, req StartRequest) error {
	if req.AllowUnsupported {
		return nil
	}
	info.Files = files
	kind := ""
	if d.opt.CuratedKind != nil {
		kind = d.opt.CuratedKind(req.Repo)
	}
	if s := SupportOf(info, kind); !s.OK {
		return fmt.Errorf("%w: %s (send allow_unsupported to download it anyway)", ErrUnsupportedModel, s.Reason)
	}
	return nil
}

func (d *Downloads) normalizeStart(req StartRequest) (StartRequest, error) {
	if err := ValidRepo(req.Repo); err != nil {
		return req, err
	}
	if req.Revision == "" {
		req.Revision = defaultRevision
	}
	if err := validRevision(req.Revision); err != nil {
		return req, err
	}
	if req.Name != "" {
		if err := validTargetName(req.Name); err != nil {
			return req, err
		}
	}
	return req, nil
}

func defaultName(repo, variant string) string {
	_, name, _ := strings.Cut(repo, "/")
	if variant == "" {
		return name
	}
	return name + "-" + sanitizeName(variant)
}

func sanitizeName(s string) string {
	return strings.Map(func(r rune) rune {
		if r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '.' || r == '_' || r == '-' {
			return r
		}
		return '_'
	}, s)
}

// checkPlan validates the hub's file list: names must be safe and distinct (also ignoring case, as on
// the default macOS filesystem), every file needs a checksum.
func checkPlan(files []RepoFile) error {
	if len(files) == 0 {
		return fmt.Errorf("%w: the repository has no files", ErrNoFiles)
	}
	if len(files) > maxFileCount {
		return fmt.Errorf("%w: %d files", ErrBadResponse, len(files))
	}
	seen := make(map[string]string, len(files))
	dirs := make(map[string]string)
	var total int64
	for _, f := range files {
		if _, err := cleanRelPath(f.Path); err != nil {
			return err
		}
		if f.Path == markerFileName || strings.HasPrefix(f.Path, markerFileName+"/") {
			return fmt.Errorf("%w: reserved file name %q", ErrBadResponse, f.Path)
		}
		if f.Size < 0 || (len(f.SHA256) != 64 && len(f.GitOID) != commitHexLength) {
			return fmt.Errorf("%w: %s has no size or checksum", ErrBadResponse, f.Path)
		}
		if f.Size > maxFileBytes || total > maxPlanBytes-f.Size {
			return fmt.Errorf("%w: %s is larger than any model file can be", ErrBadResponse, f.Path)
		}
		total += f.Size
		key := strings.ToLower(f.Path)
		if other, dup := seen[key]; dup {
			return fmt.Errorf("%w: %q and %q differ only in case", ErrBadResponse, other, f.Path)
		}
		if other, isDir := dirs[key]; isDir {
			return fmt.Errorf("%w: %q is both a file and a directory (%q)", ErrBadResponse, f.Path, other)
		}
		seen[key] = f.Path
		for dir := filepath.ToSlash(filepath.Dir(f.Path)); dir != "."; dir = filepath.ToSlash(filepath.Dir(dir)) {
			dk := strings.ToLower(dir)
			if other, isFile := seen[dk]; isFile {
				return fmt.Errorf("%w: %q is both a file and a directory (%q)", ErrBadResponse, other, f.Path)
			}
			dirs[dk] = f.Path
		}
	}
	return nil
}

func (d *Downloads) newRecord(req StartRequest, commit, name, variant string, picked []RepoFile) (jobRecord, error) {
	id, err := newJobID()
	if err != nil {
		return jobRecord{}, err
	}
	rec := jobRecord{
		ID: id, Repo: req.Repo, Revision: req.Revision, Commit: commit, Name: name, Variant: variant, State: StateQueued,
		CreatedAt: d.opt.Now().UTC(), UpdatedAt: d.opt.Now().UTC(), Files: make([]fileRecord, len(picked)),
	}
	for i, f := range picked {
		rec.Files[i] = fileRecord{Path: f.Path, Size: f.Size, SHA256: f.SHA256}
		if f.SHA256 == "" {
			rec.Files[i].GitOID = f.GitOID
		}
	}
	return rec, nil
}

// enqueue checks name and disk conflicts and adds the job, all under one lock so two starts cannot both pass.
func (d *Downloads) enqueue(rec jobRecord) (DownloadView, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.closing {
		return DownloadView{}, ErrClosed
	}
	for _, o := range d.jobs {
		if !isFinished(o.rec.State) && o.rec.Name == rec.Name {
			return DownloadView{}, &ConflictError{Kind: ErrInProgress, JobID: o.rec.ID}
		}
	}
	if _, err := os.Lstat(filepath.Join(d.opt.Root, rec.Name)); err == nil {
		return DownloadView{}, &ConflictError{Kind: ErrTargetExists, Name: rec.Name}
	} else if !errors.Is(err, os.ErrNotExist) {
		return DownloadView{}, fmt.Errorf("check target %s: %w", rec.Name, err)
	}
	if err := d.checkDiskLocked(rec.total(), ""); err != nil {
		return DownloadView{}, err
	}
	j := newJob(rec)
	d.jobs[rec.ID] = j
	d.order = append(d.order, rec.ID)
	d.touchLocked(j)
	d.dispatchLocked()
	return d.viewLocked(j, true), nil
}

// DiskStatus is the disk rule downloads are held to, for the volume of the models directory: a download of
// N bytes starts only when FreeBytes >= N + ReservedBytes + MinFreeBytes.
type DiskStatus struct {
	// FreeBytes is the free space of the volume now.
	FreeBytes int64 `json:"free_bytes"`
	// MinFreeBytes must remain free after all downloads.
	MinFreeBytes int64 `json:"min_free_bytes"`
	// ReservedBytes is what the queued and running downloads still have to write.
	ReservedBytes int64 `json:"reserved_bytes"`
}

// Disk reports the numbers checkDiskLocked works with.
func (d *Downloads) Disk() (DiskStatus, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	free, err := d.opt.Free(d.opt.Root)
	if err != nil {
		return DiskStatus{}, err
	}
	st := DiskStatus{FreeBytes: free, MinFreeBytes: d.opt.MinFree}
	for _, o := range d.jobs {
		if o.rec.State == StateRunning || o.rec.State == StateQueued {
			st.ReservedBytes += max(o.rec.total()-o.doneBytes.Load(), 0)
		}
	}
	return st, nil
}

// checkDiskLocked verifies that need more bytes fit next to what the other queued and running downloads
// still have to write, leaving MinFree. except is a job id left out of the sum (the one being checked).
func (d *Downloads) checkDiskLocked(need int64, except string) error {
	free, err := d.opt.Free(d.opt.Root)
	if err != nil {
		return err
	}
	for id, o := range d.jobs {
		if id != except && (o.rec.State == StateRunning || o.rec.State == StateQueued) {
			need += max(o.rec.total()-o.doneBytes.Load(), 0)
		}
	}
	need += d.opt.MinFree
	if free < need {
		return &DiskError{NeedBytes: need, FreeBytes: free}
	}
	return nil
}

// dispatchLocked starts queued downloads while there are free slots.
func (d *Downloads) dispatchLocked() {
	if d.closing || d.ctx == nil {
		return
	}
	running := 0
	for _, j := range d.jobs {
		if j.rec.State == StateRunning {
			running++
		}
	}
	for _, id := range d.order {
		if running >= d.opt.MaxDownloads {
			return
		}
		if j := d.jobs[id]; j.rec.State == StateQueued {
			d.startLocked(j)
			running++
		}
	}
}

func (d *Downloads) startLocked(j *job) {
	ctx, cancel := context.WithCancel(d.ctx)
	now := d.opt.Now().UTC()
	j.cancel, j.stop, j.exited = cancel, stopNone, make(chan struct{})
	j.phase, j.attempt, j.retryAt = PhasePreparing, 0, time.Time{}
	j.rec.State, j.rec.Error, j.rec.Interrupted, j.rec.StartedAt, j.rec.FinishedAt = StateRunning, nil, false, &now, nil
	j.speed.reset()
	d.touchLocked(j)
	d.wg.Go(func() {
		started := time.Now()
		err := d.execute(ctx, j)
		d.finish(j, err, time.Since(started)) //nolint:contextcheck // a queued download starts on the manager's own context, not the finished one's
	})
}

// touchLocked records a state change: timestamp, persistence, version.
func (d *Downloads) touchLocked(j *job) {
	j.rec.UpdatedAt = d.opt.Now().UTC()
	d.version.Add(1)
	if err := d.persistLocked(); err != nil {
		d.log.Error("hub: saving downloads failed", slog.String("error", err.Error()))
	}
}

func (d *Downloads) persistLocked() error {
	d.trimFinishedLocked()
	recs := make([]jobRecord, 0, len(d.order))
	for _, id := range d.order {
		recs = append(recs, d.jobs[id].rec)
	}
	return d.store.save(recs)
}

// trimFinishedLocked forgets the oldest finished downloads beyond the retention limit.
func (d *Downloads) trimFinishedLocked() {
	finished := 0
	for _, id := range d.order {
		if isFinished(d.jobs[id].rec.State) {
			finished++
		}
	}
	for finished > maxFinishedJobs {
		for _, id := range d.order {
			if isFinished(d.jobs[id].rec.State) {
				d.forgetLocked(id)
				finished--
				break
			}
		}
	}
}

func (d *Downloads) forgetLocked(id string) {
	delete(d.jobs, id)
	d.order = slices.DeleteFunc(d.order, func(o string) bool { return o == id })
}

// finish records how a worker ended and starts the next queued download.
func (d *Downloads) finish(j *job, err error, took time.Duration) {
	d.mu.Lock()
	cleanup := false
	now := d.opt.Now().UTC()
	switch {
	case err == nil:
		j.rec.State, j.rec.Error, j.rec.FinishedAt = StateCompleted, nil, &now
		d.opt.Observer.HubDownloadFinished("completed", took)
	case j.stop == stopPause:
		j.rec.State = StatePaused
	case j.stop == stopCancel:
		j.rec.State, j.rec.FinishedAt, cleanup = StateCancelled, &now, true
		d.opt.Observer.HubDownloadFinished("cancelled", took)
	case j.stop == stopShutdown:
		j.rec.State, j.rec.Interrupted = StatePaused, true
	default:
		j.rec.State, j.rec.Error, j.rec.FinishedAt = StateFailed, errorOf(err), &now
		d.opt.Observer.HubDownloadFinished("failed", took)
		d.log.Warn("hub: download failed", slog.String("download", j.rec.ID), slog.String("repo", j.rec.Repo), slog.String("error", j.rec.Error.Message))
	}
	j.phase, j.stop = "", stopNone
	j.cancel()
	d.touchLocked(j)
	d.dispatchLocked()
	exited := j.exited
	d.mu.Unlock()
	if cleanup {
		d.removeFiles(j.rec.ID)
	}
	close(exited)
}

// errorOf turns a worker error into the code and message of a failed download.
func errorOf(err error) *DownloadError {
	code := CodeIO
	switch {
	case errors.Is(err, ErrInsufficientDisk):
		code = CodeInsufficientDisk
	case errors.Is(err, ErrChecksum):
		code = CodeChecksum
	case errors.Is(err, ErrGated):
		code = CodeGated
	case errors.Is(err, ErrAuthRequired):
		code = CodeAuthRequired
	case errors.Is(err, ErrUnsupportedModel):
		code = CodeUnsupported
	case errors.Is(err, ErrNotFoundOrPrivate):
		code = CodeNotFoundOrPrivate
	case errors.Is(err, ErrNotFound):
		code = CodeNotFound
	case errors.Is(err, ErrRateLimited):
		code = CodeRateLimited
	case errors.Is(err, ErrUnavailable):
		code = CodeUnavailable
	case errors.Is(err, ErrBadResponse):
		code = CodeBadResponse
	case errors.Is(err, ErrTargetExists):
		code = CodeTargetExists
	}
	return &DownloadError{Code: code, Message: Scrub(err.Error(), "")}
}

// removeFiles deletes the partial data of a download.
func (d *Downloads) removeFiles(id string) {
	if !jobIDRe.MatchString(id) {
		return
	}
	if err := os.RemoveAll(d.jobDir(id)); err != nil {
		d.log.Warn("hub: removing partial files failed", slog.String("download", id), slog.String("error", err.Error()))
	}
}

func (d *Downloads) find(id string) (*job, error) {
	j, ok := d.jobs[id]
	if !ok {
		return nil, fmt.Errorf("%w: %q", ErrDownloadNotFound, id)
	}
	return j, nil
}

// List returns every download, oldest first, without per-file detail.
func (d *Downloads) List() []DownloadView {
	d.mu.Lock()
	defer d.mu.Unlock()
	out := make([]DownloadView, 0, len(d.order))
	for _, id := range d.order {
		out = append(out, d.viewLocked(d.jobs[id], false))
	}
	return out
}

// Active returns the downloads that are not finished, with per-file detail.
func (d *Downloads) Active() []DownloadView {
	d.mu.Lock()
	defer d.mu.Unlock()
	var out []DownloadView
	for _, id := range d.order {
		if j := d.jobs[id]; !isFinished(j.rec.State) {
			out = append(out, d.viewLocked(j, false))
		}
	}
	return out
}

// Get returns one download with per-file detail.
func (d *Downloads) Get(id string) (DownloadView, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	j, err := d.find(id)
	if err != nil {
		return DownloadView{}, err
	}
	return d.viewLocked(j, true), nil
}

// Pause stops a download and keeps its partial files; Resume continues it.
func (d *Downloads) Pause(id string) (DownloadView, error) {
	d.mu.Lock()
	j, err := d.find(id)
	if err != nil {
		d.mu.Unlock()
		return DownloadView{}, err
	}
	switch {
	case d.closing:
		d.mu.Unlock()
		return DownloadView{}, ErrClosed
	case j.rec.State == StateQueued:
		j.rec.State = StatePaused
		d.touchLocked(j)
		v := d.viewLocked(j, true)
		d.mu.Unlock()
		return v, nil
	case j.rec.State == StateRunning && j.stop == stopNone:
		j.stop = stopPause
		j.cancel()
		return d.awaitStop(j)
	}
	state := j.rec.State
	d.mu.Unlock()
	return DownloadView{}, fmt.Errorf("%w: %s is %s", ErrDownloadState, id, state)
}

// awaitStop waits (with d.mu held on entry, released here) for a stopping worker and returns the view.
func (d *Downloads) awaitStop(j *job) (DownloadView, error) {
	exited, id := j.exited, j.rec.ID
	d.mu.Unlock()
	select {
	case <-exited:
	case <-time.After(stopWait):
	}
	return d.Get(id)
}

// Resume queues a paused or failed download again.
func (d *Downloads) Resume(id string) (DownloadView, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	j, err := d.find(id)
	if err != nil {
		return DownloadView{}, err
	}
	switch {
	case d.closing:
		return DownloadView{}, ErrClosed
	case j.rec.State != StatePaused && j.rec.State != StateFailed:
		return DownloadView{}, fmt.Errorf("%w: %s is %s", ErrDownloadState, id, j.rec.State)
	}
	j.rec.State, j.rec.Error, j.rec.Interrupted, j.rec.FinishedAt = StateQueued, nil, false, nil
	d.touchLocked(j)
	d.dispatchLocked()
	return d.viewLocked(j, true), nil
}

// Cancel stops a download and deletes its partial files.
func (d *Downloads) Cancel(id string) (DownloadView, error) {
	d.mu.Lock()
	j, err := d.find(id)
	if err != nil {
		d.mu.Unlock()
		return DownloadView{}, err
	}
	switch j.rec.State {
	case StateRunning:
		if d.closing {
			d.mu.Unlock()
			return DownloadView{}, ErrClosed
		}
		j.stop = stopCancel
		j.cancel()
		return d.awaitStop(j)
	case StateQueued, StatePaused, StateFailed:
		now := d.opt.Now().UTC()
		j.rec.State, j.rec.FinishedAt = StateCancelled, &now
		d.touchLocked(j)
		v := d.viewLocked(j, true)
		d.mu.Unlock()
		d.removeFiles(id)
		d.opt.Observer.HubDownloadFinished("cancelled", 0)
		return v, nil
	}
	state := j.rec.State
	d.mu.Unlock()
	return DownloadView{}, fmt.Errorf("%w: %s is %s", ErrDownloadState, id, state)
}

// Remove forgets a finished download (and the partial files a failed one left).
func (d *Downloads) Remove(id string) error {
	d.mu.Lock()
	j, err := d.find(id)
	if err != nil {
		d.mu.Unlock()
		return err
	}
	if !isFinished(j.rec.State) {
		state := j.rec.State
		d.mu.Unlock()
		return fmt.Errorf("%w: %s is %s; cancel it first", ErrDownloadState, id, state)
	}
	d.forgetLocked(id)
	d.version.Add(1)
	err = d.persistLocked()
	d.mu.Unlock()
	d.removeFiles(id)
	return err
}

// ClearFinished forgets every finished download and reports how many.
func (d *Downloads) ClearFinished() (int, error) {
	d.mu.Lock()
	var ids []string
	for _, id := range d.order {
		if isFinished(d.jobs[id].rec.State) {
			ids = append(ids, id)
		}
	}
	for _, id := range ids {
		d.forgetLocked(id)
	}
	if len(ids) > 0 {
		d.version.Add(1)
	}
	err := d.persistLocked()
	d.mu.Unlock()
	for _, id := range ids {
		d.removeFiles(id)
	}
	return len(ids), err
}

// setPhase records what a running download is doing.
func (d *Downloads) setPhase(j *job, phase string) {
	d.mu.Lock()
	j.phase = phase
	d.mu.Unlock()
}
