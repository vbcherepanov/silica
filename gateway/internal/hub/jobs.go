package hub

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"regexp"
	"slices"
	"sync"
	"sync/atomic"
	"time"
)

// Download states.
const (
	StateQueued    = "queued"
	StateRunning   = "running"
	StatePaused    = "paused"
	StateCompleted = "completed"
	StateFailed    = "failed"
	StateCancelled = "cancelled"
)

// Phases of a running download.
const (
	PhasePreparing   = "preparing"
	PhaseDownloading = "downloading"
	PhaseVerifying   = "verifying"
	PhaseWaiting     = "waiting"
	PhaseInstalling  = "installing"
)

// File states in a download view.
const (
	FilePending     = "pending"
	FileDownloading = "downloading"
	FileDone        = "done"
)

// Error codes of a failed download.
const (
	CodeInsufficientDisk  = "insufficient_disk"
	CodeChecksum          = "checksum_mismatch"
	CodeGated             = "gated_repo"
	CodeAuthRequired      = "hub_auth_required"
	CodeNotFound          = "not_found"
	CodeNotFoundOrPrivate = "not_found_or_private"
	CodeUnsupported       = "unsupported_model"
	CodeRateLimited       = "hub_rate_limited"
	CodeUnavailable       = "hub_unavailable"
	CodeBadResponse       = "hub_bad_response"
	CodeTargetExists      = "target_exists"
	CodeIO                = "io_error"
)

const (
	// DownloadsFileName is the persisted job list in the state directory.
	DownloadsFileName = "downloads.json"
	downloadsVersion  = 1
	// maxFinishedJobs bounds how many finished downloads are remembered.
	maxFinishedJobs = 100
	// speedWindow is the span the transfer speed is averaged over.
	speedWindow = 5 * time.Second
	// speedSampleGap is the shortest gap between two speed samples.
	speedSampleGap = 250 * time.Millisecond
)

var jobIDRe = regexp.MustCompile(`^dl_[0-9a-f]{16}$`)

// DownloadError is why a download failed.
type DownloadError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type fileRecord struct {
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256,omitempty"`
	GitOID string `json:"git_oid,omitempty"`
	// Done is true once the file is verified and in the content directory.
	Done bool `json:"done"`
}

type jobRecord struct {
	ID          string         `json:"id"`
	Repo        string         `json:"repo"`
	Revision    string         `json:"revision"`
	Commit      string         `json:"commit"`
	Name        string         `json:"name"`
	Variant     string         `json:"variant,omitempty"`
	Files       []fileRecord   `json:"files"`
	State       string         `json:"state"`
	Error       *DownloadError `json:"error,omitempty"`
	Interrupted bool           `json:"interrupted,omitempty"`
	CreatedAt   time.Time      `json:"created_at"`
	UpdatedAt   time.Time      `json:"updated_at"`
	StartedAt   *time.Time     `json:"started_at,omitempty"`
	FinishedAt  *time.Time     `json:"finished_at,omitempty"`
}

type jobsFile struct {
	Version int         `json:"version"`
	Jobs    []jobRecord `json:"jobs"`
}

func (r jobRecord) total() int64 {
	var n int64
	for _, f := range r.Files {
		n += f.Size
	}
	return n
}

func isFinished(state string) bool {
	return state == StateCompleted || state == StateFailed || state == StateCancelled
}

// stopReason says why a worker was asked to stop.
type stopReason int

const (
	stopNone stopReason = iota
	stopPause
	stopCancel
	stopShutdown
)

// job is a download with its live state. Fields after rec are guarded by Downloads.mu unless atomic.
type job struct {
	rec jobRecord

	doneBytes atomic.Int64
	fileDone  []atomic.Int64
	speed     speedMeter

	phase   string
	attempt int
	retryAt time.Time
	stop    stopReason
	cancel  context.CancelFunc
	exited  chan struct{}
}

func newJob(rec jobRecord) *job {
	return &job{rec: rec, fileDone: make([]atomic.Int64, len(rec.Files))}
}

// addProgress records n received bytes of file idx.
func (j *job) addProgress(idx int, n int64, now time.Time) {
	j.fileDone[idx].Add(n)
	j.doneBytes.Add(n)
	j.speed.add(n, now)
}

// setFileProgress resets the progress of file idx to n bytes (a resume found n bytes on disk, or a restart dropped them).
func (j *job) setFileProgress(idx int, n int64) {
	old := j.fileDone[idx].Swap(n)
	j.doneBytes.Add(n - old)
}

// speedMeter measures the transfer rate over a sliding window.
type speedMeter struct {
	mu      sync.Mutex
	total   int64
	samples []speedSample
}

type speedSample struct {
	at    time.Time
	total int64
}

func (m *speedMeter) add(n int64, now time.Time) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.total += n
	if len(m.samples) == 0 || now.Sub(m.samples[len(m.samples)-1].at) >= speedSampleGap {
		m.samples = append(m.samples, speedSample{at: now, total: m.total})
	}
	m.trim(now)
}

func (m *speedMeter) trim(now time.Time) {
	i := 0
	for i < len(m.samples)-1 && now.Sub(m.samples[i].at) > speedWindow {
		i++
	}
	m.samples = slices.Delete(m.samples, 0, i)
}

// rate is bytes per second over the window; 0 when nothing arrived recently.
func (m *speedMeter) rate(now time.Time) float64 {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.trim(now)
	if len(m.samples) == 0 || now.Sub(m.samples[len(m.samples)-1].at) > speedWindow {
		return 0
	}
	first := m.samples[0]
	span := now.Sub(first.at).Seconds()
	if span <= 0 {
		return 0
	}
	return float64(m.total-first.total) / span
}

func (m *speedMeter) reset() {
	m.mu.Lock()
	m.samples = nil
	m.mu.Unlock()
}

// jobStore persists the job list.
type jobStore struct {
	path string
	log  *slog.Logger
	now  func() time.Time
}

func (s jobStore) load() []jobRecord {
	if s.path == "" {
		return nil
	}
	raw, err := os.ReadFile(s.path)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	var f jobsFile
	if err == nil {
		err = decodeStrict(raw, &f)
	}
	if err == nil && f.Version != downloadsVersion {
		err = fmt.Errorf("unsupported state version %d", f.Version)
	}
	for i := 0; err == nil && i < len(f.Jobs); i++ {
		err = validateRecord(f.Jobs[i])
	}
	if err != nil {
		setAside(s.path, err, s.now(), s.log)
		return nil
	}
	return f.Jobs
}

func (s jobStore) save(recs []jobRecord) error {
	if s.path == "" {
		return nil
	}
	raw, err := json.MarshalIndent(jobsFile{Version: downloadsVersion, Jobs: recs}, "", "  ")
	if err != nil {
		return fmt.Errorf("encode downloads: %w", err)
	}
	return writeFileAtomic(s.path, raw)
}

// validateRecord rejects a persisted job whose ids or paths could not have been written by this code:
// the state file is trusted no further than the hub's answers.
func validateRecord(r jobRecord) error {
	if !jobIDRe.MatchString(r.ID) {
		return fmt.Errorf("download %q: invalid id", r.ID)
	}
	if err := ValidRepo(r.Repo); err != nil {
		return fmt.Errorf("download %s: %w", r.ID, err)
	}
	if err := validTargetName(r.Name); err != nil {
		return fmt.Errorf("download %s: %w", r.ID, err)
	}
	if !commitRe.MatchString(r.Commit) {
		return fmt.Errorf("download %s: invalid commit", r.ID)
	}
	if !slices.Contains([]string{StateQueued, StateRunning, StatePaused, StateCompleted, StateFailed, StateCancelled}, r.State) {
		return fmt.Errorf("download %s: unknown state %q", r.ID, r.State)
	}
	for _, f := range r.Files {
		if _, err := cleanRelPath(f.Path); err != nil || f.Size < 0 {
			return fmt.Errorf("download %s: invalid file %q", r.ID, f.Path)
		}
	}
	return nil
}

// DownloadView is a download as the admin API shows it.
type DownloadView struct {
	ID       string `json:"id"`
	Repo     string `json:"repo"`
	Revision string `json:"revision"`
	// Commit is the commit every file of this download is taken from.
	Commit string `json:"commit"`
	// Name is the directory the model is installed as, and so its model id.
	Name    string  `json:"name"`
	Variant *string `json:"variant"`
	State   string  `json:"state"`
	// Phase is set while running: preparing, downloading, verifying, waiting (before a retry), installing.
	Phase *string        `json:"phase"`
	Error *DownloadError `json:"error"`
	// Interrupted is true for a download that was stopped by a gateway restart and not resumed yet.
	Interrupted bool  `json:"interrupted"`
	TotalBytes  int64 `json:"total_bytes"`
	DoneBytes   int64 `json:"done_bytes"`
	// SpeedBPS is the transfer rate over the last seconds; ETAMS the estimated time left, null when not known.
	SpeedBPS   int64  `json:"speed_bps"`
	ETAMS      *int64 `json:"eta_ms"`
	FilesTotal int    `json:"files_total"`
	FilesDone  int    `json:"files_done"`
	// Attempt is the number of consecutive failed attempts of the current file; RetryAt when the next one starts.
	Attempt    int        `json:"attempt"`
	RetryAt    *time.Time `json:"retry_at"`
	CreatedAt  time.Time  `json:"created_at"`
	UpdatedAt  time.Time  `json:"updated_at"`
	StartedAt  *time.Time `json:"started_at"`
	FinishedAt *time.Time `json:"finished_at"`
	// InstalledAs is the model id once completed.
	InstalledAs *string `json:"installed_as"`
	// Files is the per-file progress; only in the detail view.
	Files []DownloadFileView `json:"files,omitempty"`
}

// DownloadFileView is the progress of one file.
type DownloadFileView struct {
	Path      string `json:"path"`
	SizeBytes int64  `json:"size_bytes"`
	DoneBytes int64  `json:"done_bytes"`
	State     string `json:"state"`
}

func (d *Downloads) viewLocked(j *job, detail bool) DownloadView {
	r := j.rec
	now := d.opt.Now()
	v := DownloadView{
		ID: r.ID, Repo: r.Repo, Revision: r.Revision, Commit: r.Commit, Name: r.Name, State: r.State, Error: r.Error,
		Interrupted: r.Interrupted, TotalBytes: r.total(), FilesTotal: len(r.Files),
		CreatedAt: r.CreatedAt, UpdatedAt: r.UpdatedAt, StartedAt: r.StartedAt, FinishedAt: r.FinishedAt, Attempt: j.attempt,
	}
	if r.Variant != "" {
		v.Variant = &r.Variant
	}
	if r.State == StateRunning && j.phase != "" {
		phase := j.phase
		v.Phase = &phase
	}
	if !j.retryAt.IsZero() && j.phase == PhaseWaiting {
		t := j.retryAt
		v.RetryAt = &t
	}
	for _, f := range r.Files {
		if f.Done {
			v.FilesDone++
		}
	}
	v.DoneBytes = min(j.doneBytes.Load(), v.TotalBytes)
	if r.State == StateCompleted {
		v.DoneBytes, v.FilesDone = v.TotalBytes, len(r.Files)
		name := r.Name
		v.InstalledAs = &name
	}
	if r.State == StateRunning && j.phase == PhaseDownloading {
		if rate := j.speed.rate(now); rate > 0 {
			v.SpeedBPS = int64(rate)
			eta := int64(float64(v.TotalBytes-v.DoneBytes) / rate * 1000)
			v.ETAMS = &eta
		}
	}
	if detail {
		v.Files = make([]DownloadFileView, len(r.Files))
		for i, f := range r.Files {
			fv := DownloadFileView{Path: f.Path, SizeBytes: f.Size, DoneBytes: min(j.fileDone[i].Load(), f.Size), State: FilePending}
			switch {
			case f.Done || r.State == StateCompleted:
				fv.State, fv.DoneBytes = FileDone, f.Size
			case r.State == StateRunning && fv.DoneBytes > 0:
				fv.State = FileDownloading
			}
			v.Files[i] = fv
		}
	}
	return v
}
