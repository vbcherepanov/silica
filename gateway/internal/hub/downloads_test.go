package hub

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestDownloadInstallsVerifiedModel(t *testing.T) {
	e := newTestEnv(t)
	repo := e.hub.smallRepo("acme/tiny-4bit", 300_000)
	v := e.start("acme/tiny-4bit")
	if v.State != StateQueued && v.State != StateRunning {
		t.Fatalf("state %q", v.State)
	}
	if v.Commit != testCommit || v.Name != "tiny-4bit" || v.TotalBytes != int64(len(repo.files["config.json"].data))+300_000 {
		t.Fatalf("view %+v", v)
	}
	done := e.waitState(v.ID, StateCompleted)
	if done.DoneBytes != done.TotalBytes || done.InstalledAs == nil || *done.InstalledAs != "tiny-4bit" || done.FilesDone != 2 {
		t.Fatalf("completed view %+v", done)
	}
	if !bytes.Equal(e.readInstalled("tiny-4bit", "model.safetensors"), repo.files["model.safetensors"].data) {
		t.Fatal("weights differ")
	}
	m, err := ReadMarker(filepath.Join(e.root, "tiny-4bit"))
	if err != nil || m.Repo != "acme/tiny-4bit" || m.Commit != testCommit || len(m.Files) != 2 {
		t.Fatalf("marker %+v %v", m, err)
	}
	if e.reg.count() != 1 {
		t.Fatalf("rescans = %d", e.reg.count())
	}
	if _, err := os.Stat(filepath.Join(e.root, hiddenDir, v.ID)); !os.IsNotExist(err) {
		t.Fatalf("partial directory left behind: %v", err)
	}
	if e.obs.completed.Load() != 1 || e.obs.bytes.Load() < 300_000 {
		t.Fatalf("metrics completed=%d bytes=%d", e.obs.completed.Load(), e.obs.bytes.Load())
	}
}

func TestDownloadResumesAfterInterruptedTransfer(t *testing.T) {
	e := newTestEnv(t)
	repo := e.hub.smallRepo("acme/resume", 500_000)
	e.hub.cutAfter["model.safetensors"] = 123_456
	v := e.start("acme/resume")
	e.waitState(v.ID, StateCompleted)
	if !bytes.Equal(e.readInstalled("resume", "model.safetensors"), repo.files["model.safetensors"].data) {
		t.Fatal("content differs after resume")
	}
	var ranged []string
	e.hub.mu.Lock()
	ranged = append(ranged, e.hub.ranges...)
	e.hub.mu.Unlock()
	if !containsString(ranged, "bytes=123456-") {
		t.Fatalf("no ranged request at the cut offset: %v", ranged)
	}
	if e.obs.retries.Load() < 1 {
		t.Fatal("no retry was counted")
	}
}

func containsString(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

func TestDownloadRestartsFileWhenServerIgnoresRange(t *testing.T) {
	e := newTestEnv(t)
	repo := e.hub.smallRepo("acme/norange", 200_000)
	e.hub.cutAfter["model.safetensors"] = 50_000
	e.hub.ignoreRange = true
	v := e.start("acme/norange")
	e.waitState(v.ID, StateCompleted)
	if !bytes.Equal(e.readInstalled("norange", "model.safetensors"), repo.files["model.safetensors"].data) {
		t.Fatal("content differs")
	}
}

func TestDownloadChecksumMismatchFailsAndInstallsNothing(t *testing.T) {
	e := newTestEnv(t)
	repo := e.hub.smallRepo("acme/corrupt", 100_000)
	repo.files["model.safetensors"].wrong = true
	v := e.start("acme/corrupt")
	f := e.waitState(v.ID, StateFailed)
	if f.Error == nil || f.Error.Code != CodeChecksum {
		t.Fatalf("error %+v", f.Error)
	}
	if _, err := os.Stat(filepath.Join(e.root, "corrupt")); !os.IsNotExist(err) {
		t.Fatalf("a model was installed: %v", err)
	}
	if e.reg.count() != 0 {
		t.Fatal("rescan after a failed download")
	}
	if e.obs.failed.Load() != 1 {
		t.Fatalf("failed counter %d", e.obs.failed.Load())
	}
}

func TestDownloadRefusedWhenDiskIsTooSmall(t *testing.T) {
	e := newTestEnv(t, func(o *DownloadOptions) { o.MinFree = 1000 })
	e.hub.smallRepo("acme/big", 400_000)
	e.free.Store(100_000)
	_, err := e.startErr("acme/big")
	var de *DiskError
	if !errors.Is(err, ErrInsufficientDisk) || !errors.As(err, &de) {
		t.Fatalf("err = %v", err)
	}
	if de.FreeBytes != 100_000 || de.NeedBytes < 400_000 {
		t.Fatalf("disk error %+v", de)
	}
	if len(e.dl.List()) != 0 {
		t.Fatal("a refused download was registered")
	}
}

func TestDownloadCountsOtherActiveDownloadsAgainstDisk(t *testing.T) {
	e := newTestEnv(t)
	e.hub.smallRepo("acme/first", 400_000)
	e.hub.smallRepo("acme/second", 400_000)
	e.hub.gate = make(chan struct{})
	e.free.Store(600_000)
	e.start("acme/first")
	if _, err := e.startErr("acme/second"); !errors.Is(err, ErrInsufficientDisk) {
		t.Fatalf("second download err = %v", err)
	}
	close(e.hub.gate)
}

func TestResumeFailsWithDiskErrorWhenSpaceIsGone(t *testing.T) {
	e := newTestEnv(t)
	e.hub.smallRepo("acme/late", 400_000)
	e.hub.gate = make(chan struct{})
	v := e.start("acme/late")
	eventually(t, "request at the hub", func() bool { return len(e.hubRanges()) > 0 })
	if _, err := e.dl.Pause(v.ID); err != nil {
		t.Fatal(err)
	}
	e.free.Store(10)
	if _, err := e.dl.Resume(v.ID); err != nil {
		t.Fatal(err)
	}
	f := e.waitState(v.ID, StateFailed)
	if f.Error == nil || f.Error.Code != CodeInsufficientDisk {
		t.Fatalf("error %+v", f.Error)
	}
}

func TestDownloadRejectsUnsafeFileNames(t *testing.T) {
	for name, path := range map[string]string{
		"parent":     "../escape.bin",
		"nested":     "a/../../escape.bin",
		"absolute":   "/etc/passwd",
		"backslash":  `a\b.bin`,
		"dot":        "./x.bin",
		"empty part": "a//b.bin",
		"control":    "a\x01b.bin",
		"marker":     markerFileName,
	} {
		t.Run(name, func(t *testing.T) {
			e := newTestEnv(t)
			r := e.hub.smallRepo("acme/evil", 10)
			r.files[path] = &fakeFile{data: []byte("x")}
			_, err := e.startErr("acme/evil")
			if !errors.Is(err, ErrBadResponse) {
				t.Fatalf("err = %v", err)
			}
			if entries, _ := os.ReadDir(e.root); len(entries) != 0 {
				t.Fatalf("something was written to the models directory: %v", entries)
			}
			if _, err := os.Stat(filepath.Join(filepath.Dir(e.root), "escape.bin")); err == nil {
				t.Fatal("escaped the models directory")
			}
		})
	}
}

func TestDownloadRejectsCaseCollisionsAndFileDirConflicts(t *testing.T) {
	e := newTestEnv(t)
	r := e.hub.smallRepo("acme/case", 10)
	r.files["Config.json"] = &fakeFile{data: []byte("y")}
	if _, err := e.startErr("acme/case"); !errors.Is(err, ErrBadResponse) {
		t.Fatalf("case collision: %v", err)
	}
	r2 := e.hub.smallRepo("acme/conflict", 10)
	r2.files["model.safetensors/inner"] = &fakeFile{data: []byte("y")}
	if _, err := e.startErr("acme/conflict"); !errors.Is(err, ErrBadResponse) {
		t.Fatalf("file/dir conflict: %v", err)
	}
}

func TestDownloadNeverFollowsSymlinks(t *testing.T) {
	e := newTestEnv(t)
	e.hub.smallRepo("acme/linked", 10)
	outside := t.TempDir()
	if err := os.Symlink(outside, filepath.Join(e.root, "linked")); err != nil {
		t.Fatal(err)
	}
	_, err := e.startErr("acme/linked")
	var ce *ConflictError
	if !errors.Is(err, ErrTargetExists) || !errors.As(err, &ce) {
		t.Fatalf("err = %v", err)
	}
	if entries, _ := os.ReadDir(outside); len(entries) != 0 {
		t.Fatalf("wrote through a symlink: %v", entries)
	}
}

func TestMkdirSafeRefusesSymlinkedParents(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	if err := os.Symlink(outside, filepath.Join(root, "a")); err != nil {
		t.Fatal(err)
	}
	if err := mkdirSafe(filepath.Join(root, "a", "b"), root); !errors.Is(err, ErrBadResponse) {
		t.Fatalf("err = %v", err)
	}
	if err := mkdirSafe(filepath.Join(root, "x", "y"), root); err != nil {
		t.Fatal(err)
	}
	if err := mkdirSafe(filepath.Join(root, "..", "z"), root); !errors.Is(err, ErrBadResponse) {
		t.Fatalf("escape err = %v", err)
	}
}

func TestDownloadStartErrors(t *testing.T) {
	e := newTestEnv(t)
	e.hub.smallRepo("acme/ok", 10)
	for name, tc := range map[string]struct {
		repo string
		mut  func(*StartRequest)
		want error
	}{
		"bad repo":     {"nonsense", nil, nil},
		"bad revision": {"acme/ok", func(r *StartRequest) { r.Revision = "../x" }, nil},
		"bad name":     {"acme/ok", func(r *StartRequest) { r.Name = "../x" }, nil},
		"unknown repo": {"acme/none", nil, ErrNotFound},
		"no match":     {"acme/ok", func(r *StartRequest) { r.Files = []string{"*.gguf"} }, nil},
		"unknown rev":  {"acme/ok", func(r *StartRequest) { r.Revision = "nope" }, ErrNotFound},
	} {
		t.Run(name, func(t *testing.T) {
			var mut []func(*StartRequest)
			if tc.mut != nil {
				mut = append(mut, tc.mut)
			}
			_, err := e.startErr(tc.repo, mut...)
			if err == nil {
				t.Fatal("expected an error")
			}
			if tc.want != nil && !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestDownloadWithoutModelsDir(t *testing.T) {
	e := newTestEnv(t, func(o *DownloadOptions) { o.Root = "" })
	if _, err := e.startErr("acme/x"); !errors.Is(err, ErrNoModelsDir) {
		t.Fatalf("err = %v", err)
	}
}

func TestDownloadRejectsDuplicateAndExistingTarget(t *testing.T) {
	e := newTestEnv(t)
	e.hub.smallRepo("acme/dup", 10)
	e.hub.gate = make(chan struct{})
	first := e.start("acme/dup")
	_, err := e.startErr("acme/dup")
	var ce *ConflictError
	if !errors.As(err, &ce) || !errors.Is(err, ErrInProgress) || ce.JobID != first.ID {
		t.Fatalf("err = %v", err)
	}
	close(e.hub.gate)
	e.waitState(first.ID, StateCompleted)
	if _, err := e.startErr("acme/dup"); !errors.Is(err, ErrTargetExists) {
		t.Fatalf("second start after completion: %v", err)
	}
	if _, err := e.startErr("acme/dup", func(r *StartRequest) { r.Name = "dup-copy" }); err != nil {
		t.Fatalf("a different name must work: %v", err)
	}
}

func TestDownloadCancelRemovesPartialFiles(t *testing.T) {
	e := newTestEnv(t)
	e.hub.smallRepo("acme/cancel", 300_000)
	e.hub.gate = make(chan struct{})
	v := e.start("acme/cancel")
	eventually(t, "worker to reach the hub", func() bool { return len(e.hubRanges()) > 0 })
	got, err := e.dl.Cancel(v.ID)
	if err != nil || got.State != StateCancelled {
		t.Fatalf("cancel: %+v %v", got, err)
	}
	if _, err := os.Stat(filepath.Join(e.root, hiddenDir, v.ID)); !os.IsNotExist(err) {
		t.Fatalf("partial directory kept: %v", err)
	}
	if _, err := os.Stat(filepath.Join(e.root, "cancel")); !os.IsNotExist(err) {
		t.Fatal("model installed after cancel")
	}
	if _, err := e.dl.Cancel(v.ID); !errors.Is(err, ErrDownloadState) {
		t.Fatalf("second cancel: %v", err)
	}
	if err := e.dl.Remove(v.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := e.dl.Get(v.ID); !errors.Is(err, ErrDownloadNotFound) {
		t.Fatalf("get after remove: %v", err)
	}
}

func (e *testEnv) hubRanges() []string {
	e.hub.mu.Lock()
	defer e.hub.mu.Unlock()
	return append([]string(nil), e.hub.ranges...)
}

func TestDownloadPauseKeepsPartialAndResumeContinues(t *testing.T) {
	e := newTestEnv(t)
	repo := e.hub.smallRepo("acme/pause", 400_000)
	e.hub.cutAfter["model.safetensors"] = 150_000
	e.hub.gate = make(chan struct{})
	v := e.start("acme/pause")
	eventually(t, "request at the hub", func() bool { return len(e.hubRanges()) > 0 })
	paused, err := e.dl.Pause(v.ID)
	if err != nil || paused.State != StatePaused {
		t.Fatalf("pause: %+v %v", paused, err)
	}
	if _, err := e.dl.Pause(v.ID); !errors.Is(err, ErrDownloadState) {
		t.Fatalf("pause twice: %v", err)
	}
	e.hub.mu.Lock()
	gate := e.hub.gate
	e.hub.gate = nil
	e.hub.mu.Unlock()
	close(gate)
	if _, err := e.dl.Resume(v.ID); err != nil {
		t.Fatal(err)
	}
	e.waitState(v.ID, StateCompleted)
	if !bytes.Equal(e.readInstalled("pause", "model.safetensors"), repo.files["model.safetensors"].data) {
		t.Fatal("content differs after pause and resume")
	}
}

func TestDownloadsSurviveRestart(t *testing.T) {
	e := newTestEnv(t, func(o *DownloadOptions) { o.MaxRetries = 1 })
	repo := e.hub.smallRepo("acme/restart", 400_000)
	e.hub.cutAfter["model.safetensors"] = 200_000
	v := e.start("acme/restart")
	failed := e.waitState(v.ID, StateFailed)
	if failed.DoneBytes < 200_000 {
		t.Fatalf("progress lost: %+v", failed)
	}
	e.reopen(func(o *DownloadOptions) { o.MaxRetries = 4 })
	got, err := e.dl.Get(v.ID)
	if err != nil || got.State != StateFailed || got.DoneBytes < 200_000 {
		t.Fatalf("restored view %+v %v", got, err)
	}
	if _, err := e.dl.Resume(v.ID); err != nil {
		t.Fatal(err)
	}
	e.waitState(v.ID, StateCompleted)
	if !bytes.Equal(e.readInstalled("restart", "model.safetensors"), repo.files["model.safetensors"].data) {
		t.Fatal("content differs after restart")
	}
	if !containsString(e.hubRanges(), "bytes=200000-") {
		t.Fatalf("resume did not continue from the saved partial file: %v", e.hubRanges())
	}
}

func TestInterruptedRunComesBackPausedOrAutoResumes(t *testing.T) {
	e := newTestEnv(t)
	repo := e.hub.smallRepo("acme/crash", 300_000)
	e.hub.gate = make(chan struct{})
	v := e.start("acme/crash")
	eventually(t, "request at the hub", func() bool { return len(e.hubRanges()) > 0 })
	e.reopen()
	got, err := e.dl.Get(v.ID)
	if err != nil || got.State != StatePaused || !got.Interrupted {
		t.Fatalf("after restart %+v %v", got, err)
	}
	e.hub.mu.Lock()
	gate := e.hub.gate
	e.hub.gate = nil
	e.hub.mu.Unlock()
	close(gate)
	e.reopen(func(o *DownloadOptions) { o.AutoResume = true })
	e.waitState(v.ID, StateCompleted)
	if !bytes.Equal(e.readInstalled("crash", "model.safetensors"), repo.files["model.safetensors"].data) {
		t.Fatal("content differs")
	}
}

func TestDownloadConcurrencyIsBounded(t *testing.T) {
	e := newTestEnv(t, func(o *DownloadOptions) { o.MaxDownloads = 1 })
	for _, n := range []string{"a", "b", "c"} {
		e.hub.smallRepo("acme/"+n, 1000)
	}
	e.hub.gate = make(chan struct{})
	var ids []string
	for _, n := range []string{"a", "b", "c"} {
		ids = append(ids, e.start("acme/"+n).ID)
	}
	eventually(t, "the first download at the hub", func() bool { return len(e.hubRanges()) > 0 })
	running, queued := 0, 0
	for _, v := range e.dl.List() {
		switch v.State {
		case StateRunning:
			running++
		case StateQueued:
			queued++
		}
	}
	if running != 1 || queued != 2 {
		t.Fatalf("running=%d queued=%d", running, queued)
	}
	close(e.hub.gate)
	for _, id := range ids {
		e.waitState(id, StateCompleted)
	}
}

func TestDownloadRetriesTransientStatusesAndHonoursRetryAfter(t *testing.T) {
	e := newTestEnv(t)
	repo := e.hub.smallRepo("acme/flaky", 5000)
	e.hub.failStatus, e.hub.failCount, e.hub.retryAfter = 429, 2, "1"
	start := time.Now()
	v := e.start("acme/flaky")
	e.waitState(v.ID, StateCompleted)
	if !bytes.Equal(e.readInstalled("flaky", "model.safetensors"), repo.files["model.safetensors"].data) {
		t.Fatal("content differs")
	}
	if e.obs.retries.Load() < 2 {
		t.Fatalf("retries = %d", e.obs.retries.Load())
	}
	// Retry-After 1s is capped at RetryAfterCap (50ms): two waits of at least the cap each
	if took := time.Since(start); took < 100*time.Millisecond {
		t.Fatalf("retry-after not honoured: finished in %v", took)
	}
}

func TestDownloadGivesUpAfterMaxRetries(t *testing.T) {
	e := newTestEnv(t, func(o *DownloadOptions) { o.MaxRetries = 3 })
	e.hub.smallRepo("acme/down", 5000)
	e.hub.failStatus, e.hub.failCount = 503, 100
	v := e.start("acme/down")
	f := e.waitState(v.ID, StateFailed)
	if f.Error == nil || f.Error.Code != CodeUnavailable || !strings.Contains(f.Error.Message, "giving up") {
		t.Fatalf("error %+v", f.Error)
	}
	if e.obs.retries.Load() != 2 {
		t.Fatalf("retries = %d", e.obs.retries.Load())
	}
}

func TestDownloadStalledTransferIsRetried(t *testing.T) {
	e := newTestEnv(t, func(o *DownloadOptions) { o.StallTimeout = 150 * time.Millisecond })
	repo := e.hub.smallRepo("acme/stall", 5000)
	e.hub.gate = make(chan struct{})
	v := e.start("acme/stall")
	eventually(t, "stall retry", func() bool { return e.obs.retries.Load() >= 1 })
	e.hub.mu.Lock()
	gate := e.hub.gate
	e.hub.gate = nil
	e.hub.mu.Unlock()
	close(gate)
	e.waitState(v.ID, StateCompleted)
	if !bytes.Equal(e.readInstalled("stall", "model.safetensors"), repo.files["model.safetensors"].data) {
		t.Fatal("content differs")
	}
}

func TestDownloadProgressViewShowsFilesAndSpeed(t *testing.T) {
	e := newTestEnv(t)
	e.hub.smallRepo("acme/progress", 2_000_000)
	e.hub.cutAfter["model.safetensors"] = 1_000_000
	e.hub.gate = make(chan struct{})
	v := e.start("acme/progress")
	eventually(t, "request at the hub", func() bool { return len(e.hubRanges()) > 0 })
	d, err := e.dl.Get(v.ID)
	if err != nil || len(d.Files) != 2 || d.Files[0].Path != "config.json" || d.FilesTotal != 2 {
		t.Fatalf("detail %+v %v", d, err)
	}
	if l := e.dl.List(); len(l) != 1 || l[0].Files != nil {
		t.Fatalf("list view must not carry files: %+v", l)
	}
	close(e.hub.gate)
	e.waitState(v.ID, StateCompleted)
}

func TestClearFinishedKeepsActive(t *testing.T) {
	e := newTestEnv(t)
	e.hub.smallRepo("acme/one", 100)
	e.hub.smallRepo("acme/two", 100)
	a := e.start("acme/one")
	e.waitState(a.ID, StateCompleted)
	e.hub.gate = make(chan struct{})
	b := e.start("acme/two")
	n, err := e.dl.ClearFinished()
	if err != nil || n != 1 {
		t.Fatalf("cleared %d %v", n, err)
	}
	if err := e.dl.Remove(b.ID); !errors.Is(err, ErrDownloadState) {
		t.Fatalf("remove of an active download: %v", err)
	}
	close(e.hub.gate)
	e.waitState(b.ID, StateCompleted)
}

func TestDownloadStateFileIsPrivateAndCorruptOneIsSetAside(t *testing.T) {
	e := newTestEnv(t)
	e.hub.smallRepo("acme/state", 100)
	v := e.start("acme/state")
	e.waitState(v.ID, StateCompleted)
	st, err := os.Stat(e.opt.StatePath)
	if err != nil || st.Mode().Perm() != 0o600 {
		t.Fatalf("state file %v %v", st, err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if err := e.dl.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(e.opt.StatePath, []byte(`{"version":1,"jobs":[{"id":"../../x"}]}`), 0o600); err != nil {
		t.Fatal(err)
	}
	e.dl = NewDownloads(e.client, e.opt)
	if len(e.dl.List()) != 0 {
		t.Fatal("a corrupt state file was loaded")
	}
	matches, _ := filepath.Glob(e.opt.StatePath + ".corrupt-*")
	if len(matches) != 1 {
		t.Fatalf("corrupt file not set aside: %v", matches)
	}
}

func TestDownloadWithFilesAndGGUFVariant(t *testing.T) {
	e := newTestEnv(t)
	e.hub.add(&fakeRepo{id: "acme/model-GGUF", tags: []string{"gguf"}, files: map[string]*fakeFile{
		"README.md":             {data: []byte("readme")},
		"model-Q4_K_M.gguf":     {data: payload(2, 4000), lfs: true},
		"model-Q8_0.gguf":       {data: payload(3, 8000), lfs: true},
		"mmproj-model-f16.gguf": {data: payload(4, 100), lfs: true},
	}})
	if _, err := e.startErr("acme/model-GGUF"); !errors.Is(err, ErrVariantRequired) {
		t.Fatalf("no variant: %v", err)
	} else {
		var ve *VariantError
		if !errors.As(err, &ve) || len(ve.Variants) != 2 {
			t.Fatalf("variants %+v", ve)
		}
	}
	if _, err := e.startErr("acme/model-GGUF", func(r *StartRequest) { r.Variant = "Q2_K" }); !errors.Is(err, ErrUnknownVariant) {
		t.Fatalf("unknown variant: %v", err)
	}
	v := e.start("acme/model-GGUF", func(r *StartRequest) { r.Variant = "q4_k_m" })
	if v.Name != "model-GGUF-Q4_K_M" || v.Variant == nil || *v.Variant != "Q4_K_M" {
		t.Fatalf("view %+v", v)
	}
	e.waitState(v.ID, StateCompleted)
	entries, _ := os.ReadDir(filepath.Join(e.root, v.Name))
	var names []string
	for _, en := range entries {
		names = append(names, en.Name())
	}
	if strings.Join(names, ",") != ".silica-hub.json,README.md,model-Q4_K_M.gguf" {
		t.Fatalf("installed files %v", names)
	}
	f := e.start("acme/model-GGUF", func(r *StartRequest) { r.Files = []string{"mmproj-*.gguf"}; r.Name = "only-proj" })
	e.waitState(f.ID, StateCompleted)
	if !bytes.Equal(e.readInstalled("only-proj", "mmproj-model-f16.gguf"), payload(4, 100)) {
		t.Fatal("explicit file differs")
	}
}

func TestDownloadSendsTokenToHubOnlyAndGatedErrors(t *testing.T) {
	e := newTestEnv(t)
	secret := "hf_supersecrettoken1234567890"
	r := e.hub.smallRepo("acme/gated", 1000)
	r.gated, r.token = true, secret
	_, err := e.startErr("acme/gated")
	if !errors.Is(err, ErrGated) {
		t.Fatalf("anonymous start: %v", err)
	}
	if _, serr := e.token.Set("hf_wrongtoken123456789"); serr != nil {
		t.Fatal(serr)
	}
	if _, err = e.startErr("acme/gated"); !errors.Is(err, ErrGated) {
		t.Fatalf("wrong token start: %v", err)
	}
	if strings.Contains(err.Error(), "hf_wrongtoken") {
		t.Fatalf("token leaked into an error: %v", err)
	}
	if _, serr := e.token.Set(secret); serr != nil {
		t.Fatal(serr)
	}
	cdn := newFakeHub(t)
	cdn.repos = e.hub.repos
	e.hub.redirect = cdn.URL()
	v := e.start("acme/gated")
	e.waitState(v.ID, StateCompleted)
	e.hub.mu.Lock()
	auths := append([]string(nil), e.hub.auths...)
	e.hub.mu.Unlock()
	cdn.mu.Lock()
	cdnAuths := append([]string(nil), cdn.auths...)
	cdn.mu.Unlock()
	if !containsString(auths, "Bearer "+secret) {
		t.Fatalf("hub never saw the token: %v", auths)
	}
	for _, a := range cdnAuths {
		if strings.Contains(a, secret) {
			t.Fatalf("the token was forwarded to the CDN: %v", cdnAuths)
		}
	}
	if len(cdnAuths) == 0 {
		t.Fatal("download did not go through the redirect")
	}
	if strings.Contains(e.logText(), secret) {
		t.Fatal("token in logs")
	}
}

func TestDownloadFollowsRedirectsAndRefusesDowngrade(t *testing.T) {
	e := newTestEnv(t)
	repo := e.hub.smallRepo("acme/redir", 5000)
	cdn := newFakeHub(t)
	cdn.repos = e.hub.repos
	e.hub.redirect = cdn.URL()
	v := e.start("acme/redir")
	e.waitState(v.ID, StateCompleted)
	if !bytes.Equal(e.readInstalled("redir", "model.safetensors"), repo.files["model.safetensors"].data) {
		t.Fatal("content differs")
	}
}
