package models

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	// CalibrationFileName is the file under the state directory that keeps what was measured.
	CalibrationFileName = "calibration.json"

	calibrationVersion    = 1
	calibrationPerm       = 0o600
	calibrationDirPerm    = 0o700
	calibrationCorruptFmt = "20060102T150405Z"
	calibrationKeySep     = "|"
	ggufSuffix            = ".gguf"

	// ActivationWindow is how many measurements of the working memory per prompt token a variant keeps; the
	// highest of them is given to the next load. A single high reading leaves the window after this many newer
	// ones, where a plain maximum would shorten the prompt steps for good.
	ActivationWindow = 3
	// ActivationRemeasureLoads makes every load of this number go without the measured value. An engine that is
	// given a value starts from it and reports it back unless it measures more, so only a load that starts from
	// the engine's own estimate brings a reading that can be lower.
	ActivationRemeasureLoads = 4
	// OffloadHitWindow is how many engines' hit rates of the expert cache a variant keeps; their mean is what the
	// speed of the next load is estimated with.
	OffloadHitWindow = 3
)

// KillKind tells why the kernel killed an engine.
type KillKind int

const (
	// KillAtLimit is a kill at the engine's own kernel limit while it served requests.
	KillAtLimit KillKind = iota
	// KillWhileLoading is a kill before the engine reported ready; it counts as a kill at the limit.
	KillWhileLoading
	// KillUnderPressure is a kill well below the limit: the Mac ran out of memory.
	KillUnderPressure
)

// VariantKey names one way a model runs: the files, the engine that runs them and the options that change its
// memory. An empty MLXVersion matches any version (the gateway learns it only from ready).
type VariantKey struct {
	// Model is ModelKey of the folder; ID is the model id, kept in the file for people reading it.
	Model, ID                 string
	EngineVersion, MLXVersion string
	// Options is the hash of the options that change the memory of the engine.
	Options string
}

// Variant is what was measured for one VariantKey. BaselineBytes and WorkingPeakBytes guard against a kernel
// kill and are maxima over the loads, never means; BaselineBytes leaves out a KV cache the runtime allocates
// whole at load (llama.cpp), so that the plan does not count that cache twice. ActivationBytesPerToken only
// shortens prompt steps: it is the highest of ActivationSamples, the last ActivationWindow readings.
type Variant struct {
	BaselineBytes           int64   `json:"baseline_bytes"`
	WorkingPeakBytes        int64   `json:"working_peak_bytes"`
	KVLayers                int     `json:"kv_layers"`
	ActivationBytesPerToken int64   `json:"activation_bytes_per_token"`
	ActivationSamples       []int64 `json:"activation_samples,omitempty"`
	Loads                   int     `json:"loads"`
	LimitKills              int     `json:"limit_kills"`
	PressureKills           int     `json:"pressure_kills"`
	// WorkingFloorBytes is the floor of the working reserve and BaselineFloorBytes the least the expected idle
	// footprint may be; kills widen them and nothing narrows them but a reset.
	WorkingFloorBytes  int64 `json:"working_floor_bytes,omitempty"`
	BaselineFloorBytes int64 `json:"baseline_floor_bytes,omitempty"`
	// LoadPeakBytes is the highest footprint an engine had before it reported ready (the highest over the loads),
	// PassBytes what its largest forward pass raises memory by (embedding and rerank, the highest over the loads;
	// 0 for an engine that does not measure it) and LoadFloorBytes the least a kill while loading says the load
	// needs. All three guard against a kernel kill and only a reset narrows them.
	LoadPeakBytes int64 `json:"load_peak_bytes,omitempty"`
	PassBytes     int64 `json:"pass_bytes,omitempty"`
	// PassFit says PassBytes was measured the way the engine does now: the fixed part of a pass apart from the
	// cost of a token, and only when the sample was not cut short by the memory ceiling. A value without it (what
	// 0.2.2 and 0.2.3 wrote) charged the fixed part to every token and is ignored: it asked a 0.6B model for 15 GB.
	PassFit        bool  `json:"pass_fit,omitempty"`
	LoadFloorBytes int64 `json:"load_floor_bytes,omitempty"`
	// What a variant with its experts on disk measured, for the speed estimate only: the read rate of the weight
	// files, the seconds of a token besides reads and syncs, the seconds one paged layer takes to bring its
	// routing to the CPU (each the latest reading) and the hit rates of the last OffloadHitWindow engines. Its
	// BaselineBytes is without the expert cache.
	OffloadReadBytesPerS float64   `json:"offload_read_bytes_per_s,omitempty"`
	OffloadRAMSPerToken  float64   `json:"offload_ram_s_per_token,omitempty"`
	OffloadSyncSPerLayer float64   `json:"offload_sync_s_per_layer,omitempty"`
	OffloadHitSamples    []float64 `json:"offload_hit_samples,omitempty"`
	Updated              time.Time `json:"updated"`
}

// OffloadHitRate is the mean hit rate of the expert cache over the kept engines; 0 while none was measured.
func (v Variant) OffloadHitRate() float64 {
	if len(v.OffloadHitSamples) == 0 {
		return 0
	}
	var sum float64
	for _, h := range v.OffloadHitSamples {
		sum += h
	}
	return sum / float64(len(v.OffloadHitSamples))
}

type calibratedRuntime struct {
	RuntimeBytes int64     `json:"runtime_bytes"`
	Updated      time.Time `json:"updated"`
}

type calibratedModel struct {
	ID       string             `json:"id"`
	Variants map[string]Variant `json:"variants"`
}

type calibrationFile struct {
	Version       int                          `json:"version"`
	PhysicalBytes int64                        `json:"physical_bytes"`
	Runtimes      map[string]calibratedRuntime `json:"runtimes"`
	Models        map[string]calibratedModel   `json:"models"`
}

// Calibration keeps what the engines measured, so that the next load of a model is planned from its own
// figures. It is written when an engine becomes ready, is unloaded or is killed, and is safe for concurrent use.
type Calibration struct {
	path string
	log  *slog.Logger
	now  func() time.Time

	mu  sync.Mutex
	cur calibrationFile
}

// OpenCalibration loads path ("" keeps the measurements in memory only) for a machine with physical bytes of
// memory. A file that cannot be decoded strictly is moved aside, and one measured on a machine of another size
// is dropped: both start empty.
func OpenCalibration(path string, physical int64, log *slog.Logger) *Calibration {
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	c := &Calibration{path: path, log: log, now: time.Now, cur: emptyCalibration(physical)}
	if path == "" {
		return c
	}
	raw, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return c
	}
	var loaded calibrationFile
	if err == nil {
		loaded, err = decodeCalibration(raw)
	}
	switch {
	case err != nil:
		c.setAside(err)
	case loaded.PhysicalBytes != physical:
		log.Info("calibration was measured with another memory size, starting anew",
			slog.Int64("was_physical_bytes", loaded.PhysicalBytes), slog.Int64("physical_bytes", physical))
	default:
		c.cur = loaded
	}
	return c
}

func emptyCalibration(physical int64) calibrationFile {
	return calibrationFile{Version: calibrationVersion, PhysicalBytes: physical, Runtimes: map[string]calibratedRuntime{}, Models: map[string]calibratedModel{}}
}

func decodeCalibration(raw []byte) (calibrationFile, error) {
	var f calibrationFile
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&f); err != nil {
		return calibrationFile{}, err
	}
	if dec.More() {
		return calibrationFile{}, errors.New("unexpected data after the JSON document")
	}
	if f.Version != calibrationVersion {
		return calibrationFile{}, fmt.Errorf("unsupported calibration version %d", f.Version)
	}
	if f.Runtimes == nil {
		f.Runtimes = map[string]calibratedRuntime{}
	}
	if f.Models == nil {
		f.Models = map[string]calibratedModel{}
	}
	// A record written before the window existed holds one figure: it becomes the first reading.
	for _, m := range f.Models {
		for name, v := range m.Variants {
			if len(v.ActivationSamples) == 0 && v.ActivationBytesPerToken > 0 {
				v.ActivationSamples = []int64{v.ActivationBytesPerToken}
				m.Variants[name] = v
			}
		}
	}
	return f, nil
}

func (c *Calibration) setAside(cause error) {
	aside := c.path + ".corrupt-" + c.now().UTC().Format(calibrationCorruptFmt)
	if err := os.Rename(c.path, aside); err != nil {
		c.log.Error("calibration file is unusable and could not be set aside, starting without measurements",
			slog.String("file", c.path), slog.String("cause", cause.Error()), slog.String("error", err.Error()))
		return
	}
	c.log.Error("calibration file is unusable, kept aside, starting without measurements",
		slog.String("file", c.path), slog.String("kept_as", aside), slog.String("cause", cause.Error()))
}

// saveLocked writes the file atomically; a failure is logged and the measurements stay in memory.
func (c *Calibration) saveLocked() {
	if c.path == "" {
		return
	}
	if err := c.write(); err != nil {
		c.log.Warn("cannot write the calibration file", slog.String("file", c.path), slog.String("error", err.Error()))
	}
}

func (c *Calibration) write() error {
	raw, err := json.MarshalIndent(c.cur, "", "  ")
	if err != nil {
		return fmt.Errorf("encode calibration: %w", err)
	}
	dir := filepath.Dir(c.path)
	if err := os.MkdirAll(dir, calibrationDirPerm); err != nil {
		return fmt.Errorf("create state directory: %w", err)
	}
	tmp, err := os.CreateTemp(dir, CalibrationFileName+".*")
	if err != nil {
		return fmt.Errorf("create temporary file: %w", err)
	}
	name := tmp.Name()
	_, werr := tmp.Write(append(raw, '\n'))
	if err := errors.Join(werr, tmp.Chmod(calibrationPerm), tmp.Close()); err != nil {
		return errors.Join(fmt.Errorf("write temporary file: %w", err), os.Remove(name))
	}
	if err := os.Rename(name, c.path); err != nil {
		return errors.Join(fmt.Errorf("replace calibration file: %w", err), os.Remove(name))
	}
	return nil
}

func variantName(engineVersion, mlxVersion, options string) string {
	return strings.Join([]string{engineVersion, mlxVersion, options}, calibrationKeySep)
}

// findLocked returns the variant of k and the name it is stored under. With an empty MLX version it is the most
// recently updated variant of the engine version and options under any MLX version.
func (c *Calibration) findLocked(k VariantKey) (name string, v Variant, ok bool) {
	m, exists := c.cur.Models[k.Model]
	if !exists || k.Model == "" {
		return "", Variant{}, false
	}
	if k.MLXVersion != "" {
		name = variantName(k.EngineVersion, k.MLXVersion, k.Options)
		v, ok = m.Variants[name]
		return name, v, ok
	}
	for candidate, cv := range m.Variants {
		parts := strings.Split(candidate, calibrationKeySep)
		if len(parts) != 3 || parts[0] != k.EngineVersion || parts[2] != k.Options {
			continue
		}
		if !ok || cv.Updated.After(v.Updated) || cv.Updated.Equal(v.Updated) && candidate < name {
			name, v, ok = candidate, cv, true
		}
	}
	return name, v, ok
}

// Lookup returns what was measured for k.
func (c *Calibration) Lookup(k VariantKey) (Variant, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	_, v, ok := c.findLocked(k)
	return v, ok
}

// updateLocked applies change to the variant of k and writes the file. A key without a model part (the folder
// could not be read) is not recorded.
func (c *Calibration) updateLocked(k VariantKey, change func(*Variant)) Variant {
	if k.Model == "" {
		return Variant{}
	}
	name, v, ok := c.findLocked(k)
	if !ok {
		name = variantName(k.EngineVersion, k.MLXVersion, k.Options)
	}
	change(&v)
	v.Updated = c.now().UTC()
	m := c.cur.Models[k.Model]
	if m.Variants == nil {
		m.Variants = map[string]Variant{}
	}
	m.ID = k.ID
	m.Variants[name] = v
	c.cur.Models[k.Model] = m
	c.saveLocked()
	return v
}

// ObserveReady records what an engine measured at load. An engine whose MLX version is now known takes over the
// variant recorded before it was.
func (c *Calibration) ObserveReady(k VariantKey, r wire.MemoryReport) Variant {
	c.mu.Lock()
	defer c.mu.Unlock()
	if variants := c.cur.Models[k.Model].Variants; k.MLXVersion != "" && variants != nil {
		exact, unversioned := variantName(k.EngineVersion, k.MLXVersion, k.Options), variantName(k.EngineVersion, "", k.Options)
		if v, ok := variants[unversioned]; ok {
			if _, hasExact := variants[exact]; !hasExact {
				variants[exact] = v
			}
			delete(variants, unversioned)
		}
	}
	return c.updateLocked(k, func(v *Variant) {
		v.BaselineBytes = max(v.BaselineBytes, r.BaselineBytes)
		v.LoadPeakBytes = max(v.LoadPeakBytes, r.LoadPeakBytes)
		if !v.PassFit {
			v.PassBytes, v.PassFit = 0, true
		}
		v.PassBytes = max(v.PassBytes, r.PassBytes)
		// A fact of the model, not a peak: the latest count an engine reported stands, and an engine that reports
		// none leaves the recorded one.
		v.KVLayers = firstPositive(r.KVLayers, v.KVLayers)
		v.Loads++
	})
}

// ObserveActivation records the working memory per prompt token an engine reported over its life; sent is the
// value it was loaded with (0: none). A report at or below sent is the value coming back, not a measurement, and
// is not recorded.
func (c *Calibration) ObserveActivation(k VariantKey, reported, sent int64) Variant {
	c.mu.Lock()
	defer c.mu.Unlock()
	if reported <= 0 || sent > 0 && reported <= sent {
		_, v, _ := c.findLocked(k)
		return v
	}
	return c.updateLocked(k, func(v *Variant) {
		samples := append(slices.Clone(v.ActivationSamples), reported)
		if over := len(samples) - ActivationWindow; over > 0 {
			samples = samples[over:]
		}
		v.ActivationSamples, v.ActivationBytesPerToken = samples, slices.Max(samples)
	})
}

// ActivationForLoad is the working memory per prompt token to give the next load of v: the highest reading in
// the window, or 0 on every ActivationRemeasureLoads-th load, which lets the engine measure from its own estimate.
func (v Variant) ActivationForLoad() int64 {
	if (v.Loads+1)%ActivationRemeasureLoads == 0 {
		return 0
	}
	return v.ActivationBytesPerToken
}

// ObserveStats records the lifetime peaks of an engine that was unloaded or killed.
func (c *Calibration) ObserveStats(k VariantKey, s wire.Stats) Variant {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.updateLocked(k, func(v *Variant) {
		v.WorkingPeakBytes = max(v.WorkingPeakBytes, s.WorkingPeakBytes)
	})
}

// ObserveOffloadRead records the read rate of the weight files an engine measured at load.
func (c *Calibration) ObserveOffloadRead(k VariantKey, bytesPerS float64) Variant {
	c.mu.Lock()
	defer c.mu.Unlock()
	if bytesPerS <= 0 {
		_, v, _ := c.findLocked(k)
		return v
	}
	return c.updateLocked(k, func(v *Variant) { v.OffloadReadBytesPerS = bytesPerS })
}

// ObserveOffload records what an engine with its experts on disk measured over its life; an engine that routed
// no token leaves the record as it is.
func (c *Calibration) ObserveOffload(k VariantKey, ms OffloadMeasure) Variant {
	c.mu.Lock()
	defer c.mu.Unlock()
	if !ms.Served {
		_, v, _ := c.findLocked(k)
		return v
	}
	return c.updateLocked(k, func(v *Variant) {
		if ms.ReadRate > 0 {
			v.OffloadReadBytesPerS = ms.ReadRate
		}
		v.OffloadRAMSPerToken, v.OffloadSyncSPerLayer = ms.RAMS, ms.SyncS
		samples := append(slices.Clone(v.OffloadHitSamples), ms.Hit)
		if over := len(samples) - OffloadHitWindow; over > 0 {
			samples = samples[over:]
		}
		v.OffloadHitSamples = samples
	})
}

// KillNote is what a kernel kill tells about a variant. WorkingFloor, BaselineFloor and LoadFloor, when above what
// is recorded, become the new floors; WorkingPeak is the least the working memory of the killed engine was, when
// that is known, and is kept as a working peak.
type KillNote struct {
	Kind                                   KillKind
	WorkingFloor, BaselineFloor, LoadFloor int64
	WorkingPeak                            int64
}

// NoteKill counts a kernel kill and widens the floors it names.
func (c *Calibration) NoteKill(k VariantKey, n KillNote) Variant {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.updateLocked(k, func(v *Variant) {
		if n.Kind == KillUnderPressure {
			v.PressureKills++
		} else {
			v.LimitKills++
		}
		v.WorkingFloorBytes = max(v.WorkingFloorBytes, n.WorkingFloor)
		v.BaselineFloorBytes = max(v.BaselineFloorBytes, n.BaselineFloor)
		v.LoadFloorBytes = max(v.LoadFloorBytes, n.LoadFloor)
		v.WorkingPeakBytes = max(v.WorkingPeakBytes, n.WorkingPeak)
	})
}

// RuntimeKey names one interpreter with the engine imported: its path ("" = the default one), the versions it
// runs and the stacks it has imported ("" = none). An empty MLXVersion matches any version.
type RuntimeKey struct {
	Python, EngineVersion, MLXVersion, Stacks string
}

func (k RuntimeKey) name() string {
	return strings.Join([]string{k.Python, k.EngineVersion, k.MLXVersion, k.Stacks}, calibrationKeySep)
}

// Runtime returns the largest runtime footprint measured for k.
func (c *Calibration) Runtime(k RuntimeKey) (int64, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if k.MLXVersion != "" {
		r, ok := c.cur.Runtimes[k.name()]
		return r.RuntimeBytes, ok
	}
	var best int64
	found := false
	for name, r := range c.cur.Runtimes {
		parts := strings.Split(name, calibrationKeySep)
		if len(parts) == 4 && parts[0] == k.Python && parts[1] == k.EngineVersion && parts[3] == k.Stacks {
			best, found = max(best, r.RuntimeBytes), true
		}
	}
	return best, found
}

// ObserveRuntime records a measured runtime footprint and returns the largest one known for k.
func (c *Calibration) ObserveRuntime(k RuntimeKey, footprint int64) int64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	if footprint <= 0 {
		return c.cur.Runtimes[k.name()].RuntimeBytes
	}
	r := c.cur.Runtimes[k.name()]
	if footprint > r.RuntimeBytes {
		c.cur.Runtimes[k.name()] = calibratedRuntime{RuntimeBytes: footprint, Updated: c.now().UTC()}
		c.saveLocked()
		return footprint
	}
	return r.RuntimeBytes
}

// Reset forgets every measurement.
func (c *Calibration) Reset() {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.cur = emptyCalibration(c.cur.PhysicalBytes)
	c.saveLocked()
}

// ModelKey identifies the files of a model folder: the hash of its config.json and of the name, size and
// modification time of every weights file directly inside it. A changed or replaced file gives another key.
func ModelKey(dir string) (string, error) {
	h := sha256.New()
	cfg, err := os.ReadFile(filepath.Join(dir, configFile))
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return "", fmt.Errorf("read model config: %w", err)
	}
	h.Write(cfg)
	files, err := os.ReadDir(dir)
	if err != nil {
		return "", fmt.Errorf("read model directory: %w", err)
	}
	var lines []string
	for _, f := range files {
		if f.IsDir() || !strings.HasSuffix(f.Name(), weightsSuffix) && !strings.HasSuffix(f.Name(), ggufSuffix) {
			continue
		}
		info, err := os.Stat(filepath.Join(dir, f.Name()))
		if err != nil {
			return "", fmt.Errorf("stat weights file: %w", err)
		}
		lines = append(lines, strings.Join([]string{f.Name(), strconv.FormatInt(info.Size(), 10), strconv.FormatInt(info.ModTime().UnixNano(), 10)}, ":"))
	}
	slices.Sort(lines)
	for _, l := range lines {
		h.Write([]byte{'\n'})
		h.Write([]byte(l))
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// OptionsHash is the Options part of a VariantKey: the hash of the options that change the memory of an engine,
// in a fixed order. offload is true for a model that runs with its experts on disk; false leaves the hash as it
// was before the option existed.
func OptionsHash(kind, computeDtype, visionDtype string, fastPath, ngramResident *bool, moeActiveExperts int, draft string, offload bool) string {
	flag := func(b *bool) string {
		if b == nil {
			return ""
		}
		return strconv.FormatBool(*b)
	}
	parts := []string{kind, computeDtype, visionDtype, flag(fastPath), flag(ngramResident), strconv.Itoa(moeActiveExperts), draft}
	if offload {
		parts = append(parts, optionsOffload)
	}
	sum := sha256.Sum256([]byte(strings.Join(parts, "\x00")))
	return hex.EncodeToString(sum[:optionsHashBytes])
}

// optionsOffload is what a variant with its experts on disk adds to the hashed options.
const optionsOffload = "offload"

// optionsHashBytes is how much of the hash names the options: 8 bytes tell a handful of option sets apart.
const optionsHashBytes = 8
