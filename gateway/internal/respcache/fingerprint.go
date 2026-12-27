package respcache

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Limits of the fingerprint walk.
const (
	// maxFingerprintDepth bounds the sub-folders followed below the model folder.
	maxFingerprintDepth = 8
	// maxFingerprintFiles bounds the files looked at.
	maxFingerprintFiles = 100000
	// maxContentFileBytes is the largest config or tokenizer file hashed by content.
	maxContentFileBytes = 256 << 20
	// fingerprintTTL is how long a computed fingerprint is trusted without a rescan or a registration change.
	fingerprintTTL = time.Minute
)

// contentNames are files hashed by their content: they decide how text becomes tokens and how the model is built.
var contentNames = []string{
	"config.json", "generation_config.json", "tokenizer*", "chat_template*", "*.jinja", "special_tokens_map.json",
	"added_tokens.json", "vocab*", "merges.txt", "preprocessor_config.json", "processor_config.json", "*.tiktoken",
	"spiece.model", "*.index.json", "params.json",
}

// weightSuffixes are the formats of weight files, which are identified by name, size and modification time.
var weightSuffixes = []string{
	".safetensors", ".gguf", ".bin", ".pt", ".pth", ".npz", ".npy", ".ckpt", ".onnx", ".mlmodel", ".h5", ".msgpack", ".mlpackage",
}

func isContentFile(name string) bool {
	for _, p := range contentNames {
		if ok, err := path.Match(p, strings.ToLower(name)); err == nil && ok {
			return true
		}
	}
	return false
}

func isWeightFile(name string) bool {
	lower := strings.ToLower(name)
	return slices.ContainsFunc(weightSuffixes, func(s string) bool { return strings.HasSuffix(lower, s) })
}

// ErrNoFingerprint means the files of a model could not be read: the cache is bypassed for it.
var ErrNoFingerprint = errors.New("response cache: the model files cannot be fingerprinted")

// Fingerprint identifies the files that decide a model's output: config.json, generation_config.json, the
// tokenizer files and the chat template (by content) and the name, size and modification time of every weight file
// of any format in the folder and its sub-folders. Symbolic links are followed to the real files.
func Fingerprint(dir string) (string, error) {
	var lines []string
	seen := make(map[string]bool)
	files := 0
	var walk func(abs, rel string, depth int) error
	walk = func(abs, rel string, depth int) error {
		resolved, err := filepath.EvalSymlinks(abs)
		if err != nil {
			return err
		}
		if seen[resolved] {
			return nil
		}
		seen[resolved] = true
		entries, err := os.ReadDir(resolved)
		if err != nil {
			return err
		}
		for _, e := range entries {
			files++
			if files > maxFingerprintFiles {
				return errors.New("too many files")
			}
			p := filepath.Join(abs, e.Name())
			name := path.Join(rel, e.Name())
			info, err := os.Stat(p) // follows a link to its target
			if err != nil {
				return err
			}
			switch {
			case info.IsDir():
				if depth >= maxFingerprintDepth {
					continue
				}
				if err := walk(p, name, depth+1); err != nil {
					return err
				}
			case !info.Mode().IsRegular():
			case isContentFile(e.Name()):
				sum, err := hashFile(p, info.Size())
				if err != nil {
					return err
				}
				lines = append(lines, "c:"+name+":"+sum)
			case isWeightFile(e.Name()):
				lines = append(lines, "w:"+name+":"+strconv.FormatInt(info.Size(), 10)+":"+strconv.FormatInt(info.ModTime().UnixNano(), 10))
			}
		}
		return nil
	}
	if err := walk(dir, "", 0); err != nil {
		return "", fmt.Errorf("%w: %w", ErrNoFingerprint, err)
	}
	if len(lines) == 0 {
		return "", fmt.Errorf("%w: no model files in %s", ErrNoFingerprint, filepath.Base(dir))
	}
	slices.Sort(lines)
	h := sha256.New()
	for _, l := range lines {
		h.Write([]byte(l))
		h.Write([]byte{'\n'})
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func hashFile(p string, size int64) (string, error) {
	if size > maxContentFileBytes {
		return "", fmt.Errorf("%s is larger than %d bytes", filepath.Base(p), maxContentFileBytes)
	}
	f, err := os.Open(p)
	if err != nil {
		return "", err
	}
	defer f.Close() // read-only
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// fingerprints caches the fingerprint of each model; a rescan or registration change (a new generation of the
// model table), a new path or interpreter, or the age of the figure computes it again. Concurrent requests for the
// same model share one computation.
type fingerprints struct {
	now func() time.Time

	mu      sync.Mutex
	m       map[string]cachedFingerprint
	flights map[string]*fingerprintFlight
}

// fingerprintInput is what a cached fingerprint is valid for.
type fingerprintInput struct {
	path, interpreter string
	gen               uint64
}

type cachedFingerprint struct {
	in  fingerprintInput
	at  time.Time
	sum string
}

type fingerprintFlight struct {
	done chan struct{}
	in   fingerprintInput
	sum  string
	err  error
}

func newFingerprints(now func() time.Time) *fingerprints {
	return &fingerprints{now: now, m: make(map[string]cachedFingerprint), flights: make(map[string]*fingerprintFlight)}
}

func (f *fingerprints) get(id string, in fingerprintInput, compute func() (string, error)) (string, error) {
	f.mu.Lock()
	if c, ok := f.m[id]; ok && c.in == in && f.now().Sub(c.at) < fingerprintTTL {
		f.mu.Unlock()
		return c.sum, nil
	}
	if fl, ok := f.flights[id]; ok && fl.in == in {
		f.mu.Unlock()
		<-fl.done
		return fl.sum, fl.err
	}
	fl := &fingerprintFlight{done: make(chan struct{}), in: in}
	f.flights[id] = fl
	f.mu.Unlock()

	fl.sum, fl.err = compute()

	f.mu.Lock()
	if fl.err == nil {
		f.m[id] = cachedFingerprint{in: in, at: f.now(), sum: fl.sum}
	}
	if f.flights[id] == fl {
		delete(f.flights, id)
	}
	f.mu.Unlock()
	close(fl.done)
	return fl.sum, fl.err
}
