package respcache

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"time"
)

// ModelState is what the model manager tells about a model.
type ModelState struct {
	ID string
	// Path is the model folder.
	Path string
	// Options is the canonical JSON of the per-model options that change the output.
	Options json.RawMessage
	// Interpreter is the interpreter that runs the model; the engine identity is read from its environment.
	Interpreter string
	// Generation changes whenever the model table changes (rescan, registration).
	Generation uint64
}

// ModelSource is the part of the model manager the identities need.
type ModelSource interface {
	ModelState(id string) (ModelState, error)
}

// EngineIdentity names the engine installed for an interpreter, from files on disk (see InstalledEngine).
type EngineIdentity func(interpreter string) (string, error)

// Identities turns a model id into the identity a key is bound to.
type Identities struct {
	src     ModelSource
	version string
	engine  EngineIdentity
	fp      *fingerprints
}

// NewIdentities builds the resolver; version is the gateway version and engine reads the installed engine (nil
// reads it from the environment of the interpreter).
func NewIdentities(src ModelSource, version string, engine EngineIdentity) *Identities {
	if engine == nil {
		engine = InstalledEngine
	}
	return &Identities{src: src, version: version, engine: engine, fp: newFingerprints(time.Now)}
}

// Resolve returns the identity of a model; an error means the answer must bypass the cache. The fingerprint covers
// the files of the model, the engine installed for it (known before the first load in this process, so an upgrade
// is seen at once) and the gateway version.
func (i *Identities) Resolve(id string) (ModelIdentity, error) {
	st, err := i.src.ModelState(id)
	if err != nil {
		return ModelIdentity{}, err
	}
	files, err := i.fp.get(st.ID, fingerprintInput{path: st.Path, interpreter: st.Interpreter, gen: st.Generation}, func() (string, error) {
		files, err := Fingerprint(st.Path)
		if err != nil {
			return "", err
		}
		engine, err := i.engine(st.Interpreter)
		if err != nil {
			return "", err
		}
		return files + "\x00" + engine, nil
	})
	if err != nil {
		return ModelIdentity{}, err
	}
	sum := sha256.Sum256([]byte(files + "\x00" + i.version))
	return ModelIdentity{ID: st.ID, Fingerprint: hex.EncodeToString(sum[:]), Options: string(st.Options)}, nil
}
