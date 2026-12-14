package wire

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
)

// Kind sources of a probe result.
const (
	KindSourceDetected = "detected"
	KindSourceOverride = "override"
)

// ErrBadProbe means the probe output is not a probe result.
var ErrBadProbe = errors.New("malformed probe output")

// ProbeResult is the single JSON object `python -m silica_engine --probe PATH` prints: what a model
// folder is and what it needs, without loading any weights.
type ProbeResult struct {
	Kind         string        `json:"kind"`
	KindSource   string        `json:"kind_source"`
	Capabilities *Capabilities `json:"capabilities,omitempty"`
	WeightsBytes int64         `json:"weights_bytes"`
	ScratchBytes int64         `json:"scratch_bytes"`
	Supported    bool          `json:"supported"`
	Reason       string        `json:"reason,omitempty"`
}

// DecodeProbe parses the probe output and checks that a supported folder names a valid kind.
func DecodeProbe(data []byte) (ProbeResult, error) {
	var r ProbeResult
	dec := json.NewDecoder(bytes.NewReader(bytes.TrimSpace(data)))
	if err := dec.Decode(&r); err != nil {
		return ProbeResult{}, fmt.Errorf("%w: %w", ErrBadProbe, err)
	}
	switch {
	case r.WeightsBytes < 0 || r.ScratchBytes < 0:
		return ProbeResult{}, fmt.Errorf("%w: negative size", ErrBadProbe)
	case r.Supported && r.Kind != "" && !ValidKind(r.Kind):
		return ProbeResult{}, fmt.Errorf("%w: unknown kind %q", ErrBadProbe, r.Kind)
	case r.Supported && r.Kind == "":
		return ProbeResult{}, fmt.Errorf("%w: a supported model has no kind", ErrBadProbe)
	}
	return r, nil
}
