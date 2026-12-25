package wire

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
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
	// WeightsBytes is the size of all weights, including NgramScalesBytes.
	WeightsBytes int64 `json:"weights_bytes"`
	// NgramScalesBytes is the part of the weights the n-gram table keeps as scales and biases when they are
	// resident; 0 or absent when the model has no such table (older engines never send it).
	NgramScalesBytes int64  `json:"ngram_scales_bytes,omitempty"`
	ScratchBytes     int64  `json:"scratch_bytes"`
	Supported        bool   `json:"supported"`
	Reason           string `json:"reason,omitempty"`
	// Features names what the engine understands beyond the base protocol (see FeatureSizing); absent from
	// engines that predate the list.
	Features []string `json:"features,omitempty"`
	// Offload describes the experts of a mixture-of-experts model that can stay on disk; nil when the model has
	// none or the engine cannot page them (see FeatureOffload).
	Offload *ExpertLayout `json:"offload,omitempty"`
}

// ExpertLayout is the offload object of a probe: the experts of a model as its weight files lay them out, read
// from the file headers only. ExpertsBytes is all of them and part of WeightsBytes; ExpertBytes is one expert
// of one layer; Layers have Experts each and a token is routed to ExpertsPerToken of them.
type ExpertLayout struct {
	ExpertsBytes    int64 `json:"experts_bytes"`
	ExpertBytes     int64 `json:"expert_bytes"`
	Layers          int   `json:"layers"`
	Experts         int   `json:"experts"`
	ExpertsPerToken int   `json:"experts_per_token"`
}

// valid reports whether the figures describe experts inside weights bytes of weights.
func (l ExpertLayout) valid(weights int64) bool {
	return l.ExpertBytes > 0 && l.Layers > 0 && l.Experts > 0 && l.ExpertsPerToken > 0 && l.ExpertsPerToken <= l.Experts &&
		l.ExpertsBytes > 0 && l.ExpertsBytes <= weights
}

// FeatureSizing is the probe feature of an engine that takes the sizing and working_reserve_bytes options and
// reports the memory object in ready. Without it the gateway sends neither option: an unknown option is fatal.
const FeatureSizing = "sizing"

// FeatureActivation is the probe feature of an engine that takes the activation_bytes_per_token option, reports
// the value in stats and derives vision_prefill_tokens and vision_checkpoint_tokens when they are not passed.
const FeatureActivation = "activation"

// FeatureOffload is the probe feature of an engine that takes the offload and offload_cache_bytes options, sends
// the offload object in its probe and reports the offload objects in ready and stats.
const FeatureOffload = "offload"

// HasFeature reports whether the probed engine lists the feature.
func (r ProbeResult) HasFeature(name string) bool {
	return slices.Contains(r.Features, name)
}

// DecodeProbe parses the probe output and checks that a supported folder names a valid kind.
func DecodeProbe(data []byte) (ProbeResult, error) {
	var r ProbeResult
	dec := json.NewDecoder(bytes.NewReader(bytes.TrimSpace(data)))
	if err := dec.Decode(&r); err != nil {
		return ProbeResult{}, fmt.Errorf("%w: %w", ErrBadProbe, err)
	}
	switch {
	case r.WeightsBytes < 0 || r.ScratchBytes < 0 || r.NgramScalesBytes < 0:
		return ProbeResult{}, fmt.Errorf("%w: negative size", ErrBadProbe)
	case r.Supported && r.Kind != "" && !ValidKind(r.Kind):
		return ProbeResult{}, fmt.Errorf("%w: unknown kind %q", ErrBadProbe, r.Kind)
	case r.Supported && r.Kind == "":
		return ProbeResult{}, fmt.Errorf("%w: a supported model has no kind", ErrBadProbe)
	case r.Offload != nil && !r.Offload.valid(r.WeightsBytes):
		return ProbeResult{}, fmt.Errorf("%w: the offload object does not describe experts within the weights", ErrBadProbe)
	}
	return r, nil
}
