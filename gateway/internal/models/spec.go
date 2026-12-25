package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	// FootprintOverheadPercent scales safetensors size to account for loading overhead (x1.05).
	FootprintOverheadPercent = 105
	// FootprintScratchBytes is the fixed per-engine scratch allowance.
	FootprintScratchBytes int64 = 512 << 20
	// FootprintProcessOverheadBytes covers the engine process outside MLX memory (interpreter, libraries, buffers).
	FootprintProcessOverheadBytes int64 = 1 << 30
	// DefaultKVBudgetPercent is the share of the memory limit that bounds the derived per-engine KV budget.
	DefaultKVBudgetPercent = 25

	weightsSuffix = ".safetensors"
	configFile    = "config.json"
)

// Spec is the static description of a model.
type Spec struct {
	ID                 string
	Path               string
	Aliases            []string
	Source             string
	Pinned             bool
	IdleTTL            time.Duration
	MaxNumSeqs         int
	MaxModelLen        int
	KVBudget           int64
	ChatTemplateKwargs json.RawMessage
	// Kind is the configured model kind; empty or "auto" means the engine detects it.
	Kind string
	// ComputeDtype, VisionDtype, MoeActiveExperts and MoeRescale override the defaults; empty and 0 take them.
	ComputeDtype     string
	VisionDtype      string
	MoeActiveExperts int
	MoeRescale       string
	Draft            string
	// Offload (auto, on or off; empty takes the default) and OffloadCache (bytes, 0 derives it) are the expert
	// offload of a mixture-of-experts model.
	Offload        string
	OffloadCache   int64
	DraftSeeded    *bool
	ThinkingBudget *wire.ThinkingBudget
	// FastPath and Vision override the defaults of the same names; nil, empty and 0 take them.
	FastPath *bool
	Vision   engine.VisionTuning
	// Python is the interpreter for this model (probe and engine); empty falls back to the kind's interpreter,
	// then to the default one.
	Python string
}

// Footprint is the memory a model reserves and the kernel-enforced cap of its process:
// weights x1.05 + KV budget + scratch + process overhead.
func Footprint(weights, kvBudget int64) int64 {
	return weights*FootprintOverheadPercent/100 + kvBudget + FootprintScratchBytes + FootprintProcessOverheadBytes
}

// MLXLimit is the MLX memory limit inside a footprint: the footprint without the process overhead.
func MLXLimit(footprint int64) int64 {
	return footprint - FootprintProcessOverheadBytes
}

// DefaultKVBudget is 25% of the memory limit; it is the budget when nothing is known about the
// model's per-token cost, and the upper bound of a derived one.
func DefaultKVBudget(limit int64) int64 {
	return limit * DefaultKVBudgetPercent / 100
}

// Budget bases: where the per-token and per-sequence figures of a derived KV budget come from.
const (
	BasisReady    = "ready"
	BasisConfig   = "config_estimate"
	BasisConstant = "constant"
)

// KVCost is what a sequence costs in the KV cache: PerToken for every token of context, PerSeq regardless
// of length. Basis says where the figures come from; the zero value means unknown.
type KVCost struct {
	PerToken, PerSeq int64
	Basis            string
}

// KVBudgetFor is the engine's own default budget formula, so both sides agree:
// clamp(seqs x (min(modelLen, 8192) x PerToken + PerSeq), 256 MiB, 25% of limit).
// seqs is max_num_seqs, the engine's default (EngineDefaultNumSeqs) when it is 0. Without a known cost it is
// DefaultKVBudget.
func KVBudgetFor(c KVCost, seqs, modelLen int, limit int64) int64 {
	hi := DefaultKVBudget(limit)
	if c.PerToken <= 0 {
		return hi
	}
	if seqs <= 0 {
		seqs = EngineDefaultNumSeqs
	}
	ctx := int64(DefaultBudgetContext)
	if modelLen > 0 {
		ctx = min(int64(modelLen), DefaultBudgetContext)
	}
	return max(min(int64(seqs)*(ctx*c.PerToken+c.PerSeq), hi), min(MinDerivedKVBudget, hi))
}

// Parameters of the derived KV budget.
const (
	// EngineDefaultNumSeqs is the engine's default --max-num-seqs.
	EngineDefaultNumSeqs = 32
	// DefaultBudgetContext caps the per-sequence context the derived budget provisions for.
	DefaultBudgetContext = 8192
	// MinDerivedKVBudget is the floor of the derived budget.
	MinDerivedKVBudget int64 = 256 << 20
	bytesPerKVElement        = 2
)

// configKV is the part of a model's config.json that sizes the KV cache of a dense transformer.
type configKV struct {
	Layers     int      `json:"num_hidden_layers"`
	LayerTypes []string `json:"layer_types"`
	Heads      int      `json:"num_attention_heads"`
	KVHeads    int      `json:"num_key_value_heads"`
	HeadDim    int      `json:"head_dim"`
	Hidden     int      `json:"hidden_size"`
	MaxLen     int      `json:"max_position_embeddings"`
	TextConfig *struct {
		Layers     int      `json:"num_hidden_layers"`
		LayerTypes []string `json:"layer_types"`
		Heads      int      `json:"num_attention_heads"`
		KVHeads    int      `json:"num_key_value_heads"`
		HeadDim    int      `json:"head_dim"`
		Hidden     int      `json:"hidden_size"`
		MaxLen     int      `json:"max_position_embeddings"`
	} `json:"text_config"`
}

// linearAttentionLayer is the layer_types entry of a recurrent layer: its state has a fixed size, so it holds no KV.
const linearAttentionLayer = "linear_attention"

// EstimateKV reads dir/config.json and estimates a dense model's KV cost: 2 x layers x kv_heads x head_dim x 2
// bytes per token. It returns the zero KVCost and 0 when the config gives nothing usable (a hybrid model's
// real figure arrives with its first ready). The second result is max_position_embeddings, 0 when absent.
func EstimateKV(dir string) (cost KVCost, maxLen int) {
	raw, err := os.ReadFile(filepath.Join(dir, configFile))
	if err != nil {
		return KVCost{}, 0
	}
	return ParseKV(raw)
}

// kvLayersOf reads the number of layers that hold KV from dir/config.json; 0 when the file gives none.
func kvLayersOf(dir string) int {
	raw, err := os.ReadFile(filepath.Join(dir, configFile))
	if err != nil {
		return 0
	}
	return ParseKVLayers(raw)
}

// ParseKVLayers is the number of layers whose cache grows with the prompt, from the content of a config.json: all
// of num_hidden_layers, less the recurrent ones when layer_types lists every layer (a hybrid model). It is the
// engine's own rule for its probe, and only the prior: the count an engine reports at ready replaces it.
func ParseKVLayers(raw []byte) int {
	var c configKV
	if json.Unmarshal(raw, &c) != nil {
		return 0
	}
	layers, types := c.Layers, c.LayerTypes
	if t := c.TextConfig; t != nil {
		layers = firstPositive(c.Layers, t.Layers)
		if len(types) == 0 {
			types = t.LayerTypes
		}
	}
	if layers <= 0 {
		return 0
	}
	if len(types) != layers {
		return layers
	}
	for _, kind := range types {
		if kind == linearAttentionLayer {
			layers--
		}
	}
	return layers
}

// ParseKV is EstimateKV for the content of a config.json (the hub estimate reads it without a folder).
func ParseKV(raw []byte) (cost KVCost, maxLen int) {
	var c configKV
	if json.Unmarshal(raw, &c) != nil {
		return KVCost{}, 0
	}
	if t := c.TextConfig; t != nil {
		c.Layers, c.Heads, c.KVHeads, c.HeadDim, c.Hidden, c.MaxLen = firstPositive(c.Layers, t.Layers), firstPositive(c.Heads, t.Heads),
			firstPositive(c.KVHeads, t.KVHeads), firstPositive(c.HeadDim, t.HeadDim), firstPositive(c.Hidden, t.Hidden), firstPositive(c.MaxLen, t.MaxLen)
	}
	kvHeads := firstPositive(c.KVHeads, c.Heads)
	headDim := c.HeadDim
	if headDim <= 0 && c.Heads > 0 {
		headDim = c.Hidden / c.Heads
	}
	if c.Layers <= 0 || kvHeads <= 0 || headDim <= 0 {
		return KVCost{}, c.MaxLen
	}
	return KVCost{PerToken: 2 * int64(c.Layers) * int64(kvHeads) * int64(headDim) * bytesPerKVElement, Basis: BasisConfig}, c.MaxLen
}

// WeightsBytes sums the *.safetensors files directly inside dir.
func WeightsBytes(dir string) (int64, error) {
	files, err := os.ReadDir(dir)
	if err != nil {
		return 0, fmt.Errorf("read model directory: %w", err)
	}
	var total int64
	for _, f := range files {
		if f.IsDir() || !strings.HasSuffix(f.Name(), weightsSuffix) {
			continue
		}
		info, err := os.Stat(filepath.Join(dir, f.Name()))
		if err != nil {
			return 0, fmt.Errorf("stat weights file: %w", err)
		}
		total += info.Size()
	}
	return total, nil
}

// Discover returns a Spec for every sub-directory of dirs. Without a prober only folders that look like
// a model (config.json or safetensors) count; with one, every visible sub-directory does and the probe
// decides whether it is usable.
func Discover(dirs []string, probing bool) ([]Spec, error) {
	var out []Spec
	for _, dir := range dirs {
		entries, err := os.ReadDir(dir)
		if err != nil {
			return nil, fmt.Errorf("read models directory %s: %w", dir, err)
		}
		for _, e := range entries {
			path := filepath.Join(dir, e.Name())
			if st, err := os.Stat(path); err != nil || !st.IsDir() || strings.HasPrefix(e.Name(), ".") || !probing && !isModelDir(path) {
				continue
			}
			out = append(out, Spec{ID: e.Name(), Path: path, Source: config.SourceDiscovered})
		}
	}
	return out, nil
}

// isModelDir accepts a folder with a config.json or safetensors weights; whether the engine can run it
// is the probe's call, so folders with other weight formats are listed rather than skipped.
func isModelDir(path string) bool {
	if _, err := os.Stat(filepath.Join(path, configFile)); err == nil {
		return true
	}
	matches, err := filepath.Glob(filepath.Join(path, "*"+weightsSuffix))
	return err == nil && len(matches) > 0
}
