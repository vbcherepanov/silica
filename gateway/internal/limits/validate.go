package limits

import (
	"fmt"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

// Bounds of the per-model engine settings.
const (
	MaxNumSeqsCeiling  = 1024
	MaxModelLenCeiling = 4 << 20
)

// FieldError names a request field and what is wrong with it.
type FieldError struct {
	Path    string `json:"path"`
	Message string `json:"message"`
}

// ValidationError is returned when a request is not acceptable; nothing was applied.
type ValidationError struct {
	Fields []FieldError
}

func (e *ValidationError) Error() string {
	parts := make([]string, 0, len(e.Fields))
	for _, f := range e.Fields {
		parts = append(parts, f.Path+": "+f.Message)
	}
	return "invalid limits: " + strings.Join(parts, "; ")
}

func fieldErr(path, format string, args ...any) FieldError {
	return FieldError{Path: path, Message: fmt.Sprintf(format, args...)}
}

// globalCheck is the context a global override is validated in.
type globalCheck struct {
	physical int64
	// checkRequired turns on the "not below what pinned or loaded models need" rule for target, the
	// limit the request resolves to; requiredPath is the request field it is reported on.
	checkRequired bool
	target        int64
	requiredPath  string
	required      int64
	requiredBy    string
	force         bool
}

// effectiveLimit is the memory limit the override resolves to, or base when it has none.
func effectiveLimit(g GlobalOverride, base, physical int64) int64 {
	switch {
	case g.MemoryLimit != nil:
		return *g.MemoryLimit
	case g.Utilization != nil && physical > 0:
		return int64(float64(physical) * *g.Utilization)
	}
	return base
}

func validateGlobal(g GlobalOverride, c globalCheck) []FieldError {
	var errs []FieldError
	if g.MemoryLimit != nil && g.Utilization != nil {
		errs = append(errs, fieldErr("utilization", "set either memory_limit_bytes or utilization, not both"))
	}
	if g.MemoryLimit != nil {
		switch {
		case *g.MemoryLimit <= 0:
			errs = append(errs, fieldErr("memory_limit_bytes", "must be above 0"))
		case c.physical > 0 && *g.MemoryLimit > c.physical:
			errs = append(errs, fieldErr("memory_limit_bytes", "%d is above the physical memory of %d bytes", *g.MemoryLimit, c.physical))
		}
	}
	if g.Utilization != nil {
		switch {
		case *g.Utilization <= 0 || *g.Utilization > 1:
			errs = append(errs, fieldErr("utilization", "must be above 0 and at most 1, got %v", *g.Utilization))
		case c.physical <= 0:
			errs = append(errs, fieldErr("utilization", "the physical memory size is unknown, use memory_limit_bytes"))
		}
	}
	if g.SwapLimit != nil && *g.SwapLimit < 0 {
		errs = append(errs, fieldErr("swap_limit_bytes", "must not be negative (0 disables the limit)"))
	}
	if len(errs) == 0 && c.checkRequired && !c.force && c.target < c.required {
		who := "the pinned and loaded models together"
		if c.requiredBy != "" {
			who = "model " + c.requiredBy
		}
		errs = append(errs, fieldErr(c.requiredPath, "%d bytes is below what %s needs (%d bytes); set force to apply anyway", c.target, who, c.required))
	}
	return errs
}

// modelCheck is the context a model override is validated in.
type modelCheck struct {
	// bounds are the smallest KV budget and memory cap of the model and the KV budget that fits under the cap
	// being validated.
	bounds      models.CapBounds
	memoryLimit int64
	// kvInPatch and capInPatch tell which field a cross-field error belongs to.
	kvInPatch bool
}

func validateModel(o models.ModelOverride, c modelCheck) []FieldError {
	var errs []FieldError
	// A model whose smallest budget is not known yet (no per-token cost) still needs a budget above 0.
	minKV := max(c.bounds.MinKV, 1)
	if o.KVBudget != nil && *o.KVBudget < minKV {
		errs = append(errs, fieldErr("kv_budget_bytes", "must be at least %d bytes", minKV))
	}
	if o.MaxNumSeqs != nil && (*o.MaxNumSeqs < 1 || *o.MaxNumSeqs > MaxNumSeqsCeiling) {
		errs = append(errs, fieldErr("max_num_seqs", "must be between 1 and %d", MaxNumSeqsCeiling))
	}
	if o.MaxModelLen != nil && (*o.MaxModelLen < 1 || *o.MaxModelLen > MaxModelLenCeiling) {
		errs = append(errs, fieldErr("max_model_len", "must be between 1 and %d", MaxModelLenCeiling))
	}
	if o.MemoryCap == nil {
		return errs
	}
	minimum := c.bounds.MinimumBytes
	switch {
	case *o.MemoryCap < minimum:
		errs = append(errs, fieldErr("memory_cap_bytes", "%d is below the smallest cap this model can run with (%d bytes)", *o.MemoryCap, minimum))
	case c.memoryLimit > 0 && *o.MemoryCap > c.memoryLimit:
		errs = append(errs, fieldErr("memory_cap_bytes", "%d is above the global memory limit of %d bytes", *o.MemoryCap, c.memoryLimit))
	case o.KVBudget != nil && *o.KVBudget >= minKV:
		if room := c.bounds.KVRoom; *o.KVBudget > room {
			path := "memory_cap_bytes"
			if c.kvInPatch {
				path = "kv_budget_bytes"
			}
			errs = append(errs, fieldErr(path, "kv_budget_bytes %d does not fit under memory_cap_bytes %d: at most %d bytes are left for the KV budget", *o.KVBudget, *o.MemoryCap, room))
		}
	}
	return errs
}
