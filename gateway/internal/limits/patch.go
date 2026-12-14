package limits

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"slices"
	"sort"
)

// Opt is a JSON field that tells "absent" (Set false) from "null" (Set, Val nil) and from a value.
type Opt[T any] struct {
	Set bool
	Val *T
}

// apply merges o into cur: absent keeps, null clears, a value sets.
func apply[T any](cur *T, o Opt[T]) *T {
	if !o.Set {
		return cur
	}
	return o.Val
}

// GlobalPatch is the body of PUT /admin/api/limits/global.
type GlobalPatch struct {
	MemoryLimitBytes Opt[int64]
	Utilization      Opt[float64]
	SwapLimitBytes   Opt[int64]
	RequireAvailable Opt[bool]
	Force            bool
}

// ModelPatch is the body of PUT /admin/api/limits/models/{id}.
type ModelPatch struct {
	KVBudgetBytes  Opt[int64]
	MaxNumSeqs     Opt[int]
	MaxModelLen    Opt[int]
	MemoryCapBytes Opt[int64]
}

// ParseGlobalPatch decodes a request body strictly: unknown fields and wrong types are field errors.
func ParseGlobalPatch(raw []byte) (GlobalPatch, error) {
	var p GlobalPatch
	err := parseFields(raw, map[string]func(json.RawMessage) error{
		"memory_limit_bytes": setter(&p.MemoryLimitBytes), "utilization": setter(&p.Utilization),
		"swap_limit_bytes": setter(&p.SwapLimitBytes), "require_available": setter(&p.RequireAvailable),
		"force": func(r json.RawMessage) error { return decodeValue(r, &p.Force) },
	})
	return p, err
}

// ParseModelPatch decodes a request body strictly.
func ParseModelPatch(raw []byte) (ModelPatch, error) {
	var p ModelPatch
	err := parseFields(raw, map[string]func(json.RawMessage) error{
		"kv_budget_bytes": setter(&p.KVBudgetBytes), "max_num_seqs": setter(&p.MaxNumSeqs),
		"max_model_len": setter(&p.MaxModelLen), "memory_cap_bytes": setter(&p.MemoryCapBytes),
	})
	return p, err
}

func setter[T any](o *Opt[T]) func(json.RawMessage) error {
	return func(r json.RawMessage) error {
		o.Set = true
		if bytes.Equal(bytes.TrimSpace(r), []byte("null")) {
			o.Val = nil
			return nil
		}
		var v T
		if err := decodeValue(r, &v); err != nil {
			return err
		}
		o.Val = &v
		return nil
	}
}

func decodeValue[T any](r json.RawMessage, v *T) error {
	if err := json.Unmarshal(r, v); err != nil {
		var kind string
		switch reflect.TypeFor[T]().Kind() {
		case reflect.Bool:
			kind = "true or false"
		case reflect.Float64:
			kind = "a number"
		default:
			kind = "an integer"
		}
		return fmt.Errorf("must be %s (or null to remove the override), got %s", kind, bytes.TrimSpace(r))
	}
	return nil
}

func parseFields(raw []byte, fields map[string]func(json.RawMessage) error) error {
	if len(bytes.TrimSpace(raw)) == 0 {
		return nil
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		return &ValidationError{Fields: []FieldError{{Path: "", Message: "invalid JSON body: " + err.Error()}}}
	}
	keys := make([]string, 0, len(obj))
	for k := range obj {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var errs []FieldError
	for _, k := range keys {
		set, known := fields[k]
		if !known {
			errs = append(errs, FieldError{Path: k, Message: "unknown field"})
			continue
		}
		if err := set(obj[k]); err != nil {
			errs = append(errs, FieldError{Path: k, Message: err.Error()})
		}
	}
	if len(errs) == 0 {
		return nil
	}
	slices.SortStableFunc(errs, func(a, b FieldError) int { return compareStrings(a.Path, b.Path) })
	return &ValidationError{Fields: errs}
}

func compareStrings(a, b string) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}
