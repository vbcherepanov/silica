package admin

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"net/http"
	"reflect"
	"sort"
	"strconv"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/api"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/tokens"
)

const (
	routingPath = apiPrefix + "/routing"
	unknownPre  = "json: unknown field "
)

// OrderRequest is the body of PUT /admin/api/routing/order.
type OrderRequest struct {
	Order []string `json:"order"`
}

// OrderResponse is the answer of PUT /admin/api/routing/order.
type OrderResponse struct {
	Rules []routing.Rule `json:"rules"`
}

// EnabledBody is the body and answer of PUT /admin/api/routing/enabled.
type EnabledBody struct {
	Enabled *bool `json:"enabled"`
}

func (h *Handlers) registerRouting(r *api.Router) {
	r.Handle("GET "+routingPath, "admin_routing", http.HandlerFunc(h.routingGet))
	r.Handle("POST "+routingPath+"/rules", "admin_routing_create", http.HandlerFunc(h.routingCreate))
	r.Handle("PUT "+routingPath+"/rules/{id}", "admin_routing_update", http.HandlerFunc(h.routingUpdate))
	r.Handle("DELETE "+routingPath+"/rules/{id}", "admin_routing_delete", http.HandlerFunc(h.routingDelete))
	r.Handle("PUT "+routingPath+"/order", "admin_routing_order", http.HandlerFunc(h.routingOrder))
	r.Handle("PUT "+routingPath+"/enabled", "admin_routing_enabled", http.HandlerFunc(h.routingEnabled))
	r.Handle("POST "+routingPath+"/test", "admin_routing_test", http.HandlerFunc(h.routingTest))
}

func (h *Handlers) routingGet(w http.ResponseWriter, _ *http.Request) {
	api.WriteJSON(w, http.StatusOK, h.rt.Store().View())
}

func (h *Handlers) routingCreate(w http.ResponseWriter, r *http.Request) {
	in, ok := decodeStrict[routing.Input](w, r)
	if !ok {
		return
	}
	rule, err := h.rt.Store().Create(in.Definition)
	reply(w, http.StatusCreated, rule, err)
}

func (h *Handlers) routingUpdate(w http.ResponseWriter, r *http.Request) {
	in, ok := decodeStrict[routing.Input](w, r)
	if !ok {
		return
	}
	id := r.PathValue("id")
	if in.ID != "" && in.ID != id {
		fail(w, &routing.ValidationError{Fields: []routing.FieldError{{Path: "id", Message: "must match the id in the path"}}})
		return
	}
	rule, err := h.rt.Store().Update(id, in.Definition)
	reply(w, http.StatusOK, rule, err)
}

func (h *Handlers) routingDelete(w http.ResponseWriter, r *http.Request) {
	if err := h.rt.Store().Delete(r.PathValue("id")); err != nil {
		fail(w, err)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (h *Handlers) routingOrder(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeStrict[OrderRequest](w, r)
	if !ok {
		return
	}
	rules, err := h.rt.Store().Reorder(body.Order)
	reply(w, http.StatusOK, OrderResponse{Rules: rules}, err)
}

func (h *Handlers) routingEnabled(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeStrict[EnabledBody](w, r)
	if !ok {
		return
	}
	if body.Enabled == nil {
		fail(w, &routing.ValidationError{Fields: []routing.FieldError{{Path: "enabled", Message: "is required"}}})
		return
	}
	err := h.rt.Store().SetEnabled(*body.Enabled)
	reply(w, http.StatusOK, body, err)
}

func (h *Handlers) routingTest(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeStrict[routing.DryRunRequest](w, r)
	if !ok {
		return
	}
	resp, err := h.rt.DryRun(r.Context(), body)
	reply(w, http.StatusOK, resp, err)
}

// decodeStrict parses a JSON body and rejects unknown fields, naming the offending field.
func decodeStrict[T any](w http.ResponseWriter, r *http.Request) (T, bool) {
	v, err := decodeBody[T](r)
	if err != nil {
		fail(w, err)
		return v, false
	}
	return v, true
}

func decodeBody[T any](r *http.Request) (T, error) {
	var v T
	raw, err := io.ReadAll(r.Body)
	if err != nil {
		return v, bodyError(err, nil, nil)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&v); err != nil {
		return v, bodyError(err, raw, reflect.TypeOf(v))
	}
	return v, nil
}

func bodyError(err error, raw []byte, t reflect.Type) error {
	var typeErr *json.UnmarshalTypeError
	switch {
	case errors.As(err, &typeErr):
		return &routing.ValidationError{Fields: []routing.FieldError{{Path: jsonPath(typeErr.Field, t), Message: "expected " + typeErr.Type.String() + ", got " + typeErr.Value}}}
	case strings.HasPrefix(err.Error(), unknownPre):
		if fields := unknownFields(raw, t, ""); len(fields) > 0 {
			return &routing.ValidationError{Fields: fields}
		}
		name := strings.Trim(strings.TrimPrefix(err.Error(), unknownPre), `"`)
		return &routing.ValidationError{Fields: []routing.FieldError{{Path: name, Message: "unknown field"}}}
	}
	return &routing.ValidationError{Fields: []routing.FieldError{{Path: "", Message: "invalid JSON body: " + err.Error()}}}
}

// jsonPath is the JSON path of the field a decode error names. Go before 1.27 puts the names of embedded structs
// into that field, which no client ever sent.
func jsonPath(field string, t reflect.Type) string {
	var out []string
	for seg := range strings.SplitSeq(field, ".") {
		for t != nil && (t.Kind() == reflect.Pointer || t.Kind() == reflect.Slice) {
			t = t.Elem()
		}
		if t == nil || t.Kind() != reflect.Struct {
			out, t = append(out, seg), nil
			continue
		}
		if ft, ok := jsonFields(t)[seg]; ok {
			out, t = append(out, seg), ft
			continue
		}
		if f, ok := t.FieldByName(seg); ok && f.Anonymous {
			t = f.Type
			continue
		}
		out, t = append(out, seg), nil
	}
	return strings.Join(out, ".")
}

// unknownFields lists the JSON keys of raw that have no field in t, with their full paths.
func unknownFields(raw []byte, t reflect.Type, prefix string) []routing.FieldError {
	for t != nil && t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t == nil {
		return nil
	}
	switch t.Kind() {
	case reflect.Slice:
		var items []json.RawMessage
		if json.Unmarshal(raw, &items) != nil {
			return nil
		}
		var out []routing.FieldError
		for i, item := range items {
			out = append(out, unknownFields(item, t.Elem(), prefix+"["+strconv.Itoa(i)+"]")...)
		}
		return out
	case reflect.Struct:
		var obj map[string]json.RawMessage
		if json.Unmarshal(raw, &obj) != nil {
			return nil
		}
		known := jsonFields(t)
		var out []routing.FieldError
		for key, val := range obj {
			path := prefix + key
			ft, ok := lookupField(known, key)
			if !ok {
				out = append(out, routing.FieldError{Path: path, Message: "unknown field"})
				continue
			}
			out = append(out, unknownFields(val, ft, path+".")...)
		}
		sort.Slice(out, func(i, j int) bool { return out[i].Path < out[j].Path })
		return out
	}
	return nil
}

func lookupField(known map[string]reflect.Type, key string) (reflect.Type, bool) {
	for name, ft := range known {
		if strings.EqualFold(name, key) {
			return ft, true
		}
	}
	return nil, false
}

// jsonFields maps the JSON names of a struct (embedded structs flattened) to their types.
func jsonFields(t reflect.Type) map[string]reflect.Type {
	out := make(map[string]reflect.Type)
	for i := range t.NumField() {
		f := t.Field(i)
		name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
		switch {
		case name == "-":
		case f.Anonymous && name == "":
			maps.Copy(out, jsonFields(f.Type))
		case name == "":
			out[f.Name] = f.Type
		default:
			out[name] = f.Type
		}
	}
	return out
}

// decodeToken parses a token API body; an empty body is the zero value when optional. Body
// errors are reported as invalid_token_spec.
func decodeToken[T any](w http.ResponseWriter, r *http.Request, optional bool) (T, bool) {
	raw, err := io.ReadAll(r.Body)
	var zero T
	if err != nil {
		fail(w, bodyError(err, nil, nil))
		return zero, false
	}
	if optional && len(bytes.TrimSpace(raw)) == 0 {
		return zero, true
	}
	r.Body = io.NopCloser(bytes.NewReader(raw))
	v, err := decodeBody[T](r)
	if err != nil {
		var ve *routing.ValidationError
		if errors.As(err, &ve) {
			fields := make([]tokens.FieldError, 0, len(ve.Fields))
			for _, f := range ve.Fields {
				fields = append(fields, tokens.FieldError{Path: f.Path, Message: f.Message})
			}
			err = &tokens.ValidationError{Fields: fields}
		}
		fail(w, err)
		return zero, false
	}
	return v, true
}
