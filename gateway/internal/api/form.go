package api

import (
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"

	"github.com/vbcherepanov/silica/gateway/internal/openai"
)

// form is a parsed multipart body: short text fields and the named file parts.
type form struct {
	values map[string]string
	files  map[string][]byte
}

// isMultipart reports whether the request body is multipart/form-data.
func isMultipart(r *http.Request) bool {
	mt, _, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	return err == nil && mt == "multipart/form-data"
}

// readForm reads a multipart body part by part. Nothing goes to disk and no part or file name is ever used
// as a path. Only the named file parts may be large; every other part is a text field of at most
// maxFormValueBytes. Repeated names are rejected.
func readForm(r *http.Request, fileFields ...string) (*form, *openai.Error) {
	mt, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mt != "multipart/form-data" || params["boundary"] == "" {
		return nil, openai.BadRequest("", "the body must be multipart/form-data")
	}
	mr := multipart.NewReader(r.Body, params["boundary"])
	f := &form{values: map[string]string{}, files: map[string][]byte{}}
	for range maxFormParts {
		part, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			return f, nil
		}
		if err != nil {
			return nil, formReadError(err)
		}
		name := part.FormName()
		if _, dup := f.values[name]; dup || f.files[name] != nil {
			return nil, openai.BadRequest(name, "%s must be sent once", name)
		}
		if isIn(fileFields, name) {
			data, err := io.ReadAll(part)
			if err != nil {
				return nil, formReadError(err)
			}
			f.files[name] = append([]byte{}, data...)
			continue
		}
		raw, err := io.ReadAll(io.LimitReader(part, maxFormValueBytes+1))
		if err != nil {
			return nil, formReadError(err)
		}
		if len(raw) > maxFormValueBytes {
			return nil, openai.BadRequest(name, "form field %q is too long", name)
		}
		f.values[name] = string(raw)
	}
	return nil, openai.BadRequest("", "the form has too many parts")
}

func isIn(list []string, s string) bool {
	for _, v := range list {
		if v == s {
			return true
		}
	}
	return false
}
