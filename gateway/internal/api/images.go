package api

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"strconv"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	dataURLPrefix = "data:"
	base64Marker  = "base64"
	// MaxRemoteImages bounds the downloads one chat request may trigger.
	MaxRemoteImages = 8

	partTypeImage    = "image"
	partTypeText     = "text"
	codeInvalidImage = "invalid_image_url"
)

// imageRef is one image part of a chat request: validated bytes first, a file in the media directory later.
type imageRef struct {
	info media.Image
	data []byte
	file *media.File
}

type partPlan struct {
	text string
	img  *imageRef
}

type messagePlan struct {
	fields map[string]json.RawMessage
	// parts is non-nil for messages whose content is an array.
	parts []partPlan
}

// chatImages is a chat request whose image parts were decoded and checked; it rewrites the messages once
// the files exist.
type chatImages struct {
	msgs []messagePlan
	refs []*imageRef
	out  json.RawMessage
}

// planImages reads the image parts of a chat request. It returns nil when there are none. Every image is
// sniffed by content and has its size read from the header, before any model is loaded.
func (g *Generator) planImages(ctx context.Context, req *openai.ChatRequest) (*chatImages, *openai.Error) {
	if !bytes.Contains(req.Messages, []byte(openai.ContentTypeImageURL)) {
		return nil, nil
	}
	var raw []map[string]json.RawMessage
	if err := json.Unmarshal(req.Messages, &raw); err != nil {
		return nil, openai.BadRequest("messages", "messages must be a non-empty array of message objects")
	}
	if countRemote(raw) > MaxRemoteImages {
		return nil, modalFailure(http.StatusBadRequest, wire.CodeTooManyImages, "messages", "a request may reference at most %d remote images", MaxRemoteImages)
	}
	ci := &chatImages{}
	for i, fields := range raw {
		plan := messagePlan{fields: fields}
		parts, ok := contentParts(fields["content"])
		if ok {
			plan.parts = make([]partPlan, 0, len(parts))
		}
		for _, p := range parts {
			if p.Type != openai.ContentTypeImageURL {
				plan.parts = append(plan.parts, partPlan{text: p.Text})
				continue
			}
			url, _ := openai.ImageURL(p.ImageURL)
			ref, oerr := g.resolveImage(ctx, url)
			if oerr != nil {
				oerr.Param = ptr("messages[" + itoa(i) + "].content")
				return nil, oerr
			}
			ci.refs = append(ci.refs, ref)
			plan.parts = append(plan.parts, partPlan{img: ref})
		}
		ci.msgs = append(ci.msgs, plan)
	}
	if len(ci.refs) == 0 {
		return nil, nil
	}
	return ci, nil
}

func countRemote(msgs []map[string]json.RawMessage) int {
	n := 0
	for _, fields := range msgs {
		parts, _ := contentParts(fields["content"])
		for _, p := range parts {
			if url, _ := openai.ImageURL(p.ImageURL); p.Type == openai.ContentTypeImageURL && isRemote(url) {
				n++
			}
		}
	}
	return n
}

type rawPart struct {
	Type     string          `json:"type"`
	Text     string          `json:"text"`
	ImageURL json.RawMessage `json:"image_url"`
}

func contentParts(content json.RawMessage) ([]rawPart, bool) {
	if len(content) == 0 || content[0] != '[' {
		return nil, false
	}
	var parts []rawPart
	if json.Unmarshal(content, &parts) != nil {
		return nil, false
	}
	return parts, true
}

func isRemote(url string) bool {
	l := strings.ToLower(url)
	return strings.HasPrefix(l, "http://") || strings.HasPrefix(l, "https://")
}

func (g *Generator) resolveImage(ctx context.Context, url string) (*imageRef, *openai.Error) {
	var (
		data []byte
		oerr *openai.Error
	)
	switch l := strings.ToLower(url); {
	case strings.HasPrefix(l, dataURLPrefix):
		data, oerr = decodeDataURL(url)
	case isRemote(url):
		data, oerr = g.fetchImage(ctx, url)
	default:
		oerr = modalFailure(http.StatusBadRequest, codeInvalidImage, "", "image_url must be a data: URL (an http(s) URL only when remote images are enabled)")
	}
	if oerr != nil {
		return nil, oerr
	}
	info, err := media.SniffImage(data)
	switch {
	case errors.Is(err, media.ErrUnknownFormat):
		return nil, modalFailure(http.StatusUnsupportedMediaType, wire.CodeUnsupportedMedia, "", "the image is not in a recognised format (png, jpeg, gif, webp, bmp)")
	case err != nil:
		return nil, modalFailure(http.StatusBadRequest, wire.CodeInvalidMedia, "", "the image header is damaged")
	}
	return &imageRef{info: info, data: data}, nil
}

// decodeDataURL accepts data:[<type>][;param]*;base64,<payload>. The declared type is not trusted and not used.
func decodeDataURL(url string) ([]byte, *openai.Error) {
	head, payload, ok := strings.Cut(url[len(dataURLPrefix):], ",")
	if !ok || !hasBase64(head) {
		return nil, modalFailure(http.StatusBadRequest, codeInvalidImage, "", "a data: URL image must be base64 encoded: data:image/png;base64,...")
	}
	if data, ok := decodeBase64(payload); ok {
		return data, nil
	}
	return nil, modalFailure(http.StatusBadRequest, codeInvalidImage, "", "the data: URL payload is not valid base64")
}

// decodeBase64 reads a base64 payload in any of the four standard alphabets and paddings, ignoring white space.
func decodeBase64(payload string) ([]byte, bool) {
	payload = strings.NewReplacer("\n", "", "\r", "", " ", "").Replace(payload)
	for _, enc := range []*base64.Encoding{base64.StdEncoding, base64.RawStdEncoding, base64.URLEncoding, base64.RawURLEncoding} {
		if data, err := enc.DecodeString(payload); err == nil {
			return data, true
		}
	}
	return nil, false
}

func hasBase64(head string) bool {
	for _, p := range strings.Split(head, ";") {
		if strings.EqualFold(strings.TrimSpace(p), base64Marker) {
			return true
		}
	}
	return false
}

func (g *Generator) fetchImage(ctx context.Context, url string) ([]byte, *openai.Error) {
	if g.fetch == nil {
		return nil, modalFailure(http.StatusBadRequest, CodeRemoteImagesDisabled, "", "remote image URLs are disabled on this server; send the image as a data: URL")
	}
	data, err := g.fetch.Fetch(ctx, url)
	switch {
	case err == nil:
		return data, nil
	case errors.Is(err, media.ErrFetchBlocked), errors.Is(err, media.ErrFetchScheme):
		return nil, modalFailure(http.StatusBadRequest, CodeImageFetchBlocked, "", "this image URL is not allowed")
	case errors.Is(err, media.ErrFetchTooLarge):
		return nil, modalFailure(http.StatusRequestEntityTooLarge, wire.CodeImageTooLarge, "", "the image is larger than the %d bytes the server downloads", g.fetch.MaxBytes())
	}
	g.log.WarnContext(ctx, "remote image fetch failed", "error", err.Error())
	return nil, modalFailure(http.StatusBadRequest, CodeImageFetchFailed, "", "the image could not be downloaded")
}

// attach enforces the vision limits of the leased engine and writes the images to its media directory, in
// the order the engine checks them. Nothing is written when a limit fails.
func (ci *chatImages) attach(l *models.Lease) (func(), error) {
	caps, err := engineCaps(l, func(c *wire.Capabilities) *wire.VisionCaps { return c.Vision })
	if err != nil {
		return nil, err
	}
	if err := ci.checkLimits(caps); err != nil {
		return nil, err
	}
	return putImages(l, ci.refs)
}

// putImages writes the images to the media directory of the leased engine; nothing stays behind on a failure.
func putImages(l *models.Lease, refs []*imageRef) (func(), error) {
	dir := l.Client.Media()
	if dir == nil {
		return nil, errNoMediaDir
	}
	release := func() {
		for _, r := range refs {
			if r.file != nil {
				r.file.Remove()
			}
		}
	}
	for _, r := range refs {
		f, err := dir.Put(r.data, r.info.Ext())
		if err != nil {
			release()
			return nil, err
		}
		r.file, r.data = f, nil
	}
	return release, nil
}

func (ci *chatImages) checkLimits(caps *wire.VisionCaps) error {
	if caps.MaxImages > 0 && len(ci.refs) > caps.MaxImages {
		return modalFailure(http.StatusBadRequest, wire.CodeTooManyImages, "messages", "the request has %d images, the model accepts at most %d", len(ci.refs), caps.MaxImages)
	}
	return checkImageFiles(ci.refs, caps, "messages")
}

// checkImageFiles enforces the byte, format and pixel limits of a model on loaded images.
func checkImageFiles(refs []*imageRef, caps *wire.VisionCaps, param string) error {
	for _, r := range refs {
		switch {
		case caps.MaxImageBytes > 0 && int64(len(r.data)) > caps.MaxImageBytes:
			return modalFailure(http.StatusRequestEntityTooLarge, wire.CodeImageTooLarge, param, "an image is %d bytes, the model accepts at most %d", len(r.data), caps.MaxImageBytes)
		case len(caps.Formats) > 0 && !media.FormatAllowed(r.info.Format, caps.Formats):
			return modalFailure(http.StatusUnsupportedMediaType, wire.CodeUnsupportedMedia, param, "the %s format is not accepted by this model; it takes %s", r.info.Format, strings.Join(caps.Formats, ", "))
		case caps.MaxImagePixels > 0 && r.info.Pixels() > caps.MaxImagePixels:
			return modalFailure(http.StatusRequestEntityTooLarge, wire.CodeImageTooLarge, param, "an image has %d pixels, the model accepts at most %d", r.info.Pixels(), caps.MaxImagePixels)
		}
	}
	return nil
}

// messages is the request's message array with every image part replaced by {"type":"image","path":...}
// and text parts normalised to {"type":"text","text":...}, as the engine expects.
func (ci *chatImages) messages() json.RawMessage {
	if ci.out != nil {
		return ci.out
	}
	out := make([]map[string]json.RawMessage, len(ci.msgs))
	for i, m := range ci.msgs {
		fields := make(map[string]json.RawMessage, len(m.fields))
		for k, v := range m.fields {
			fields[k] = v
		}
		if m.parts != nil {
			parts := make([]map[string]string, len(m.parts))
			for j, p := range m.parts {
				parts[j] = p.wire()
			}
			fields["content"] = mustMarshal(parts)
		}
		out[i] = fields
	}
	ci.out = mustMarshal(out)
	return ci.out
}

func (p partPlan) wire() map[string]string {
	if p.img != nil {
		return map[string]string{"type": partTypeImage, "path": p.img.file.Path}
	}
	return map[string]string{"type": partTypeText, "text": p.text}
}

// mustMarshal encodes maps of strings and raw JSON, which cannot fail.
func mustMarshal(v any) json.RawMessage {
	b, err := json.Marshal(v)
	if err != nil {
		panic("api: marshal of a string map failed: " + err.Error())
	}
	return b
}

func ptr[T any](v T) *T { return &v }

func itoa(i int) string { return strconv.Itoa(i) }
