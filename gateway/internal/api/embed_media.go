package api

import (
	"context"
	"errors"
	"net/http"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const codeInvalidMediaURL = "invalid_media_url"

// mediaRef is one audio or video part of an embedding input: validated bytes first, a file in the media
// directory later.
type mediaRef struct {
	kind   string
	format string
	// seconds is the duration read from the header; zero when the container does not say.
	seconds float64
	data    []byte
	size    int
	file    *media.File
}

// loadEmbedMedia loads and sniffs every audio and video part of the inputs before any model is touched. Remote
// media follow the switch and the size bound of remote images.
func (g *Generator) loadEmbedMedia(ctx context.Context, inputs []openai.EmbedInput) ([][]*mediaRef, *openai.Error) {
	remote := 0
	for _, in := range inputs {
		for _, p := range in.Parts {
			if p.Media != "" && isRemote(p.URL) {
				remote++
			}
		}
	}
	if remote > MaxRemoteImages {
		return nil, modalFailure(http.StatusBadRequest, wire.CodeTooManyItems, "input", "a request may reference at most %d remote files", MaxRemoteImages)
	}
	out := make([][]*mediaRef, len(inputs))
	for i, in := range inputs {
		for _, p := range in.Parts {
			if p.Media == "" {
				continue
			}
			ref, oerr := g.resolveMedia(ctx, p.Media, p.URL)
			if oerr != nil {
				oerr.Param = ptr("input[" + itoa(i) + "]")
				return nil, oerr
			}
			out[i] = append(out[i], ref)
		}
	}
	return out, nil
}

func (g *Generator) resolveMedia(ctx context.Context, kind, url string) (*mediaRef, *openai.Error) {
	var (
		data []byte
		oerr *openai.Error
	)
	switch l := strings.ToLower(url); {
	case strings.HasPrefix(l, dataURLPrefix):
		data, oerr = decodeMediaURL(kind, url)
	case isRemote(url):
		data, oerr = g.fetchMedia(ctx, kind, url)
	default:
		oerr = modalFailure(http.StatusBadRequest, codeInvalidMediaURL, "", "a %s must be a data: URL (an http(s) URL only when remote downloads are enabled)", kind)
	}
	if oerr != nil {
		return nil, oerr
	}
	ref := &mediaRef{kind: kind, data: data, size: len(data)}
	var err error
	if kind == openai.MediaAudio {
		ref.format, err = media.SniffAudio(data)
		ref.seconds, _ = media.AudioSeconds(data, ref.format)
	} else {
		ref.format, err = media.SniffVideo(data)
	}
	if err != nil {
		return nil, modalFailure(http.StatusUnsupportedMediaType, wire.CodeUnsupportedMedia, "", "the %s is not in a recognised container", kind)
	}
	return ref, nil
}

// decodeMediaURL accepts data:[<type>][;param]*;base64,<payload>. The declared type is not trusted.
func decodeMediaURL(kind, url string) ([]byte, *openai.Error) {
	head, payload, ok := strings.Cut(url[len(dataURLPrefix):], ",")
	if !ok || !hasBase64(head) {
		return nil, modalFailure(http.StatusBadRequest, codeInvalidMediaURL, "", "a data: URL %s must be base64 encoded: data:%s/...;base64,...", kind, kind)
	}
	data, ok := decodeBase64(payload)
	if !ok {
		return nil, modalFailure(http.StatusBadRequest, codeInvalidMediaURL, "", "the data: URL payload is not valid base64")
	}
	return data, nil
}

func (g *Generator) fetchMedia(ctx context.Context, kind, url string) ([]byte, *openai.Error) {
	if g.fetch == nil {
		return nil, modalFailure(http.StatusBadRequest, CodeRemoteImagesDisabled, "", "remote URLs are disabled on this server; send the %s as a data: URL", kind)
	}
	data, err := g.fetch.Fetch(ctx, url)
	switch {
	case err == nil:
		return data, nil
	case errors.Is(err, media.ErrFetchBlocked), errors.Is(err, media.ErrFetchScheme):
		return nil, modalFailure(http.StatusBadRequest, CodeImageFetchBlocked, "", "this URL is not allowed")
	case errors.Is(err, media.ErrFetchTooLarge):
		return nil, modalFailure(http.StatusRequestEntityTooLarge, wire.CodeVideoTooLarge, "", "the file is larger than the %d bytes the server downloads", g.fetch.MaxBytes())
	}
	g.log.WarnContext(ctx, "remote media fetch failed", "kind", kind, "error", err.Error())
	return nil, modalFailure(http.StatusBadRequest, CodeImageFetchFailed, "", "the %s could not be downloaded", kind)
}

// checkAudioFiles enforces the byte, format and duration limits of a model on loaded audio.
func checkAudioFiles(refs []*mediaRef, caps *wire.EmbedAudioCaps, param string) error {
	for _, r := range refs {
		switch {
		case caps.MaxAudioBytes > 0 && int64(r.size) > caps.MaxAudioBytes:
			return modalFailure(http.StatusRequestEntityTooLarge, wire.CodeAudioTooLarge, param, "an audio file is %d bytes, the model accepts at most %d", r.size, caps.MaxAudioBytes)
		case len(caps.Formats) > 0 && !media.FormatAllowed(r.format, caps.Formats):
			return modalFailure(http.StatusUnsupportedMediaType, wire.CodeUnsupportedMedia, param, "the %s audio format is not accepted by this model; it takes %s", r.format, strings.Join(caps.Formats, ", "))
		case caps.MaxAudioSeconds > 0 && r.seconds > caps.MaxAudioSeconds:
			return modalFailure(http.StatusRequestEntityTooLarge, wire.CodeAudioTooLong, param, "the audio is %.1f seconds, the model accepts at most %.0f", r.seconds, caps.MaxAudioSeconds)
		}
	}
	return nil
}

// checkVideoFiles enforces the byte and format limits of a model on loaded video.
func checkVideoFiles(refs []*mediaRef, caps *wire.EmbedVideoCaps, param string) error {
	for _, r := range refs {
		switch {
		case caps.MaxVideoBytes > 0 && int64(r.size) > caps.MaxVideoBytes:
			return modalFailure(http.StatusRequestEntityTooLarge, wire.CodeVideoTooLarge, param, "a video is %d bytes, the model accepts at most %d", r.size, caps.MaxVideoBytes)
		case len(caps.Formats) > 0 && !media.FormatAllowed(r.format, caps.Formats):
			return modalFailure(http.StatusUnsupportedMediaType, wire.CodeUnsupportedMedia, param, "the %s video format is not accepted by this model; it takes %s", r.format, strings.Join(caps.Formats, ", "))
		}
	}
	return nil
}

// putMedia writes the files to the media directory of the leased engine; nothing stays behind on a failure.
func putMedia(l *models.Lease, refs []*mediaRef) (func(), error) {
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
		f, err := dir.Put(r.data, r.format)
		if err != nil {
			release()
			return nil, err
		}
		r.file, r.data = f, nil
	}
	return release, nil
}

func flattenMedia(groups [][]*mediaRef) []*mediaRef {
	var out []*mediaRef
	for _, g := range groups {
		out = append(out, g...)
	}
	return out
}

// ofKind keeps the refs of one kind.
func ofKind(refs []*mediaRef, kind string) []*mediaRef {
	var out []*mediaRef
	for _, r := range refs {
		if r.kind == kind {
			out = append(out, r)
		}
	}
	return out
}
