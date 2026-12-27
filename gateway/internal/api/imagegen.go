package api

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/sse"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// maxImageFileBytes bounds one generated picture read back from the media directory.
const maxImageFileBytes = 256 << 20

type imageJob struct {
	req    *openai.ImageRequest
	params openai.ImageParams
}

func (h *Handlers) imageGenerations(w http.ResponseWriter, r *http.Request) {
	serveModal(h, modalEndpoint[imageJob]{
		route: RouteImages, need: models.NeedImage,
		parse: func(r *http.Request) (*imageJob, *openai.Error) {
			req, oerr := decodeBody[openai.ImageRequest](r)
			if oerr != nil {
				return nil, oerr
			}
			p, oerr := req.Normalize()
			return &imageJob{req: &req, params: p}, oerr
		},
		model:   func(j *imageJob) string { return j.req.Model },
		prepare: checkImageLimits,
		exec:    execImages,
		cache:   h.gen.imageCacheSpec,
		replay:  replayImages,
	}, w, r)
}

// checkImageLimits enforces capabilities.image before the engine is asked anything.
func checkImageLimits(j *imageJob, l *models.Lease) (func(), error) {
	caps, err := engineCaps(l, func(c *wire.Capabilities) *wire.ImageCaps { return c.Image })
	if err != nil {
		return nil, err
	}
	p, req := j.params, j.req
	switch {
	case caps.MaxImages > 0 && p.N > caps.MaxImages:
		return nil, modalFailure(http.StatusBadRequest, wire.CodeTooManyItems, "n", "n is %d, the model makes at most %d images per request", p.N, caps.MaxImages)
	case req.Steps != nil && caps.MaxSteps > 0 && *req.Steps > caps.MaxSteps:
		return nil, openai.BadRequest("steps", "steps is %d, the model accepts at most %d", *req.Steps, caps.MaxSteps)
	case req.Guidance != nil && !caps.Guidance:
		return nil, modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, "guidance", "this model has no guidance control")
	case req.NegativePrompt != "" && !caps.NegativePrompt:
		return nil, modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, "negative_prompt", "this model does not take a negative prompt")
	case len(caps.Formats) > 0 && !slices.Contains(caps.Formats, wire.FormatPNG):
		return nil, modalFailure(http.StatusBadRequest, openai.CodeUnsupportedFormat, "response_format", "this model cannot produce PNG")
	}
	if p.Width > 0 {
		if oerr := checkImageSize(p, caps); oerr != nil {
			return nil, oerr
		}
	}
	if l.Client != nil && l.Client.Media() == nil {
		return nil, errNoMediaDir
	}
	return nil, nil
}

func checkImageSize(p openai.ImageParams, caps *wire.ImageCaps) *openai.Error {
	for _, side := range []int{p.Width, p.Height} {
		switch {
		case caps.MinSide > 0 && side < caps.MinSide, caps.MaxSide > 0 && side > caps.MaxSide:
			return openai.BadRequest("size", "each side must be between %d and %d pixels", caps.MinSide, caps.MaxSide)
		case caps.SideMultiple > 1 && side%caps.SideMultiple != 0:
			return openai.BadRequest("size", "each side must be a multiple of %d", caps.SideMultiple)
		}
	}
	if caps.MaxPixels > 0 && int64(p.Width)*int64(p.Height) > caps.MaxPixels {
		return openai.BadRequest("size", "%dx%d is more than the %d pixels the model makes", p.Width, p.Height, caps.MaxPixels)
	}
	return nil
}

func execImages(w http.ResponseWriter, run *ModalRun, j *imageJob) (Units, error) {
	req := j.req
	op := wire.GenerateImage{
		Prompt: req.Prompt, NegativePrompt: req.NegativePrompt, Width: j.params.Width, Height: j.params.Height,
		Guidance: req.Guidance, Seed: req.Seed, N: j.params.N, Format: wire.FormatPNG,
	}
	if req.Steps != nil {
		op.Steps = *req.Steps
	}
	sp, err := run.Client().GenerateImage(run.Context(), op)
	if err != nil {
		return Units{}, err
	}
	defer sp.Close()
	dir := run.Client().Media()
	var sw *sse.Writer
	done, err := pumpImages(run.Context(), sp, func(p wire.ImageProgress) error {
		if !req.Stream {
			return nil
		}
		if sw == nil {
			sw = sse.New(w)
		}
		return sse.Data(sw, openai.ImageProgress{Type: openai.ImageProgressEvent, Image: p.Image, Step: p.Step, Steps: p.Steps})
	})
	var data []openai.ImageData
	if err == nil {
		data, err = readImages(dir, done, run.g.log)
	} else {
		discardImages(dir, done, run.g.log)
	}
	if err != nil {
		if sw != nil {
			_ = sse.Data(sw, openai.ErrorBody{Error: *ToError(err)}) // the client may be gone; the run records the failure
			_ = sw.Done()
			return Units{}, &reportedError{err: err}
		}
		return Units{}, err
	}
	resp := openai.ImageResponse{Created: time.Now().Unix(), Data: data}
	if storeImages(run, data) && sw == nil {
		w.Header().Set(HeaderCache, CacheStored)
	}
	if sw != nil {
		if sse.Data(sw, openai.ImageCompleted{Type: openai.ImageCompletedEvent, ImageResponse: resp}) == nil {
			_ = sw.Done() // a client that vanished after the last event has nothing left to receive
		}
	} else {
		WriteJSON(w, http.StatusOK, resp)
	}
	return Units{Items: len(data)}, nil
}

// pumpImages forwards progress frames and returns the terminal images frame.
func pumpImages(ctx context.Context, sp *engine.Speech, progress func(wire.ImageProgress) error) (wire.Images, error) {
	for {
		select {
		case ev, ok := <-sp.C:
			if !ok {
				if err := sp.Err(); err != nil {
					return wire.Images{}, err
				}
				return wire.Images{}, fmt.Errorf("%w: the generation ended without images", engine.ErrUnexpectedReply)
			}
			switch e := ev.(type) {
			case wire.ImageProgress:
				if err := progress(e); err != nil {
					return wire.Images{}, err
				}
			case wire.Images:
				return e, nil
			default:
				return wire.Images{}, fmt.Errorf("%w: %T in an image reply", engine.ErrUnexpectedReply, ev)
			}
		case <-ctx.Done():
			return wire.Images{}, context.Cause(ctx)
		}
	}
}

// imageDir is the part of the engine media directory the image reply handling uses; *media.Dir implements it.
type imageDir interface {
	Open(path string) (*os.File, error)
	Discard(path string) error
}

// warner is the structured logger the leftovers of image handling are reported to; *slog.Logger implements it.
type warner interface{ Warn(msg string, args ...any) }

// readImages reads and deletes every file the engine announced.
func readImages(dir imageDir, done wire.Images, log warner) ([]openai.ImageData, error) {
	out := make([]openai.ImageData, 0, len(done.Images))
	var firstErr error
	for _, f := range done.Images {
		data, err := readImageFile(dir, f, log)
		if err != nil && firstErr == nil {
			firstErr = err
		}
		out = append(out, openai.ImageData{B64JSON: base64.StdEncoding.EncodeToString(data), Seed: f.Seed})
	}
	if firstErr != nil {
		return nil, firstErr
	}
	return out, nil
}

func readImageFile(dir imageDir, f wire.ImageFile, log warner) ([]byte, error) {
	file, err := dir.Open(f.Path)
	if err != nil {
		return nil, err
	}
	defer func() {
		_ = file.Close() // read-only handle
		discardImage(dir, f.Path, log)
	}()
	if f.Bytes < 0 || f.Bytes > maxImageFileBytes {
		return nil, fmt.Errorf("%w: image size", engine.ErrUnexpectedReply)
	}
	data, err := io.ReadAll(io.LimitReader(file, f.Bytes+1))
	if err != nil || int64(len(data)) != f.Bytes {
		return nil, fmt.Errorf("%w: reading an image file", engine.ErrUnexpectedReply)
	}
	return data, nil
}

func discardImages(dir imageDir, done wire.Images, log warner) {
	for _, f := range done.Images {
		discardImage(dir, f.Path, log)
	}
}

// discardImage deletes one engine-written file; a file that cannot be removed is reported, because it stays in the
// media storage until the instance directory is cleaned.
func discardImage(dir imageDir, path string, log warner) {
	if err := dir.Discard(path); err != nil && !errors.Is(err, media.ErrOutside) {
		log.Warn("remove generated image", "path", filepath.Base(path), "error", err.Error())
	}
}

// storeImages writes the pictures of a finished request to the response cache, as the raw files that were encoded for
// the answer, and reports whether they were stored.
func storeImages(run *ModalRun, data []openai.ImageData) bool {
	p := run.BeginStore()
	if p == nil {
		return false
	}
	info := modalInfo{Units: Units{Items: len(data)}}
	for _, d := range data {
		raw, err := base64.StdEncoding.DecodeString(d.B64JSON)
		if err != nil {
			p.Abort()
			return false
		}
		if _, err := p.Write(raw); err != nil {
			p.Abort()
			run.g.logStoreFailure(err)
			return false
		}
		info.Images = append(info.Images, imageInfo{Seed: d.Seed, Bytes: int64(len(raw))})
	}
	return run.FinishStore(p, info)
}

// replayImages answers from stored pictures: the JSON response, or the completed event of an SSE stream.
func replayImages(w http.ResponseWriter, run *ModalRun, j *imageJob) (Units, error) {
	v, err := cachedValue(run)
	if err != nil {
		return Units{}, err
	}
	payload := run.CachePayload()
	data := make([]openai.ImageData, 0, len(v.Info.Images))
	for _, img := range v.Info.Images {
		raw := make([]byte, img.Bytes)
		if _, err := io.ReadFull(payload, raw); err != nil {
			run.CacheCorrupt()
			return Units{}, fmt.Errorf("read a stored image: %w", err)
		}
		data = append(data, openai.ImageData{B64JSON: base64.StdEncoding.EncodeToString(raw), Seed: img.Seed})
	}
	resp := openai.ImageResponse{Created: time.Now().Unix(), Data: data}
	if !j.req.Stream {
		WriteJSON(w, http.StatusOK, resp)
		return v.Info.Units, nil
	}
	sw := sse.New(w)
	if err := sse.Data(sw, openai.ImageCompleted{Type: openai.ImageCompletedEvent, ImageResponse: resp}); err != nil {
		return Units{}, err
	}
	return v.Info.Units, sw.Done()
}
