package api

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// maxSeparatedFileBytes bounds one separated stream read back from the media directory.
const maxSeparatedFileBytes = 4 << 30

// Pieces of the JSON response that is written around the streamed audio.
const (
	sourcesOpen  = `,"sources":[`
	audioOpen    = `,"audio":"`
	sourceClose  = `"}`
	usageOpen    = `],"usage":`
	responseTail = `}`
	sourceSep    = ","
)

type separateJob struct {
	req    *openai.SeparationRequest
	params openai.SeparationParams
	// format is the container found by sniffing the content; the file name and content type are never used.
	format string
	path   string
}

// separationInfo is what a stored separation keeps besides the WAV files: the response without its audio. The files
// are the payload of the entry, one after the other in the order of Sources.
type separationInfo struct {
	// ID is the id of the response that was stored; a replay repeats it, so a stored body is replayed unchanged.
	ID         string               `json:"id"`
	SampleRate int                  `json:"sample_rate"`
	Duration   float64              `json:"duration"`
	Gain       float64              `json:"gain"`
	Overlap    wire.Overlap         `json:"overlap"`
	Sources    []separationFileInfo `json:"sources"`
}

type separationFileInfo struct {
	openai.SeparationSourceInfo
	Bytes int64 `json:"bytes"`
}

// separationStream is one stream of the response: its description and the WAV file it is read from.
type separationStream struct {
	info separationFileInfo
	src  io.Reader
}

func (h *Handlers) separations(w http.ResponseWriter, r *http.Request) {
	serveModal(h, modalEndpoint[separateJob]{
		route: RouteSeparation, need: models.NeedSeparation,
		parse:   parseSeparation,
		model:   func(j *separateJob) string { return j.req.Model },
		prepare: stageSeparation,
		exec:    execSeparate,
		cache:   h.gen.separateCacheSpec,
		replay:  replaySeparate,
	}, w, r)
}

func parseSeparation(r *http.Request) (*separateJob, *openai.Error) {
	req := &openai.SeparationRequest{}
	audio, oerr := readAudioForm(r, func(name, v string) {
		switch name {
		case formModel:
			req.Model = v
		case formFormat:
			req.ResponseFormat = v
		case formSpeakers:
			req.Speakers = v
		}
	})
	if oerr != nil {
		return nil, oerr
	}
	req.Audio = audio
	if len(audio) == 0 {
		return nil, openai.BadRequest(formFile, "file is required")
	}
	params, oerr := req.Normalize()
	if oerr != nil {
		return nil, oerr
	}
	format, err := media.SniffAudio(audio)
	if err != nil {
		return nil, modalFailure(http.StatusUnsupportedMediaType, wire.CodeUnsupportedMedia, formFile, "the file is not a recognised audio container")
	}
	return &separateJob{req: req, params: params, format: format}, nil
}

// stageSeparation enforces the separation limits and, only then, writes the audio to the engine's media directory.
func stageSeparation(j *separateJob, l *models.Lease) (func(), error) {
	caps, err := engineCaps(l, func(c *wire.Capabilities) *wire.SeparationCaps { return c.Separation })
	if err != nil {
		return nil, err
	}
	switch {
	case caps.MaxAudioBytes > 0 && int64(len(j.req.Audio)) > caps.MaxAudioBytes:
		return nil, modalFailure(http.StatusRequestEntityTooLarge, wire.CodeAudioTooLarge, formFile, "the file is %d bytes, the model accepts at most %d", len(j.req.Audio), caps.MaxAudioBytes)
	case len(caps.Formats) > 0 && !media.FormatAllowed(j.format, caps.Formats):
		return nil, modalFailure(http.StatusUnsupportedMediaType, wire.CodeUnsupportedMedia, formFile, "the %s container is not accepted by this model; it takes %s", j.format, strings.Join(caps.Formats, ", "))
	case j.params.Speakers > 0 && caps.Speakers > 0 && j.params.Speakers != caps.Speakers:
		return nil, modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, formSpeakers, "this model separates %d speakers, not %d", caps.Speakers, j.params.Speakers)
	}
	if l.Client == nil {
		return nil, nil // the preflight check against the probed capabilities stops here
	}
	dir := l.Client.Media()
	if dir == nil {
		return nil, errNoMediaDir
	}
	f, err := dir.Put(j.req.Audio, j.format)
	if err != nil {
		return nil, err
	}
	j.path = f.Path
	return f.Remove, nil
}

func execSeparate(w http.ResponseWriter, run *ModalRun, j *separateJob) (Units, error) {
	res, err := run.Client().Separate(run.Context(), wire.Separate{Path: j.path, Speakers: j.params.Speakers})
	if err != nil {
		return Units{}, err
	}
	dir := run.Client().Media()
	defer discardSeparated(dir, res, run.g.log)
	files, err := openSeparated(dir, res, run.Caps().Separation)
	if err != nil {
		return Units{}, err
	}
	defer closeAll(files)
	info := newSeparationInfo(run.ID(), res)
	units := separationUnits(info)
	if storeSeparation(run, files, info, units) {
		w.Header().Set(HeaderCache, CacheStored)
	}
	streams := make([]separationStream, len(files))
	for i, f := range files {
		if _, err := f.Seek(0, io.SeekStart); err != nil {
			return Units{}, fmt.Errorf("rewind a separated stream: %w", err)
		}
		streams[i] = separationStream{info: info.Sources[i], src: f}
	}
	if err := writeSeparation(w, run.Model, info, streams); err != nil {
		return Units{}, err
	}
	return units, nil
}

// replaySeparate answers from a stored separation: the files are read from the entry's payload in order.
func replaySeparate(w http.ResponseWriter, run *ModalRun, _ *separateJob) (Units, error) {
	v, err := cachedValue(run)
	if err != nil {
		return Units{}, err
	}
	info := v.Info.Separation
	if info == nil {
		run.CacheCorrupt()
		return Units{}, errCacheValue
	}
	payload := run.CachePayload()
	streams := make([]separationStream, len(info.Sources))
	for i, s := range info.Sources {
		streams[i] = separationStream{info: s, src: io.LimitReader(payload, s.Bytes)}
	}
	if err := writeSeparation(w, run.Model, *info, streams); err != nil {
		if errors.Is(err, io.ErrUnexpectedEOF) {
			run.CacheCorrupt()
		}
		return Units{}, err
	}
	return v.Info.Units, nil
}

func newSeparationInfo(id string, res wire.Separated) separationInfo {
	info := separationInfo{
		ID: id, SampleRate: res.SampleRate, Duration: res.DurationS, Gain: res.Gain, Overlap: res.Overlap,
		Sources: make([]separationFileInfo, len(res.Sources)),
	}
	if info.Overlap.Segments == nil {
		info.Overlap.Segments = []wire.OverlapSegment{}
	}
	for i, s := range res.Sources {
		info.Sources[i] = separationFileInfo{
			SeparationSourceInfo: openai.SeparationSourceInfo{
				Speaker: s.Speaker, Format: openai.SeparationAudioFormat, Samples: s.Samples, RMS: s.RMS, ActiveSeconds: s.ActiveSeconds,
			},
			Bytes: s.Bytes,
		}
	}
	return info
}

// separationUnits counts the audio that went in once and came out once per speaker.
func separationUnits(info separationInfo) Units {
	return Units{Items: 1, AudioInSeconds: info.Duration, AudioOutSeconds: info.Duration * float64(len(info.Sources))}
}

// openSeparated opens every stream the engine announced and checks it against the announcement and the
// capabilities. On failure nothing stays open.
func openSeparated(dir *media.Dir, res wire.Separated, caps *wire.SeparationCaps) ([]*os.File, error) {
	if len(res.Sources) == 0 || (caps != nil && caps.Speakers > 0 && len(res.Sources) != caps.Speakers) {
		return nil, fmt.Errorf("%w: %d separated streams", engine.ErrUnexpectedReply, len(res.Sources))
	}
	files := make([]*os.File, 0, len(res.Sources))
	for _, s := range res.Sources {
		f, err := openSeparatedFile(dir, s)
		if err != nil {
			closeAll(files)
			return nil, err
		}
		files = append(files, f)
	}
	return files, nil
}

func openSeparatedFile(dir *media.Dir, s wire.SeparatedSource) (*os.File, error) {
	f, err := dir.Open(s.Path)
	if err != nil {
		return nil, fmt.Errorf("open a separated stream: %w", err)
	}
	st, err := f.Stat()
	if err != nil || s.Bytes <= 0 || s.Bytes > maxSeparatedFileBytes || st.Size() != s.Bytes {
		return nil, errors.Join(fmt.Errorf("%w: separated stream size", engine.ErrUnexpectedReply), f.Close())
	}
	return f, nil
}

func closeAll(files []*os.File) {
	for _, f := range files {
		_ = f.Close() // read-only handle
	}
}

// discardSeparated deletes every file the engine announced; one that cannot be removed is reported, because it
// stays in the media storage until the instance directory is cleaned.
func discardSeparated(dir imageDir, res wire.Separated, log warner) {
	for _, s := range res.Sources {
		discardImage(dir, s.Path, log)
	}
}

// storeSeparation copies the streams into the response cache as one payload and reports whether they were stored.
// A failure of the cache (an answer over the entry cap) never reaches the client.
func storeSeparation(run *ModalRun, files []*os.File, info separationInfo, units Units) bool {
	p := run.BeginStore()
	if p == nil {
		return false
	}
	var total int64
	for _, f := range files {
		n, err := io.Copy(p, f)
		if err != nil {
			p.Abort()
			run.g.logStoreFailure(err)
			return false
		}
		total += n
	}
	return run.FinishStore(p, modalInfo{Units: units, Bytes: total, Separation: &info})
}

// writeSeparation writes the response JSON with the base64 of each stream encoded while it is copied, so a
// separation of an hour of audio is never held in memory. The pieces are known before the first byte, which gives
// the exact Content-Length.
func writeSeparation(w http.ResponseWriter, model string, info separationInfo, streams []separationStream) error {
	head, err := json.Marshal(openai.SeparationHead{
		ID: info.ID, Object: openai.ObjectSeparation, Model: model, SampleRate: info.SampleRate, Duration: info.Duration, Gain: info.Gain,
		Overlap: separationOverlap(info.Overlap),
	})
	if err != nil {
		return fmt.Errorf("encode a separation: %w", err)
	}
	pieces := [][]byte{append(bytes.TrimSuffix(head, []byte("}")), sourcesOpen...)}
	length := int64(len(pieces[0]))
	for i, s := range streams {
		meta, err := json.Marshal(s.info.SeparationSourceInfo)
		if err != nil {
			return fmt.Errorf("encode a separation: %w", err)
		}
		piece := bytes.TrimSuffix(meta, []byte("}"))
		if i > 0 {
			piece = append([]byte(sourceSep), piece...)
		}
		piece = append(piece, audioOpen...)
		pieces = append(pieces, piece)
		length += int64(len(piece)) + int64(base64.StdEncoding.EncodedLen(int(s.info.Bytes))) + int64(len(sourceClose))
	}
	usage, err := json.Marshal(openai.SeparationUsage{AudioSeconds: info.Duration})
	if err != nil {
		return fmt.Errorf("encode a separation: %w", err)
	}
	tail := append(append([]byte(usageOpen), usage...), responseTail...)
	length += int64(len(tail))

	h := w.Header()
	h.Set("Content-Type", "application/json")
	h.Set("Content-Length", strconv.FormatInt(length, 10))
	w.WriteHeader(http.StatusOK)
	sink := &failureSink{w: w}
	if err := writePieces(sink, pieces, tail, streams); err != nil {
		if sink.failed != nil {
			return clientGone(sink.failed)
		}
		return err
	}
	return nil
}

func writePieces(w io.Writer, pieces [][]byte, tail []byte, streams []separationStream) error {
	if _, err := w.Write(pieces[0]); err != nil {
		return err
	}
	for i, s := range streams {
		if _, err := w.Write(pieces[i+1]); err != nil {
			return err
		}
		if err := copyBase64(w, s); err != nil {
			return err
		}
		if _, err := io.WriteString(w, sourceClose); err != nil {
			return err
		}
	}
	_, err := w.Write(tail)
	return err
}

// failureSink remembers the first failed write, which tells a client that went away from a source that broke.
type failureSink struct {
	w      io.Writer
	failed error
}

func (s *failureSink) Write(b []byte) (int, error) {
	n, err := s.w.Write(b)
	if err != nil && s.failed == nil {
		s.failed = err
	}
	return n, err
}

// copyBase64 encodes one stream into the response. A stream shorter than announced is io.ErrUnexpectedEOF.
func copyBase64(w io.Writer, s separationStream) error {
	enc := base64.NewEncoder(base64.StdEncoding, w)
	n, err := io.Copy(enc, s.src)
	if err != nil {
		return fmt.Errorf("copy a separated stream: %w", err)
	}
	if n != s.info.Bytes {
		return fmt.Errorf("a separated stream has %d of %d bytes: %w", n, s.info.Bytes, io.ErrUnexpectedEOF)
	}
	return enc.Close()
}

func separationOverlap(o wire.Overlap) openai.SeparationOverlap {
	out := openai.SeparationOverlap{
		Detected: o.Detected, Basis: o.Basis, Segments: make([]openai.SeparationOverlapSegment, len(o.Segments)),
		OverlapSeconds: o.OverlapSeconds, BothActiveSeconds: o.BothActiveSeconds, MedianCorrelation: o.MedianCorrelation,
	}
	for i, s := range o.Segments {
		out.Segments[i] = openai.SeparationOverlapSegment{Start: s.Start, End: s.End}
	}
	return out
}
