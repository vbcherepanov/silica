package api

import (
	"errors"
	"fmt"
	"io"
	"math"
	"mime"
	"mime/multipart"
	"net/http"
	"slices"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	formFile          = "file"
	formModel         = "model"
	formLanguage      = "language"
	formFormat        = "response_format"
	formPrompt        = "prompt"
	formTask          = "task"
	formSpeakers      = "speakers"
	formGranularities = "timestamp_granularities[]"
	// maxFormValueBytes bounds every text field of a multipart body (the file has the route's body limit).
	maxFormValueBytes = 64 << 10
	maxFormParts      = 32
)

type transcribeJob struct {
	req    *openai.TranscriptionRequest
	params openai.TranscriptionParams
	// format is the container found by sniffing the content; the file name and content type are never used.
	format string
	path   string
}

func (h *Handlers) transcriptions(w http.ResponseWriter, r *http.Request) {
	h.serveAudioToText(w, r, "")
}

func (h *Handlers) translations(w http.ResponseWriter, r *http.Request) {
	h.serveAudioToText(w, r, openai.TaskTranslate)
}

func (h *Handlers) serveAudioToText(w http.ResponseWriter, r *http.Request, task string) {
	route := RouteTranscription
	if task == openai.TaskTranslate {
		route = RouteTranslation
	}
	serveModal(h, modalEndpoint[transcribeJob]{
		route: route, need: models.NeedASR,
		parse:   func(r *http.Request) (*transcribeJob, *openai.Error) { return parseTranscription(r, task) },
		model:   func(j *transcribeJob) string { return j.req.Model },
		prepare: stageAudio,
		exec:    execTranscribe,
		cache:   h.gen.transcribeCacheSpec,
		replay:  replayTranscribe,
	}, w, r)
}

func parseTranscription(r *http.Request, task string) (*transcribeJob, *openai.Error) {
	req, oerr := readTranscriptionForm(r)
	if oerr != nil {
		return nil, oerr
	}
	params, oerr := req.Normalize(task)
	if oerr != nil {
		return nil, oerr
	}
	format, err := media.SniffAudio(req.Audio)
	if err != nil {
		return nil, modalFailure(http.StatusUnsupportedMediaType, wire.CodeUnsupportedMedia, formFile, "the file is not a recognised audio container")
	}
	return &transcribeJob{req: req, params: params, format: format}, nil
}

// readTranscriptionForm reads the multipart body of a transcription request.
func readTranscriptionForm(r *http.Request) (*openai.TranscriptionRequest, *openai.Error) {
	req := &openai.TranscriptionRequest{}
	audio, oerr := readAudioForm(r, func(name, v string) {
		switch name {
		case formModel:
			req.Model = v
		case formLanguage:
			req.Language = v
		case formFormat:
			req.ResponseFormat = v
		case formPrompt:
			req.Prompt = v
		case formTask:
			req.Task = v
		case formGranularities:
			req.Granularities = append(req.Granularities, v)
		}
	})
	req.Audio = audio
	return req, oerr
}

// readAudioForm reads a multipart body part by part: the file part is returned, every other part goes to field.
// Nothing goes to disk, and no part name or file name is ever used as a path.
func readAudioForm(r *http.Request, field func(name, value string)) ([]byte, *openai.Error) {
	mt, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || mt != "multipart/form-data" || params["boundary"] == "" {
		return nil, openai.BadRequest("", "the body must be multipart/form-data")
	}
	mr := multipart.NewReader(r.Body, params["boundary"])
	var audio []byte
	haveFile := false
	for range maxFormParts {
		part, err := mr.NextPart()
		if errors.Is(err, io.EOF) {
			return audio, nil
		}
		if err != nil {
			return nil, formReadError(err)
		}
		if part.FormName() == formFile {
			if haveFile {
				return nil, openai.BadRequest(formFile, "file must be sent once")
			}
			haveFile = true
			audio, err = io.ReadAll(part)
		} else {
			err = readFormField(part, field)
		}
		if err != nil {
			return nil, formReadError(err)
		}
	}
	return nil, openai.BadRequest("", "the form has too many parts")
}

func readFormField(part *multipart.Part, field func(name, value string)) error {
	raw, err := io.ReadAll(io.LimitReader(part, maxFormValueBytes+1))
	if err != nil {
		return err
	}
	if len(raw) > maxFormValueBytes {
		return fmt.Errorf("form field %q is too long", part.FormName())
	}
	field(part.FormName(), string(raw))
	return nil
}

func formReadError(err error) *openai.Error {
	var tooBig *http.MaxBytesError
	if errors.As(err, &tooBig) {
		return openai.NewError(http.StatusRequestEntityTooLarge, openai.TypeInvalidRequest, CodePayloadTooLarge, "request body is too large")
	}
	return openai.BadRequest("", "cannot read the multipart body: %v", err)
}

// stageAudio enforces the ASR limits and, only then, writes the audio to the engine's media directory.
func stageAudio(j *transcribeJob, l *models.Lease) (func(), error) {
	caps, err := engineCaps(l, func(c *wire.Capabilities) *wire.ASRCaps { return c.ASR })
	if err != nil {
		return nil, err
	}
	switch {
	case caps.MaxAudioBytes > 0 && int64(len(j.req.Audio)) > caps.MaxAudioBytes:
		return nil, modalFailure(http.StatusRequestEntityTooLarge, wire.CodeAudioTooLarge, formFile, "the file is %d bytes, the model accepts at most %d", len(j.req.Audio), caps.MaxAudioBytes)
	case len(caps.Formats) > 0 && !media.FormatAllowed(j.format, caps.Formats):
		return nil, modalFailure(http.StatusUnsupportedMediaType, wire.CodeUnsupportedMedia, formFile, "the %s container is not accepted by this model; it takes %s", j.format, strings.Join(caps.Formats, ", "))
	case j.params.Language != "" && len(caps.Languages) > 0 && !slices.Contains(caps.Languages, j.params.Language):
		return nil, modalFailure(http.StatusBadRequest, wire.CodeUnsupportedLanguage, formLanguage, "language %q is not supported by this model", j.params.Language)
	}
	if err := checkASROptions(j, caps); err != nil {
		return nil, err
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

func execTranscribe(w http.ResponseWriter, run *ModalRun, j *transcribeJob) (Units, error) {
	p := j.params
	res, err := run.Client().Transcribe(run.Context(), wire.Transcribe{
		Path: j.path, Language: p.Language, Task: p.Task, Prompt: p.Prompt,
		Timestamps: p.Segments || p.Words, WordTimestamps: p.Words,
	})
	if err != nil {
		return Units{}, err
	}
	units := Units{Items: 1, AudioInSeconds: res.DurationS}
	stored := res
	stored.ID, stored.Timing = "", wire.OpTimes{} // what belongs to this request alone stays out of the cache
	if run.StoreJSON(modalInfo{Units: units}, stored) {
		w.Header().Set(HeaderCache, CacheStored)
	}
	writeTranscript(w, res, p)
	return units, nil
}

// replayTranscribe answers from a stored transcript in the format of this request.
func replayTranscribe(w http.ResponseWriter, run *ModalRun, j *transcribeJob) (Units, error) {
	v, res, err := cachedResult[wire.Transcript](run)
	if err != nil {
		return Units{}, err
	}
	writeTranscript(w, res, j.params)
	return v.Info.Units, nil
}

// checkASROptions refuses, before the engine is touched, every option the model's capabilities do not offer.
// Timestamps that nobody asked for (the default of verbose_json) are dropped silently for a model without them.
func checkASROptions(j *transcribeJob, caps *wire.ASRCaps) *openai.Error {
	p := &j.params
	switch {
	case p.Task == openai.TaskTranslate && !caps.Can(wire.TaskTranslate):
		return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, formTask, "this model cannot translate; it only transcribes")
	case p.Prompt != "" && !caps.Prompt:
		return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, formPrompt, "this model does not take a prompt")
	case p.Words && !caps.WordTimestamps:
		return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, formGranularities, "this model has no word timestamps")
	case p.Segments && !caps.Timestamps && !p.Implicit:
		return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, formGranularities, "this model has no timestamps")
	case p.Segments && !caps.Timestamps && (p.Format == openai.TranscriptSRT || p.Format == openai.TranscriptVTT):
		return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, formFormat, "this model has no timestamps, so %s subtitles cannot be made", p.Format)
	}
	p.Segments = p.Segments && caps.Timestamps
	return nil
}

func writeTranscript(w http.ResponseWriter, res wire.Transcript, p openai.TranscriptionParams) {
	usage := openai.NewTranscriptionUsage(res.DurationS)
	switch p.Format {
	case openai.TranscriptText:
		writeText(w, "text/plain; charset=utf-8", res.Text)
	case openai.TranscriptSRT, openai.TranscriptVTT:
		writeText(w, subtitleContentType(p.Format), subtitles(res, p.Format))
	case openai.TranscriptVerbose:
		out := openai.VerboseTranscription{
			Task: p.Task, Language: res.Language, Duration: res.DurationS, Text: res.Text,
			Segments: make([]openai.TranscriptionSegment, len(res.Segments)), Usage: usage,
		}
		for i, s := range res.Segments {
			out.Segments[i] = openai.TranscriptionSegment{ID: i, Start: s.Start, End: s.End, Text: s.Text}
			for _, wd := range s.Words {
				out.Words = append(out.Words, openai.TranscriptionWord{Word: wd.Text, Start: wd.Start, End: wd.End})
			}
		}
		WriteJSON(w, http.StatusOK, out)
	default:
		WriteJSON(w, http.StatusOK, openai.TranscriptionResponse{Text: res.Text, Usage: usage})
	}
}

func writeText(w http.ResponseWriter, contentType, body string) {
	w.Header().Set("Content-Type", contentType)
	w.WriteHeader(http.StatusOK)
	_, _ = io.WriteString(w, body) // a client that vanished has nobody left to tell
}

func subtitleContentType(format string) string {
	if format == openai.TranscriptVTT {
		return "text/vtt; charset=utf-8"
	}
	return "application/x-subrip; charset=utf-8"
}

// subtitles renders the segments as SRT or WebVTT; a transcript without segments is one cue over the whole audio.
func subtitles(res wire.Transcript, format string) string {
	segs := res.Segments
	if len(segs) == 0 {
		segs = []wire.Segment{{Start: 0, End: res.DurationS, Text: res.Text}}
	}
	vtt := format == openai.TranscriptVTT
	var b strings.Builder
	if vtt {
		b.WriteString("WEBVTT\n\n")
	}
	for i, s := range segs {
		if !vtt {
			fmt.Fprintf(&b, "%d\n", i+1)
		}
		fmt.Fprintf(&b, "%s --> %s\n%s\n\n", cueTime(s.Start, vtt), cueTime(s.End, vtt), strings.TrimSpace(s.Text))
	}
	return b.String()
}

func cueTime(seconds float64, vtt bool) string {
	ms := int64(math.Round(max(seconds, 0) * msPerSecond))
	sep := ","
	if vtt {
		sep = "."
	}
	return fmt.Sprintf("%02d:%02d:%02d%s%03d", ms/msPerHour, ms/msPerMinute%minutesPerHour, ms/msPerSecond%secondsPerMinute, sep, ms%msPerSecond)
}

const (
	msPerSecond      = 1000
	secondsPerMinute = 60
	minutesPerHour   = 60
	msPerMinute      = msPerSecond * secondsPerMinute
	msPerHour        = msPerMinute * minutesPerHour
)
