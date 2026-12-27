package api

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"github.com/vbcherepanov/silica/gateway/internal/sse"
	"io"
	"log/slog"
	"maps"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	contentTypeWAV = "audio/wav"
	contentTypePCM = "audio/pcm"
	// maxAudioChunkBytes bounds one audio_chunk read; an engine sentence is far below it.
	maxAudioChunkBytes = 16 << 20
	bytesPerSample     = 2
	wavHeaderBytes     = 44
	wavFormatPCM       = 1
	wavFmtChunkBytes   = 16
	wavUnknownLength   = 0xFFFFFFFF
	bitsPerSample      = 16
	monoChannels       = 1
)

type speechJob struct {
	req    *openai.SpeechRequest
	params openai.SpeechParams
	// stream and format are what the engine is asked for, decided from its capabilities.
	stream bool
	format string
	// ref is the voice-cloning sample (inline, uploaded or from a stored voice) with its sniffed container;
	// refText is its transcript. refPath is where the sample was copied for the engine.
	ref       []byte
	refFormat string
	refText   string
	refPath   string
	// voice is the voice name sent to the engine; a stored voice clears it.
	voice string
}

func (h *Handlers) speech(w http.ResponseWriter, r *http.Request) {
	serveModal(h, modalEndpoint[speechJob]{
		route: RouteSpeech, need: models.NeedTTS,
		parse:   h.parseSpeech,
		model:   func(j *speechJob) string { return j.req.Model },
		prepare: stageSpeech,
		exec:    execSpeech,
		cache:   h.gen.speechCacheSpec,
		replay:  replaySpeech,
	}, w, r)
}

func (h *Handlers) parseSpeech(r *http.Request) (*speechJob, *openai.Error) {
	req, upload, oerr := readSpeechRequest(r)
	if oerr != nil {
		return nil, oerr
	}
	p, oerr := req.Normalize()
	if oerr != nil {
		return nil, oerr
	}
	j := &speechJob{req: &req, params: p, voice: req.Voice, refText: strings.TrimSpace(req.ReferenceText)}
	if oerr := h.attachReference(r, j, upload); oerr != nil {
		return nil, oerr
	}
	return j, nil
}

// readSpeechRequest reads the JSON body, or the multipart form whose reference_audio part is the sample.
func readSpeechRequest(r *http.Request) (req openai.SpeechRequest, upload []byte, oerr *openai.Error) {
	if !isMultipart(r) {
		req, oerr = decodeBody[openai.SpeechRequest](r)
		return req, nil, oerr
	}
	f, oerr := readForm(r, formReferenceAudio)
	if oerr != nil {
		return req, nil, oerr
	}
	req = openai.SpeechRequest{
		Model: f.values["model"], Input: f.values["input"], Voice: f.values["voice"], ResponseFormat: f.values["response_format"],
		Language: f.values["language"], Instructions: f.values["instructions"], StreamFormat: f.values["stream_format"],
		ReferenceText: f.values[formVoiceText],
	}
	if v := f.values["speed"]; v != "" {
		speed, err := strconv.ParseFloat(v, 64)
		if err != nil {
			return req, nil, openai.BadRequest("speed", "speed must be a number")
		}
		req.Speed = &speed
	}
	return req, f.files[formReferenceAudio], nil
}

const formReferenceAudio = "reference_audio"

// attachReference decides where the voice-cloning sample comes from: an upload, inline data or a stored
// voice named in the voice field. Exactly one source is accepted.
func (h *Handlers) attachReference(r *http.Request, j *speechJob, upload []byte) *openai.Error {
	inline := j.req.ReferenceAudio
	switch {
	case upload != nil && inline != nil:
		return openai.BadRequest(formReferenceAudio, "send the sample either as a file part or as JSON, not both")
	case upload != nil:
		j.ref = upload
	case inline != nil:
		data, err := base64.StdEncoding.DecodeString(inline.Data)
		if err != nil || len(data) == 0 {
			return openai.BadRequest("reference_audio.data", "reference_audio.data must be non-empty base64")
		}
		j.ref = data
	}
	if j.ref != nil {
		format, err := media.SniffAudio(j.ref)
		if err != nil {
			return modalFailure(http.StatusUnsupportedMediaType, wire.CodeUnsupportedMedia, formReferenceAudio, "the sample is not a recognised audio container")
		}
		if inline != nil && inline.Format != "" && !media.FormatAllowed(format, []string{inline.Format}) {
			return openai.BadRequest("reference_audio.format", "the sample is %s, not %s", format, inline.Format)
		}
		j.refFormat = format
		return nil
	}
	return h.attachStoredVoice(r, j)
}

func (h *Handlers) attachStoredVoice(r *http.Request, j *speechJob) *openai.Error {
	if j.voice == "" || h.voices.Store == nil {
		return nil
	}
	v, ok := h.voices.Store.Resolve(TokenIDOf(r.Context()), j.voice)
	if !ok {
		return nil // a built-in voice of the model, checked against its list later
	}
	data, err := h.voices.Store.Read(v)
	if err != nil {
		return ToError(err)
	}
	j.ref, j.refFormat, j.voice = data, v.Format, ""
	if j.refText == "" {
		j.refText = v.ReferenceText
	}
	return nil
}

// stageSpeech enforces the TTS limits, decides how the engine is asked (streamed PCM when the model streams;
// the gateway adds a WAV header of unknown length itself, else one finished file) and copies a cloning
// sample into the engine's media directory.
func stageSpeech(j *speechJob, l *models.Lease) (func(), error) {
	caps, err := engineCaps(l, func(c *wire.Capabilities) *wire.TTSCaps { return c.TTS })
	if err != nil {
		return nil, err
	}
	if err := checkSpeechLimits(j, caps); err != nil {
		return nil, err
	}
	j.stream = caps.Streaming && slices.Contains(caps.Formats, wire.FormatPCM16)
	j.format = wire.FormatPCM16
	if !j.stream && !j.params.PCM && !j.params.SSE {
		j.format = wire.FormatWAV
	}
	if !slices.Contains(caps.Formats, j.format) {
		return nil, modalFailure(http.StatusBadRequest, openai.CodeUnsupportedFormat, "response_format", "this model cannot produce the requested format")
	}
	if l.Client == nil {
		return nil, nil // the preflight check against the probed capabilities stops here
	}
	if l.Client.Media() == nil {
		return nil, errNoMediaDir
	}
	if j.ref == nil {
		return nil, nil
	}
	f, err := l.Client.Media().Put(j.ref, j.refFormat)
	if err != nil {
		return nil, err
	}
	j.refPath = f.Path
	return f.Remove, nil
}

func checkSpeechLimits(j *speechJob, caps *wire.TTSCaps) error {
	switch {
	case caps.MaxInputChars > 0 && len([]rune(j.req.Input)) > caps.MaxInputChars:
		return modalFailure(http.StatusBadRequest, wire.CodeInputTooLong, "input", "input is longer than the %d characters the model accepts", caps.MaxInputChars)
	case j.req.Instructions != "" && !caps.Instructions:
		return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, "instructions", "this model does not take instructions")
	case j.req.Language != "" && len(caps.Languages) > 0 && languageKey(caps.Languages, j.req.Language) == "":
		return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedLanguage, "language", "language %q is not supported by this model; it speaks %s", j.req.Language, strings.Join(caps.Languages, ", "))
	case j.req.Speed != nil && len(caps.SpeedRange) == 2 && (*j.req.Speed < caps.SpeedRange[0] || *j.req.Speed > caps.SpeedRange[1]):
		return openai.BadRequest("speed", "speed must be between %v and %v for this model", caps.SpeedRange[0], caps.SpeedRange[1])
	}
	if j.ref != nil {
		return checkCloning(j, caps)
	}
	if err := matchVoiceToLanguage(j, caps); err != nil {
		return err
	}
	if vc := caps.VoiceCloning; vc != nil && vc.ReferenceRequired {
		return openai.BadRequest(formReferenceAudio, "this model clones a voice from a sample on every request: send reference_audio or the name of a stored voice")
	}
	if j.voice != "" && len(caps.Voices) > 0 && !slices.Contains(caps.Voices, j.voice) {
		return modalFailure(http.StatusBadRequest, wire.CodeUnknownVoice, "voice", "voice %q is not available; use one of %v", j.voice, caps.Voices)
	}
	return nil
}

// checkCloning applies capabilities.tts.voice_cloning to the sample of the request.
func checkCloning(j *speechJob, caps *wire.TTSCaps) error {
	vc := caps.VoiceCloning
	if vc == nil {
		return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedFeature, formReferenceAudio, "this model cannot clone a voice")
	}
	size := int64(len(j.ref))
	secs, known := media.AudioSeconds(j.ref, j.refFormat)
	switch {
	case len(vc.Formats) > 0 && !media.FormatAllowed(j.refFormat, vc.Formats):
		return modalFailure(http.StatusUnsupportedMediaType, wire.CodeUnsupportedMedia, formReferenceAudio, "the %s sample is not accepted; use %s", j.refFormat, strings.Join(vc.Formats, ", "))
	case vc.MaxBytes > 0 && size > vc.MaxBytes:
		return modalFailure(http.StatusRequestEntityTooLarge, wire.CodeAudioTooLarge, formReferenceAudio, "the sample is %d bytes, the model accepts at most %d", size, vc.MaxBytes)
	case known && vc.MaxSeconds > 0 && secs > vc.MaxSeconds:
		return modalFailure(http.StatusBadRequest, wire.CodeAudioTooLong, formReferenceAudio, "the sample is %.1f s, the model accepts at most %.1f s", secs, vc.MaxSeconds)
	case known && secs < vc.MinSeconds:
		return modalFailure(http.StatusBadRequest, wire.CodeInvalidMedia, formReferenceAudio, "the sample is %.1f s, the model needs at least %.1f s", secs, vc.MinSeconds)
	case vc.ReferenceText == wire.RefTextRequired && j.refText == "":
		return openai.BadRequest(formVoiceText, "this model needs the transcript of the sample in reference_text")
	case j.voice != "" && !vc.ReferenceRequired:
		return openai.BadRequest("voice", "send a voice or a reference sample, not both")
	}
	if vc.ReferenceText == wire.RefTextIgnored {
		j.refText = ""
	}
	return nil
}

func execSpeech(w http.ResponseWriter, run *ModalRun, j *speechJob) (Units, error) {
	sp, err := run.Client().Speak(run.Context(), wire.Speak{
		Text: j.req.Input, Voice: j.voice, Speed: j.req.Speed, Language: j.req.Language, Stream: j.stream, Format: j.format,
		Instruct: j.req.Instructions, ReferenceAudio: j.refPath, ReferenceText: j.refText,
	})
	if err != nil {
		return Units{}, err
	}
	defer sp.Close()
	out := &speechOutput{w: w, dir: run.Client().Media(), log: run.g.log, wav: !j.params.PCM && !j.params.SSE, sse: j.params.SSE,
		engineWAV: j.format == wire.FormatWAV, capture: newPCMCapture(run.BeginStore()),
		onAudio: func() { run.FirstOutput(); run.Touch() }}
	defer out.cleanup()
	defer out.capture.abort()
	end, err := out.pump(run.Context(), sp)
	if err != nil {
		if out.sw != nil {
			// the stream is already open: tell the client inside it instead of cutting the connection
			_ = sse.Data(out.sw, openai.ErrorBody{Error: *ToError(err)}) // the client may be gone; the run records the failure
			return Units{}, &reportedError{err: err}
		}
		return Units{}, err
	}
	if out.sse {
		if err := out.done(end); err != nil {
			return Units{}, err
		}
	}
	units := Units{Items: 1, Chars: end.Chars, AudioOutSeconds: end.DurationS}
	out.capture.commit(run, modalInfo{Units: units, Rate: out.rate})
	return units, nil
}

// speechOutput turns the engine's audio frames into the HTTP response.
type speechOutput struct {
	w   http.ResponseWriter
	dir *media.Dir
	log *slog.Logger
	wav bool
	// sse sends base64 deltas as server-sent events; sw is the open stream.
	sse bool
	sw  *sse.Writer
	// onAudio runs after every piece of audio that went out; the first call is the time to first audio.
	onAudio func()
	// engineWAV is true when the engine returns a WAV file; false when it returns raw PCM16.
	engineWAV bool
	// capture receives the raw PCM16 of the answer for the response cache; nil when it is not stored.
	capture *pcmCapture

	path    string
	file    *os.File
	rate    int
	written int64
	began   bool
}

func (o *speechOutput) pump(ctx context.Context, sp *engine.Speech) (wire.AudioEnd, error) {
	for {
		select {
		case ev, ok := <-sp.C:
			if !ok {
				if err := sp.Err(); err != nil {
					return wire.AudioEnd{}, err
				}
				return wire.AudioEnd{}, fmt.Errorf("%w: the speech ended without audio_end", engine.ErrUnexpectedReply)
			}
			end, done, err := o.handle(ev)
			if err != nil || done {
				return end, err
			}
		case <-ctx.Done():
			return wire.AudioEnd{}, context.Cause(ctx)
		}
	}
}

// done closes an SSE stream with the audio format and the usage.
func (o *speechOutput) done(end wire.AudioEnd) error {
	if err := o.emit(nil, 0); err != nil {
		return err
	}
	return sse.Data(o.sw, openai.SpeechDone{
		Type: openai.SpeechDoneEvent, SampleRate: o.rate, Channels: monoChannels, SampleFormat: openai.SpeechSampleFormat,
		Usage: openai.SpeechUsage{InputCharacters: end.Chars, AudioSeconds: end.DurationS, AudioBytes: o.written},
	})
}

func (o *speechOutput) handle(ev wire.Event) (wire.AudioEnd, bool, error) {
	switch e := ev.(type) {
	case wire.AudioStart:
		return wire.AudioEnd{}, false, o.start(e)
	case wire.AudioChunk:
		return wire.AudioEnd{}, false, o.chunk(e)
	case wire.AudioEnd:
		return e, true, o.finish(e)
	}
	return wire.AudioEnd{}, false, fmt.Errorf("%w: %T in a speech reply", engine.ErrUnexpectedReply, ev)
}

func (o *speechOutput) start(e wire.AudioStart) error {
	if e.SampleFormat != "pcm_s16le" || e.Channels != monoChannels || e.SampleRate < 1 {
		return fmt.Errorf("%w: audio_start %s/%d channels/%d Hz", engine.ErrUnexpectedReply, e.SampleFormat, e.Channels, e.SampleRate)
	}
	f, err := o.dir.Open(e.Path)
	if err != nil {
		return err
	}
	o.path, o.file, o.rate = e.Path, f, e.SampleRate
	return nil
}

func (o *speechOutput) chunk(e wire.AudioChunk) error {
	if o.file == nil || e.Offset != o.written || e.Length < 0 || e.Length > maxAudioChunkBytes {
		return fmt.Errorf("%w: audio_chunk out of order or out of bounds", engine.ErrUnexpectedReply)
	}
	buf := make([]byte, e.Length)
	if _, err := o.file.ReadAt(buf, e.Offset); err != nil && (!errors.Is(err, io.EOF) || len(buf) != 0) {
		return fmt.Errorf("%w: reading an audio chunk: %w", engine.ErrUnexpectedReply, err)
	}
	o.written += e.Length
	o.capture.write(buf)
	return o.emit(buf, 0)
}

// finish writes what a non-streamed reply carries (the whole file) and checks the totals of a streamed one.
func (o *speechOutput) finish(e wire.AudioEnd) error {
	if o.file == nil {
		f, err := o.dir.Open(e.Path)
		if err != nil {
			return err
		}
		o.path, o.file, o.rate = e.Path, f, e.SampleRate
		if e.Bytes < 0 || e.Bytes > maxAudioFileBytes {
			return fmt.Errorf("%w: audio_end size", engine.ErrUnexpectedReply)
		}
		buf := make([]byte, e.Bytes)
		if _, err := io.ReadFull(f, buf); err != nil {
			return fmt.Errorf("%w: reading the audio file: %w", engine.ErrUnexpectedReply, err)
		}
		o.written = e.Bytes
		o.capturePCM(buf)
		return o.emit(buf, e.Bytes)
	}
	if o.written != e.Bytes {
		return fmt.Errorf("%w: streamed %d bytes, audio_end says %d", engine.ErrUnexpectedReply, o.written, e.Bytes)
	}
	if !o.began {
		return o.emit(nil, 0)
	}
	return nil
}

// maxAudioFileBytes bounds a non-streamed reply: one request of text-to-speech is a few minutes of audio.
const maxAudioFileBytes = 512 << 20

// emit sends bytes; the first call sends the headers. total is the full body length when known (a
// finished file), 0 when the body is open-ended.
func (o *speechOutput) emit(data []byte, total int64) error {
	if o.sse {
		return o.emitSSE(data)
	}
	if !o.began {
		o.began = true
		h := o.w.Header()
		o.audioHeaders(h)
		switch {
		case o.wav:
			h.Set("Content-Type", contentTypeWAV)
		default:
			h.Set("Content-Type", contentTypePCM)
		}
		if total > 0 {
			h.Set("Content-Length", strconv.FormatInt(total, 10))
		}
		o.w.WriteHeader(http.StatusOK)
		if o.wav && total == 0 {
			if _, err := o.w.Write(streamingWAVHeader(o.rate)); err != nil {
				return err
			}
		}
	}
	if len(data) == 0 {
		return nil
	}
	if _, err := o.w.Write(data); err != nil {
		return err
	}
	if total == 0 {
		if err := http.NewResponseController(o.w).Flush(); err != nil {
			return err
		}
	}
	o.onAudio()
	return nil
}

// Headers that describe the raw audio of a response, whatever the container.
const (
	headerSampleRate   = "X-Audio-Sample-Rate"
	headerChannels     = "X-Audio-Channels"
	headerSampleFormat = "X-Audio-Sample-Format"
)

func (o *speechOutput) audioHeaders(h http.Header) { setAudioHeaders(h, o.rate) }

func setAudioHeaders(h http.Header, rate int) {
	h.Set(headerSampleRate, strconv.Itoa(rate))
	h.Set(headerChannels, strconv.Itoa(monoChannels))
	h.Set(headerSampleFormat, openai.SpeechSampleFormat)
}

func (o *speechOutput) emitSSE(data []byte) error {
	if !o.began {
		o.began = true
		o.audioHeaders(o.w.Header())
		o.sw = sse.New(o.w)
	}
	if len(data) == 0 {
		return nil
	}
	if err := sse.Data(o.sw, openai.SpeechDelta{Type: openai.SpeechDeltaEvent, Audio: base64.StdEncoding.EncodeToString(data)}); err != nil {
		return err
	}
	o.onAudio()
	return nil
}

func (o *speechOutput) cleanup() {
	if o.file != nil {
		_ = o.file.Close() // read-only handle: nothing is lost by a failed close
	}
	if o.path != "" {
		if err := o.dir.Discard(o.path); err != nil {
			o.log.Warn("remove speech file", slog.String("error", err.Error()))
		}
	}
}

// streamingWAVHeader is a 44-byte header of a mono 16-bit PCM WAV whose length is not known yet; players
// read to the end of the stream.
func streamingWAVHeader(rate int) []byte {
	h := make([]byte, wavHeaderBytes)
	copy(h[0:], "RIFF")
	binary.LittleEndian.PutUint32(h[4:], wavUnknownLength)
	copy(h[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(h[16:], wavFmtChunkBytes)
	binary.LittleEndian.PutUint16(h[20:], wavFormatPCM)
	binary.LittleEndian.PutUint16(h[22:], monoChannels)
	binary.LittleEndian.PutUint32(h[24:], uint32(rate))
	binary.LittleEndian.PutUint32(h[28:], uint32(rate*monoChannels*bytesPerSample))
	binary.LittleEndian.PutUint16(h[32:], monoChannels*bytesPerSample)
	binary.LittleEndian.PutUint16(h[34:], bitsPerSample)
	copy(h[36:], "data")
	binary.LittleEndian.PutUint32(h[40:], wavUnknownLength)
	return h
}

// languageKey finds lang among codes ignoring case and the region (en-US matches en); it returns the code as
// the model lists it, or "" when the model does not list it.
func languageKey(codes []string, lang string) string {
	norm := func(c string) string { return strings.ToLower(strings.ReplaceAll(c, "_", "-")) }
	want := norm(lang)
	for _, c := range codes {
		if norm(c) == want {
			return c
		}
	}
	primary, _, _ := strings.Cut(want, "-")
	for _, c := range codes {
		if norm(c) == primary {
			return c
		}
	}
	return ""
}

// matchVoiceToLanguage uses capabilities.tts.voices_by_language: with only a language the first voice of that
// language is chosen (otherwise the engine would read the text with its default voice); a voice that belongs to
// other languages only contradicts the language and is refused.
func matchVoiceToLanguage(j *speechJob, caps *wire.TTSCaps) error {
	lang := j.req.Language
	if lang == "" || len(caps.VoicesByLanguage) == 0 {
		return nil
	}
	key := languageKey(slices.Collect(maps.Keys(caps.VoicesByLanguage)), lang)
	if j.voice == "" {
		if voices := caps.VoicesByLanguage[key]; len(voices) > 0 {
			j.voice = voices[0]
		}
		return nil
	}
	if key != "" && slices.Contains(caps.VoicesByLanguage[key], j.voice) {
		return nil
	}
	var owners []string
	for code, voices := range caps.VoicesByLanguage {
		if slices.Contains(voices, j.voice) {
			owners = append(owners, code)
		}
	}
	if len(owners) == 0 {
		return nil // a voice the model does not tie to a language
	}
	slices.Sort(owners)
	return modalFailure(http.StatusBadRequest, wire.CodeUnsupportedLanguage, "voice", "voice %q speaks %s, not %s", j.voice, strings.Join(owners, ", "), lang)
}
