package enginetest

import (
	"bytes"
	"cmp"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	defaultEmbedDims   = 4
	tokensPerInput     = 3
	fakeDurationS      = 3.5
	defaultSampleRate  = 24000
	defaultChunkBytes  = 960
	fakeScoreModulus   = 100
	fakeScoreMultipler = 37
	wavHeader          = 44
)

// ModalScript scripts the non-chat ops of a fake engine.
type ModalScript struct {
	// Reject answers an op with an error frame instead of a result.
	Reject func(op string) *wire.ErrorEvent
	// Hang keeps an op running until it is cancelled; the engine then answers cancelled.
	Hang func(op string) bool
	// Scores overrides the rerank scores.
	Scores []float64
	// Transcript overrides the transcript text.
	Transcript string
	// Chunks is the PCM a speak op synthesises, one audio chunk each; default is two chunks of silence.
	Chunks [][]byte
	// FailAfterChunks makes a streamed speak end with an error frame after that many chunks (0 = never).
	FailAfterChunks int
	// ChunkDelay pauses before every chunk of a streamed speak.
	ChunkDelay time.Duration
	// BadPath makes a streamed speak, an image generation or a separation report a path outside the media directory
	// (the last stream of a separation).
	BadPath string
	// SeparatedPCM is the PCM16 of each stream a separate op writes; default is two streams of SeparatedDefaultBytes.
	SeparatedPCM [][]byte
	// Overlap overrides the overlap verdict of a separate op; default is an overlap over the whole audio.
	Overlap *wire.Overlap
	// SeparatedBytesDelta is added to the size a separate op announces for every stream.
	SeparatedBytesDelta int64
}

// Constants of the separate op of the fake engine.
const (
	// SeparatedSampleRate is the rate of the streams the fake separation engine writes.
	SeparatedSampleRate = 16000
	// SeparatedDefaultBytes is the PCM size of a default stream.
	SeparatedDefaultBytes = 1600
	fakeSeparationGain    = 0.5
)

// SeparatedWAV is the file a fake separation engine writes for a stream: a WAV header and the PCM.
func SeparatedWAV(pcm []byte) []byte {
	return append(wavHeaderFor(len(pcm), SeparatedSampleRate), pcm...)
}

// DefaultSeparatedPCM is the PCM of the stream of a speaker when the script gives none.
func DefaultSeparatedPCM(speaker int) []byte {
	return bytes.Repeat([]byte{byte(speaker + 1), 0}, SeparatedDefaultBytes/2)
}

// MediaFile is a file the engine found in its media directory when an op named it.
type MediaFile struct {
	Path string
	Data []byte
	Mode os.FileMode
}

type embeddingsFrame struct {
	Ev string `json:"ev"`
	wire.Embeddings
}

type scoresFrame struct {
	Ev string `json:"ev"`
	wire.Scores
}

type transcriptFrame struct {
	Ev string `json:"ev"`
	wire.Transcript
}

type audioStartFrame struct {
	Ev string `json:"ev"`
	wire.AudioStart
}

type audioChunkFrame struct {
	Ev string `json:"ev"`
	wire.AudioChunk
}

type audioEndFrame struct {
	Ev string `json:"ev"`
	wire.AudioEnd
}

type separatedFrame struct {
	Ev string `json:"ev"`
	wire.Separated
}

type cancelledFrame struct {
	Ev string `json:"ev"`
	wire.Cancelled
}

// ImageOps returns the generate_image ops received so far.
func (e *Engine) ImageOps() []wire.GenerateImage {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]wire.GenerateImage(nil), e.imageOps...)
}

type imageProgressFrame struct {
	Ev string `json:"ev"`
	wire.ImageProgress
}

type imagesFrame struct {
	Ev string `json:"ev"`
	wire.Images
}

const (
	fakeImageSide  = 16
	fakeImageSteps = 2
)

func (e *Engine) generateImage(op wire.GenerateImage) {
	e.mu.Lock()
	e.imageOps = append(e.imageOps, op)
	e.mu.Unlock()
	go func() {
		cancel := e.beginOp(op.ID)
		defer e.endOp(op.ID)
		if e.gate(wire.OpGenerateImage, op.ID, cancel) {
			return
		}
		w, h, steps, n := cmp.Or(op.Width, fakeImageSide), cmp.Or(op.Height, fakeImageSide), cmp.Or(op.Steps, fakeImageSteps), max(op.N, 1)
		var seed int64 = 7
		if op.Seed != nil {
			seed = *op.Seed
		}
		var files []wire.ImageFile
		for i := range n {
			for s := 1; s <= steps; s++ {
				select {
				case <-cancel:
					e.send(cancelledFrame{Ev: wire.EvCancelled, Cancelled: wire.Cancelled{ID: op.ID}})
					return
				default:
				}
				e.send(imageProgressFrame{Ev: wire.EvImageProgress, ImageProgress: wire.ImageProgress{ID: op.ID, Image: i, Step: s, Steps: steps}})
			}
			var buf bytes.Buffer
			if err := pngEncode(&buf, w, h); err != nil {
				e.send(errorFrame{Ev: wire.EvError, ErrorEvent: wire.ErrorEvent{ID: op.ID, Code: wire.CodeInternal, Status: 500, Message: err.Error()}})
				return
			}
			path, err := e.writeOutput(buf.Bytes(), "png")
			if err != nil {
				e.send(errorFrame{Ev: wire.EvError, ErrorEvent: wire.ErrorEvent{ID: op.ID, Code: wire.CodeInternal, Status: 500, Message: err.Error()}})
				return
			}
			if bad := e.b.Modal.BadPath; bad != "" {
				path = bad
			}
			files = append(files, wire.ImageFile{Path: path, Width: w, Height: h, Seed: seed + int64(i), Bytes: int64(buf.Len())})
		}
		e.send(imagesFrame{Ev: wire.EvImages, Images: wire.Images{ID: op.ID, Images: files}})
	}()
}

func pngEncode(w *bytes.Buffer, width, height int) error {
	return png.Encode(w, image.NewGray(image.Rect(0, 0, width, height)))
}

// Embeds returns the embed ops received so far.
func (e *Engine) Embeds() []wire.Embed {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]wire.Embed(nil), e.embeds...)
}

// Reranks returns the rerank ops received so far.
func (e *Engine) Reranks() []wire.Rerank {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]wire.Rerank(nil), e.reranks...)
}

// Transcribes returns the transcribe ops received so far.
func (e *Engine) Transcribes() []wire.Transcribe {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]wire.Transcribe(nil), e.transcribes...)
}

// Speaks returns the speak ops received so far.
func (e *Engine) Speaks() []wire.Speak {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]wire.Speak(nil), e.speaks...)
}

// Media returns the files named by ops so far, as the engine saw them.
func (e *Engine) Media() []MediaFile {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]MediaFile(nil), e.media...)
}

// readMedia opens a file the way the real engine must: O_NOFOLLOW, a regular file whose real path lies
// directly inside the media directory.
func (e *Engine) readMedia(path string) (MediaFile, *wire.ErrorEvent) {
	bad := func(format string, args ...any) (MediaFile, *wire.ErrorEvent) {
		return MediaFile{}, &wire.ErrorEvent{Code: wire.CodeInvalidRequest, Status: 400, Message: fmt.Sprintf(format, args...)}
	}
	if e.Spec.MediaDir == "" {
		return bad("no media directory")
	}
	resolved, err := filepath.EvalSymlinks(filepath.Dir(path))
	if err != nil || resolved != e.Spec.MediaDir {
		return bad("path %q is outside the media directory", path)
	}
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW, 0)
	if err != nil {
		return bad("cannot open %q: %v", path, err)
	}
	defer func() { _ = f.Close() }() // test double: read-only handle
	st, err := f.Stat()
	if err != nil || !st.Mode().IsRegular() {
		return bad("%q is not a regular file", path)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return bad("cannot read %q", path)
	}
	mf := MediaFile{Path: path, Data: data, Mode: st.Mode().Perm()}
	e.mu.Lock()
	e.media = append(e.media, mf)
	e.mu.Unlock()
	return mf, nil
}

// imagePaths lists the paths of the image parts of a generate request's messages.
func imagePaths(messages json.RawMessage) []string {
	var msgs []struct {
		Content json.RawMessage `json:"content"`
	}
	if json.Unmarshal(messages, &msgs) != nil {
		return nil
	}
	var out []string
	for _, m := range msgs {
		var parts []struct {
			Type string `json:"type"`
			Path string `json:"path"`
		}
		if json.Unmarshal(m.Content, &parts) != nil {
			continue
		}
		for _, p := range parts {
			if p.Type == "image" {
				out = append(out, p.Path)
			}
		}
	}
	return out
}

// beginOp registers an op for cancellation; the returned channel closes on cancel.
func (e *Engine) beginOp(id string) chan struct{} {
	c := make(chan struct{})
	e.mu.Lock()
	e.seqs[id] = c
	e.mu.Unlock()
	e.active.Add(1)
	return c
}

func (e *Engine) endOp(id string) {
	e.mu.Lock()
	delete(e.seqs, id)
	e.mu.Unlock()
	e.active.Add(-1)
}

// gate applies the script's Reject and Hang; it reports whether the op is already answered.
func (e *Engine) gate(op, id string, cancel <-chan struct{}) bool {
	if r := e.b.Modal.Reject; r != nil {
		if rej := r(op); rej != nil {
			out := *rej
			out.ID = id
			e.send(errorFrame{Ev: wire.EvError, ErrorEvent: out})
			return true
		}
	}
	if h := e.b.Modal.Hang; h != nil && h(op) {
		<-cancel
		e.send(cancelledFrame{Ev: wire.EvCancelled, Cancelled: wire.Cancelled{ID: id}})
		return true
	}
	return false
}

func (e *Engine) embed(op wire.Embed) {
	e.mu.Lock()
	e.embeds = append(e.embeds, op)
	e.mu.Unlock()
	go func() {
		cancel := e.beginOp(op.ID)
		defer e.endOp(op.ID)
		if e.gate(wire.OpEmbed, op.ID, cancel) {
			return
		}
		dims := op.Dimensions
		if dims == 0 {
			dims = defaultEmbedDims
			if c := e.b.ModelInfo.Capabilities; c != nil && c.Embedding != nil && c.Embedding.Dimensions > 0 {
				dims = c.Embedding.Dimensions
			}
		}
		count := len(op.Input) + len(op.Items)
		raw := make([]byte, 0, count*dims*4)
		for i := range count {
			for j := range dims {
				raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(float32(i)+float32(j)/8))
			}
		}
		e.send(embeddingsFrame{Ev: wire.EvEmbeddings, Embeddings: wire.Embeddings{
			ID: op.ID, Count: count, Dimensions: dims, Encoding: wire.EmbeddingEncoding,
			Data: base64.StdEncoding.EncodeToString(raw), Usage: wire.Usage{PromptTokens: count * tokensPerInput},
		}})
	}()
}

func (e *Engine) rerank(op wire.Rerank) {
	e.mu.Lock()
	e.reranks = append(e.reranks, op)
	e.mu.Unlock()
	go func() {
		cancel := e.beginOp(op.ID)
		defer e.endOp(op.ID)
		if e.gate(wire.OpRerank, op.ID, cancel) {
			return
		}
		scores := e.b.Modal.Scores
		if scores == nil {
			scores = make([]float64, len(op.Documents))
			for i, d := range op.Documents {
				scores[i] = float64(len(d)*fakeScoreMultipler%fakeScoreModulus) / fakeScoreModulus
			}
		}
		e.send(scoresFrame{Ev: wire.EvScores, Scores: wire.Scores{ID: op.ID, Scores: scores, Usage: wire.Usage{PromptTokens: len(op.Documents) * tokensPerInput}}})
	}()
}

func (e *Engine) transcribe(op wire.Transcribe) {
	e.mu.Lock()
	e.transcribes = append(e.transcribes, op)
	e.mu.Unlock()
	go func() {
		cancel := e.beginOp(op.ID)
		defer e.endOp(op.ID)
		if e.gate(wire.OpTranscribe, op.ID, cancel) {
			return
		}
		mf, rej := e.readMedia(op.Path)
		if rej != nil {
			rej.ID = op.ID
			e.send(errorFrame{Ev: wire.EvError, ErrorEvent: *rej})
			return
		}
		text := e.b.Modal.Transcript
		if text == "" {
			text = fmt.Sprintf("transcript of %d bytes", len(mf.Data))
		}
		lang := "en"
		tr := wire.Transcript{ID: op.ID, Text: text, Language: &lang, DurationS: fakeDurationS, Segments: []wire.Segment{}}
		if op.Timestamps || op.WordTimestamps {
			tr.Segments = []wire.Segment{{Start: 0, End: fakeDurationS, Text: text}}
		}
		if op.WordTimestamps {
			tr.Segments[0].Words = []wire.Word{{Start: 0, End: 1, Text: "hello"}, {Start: 1, End: fakeDurationS, Text: "world"}}
		}
		e.send(transcriptFrame{Ev: wire.EvTranscript, Transcript: tr})
	}()
}

func (e *Engine) separate(op wire.Separate) {
	e.mu.Lock()
	e.separates = append(e.separates, op)
	e.mu.Unlock()
	go func() {
		cancel := e.beginOp(op.ID)
		defer e.endOp(op.ID)
		if e.gate(wire.OpSeparate, op.ID, cancel) {
			return
		}
		if _, rej := e.readMedia(op.Path); rej != nil {
			rej.ID = op.ID
			e.send(errorFrame{Ev: wire.EvError, ErrorEvent: *rej})
			return
		}
		pcms := e.b.Modal.SeparatedPCM
		if pcms == nil {
			pcms = [][]byte{DefaultSeparatedPCM(0), DefaultSeparatedPCM(1)}
		}
		res := wire.Separated{
			ID: op.ID, SampleRate: SeparatedSampleRate, Format: wire.FormatWAV, Gain: fakeSeparationGain,
			Overlap: wire.Overlap{Basis: "stream_correlation", Segments: []wire.OverlapSegment{{Start: 0, End: fakeDurationS}}, OverlapSeconds: fakeDurationS, BothActiveSeconds: fakeDurationS},
		}
		detected, corr := true, 0.02
		res.Overlap.Detected, res.Overlap.MedianCorrelation = &detected, &corr
		if o := e.b.Modal.Overlap; o != nil {
			res.Overlap = *o
		}
		res.DurationS = float64(len(pcms[0])) / 2 / SeparatedSampleRate
		res.Usage.AudioSeconds = res.DurationS
		for i, pcm := range pcms {
			file := SeparatedWAV(pcm)
			path := e.b.Modal.BadPath
			if path == "" || i != len(pcms)-1 {
				var err error
				if path, err = e.writeOutput(file, "wav"); err != nil {
					e.send(errorFrame{Ev: wire.EvError, ErrorEvent: wire.ErrorEvent{ID: op.ID, Code: wire.CodeInternal, Status: 500, Message: err.Error()}})
					return
				}
			}
			res.Sources = append(res.Sources, wire.SeparatedSource{
				Speaker: i, Path: path, Samples: int64(len(pcm) / 2), Bytes: int64(len(file)) + e.b.Modal.SeparatedBytesDelta,
				RMS: 0.1, ActiveSeconds: res.DurationS,
			})
		}
		e.send(separatedFrame{Ev: wire.EvSeparated, Separated: res})
	}()
}

// Separates returns the separate ops received so far.
func (e *Engine) Separates() []wire.Separate {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]wire.Separate(nil), e.separates...)
}

func (e *Engine) speak(op wire.Speak) {
	e.mu.Lock()
	e.speaks = append(e.speaks, op)
	e.mu.Unlock()
	go func() {
		cancel := e.beginOp(op.ID)
		defer e.endOp(op.ID)
		if e.gate(wire.OpSpeak, op.ID, cancel) {
			return
		}
		if op.ReferenceAudio != "" {
			if _, rej := e.readMedia(op.ReferenceAudio); rej != nil {
				rej.ID = op.ID
				e.send(errorFrame{Ev: wire.EvError, ErrorEvent: *rej})
				return
			}
		}
		chunks := e.b.Modal.Chunks
		if chunks == nil {
			chunks = [][]byte{make([]byte, defaultChunkBytes), make([]byte, defaultChunkBytes)}
		}
		if op.Stream {
			e.speakStream(op, chunks, cancel)
			return
		}
		e.speakWhole(op, chunks)
	}()
}

func (e *Engine) speakWhole(op wire.Speak, chunks [][]byte) {
	var pcm []byte
	for _, c := range chunks {
		pcm = append(pcm, c...)
	}
	body, ext := pcm, "pcm"
	if op.Format == wire.FormatWAV {
		body, ext = append(wavHeaderFor(len(pcm), defaultSampleRate), pcm...), "wav"
	}
	path, err := e.writeOutput(body, ext)
	if err != nil {
		e.send(errorFrame{Ev: wire.EvError, ErrorEvent: wire.ErrorEvent{ID: op.ID, Code: wire.CodeInternal, Status: 500, Message: err.Error()}})
		return
	}
	e.send(audioEndFrame{Ev: wire.EvAudioEnd, AudioEnd: wire.AudioEnd{
		ID: op.ID, Path: path, Format: op.Format, SampleRate: defaultSampleRate, Samples: int64(len(pcm) / 2), Bytes: int64(len(body)),
		DurationS: float64(len(pcm)/2) / defaultSampleRate, Chars: len(op.Text),
	}})
}

func (e *Engine) speakStream(op wire.Speak, chunks [][]byte, cancel <-chan struct{}) {
	path, err := e.writeOutput(nil, "pcm")
	if err != nil {
		e.send(errorFrame{Ev: wire.EvError, ErrorEvent: wire.ErrorEvent{ID: op.ID, Code: wire.CodeInternal, Status: 500, Message: err.Error()}})
		return
	}
	reported := path
	if e.b.Modal.BadPath != "" {
		reported = e.b.Modal.BadPath
	}
	e.send(audioStartFrame{Ev: wire.EvAudioStart, AudioStart: wire.AudioStart{ID: op.ID, Path: reported, SampleRate: defaultSampleRate, Channels: 1, SampleFormat: "pcm_s16le"}})
	var offset int64
	for i, c := range chunks {
		if f := e.b.Modal.FailAfterChunks; f > 0 && i == f {
			e.send(errorFrame{Ev: wire.EvError, ErrorEvent: wire.ErrorEvent{ID: op.ID, Code: wire.CodeInternal, Status: 500, Message: "synthesis failed"}})
			return
		}
		if d := e.b.Modal.ChunkDelay; d > 0 {
			select {
			case <-cancel:
			case <-time.After(d):
			}
		}
		select {
		case <-cancel:
			e.send(cancelledFrame{Ev: wire.EvCancelled, Cancelled: wire.Cancelled{ID: op.ID}})
			_ = os.Remove(path) // the engine removes the files of a request it cancelled
			return
		default:
		}
		if err := appendFile(path, c); err != nil {
			return
		}
		e.send(audioChunkFrame{Ev: wire.EvAudioChunk, AudioChunk: wire.AudioChunk{ID: op.ID, Seq: i, Offset: offset, Length: int64(len(c)), Samples: len(c) / 2}})
		offset += int64(len(c))
	}
	e.send(audioEndFrame{Ev: wire.EvAudioEnd, AudioEnd: wire.AudioEnd{
		ID: op.ID, Path: reported, Format: wire.FormatPCM16, SampleRate: defaultSampleRate, Samples: offset / 2, Bytes: offset,
		DurationS: float64(offset/2) / defaultSampleRate, Chars: len(op.Text),
	}})
}

func (e *Engine) writeOutput(data []byte, ext string) (string, error) {
	n := e.outSeq.Add(1)
	path := filepath.Join(e.Spec.MediaDir, fmt.Sprintf("out-%d.%s", n, ext))
	if err := os.WriteFile(path, data, 0o600); err != nil {
		return "", err
	}
	return path, nil
}

func appendFile(path string, data []byte) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND, 0o600)
	if err != nil {
		return err
	}
	_, werr := f.Write(data)
	cerr := f.Close()
	if werr != nil {
		return werr
	}
	return cerr
}

func wavHeaderFor(dataLen, rate int) []byte {
	h := make([]byte, wavHeader)
	copy(h[0:], "RIFF")
	binary.LittleEndian.PutUint32(h[4:], uint32(wavHeader-8+dataLen))
	copy(h[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(h[16:], 16)
	binary.LittleEndian.PutUint16(h[20:], 1)
	binary.LittleEndian.PutUint16(h[22:], 1)
	binary.LittleEndian.PutUint32(h[24:], uint32(rate))
	binary.LittleEndian.PutUint32(h[28:], uint32(rate*2))
	binary.LittleEndian.PutUint16(h[32:], 2)
	binary.LittleEndian.PutUint16(h[34:], 16)
	copy(h[36:], "data")
	binary.LittleEndian.PutUint32(h[40:], uint32(dataLen))
	return h
}

// Cancelled reports whether the engine received a cancel for an op id.
func (e *Engine) Cancelled(op string) bool {
	for _, id := range e.Cancels() {
		if strings.HasPrefix(id, op) {
			return true
		}
	}
	return false
}
