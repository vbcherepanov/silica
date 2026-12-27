package server_test

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const modalLimit = 16 * (gib + gib/2 + gib/2)

// The model zoo of the modality tests: id -> kind. "mystery" is configured without a kind and turns out to
// be an embedding model when it loads; "m" is a chat model without a configured kind.
var zoo = map[string]string{
	"m": "", "vis": wire.KindVisionModel, "emb": wire.KindEmbeddingModel, "emb2": wire.KindEmbeddingModel,
	"rr": wire.KindRerankModel, "asr": wire.KindASRModel, "tts": wire.KindTTSModel, "tts2": wire.KindTTSModel, "mystery": "",
	"memb": wire.KindEmbeddingModel, "sep": wire.KindSeparationModel,
}

var zooIDs = []string{"m", "vis", "emb", "emb2", "rr", "asr", "tts", "tts2", "mystery", "memb", "sep"}

func zooCaps(id string) (string, *wire.Capabilities) {
	switch id {
	case "vis":
		return wire.KindVisionModel, &wire.Capabilities{Operations: []string{wire.OpGenerate}, Vision: &wire.VisionCaps{
			MaxImages: 2, MaxImagePixels: 10000, MaxImageBytes: 5000, Formats: []string{"png", "jpeg"}, ProcessorMaxPixels: 4096}}
	case "emb":
		return wire.KindEmbeddingModel, &wire.Capabilities{Operations: []string{wire.OpEmbed}, Embedding: &wire.EmbeddingCaps{
			Dimensions: 8, MinDimensions: 2, MaxBatch: 3, MaxInputTokens: 100, Normalized: true, Instruction: true}}
	case "emb2", "mystery":
		return wire.KindEmbeddingModel, &wire.Capabilities{Operations: []string{wire.OpEmbed}, MaxConcurrency: 2, Embedding: &wire.EmbeddingCaps{
			Dimensions: 4, MinDimensions: 1, MaxBatch: 8, MaxInputTokens: 100, Normalized: true}}
	case "memb":
		return wire.KindEmbeddingModel, &wire.Capabilities{Operations: []string{wire.OpEmbed}, MaxConcurrency: 2, Embedding: &wire.EmbeddingCaps{
			Dimensions: 8, MinDimensions: 2, MaxBatch: 2, MaxInputTokens: 100, Normalized: true,
			MatryoshkaDimensions: []int{2, 4, 8}, Inputs: []string{"text", "image", "audio", "video"},
			Image: &wire.VisionCaps{MaxImages: 2, MaxImagePixels: 10000, MaxImageBytes: 5000, Formats: []string{"png", "jpeg"}},
			Audio: &wire.EmbedAudioCaps{MaxAudioSeconds: 2, MaxAudioBytes: 100000, Formats: []string{"wav", "flac"}},
			Video: &wire.EmbedVideoCaps{MaxVideoBytes: 1000, MaxFrames: 8, Formats: []string{"mp4", "webm"}}}}
	case "rr":
		return wire.KindRerankModel, &wire.Capabilities{Operations: []string{wire.OpRerank}, Rerank: &wire.RerankCaps{MaxDocuments: 3, MaxInputTokens: 100}}
	case "asr":
		return wire.KindASRModel, &wire.Capabilities{Operations: []string{wire.OpTranscribe}, ASR: &wire.ASRCaps{
			SampleRate: 16000, MaxAudioSeconds: 60, MaxAudioBytes: 200, Formats: []string{"wav", "flac", "mp3", "ogg"},
			Languages: []string{"en", "de"}, LanguageDetection: true, Timestamps: true}}
	case "sep":
		return wire.KindSeparationModel, &wire.Capabilities{Operations: []string{wire.OpSeparate}, Separation: &wire.SeparationCaps{
			SampleRate: 16000, Speakers: 2, MaxAudioSeconds: 60, MaxAudioBytes: 200, Formats: []string{"wav", "flac", "mp3", "ogg"},
			OutputFormat: "wav", WindowSeconds: 14}}
	case "tts":
		return wire.KindTTSModel, &wire.Capabilities{Operations: []string{wire.OpSpeak}, TTS: &wire.TTSCaps{
			SampleRate: 24000, Voices: []string{"af_heart", "bm_george"}, DefaultVoice: "af_heart", Languages: []string{"en"},
			MaxInputChars: 50, Streaming: true, Formats: []string{"wav", "pcm16"}, SpeedRange: []float64{0.5, 2}}}
	case "tts2":
		return wire.KindTTSModel, &wire.Capabilities{Operations: []string{wire.OpSpeak}, TTS: &wire.TTSCaps{
			SampleRate: 24000, Voices: []string{"af_heart"}, DefaultVoice: "af_heart", MaxInputChars: 50, Streaming: false,
			Formats: []string{"wav", "pcm16"}, SpeedRange: []float64{0.5, 2}}}
	}
	return "", nil
}

// modalEnv is a gateway with the whole zoo configured; scripts customises the fake engine of a model.
type modalEnv struct {
	*env
}

func newModalEnv(t *testing.T, scripts map[string]enginetest.ModalScript, mod func(*config.Config), mediaMax int64) *modalEnv {
	t.Helper()
	e := newEnv(t, envOptions{
		ids: zooIDs, limit: modalLimit, mediaMax: mediaMax,
		behavior: func(s engine.Spec) enginetest.Behavior {
			kind, caps := zooCaps(s.ModelID)
			b := enginetest.Behavior{Modal: scripts[s.ModelID]}
			b.ModelInfo.Kind, b.ModelInfo.Capabilities = kind, caps
			return b
		},
		cfg: func(c *config.Config) {
			for i := range c.Models {
				c.Models[i].Kind = zoo[c.Models[i].ID]
			}
			if mod != nil {
				mod(c)
			}
		},
	})
	return &modalEnv{e}
}

func (e *modalEnv) engine(id string) *enginetest.Engine {
	e.t.Helper()
	eng := e.fake.Last(id)
	if eng == nil {
		e.t.Fatalf("no engine was started for %s", id)
	}
	return eng
}

// started is how many engine processes were launched for a model.
func (e *modalEnv) started(id string) int { return e.fake.Starts(id) }

// mediaEntries lists what is in the media directory of the model's current engine.
func (e *modalEnv) mediaEntries(id string) []string {
	e.t.Helper()
	dir := e.engine(id).Spec.MediaDir
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	var out []string
	for _, en := range entries {
		out = append(out, filepath.Join(dir, en.Name()))
	}
	return out
}

func (e *modalEnv) waitMediaEmpty(id string) {
	e.t.Helper()
	waitFor(e.t, "the media directory of "+id+" to be empty", func() bool { return len(e.mediaEntries(id)) == 0 })
}

func pngBytes(t *testing.T, w, h int) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := png.Encode(&b, image.NewGray(image.Rect(0, 0, w, h))); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func dataURL(mime string, data []byte) string {
	return "data:" + mime + ";base64," + base64.StdEncoding.EncodeToString(data)
}

func jsonString(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

// visionBody is a chat request whose user message has the text "what is this" and one image part per url.
func visionBody(model string, urls ...string) string {
	parts := []string{`{"type":"text","text":"what is this"}`}
	for _, u := range urls {
		parts = append(parts, `{"type":"image_url","image_url":{"url":`+jsonString(u)+`}}`)
	}
	return fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":[%s]}]}`, model, strings.Join(parts, ","))
}

// wavBytes is a minimal RIFF/WAVE header plus n bytes of silence.
func wavBytes(n int) []byte {
	return append([]byte("RIFF\x24\x00\x00\x00WAVEfmt "), make([]byte, n)...)
}

// wavSeconds is a valid 16 kHz mono 16-bit WAVE file of the given length, in whole seconds, of silence.
func wavSeconds(seconds int) []byte {
	const rate, width = 16000, 2
	data := make([]byte, seconds*rate*width)
	head := make([]byte, 44)
	copy(head, "RIFF")
	binary.LittleEndian.PutUint32(head[4:], uint32(36+len(data)))
	copy(head[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(head[16:], 16)
	binary.LittleEndian.PutUint16(head[20:], 1)
	binary.LittleEndian.PutUint16(head[22:], 1)
	binary.LittleEndian.PutUint32(head[24:], rate)
	binary.LittleEndian.PutUint32(head[28:], rate*width)
	binary.LittleEndian.PutUint16(head[32:], width)
	binary.LittleEndian.PutUint16(head[34:], 8*width)
	copy(head[36:], "data")
	binary.LittleEndian.PutUint32(head[40:], uint32(len(data)))
	return append(head, data...)
}

// mp4Bytes is the start of an MP4 file: the signature is all the gateway looks at.
func mp4Bytes(n int) []byte {
	return append([]byte("\x00\x00\x00\x18ftypisom\x00\x00\x02\x00"), make([]byte, n)...)
}

type formField struct{ name, value string }

// multipartBody builds a transcription request body; fileName and file may be empty to omit the file part.
func multipartBody(t *testing.T, fileName string, file []byte, fields ...formField) (string, string) {
	t.Helper()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	for _, f := range fields {
		if err := mw.WriteField(f.name, f.value); err != nil {
			t.Fatal(err)
		}
	}
	if file != nil {
		h := textproto.MIMEHeader{}
		h.Set("Content-Disposition", fmt.Sprintf(`form-data; name="file"; filename=%q`, fileName))
		h.Set("Content-Type", "audio/wav")
		part, err := mw.CreatePart(h)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := part.Write(file); err != nil {
			t.Fatal(err)
		}
	}
	if err := mw.Close(); err != nil {
		t.Fatal(err)
	}
	return buf.String(), mw.FormDataContentType()
}

func (e *modalEnv) transcribe(body, contentType string, opts ...reqOpt) (*http.Response, []byte) {
	e.t.Helper()
	return e.post("/v1/audio/transcriptions", body, append([]reqOpt{header("Content-Type", contentType)}, opts...)...)
}

func (e *modalEnv) separate(body, contentType string, opts ...reqOpt) (*http.Response, []byte) {
	e.t.Helper()
	return e.post("/v1/audio/separations", body, append([]reqOpt{header("Content-Type", contentType)}, opts...)...)
}

func (e *modalEnv) embed(model, extra string, opts ...reqOpt) (*http.Response, []byte) {
	e.t.Helper()
	if extra != "" {
		extra = "," + extra
	}
	return e.post("/v1/embeddings", fmt.Sprintf(`{"model":%q%s}`, model, extra), opts...)
}

func (e *modalEnv) speak(model, extra string, opts ...reqOpt) (*http.Response, []byte) {
	e.t.Helper()
	if extra != "" {
		extra = "," + extra
	}
	return e.post("/v1/audio/speech", fmt.Sprintf(`{"model":%q%s}`, model, extra), opts...)
}

func statDir(path string) (os.FileInfo, error) { return os.Stat(path) }
