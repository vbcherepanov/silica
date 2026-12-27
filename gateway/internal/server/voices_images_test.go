package server_test

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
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

const (
	extSampleRate = 8000
	extLimit      = 16 * (gib + gib/2 + gib/2)
)

var extZoo = map[string]string{
	"asr2": wire.KindASRModel, "clone": wire.KindTTSModel, "clone2": wire.KindTTSModel, "img": wire.KindImageModel,
	"m": "",
}

func extCaps(id string) (string, *wire.Capabilities) {
	switch id {
	case "asr2":
		return wire.KindASRModel, &wire.Capabilities{Operations: []string{wire.OpTranscribe}, Backend: "whisper.cpp", Device: "gpu", ASR: &wire.ASRCaps{
			SampleRate: 16000, MaxAudioSeconds: 60, MaxAudioBytes: 100000, Formats: []string{"wav"}, Languages: []string{"en", "de"},
			Timestamps: true, WordTimestamps: true, Prompt: true, Tasks: []string{"transcribe", "translate"}}}
	case "clone":
		return wire.KindTTSModel, &wire.Capabilities{Operations: []string{wire.OpSpeak}, TTS: &wire.TTSCaps{
			SampleRate: 24000, Voices: []string{"af", "hans"}, DefaultVoice: "af", MaxInputChars: 200, Formats: []string{"wav", "pcm16"},
			Languages: []string{"en", "de"}, VoicesByLanguage: map[string][]string{"en": {"af"}, "de": {"hans", "greta"}},
			Instructions: true, VoiceCloning: &wire.VoiceCloning{MinSeconds: 1, MaxSeconds: 5, MaxBytes: 100000, Formats: []string{"wav"}, ReferenceText: wire.RefTextOptional}}}
	case "clone2":
		return wire.KindTTSModel, &wire.Capabilities{Operations: []string{wire.OpSpeak}, TTS: &wire.TTSCaps{
			SampleRate: 24000, Voices: []string{"af"}, DefaultVoice: "af", MaxInputChars: 200, Formats: []string{"wav", "pcm16"},
			VoiceCloning: &wire.VoiceCloning{MinSeconds: 1, MaxSeconds: 5, MaxBytes: 100000, Formats: []string{"wav"}, ReferenceText: wire.RefTextRequired, ReferenceRequired: true}}}
	case "img":
		return wire.KindImageModel, &wire.Capabilities{Operations: []string{wire.OpGenerateImage}, Image: &wire.ImageCaps{
			MaxImages: 2, MinSide: 16, MaxSide: 64, SideMultiple: 8, MaxPixels: 2048, DefaultWidth: 32, DefaultHeight: 32,
			DefaultSteps: 2, MaxSteps: 4, Guidance: true, Formats: []string{"png"}}}
	}
	return "", nil
}

func newExtEnv(t *testing.T, mod func(*config.Config)) *modalEnv { return newExtEnvWith(t, mod) }

func newExtEnvWith(t *testing.T, mod func(*config.Config)) *modalEnv {
	t.Helper()
	e := newEnv(t, envOptions{
		ids: []string{"m", "asr2", "clone", "clone2", "img"}, limit: extLimit,
		behavior: func(s engine.Spec) enginetest.Behavior {
			kind, caps := extCaps(s.ModelID)
			b := enginetest.Behavior{}
			b.ModelInfo.Kind, b.ModelInfo.Capabilities = kind, caps
			return b
		},
		cfg: func(c *config.Config) {
			for i := range c.Models {
				c.Models[i].Kind = extZoo[c.Models[i].ID]
			}
			if mod != nil {
				mod(c)
			}
		},
	})
	return &modalEnv{e}
}

// sampleWAV is a mono 16-bit WAV of the given length.
func sampleWAV(seconds float64) []byte {
	data := make([]byte, int(seconds*extSampleRate)*2)
	h := make([]byte, 44)
	copy(h, "RIFF")
	binary.LittleEndian.PutUint32(h[4:], uint32(36+len(data)))
	copy(h[8:], "WAVEfmt ")
	binary.LittleEndian.PutUint32(h[16:], 16)
	binary.LittleEndian.PutUint16(h[20:], 1)
	binary.LittleEndian.PutUint16(h[22:], 1)
	binary.LittleEndian.PutUint32(h[24:], extSampleRate)
	binary.LittleEndian.PutUint32(h[28:], extSampleRate*2)
	binary.LittleEndian.PutUint16(h[32:], 2)
	binary.LittleEndian.PutUint16(h[34:], 16)
	copy(h[36:], "data")
	binary.LittleEndian.PutUint32(h[40:], uint32(len(data)))
	return append(h, data...)
}

func formWithFile(t *testing.T, fileField string, file []byte, fields ...formField) (string, string) {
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
		h.Set("Content-Disposition", fmt.Sprintf(`form-data; name=%q; filename="../../x.wav"`, fileField))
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

func (e *modalEnv) postVoice(path string, name string, sample []byte, refText string, opts ...reqOpt) (*http.Response, []byte) {
	e.t.Helper()
	body, ctype := formWithFile(e.t, "file", sample, formField{"name", name}, formField{"reference_text", refText})
	return e.post(path, body, append([]reqOpt{header("Content-Type", ctype)}, opts...)...)
}

func TestTranscriptionOptions(t *testing.T) {
	e := newExtEnv(t, nil)
	audio := sampleWAV(0.5)
	send := func(path string, fields ...formField) (*http.Response, []byte) {
		body, ctype := multipartBody(t, "a.wav", audio, append([]formField{{"model", "asr2"}}, fields...)...)
		return e.post(path, body, header("Content-Type", ctype))
	}
	t.Run("task prompt and word timestamps reach the engine", func(t *testing.T) {
		resp, out := send("/v1/audio/transcriptions", formField{"task", "translate"}, formField{"prompt", "names: Ada"}, formField{"response_format", "verbose_json"},
			formField{"timestamp_granularities[]", "word"}, formField{"timestamp_granularities[]", "segment"}, formField{"language", "de"})
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		op := e.engine("asr2").Transcribes()[0]
		if op.Task != "translate" || op.Prompt != "names: Ada" || !op.WordTimestamps || !op.Timestamps || op.Language != "de" {
			t.Fatalf("%+v", op)
		}
		want(t, out, "task", "translate")
		want(t, out, "words.0.word", "hello")
	})
	t.Run("the translations route means task translate", func(t *testing.T) {
		resp, out := send("/v1/audio/translations")
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		ops := e.engine("asr2").Transcribes()
		if ops[len(ops)-1].Task != "translate" {
			t.Fatalf("%+v", ops[len(ops)-1])
		}
	})
	t.Run("srt and vtt", func(t *testing.T) {
		resp, out := send("/v1/audio/transcriptions", formField{"response_format", "srt"})
		if resp.StatusCode != 200 || !strings.Contains(string(out), "00:00:00,000 --> 00:00:03,500") || !strings.HasPrefix(resp.Header.Get("Content-Type"), "application/x-subrip") {
			t.Fatalf("%d %s %v", resp.StatusCode, out, resp.Header)
		}
		resp, out = send("/v1/audio/transcriptions", formField{"response_format", "vtt"})
		if resp.StatusCode != 200 || !strings.HasPrefix(string(out), "WEBVTT") || !strings.Contains(string(out), "00:00:00.000 --> 00:00:03.500") {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
	})
	t.Run("a prompt that is too long is refused before the engine", func(t *testing.T) {
		before := len(e.engine("asr2").Transcribes())
		resp, out := send("/v1/audio/transcriptions", formField{"prompt", strings.Repeat("x", 1001)})
		if resp.StatusCode != 400 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		if len(e.engine("asr2").Transcribes()) != before {
			t.Fatal("the engine was called")
		}
	})
	t.Run("a model without the feature answers unsupported_feature", func(t *testing.T) {
		e2 := newModalEnv(t, nil, nil, 0)
		body, ctype := multipartBody(t, "a.wav", wavBytes(100), formField{"model", "asr"})
		resp, out := e2.post("/v1/audio/translations", body, header("Content-Type", ctype))
		if resp.StatusCode != 400 || errCode(t, out) != "unsupported_feature" || e2.started("asr") != 0 && len(e2.engine("asr").Transcribes()) != 0 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
	})
}

func TestModelsPassBackendAndDeviceThrough(t *testing.T) {
	e := newExtEnv(t, nil)
	if resp, out := e.post("/admin/api/models/asr2/load", ""); resp.StatusCode >= 300 {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	var out []byte
	waitFor(t, "asr2 to load", func() bool {
		_, out = e.get("/v1/models")
		return bytes.Contains(out, []byte(`"capabilities":{`))
	})
	var list struct {
		Data []struct {
			ID     string
			Silica struct{ Capabilities map[string]any }
		}
	}
	if err := json.Unmarshal(out, &list); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, m := range list.Data {
		if m.ID == "asr2" && m.Silica.Capabilities["backend"] == "whisper.cpp" && m.Silica.Capabilities["device"] == "gpu" {
			found = true
		}
	}
	if !found {
		t.Fatalf("backend/device are missing: %s", out)
	}
	_, adm := e.get("/admin/api/models")
	if !bytes.Contains(adm, []byte(`"backend":"whisper.cpp"`)) || !bytes.Contains(adm, []byte(`"device":"gpu"`)) {
		t.Fatalf("admin models lack backend/device: %s", adm)
	}
}

func TestSpeechInstructionsAndCloning(t *testing.T) {
	e := newExtEnv(t, nil)
	sample := sampleWAV(2)
	b64 := base64.StdEncoding.EncodeToString(sample)
	inline := func(extra string) string {
		return `"input":"hello",` + extra
	}
	t.Run("instructions become instruct", func(t *testing.T) {
		resp, out := e.speak("clone", inline(`"instructions":"warm and slow"`))
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		if op := e.engine("clone").Speaks()[0]; op.Instruct != "warm and slow" || op.ReferenceAudio != "" {
			t.Fatalf("%+v", op)
		}
	})
	t.Run("inline sample: the engine reads a private copy and nothing is left", func(t *testing.T) {
		resp, out := e.speak("clone", inline(`"reference_audio":{"data":"`+b64+`","format":"wav"},"reference_text":"hi there"`))
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		eng := e.engine("clone")
		ops := eng.Speaks()
		op := ops[len(ops)-1]
		if op.ReferenceText != "hi there" || op.Voice != "" || !strings.HasPrefix(op.ReferenceAudio, eng.Spec.MediaDir+"/") {
			t.Fatalf("%+v", op)
		}
		var saw bool
		for _, m := range eng.Media() {
			if m.Path == op.ReferenceAudio && bytes.Equal(m.Data, sample) && m.Mode == 0o600 {
				saw = true
			}
		}
		if !saw {
			t.Fatal("the engine did not see the sample")
		}
		e.waitMediaEmpty("clone")
	})
	t.Run("multipart sample", func(t *testing.T) {
		body, ctype := formWithFile(t, "reference_audio", sample, formField{"model", "clone"}, formField{"input", "hello"}, formField{"reference_text", "words"})
		resp, out := e.post("/v1/audio/speech", body, header("Content-Type", ctype))
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		ops := e.engine("clone").Speaks()
		if ops[len(ops)-1].ReferenceText != "words" || ops[len(ops)-1].ReferenceAudio == "" {
			t.Fatalf("%+v", ops[len(ops)-1])
		}
		e.waitMediaEmpty("clone")
	})
	t.Run("refusals happen before the engine", func(t *testing.T) {
		before := len(e.engine("clone").Speaks())
		long := base64.StdEncoding.EncodeToString(sampleWAV(6))
		short := base64.StdEncoding.EncodeToString(sampleWAV(0.2))
		huge := base64.StdEncoding.EncodeToString(sampleWAV(20))
		png := base64.StdEncoding.EncodeToString(pngBytes(t, 2, 2))
		cases := map[string]struct {
			body   string
			status int
			code   string
		}{
			"too long":            {inline(`"reference_audio":{"data":"` + long + `"}`), 400, "audio_too_long"},
			"too short":           {inline(`"reference_audio":{"data":"` + short + `"}`), 400, "invalid_media"},
			"too many bytes":      {inline(`"reference_audio":{"data":"` + huge + `"}`), 413, "audio_too_large"},
			"not audio":           {inline(`"reference_audio":{"data":"` + png + `"}`), 415, "unsupported_media"},
			"declared format lie": {inline(`"reference_audio":{"data":"` + b64 + `","format":"mp3"}`), 400, ""},
			"bad base64":          {inline(`"reference_audio":{"data":"@@@"}`), 400, ""},
			"voice and sample":    {inline(`"voice":"af","reference_audio":{"data":"` + b64 + `"}`), 400, ""},
			"instructions long":   {inline(`"instructions":"` + strings.Repeat("x", 501) + `"`), 400, ""},
		}
		for name, c := range cases {
			resp, out := e.speak("clone", c.body)
			if resp.StatusCode != c.status || (c.code != "" && errCode(t, out) != c.code) {
				t.Errorf("%s: %d %s", name, resp.StatusCode, out)
			}
		}
		if len(e.engine("clone").Speaks()) != before {
			t.Error("a refused request reached the engine")
		}
		e.waitMediaEmpty("clone")
	})
	t.Run("a model that cannot clone or follow instructions says so", func(t *testing.T) {
		e2 := newModalEnv(t, nil, nil, 0)
		for name, body := range map[string]string{
			"clone":        inline(`"reference_audio":{"data":"` + b64 + `"}`),
			"instructions": inline(`"instructions":"x"`),
		} {
			resp, out := e2.speak("tts", body)
			if resp.StatusCode != 400 || errCode(t, out) != "unsupported_feature" {
				t.Errorf("%s: %d %s", name, resp.StatusCode, out)
			}
		}
	})
	t.Run("reference_text required and reference_required", func(t *testing.T) {
		resp, out := e.speak("clone2", `"input":"hello","voice":"af"`)
		if resp.StatusCode != 400 || !strings.Contains(string(out), "reference_audio") || len(e.engine("clone2").Speaks()) != 0 {
			t.Fatalf("a request without a sample: %d %s", resp.StatusCode, out)
		}
		resp, out = e.speak("clone2", inline(`"reference_audio":{"data":"`+b64+`"}`))
		if resp.StatusCode != 400 || !strings.Contains(string(out), "reference_text") {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		resp, out = e.speak("clone2", inline(`"reference_audio":{"data":"`+b64+`"},"reference_text":"t"`))
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		if op := e.engine("clone2").Speaks()[0]; op.Voice != "" || op.ReferenceAudio == "" {
			t.Fatalf("%+v", op)
		}
	})
}

func TestStoredVoices(t *testing.T) {
	e := newExtEnv(t, nil)
	sample := sampleWAV(2)
	a := e.mkToken(`{"label":"alice"}`)
	b := e.mkToken(`{"label":"bob"}`)
	asA, asB := bearer(a.secret), bearer(b.secret)

	resp, out := e.postVoice("/v1/audio/voices", "narrator", sample, "some words", asA)
	if resp.StatusCode != 201 {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	want(t, out, "name", "narrator")
	want(t, out, "format", "wav")
	want(t, out, "shared", false)
	id := jget(t, out, "id").(string)
	if bytes.Contains(out, []byte(a.id)) || bytes.Contains(out, []byte(e.cfg.StateDir())) {
		t.Fatalf("the public view leaks the owner or a path: %s", out)
	}
	dir := filepath.Join(e.cfg.StateDir(), "voices")
	if st, err := os.Stat(dir); err != nil || st.Mode().Perm() != 0o700 {
		t.Fatalf("voice dir: %v %v", st, err)
	}
	entries, _ := os.ReadDir(dir)
	for _, en := range entries {
		if en.Name() == "index.json" {
			continue
		}
		info, _ := en.Info()
		if info.Mode().Perm() != 0o600 || strings.Contains(en.Name(), "narrator") {
			t.Errorf("sample file %s %v", en.Name(), info.Mode())
		}
	}

	t.Run("owner uses it by name, others cannot see it", func(t *testing.T) {
		resp, out := e.speak("clone", `"input":"hi","voice":"narrator"`, asA)
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		eng := e.engine("clone")
		op := eng.Speaks()[0]
		if op.Voice != "" || op.ReferenceAudio == "" || op.ReferenceText != "some words" {
			t.Fatalf("%+v", op)
		}
		resp, out = e.speak("clone", `"input":"hi","voice":"narrator"`, asB)
		if resp.StatusCode != 400 {
			t.Fatalf("bob used alice's voice: %d %s", resp.StatusCode, out)
		}
		if resp, _ := e.get("/v1/audio/voices/"+id, asB); resp.StatusCode != 404 {
			t.Fatalf("get: %d", resp.StatusCode)
		}
		if resp, _ := e.do(http.MethodDelete, "/v1/audio/voices/"+id, "", asB); resp.StatusCode != 404 {
			t.Fatalf("delete: %d", resp.StatusCode)
		}
		_, out = e.get("/v1/audio/voices", asB)
		if n := len(jget(t, out, "data").([]any)); n != 0 {
			t.Fatalf("bob sees %d voices", n)
		}
		_, out = e.get("/v1/audio/voices", asA)
		if n := len(jget(t, out, "data").([]any)); n != 1 {
			t.Fatalf("alice sees %d voices", n)
		}
		e.waitMediaEmpty("clone")
	})
	t.Run("a duplicate name, bad names and bad files", func(t *testing.T) {
		if resp, out := e.postVoice("/v1/audio/voices", "narrator", sample, "", asA); resp.StatusCode != 409 || errCode(t, out) != "voice_exists" {
			t.Errorf("duplicate: %d %s", resp.StatusCode, out)
		}
		for _, name := range []string{"", "../x", "a/b", strings.Repeat("n", 200), "nul\x00"} {
			if resp, _ := e.postVoice("/v1/audio/voices", name, sample, "", asA); resp.StatusCode != 400 {
				t.Errorf("name %q: %d", name, resp.StatusCode)
			}
		}
		if resp, _ := e.postVoice("/v1/audio/voices", "png", pngBytes(t, 2, 2), "", asA); resp.StatusCode != 415 {
			t.Errorf("png: %d", resp.StatusCode)
		}
		if resp, _ := e.postVoice("/v1/audio/voices", "none", nil, "", asA); resp.StatusCode != 400 {
			t.Errorf("no file: %d", resp.StatusCode)
		}
		if resp, _ := e.postVoice("/v1/audio/voices", "long", sampleWAV(130), "", asA); resp.StatusCode != 400 {
			t.Errorf("too long: %d", resp.StatusCode)
		}
	})
	t.Run("a shared voice from the admin socket is usable by every token and deletable only there", func(t *testing.T) {
		resp, out := e.postVoice("/admin/api/voices", "house", sample, "", header("X-Unused", "1"))
		if resp.StatusCode != 201 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		want(t, out, "shared", true)
		shared := jget(t, out, "id").(string)
		if resp, out := e.speak("clone", `"input":"hi","voice":"house"`, asB); resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		if resp, _ := e.do(http.MethodDelete, "/v1/audio/voices/"+shared, "", asB); resp.StatusCode != 404 && resp.StatusCode != 403 {
			t.Fatalf("a token deleted a shared voice: %d", resp.StatusCode)
		}
		_, out = e.get("/admin/api/voices")
		if n := len(jget(t, out, "data").([]any)); n != 2 {
			t.Fatalf("admin sees %d voices: %s", n, out)
		}
		if !bytes.Contains(out, []byte(a.id)) {
			t.Fatalf("the admin view lacks the owner: %s", out)
		}
		if resp, _ := e.do(http.MethodDelete, "/admin/api/voices/"+shared, ""); resp.StatusCode != 204 {
			t.Fatalf("admin delete: %d", resp.StatusCode)
		}
	})
	t.Run("delete removes the file", func(t *testing.T) {
		if resp, _ := e.do(http.MethodDelete, "/v1/audio/voices/"+id, "", asA); resp.StatusCode != 204 {
			t.Fatalf("%d", resp.StatusCode)
		}
		entries, _ := os.ReadDir(dir)
		for _, en := range entries {
			if en.Name() != "index.json" {
				t.Errorf("left behind: %s", en.Name())
			}
		}
		if resp, _ := e.get("/v1/audio/voices/"+id, asA); resp.StatusCode != 404 {
			t.Fatalf("%d", resp.StatusCode)
		}
	})
}

func TestVoiceQuotasAndScopes(t *testing.T) {
	e := newExtEnv(t, func(c *config.Config) {
		c.Modalities.Voices.MaxPerToken = 2
		c.Modalities.Voices.MaxBytesPerToken = config.Size(len(sampleWAV(1))*2 + 10)
	})
	a := bearer(e.mkToken(`{"label":"a"}`).secret)
	sample := sampleWAV(1)
	for i, name := range []string{"v1", "v2"} {
		if resp, out := e.postVoice("/v1/audio/voices", name, sample, "", a); resp.StatusCode != 201 {
			t.Fatalf("%d: %d %s", i, resp.StatusCode, out)
		}
	}
	if resp, out := e.postVoice("/v1/audio/voices", "v3", sample, "", a); resp.StatusCode != 403 || errCode(t, out) != "voice_quota_exceeded" {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	if resp, _ := e.postVoice("/v1/audio/voices", "v3", sample, ""); resp.StatusCode != 401 {
		t.Fatalf("no token: %d", resp.StatusCode)
	}
	if resp, _ := e.get("/v1/audio/voices"); resp.StatusCode != 401 {
		t.Fatalf("list without token: %d", resp.StatusCode)
	}
	scoped := bearer(e.mkToken(`{"label":"s","models":["asr2"]}`).secret)
	if resp, out := e.speak("clone", `"input":"x"`, scoped); resp.StatusCode != 403 {
		t.Fatalf("scope: %d %s", resp.StatusCode, out)
	}
}

func TestVoiceBodyLimit(t *testing.T) {
	e := newExtEnv(t, func(c *config.Config) { c.Server.BodyLimits.Voices = 4096 })
	resp, out := e.postVoice("/v1/audio/voices", "big", sampleWAV(2), "")
	if resp.StatusCode != 413 {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
}

func TestImageGenerations(t *testing.T) {
	e := newExtEnv(t, nil)
	gen := func(extra string, opts ...reqOpt) (*http.Response, []byte) {
		return e.post("/v1/images/generations", `{"model":"img","prompt":"a cat"`+extra+`}`, opts...)
	}
	t.Run("defaults and b64_json; files are deleted", func(t *testing.T) {
		resp, out := gen("")
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		raw, err := base64.StdEncoding.DecodeString(jget(t, out, "data.0.b64_json").(string))
		if err != nil || !bytes.HasPrefix(raw, []byte("\x89PNG")) {
			t.Fatalf("not a png: %v", err)
		}
		want(t, out, "data.0.seed", 7)
		op := e.engine("img").ImageOps()[0]
		if op.Prompt != "a cat" || op.N != 1 || op.Format != "png" || op.Width != 0 {
			t.Fatalf("%+v", op)
		}
		e.waitMediaEmpty("img")
	})
	t.Run("options", func(t *testing.T) {
		resp, out := gen(`,"n":2,"size":"32x16","steps":3,"seed":10,"guidance":4.5`)
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		if n := len(jget(t, out, "data").([]any)); n != 2 {
			t.Fatalf("%d images", n)
		}
		want(t, out, "data.1.seed", 11)
		ops := e.engine("img").ImageOps()
		op := ops[len(ops)-1]
		if op.N != 2 || op.Width != 32 || op.Height != 16 || op.Steps != 3 || op.Seed == nil || *op.Seed != 10 || op.Guidance == nil || *op.Guidance != 4.5 {
			t.Fatalf("%+v", op)
		}
		e.waitMediaEmpty("img")
	})
	t.Run("limits are enforced before the engine", func(t *testing.T) {
		before := len(e.engine("img").ImageOps())
		for name, c := range map[string]struct {
			extra  string
			status int
			code   string
		}{
			"too many":          {`,"n":3`, 400, "too_many_items"},
			"n zero":            {`,"n":0`, 400, ""},
			"side too small":    {`,"size":"8x8"`, 400, ""},
			"side too large":    {`,"size":"128x16"`, 400, ""},
			"not a multiple":    {`,"size":"20x16"`, 400, ""},
			"too many pixels":   {`,"size":"64x64"`, 400, ""},
			"bad size":          {`,"size":"big"`, 400, ""},
			"too many steps":    {`,"steps":5`, 400, ""},
			"negative prompt":   {`,"negative_prompt":"ugly"`, 400, "unsupported_feature"},
			"url format":        {`,"response_format":"url"`, 400, "unsupported_format"},
			"empty prompt":      {`,"prompt":""`, 400, ""},
			"negative guidance": {`,"guidance":-1`, 400, ""},
		} {
			resp, out := gen(c.extra)
			if resp.StatusCode != c.status || (c.code != "" && errCode(t, out) != c.code) {
				t.Errorf("%s: %d %s", name, resp.StatusCode, out)
			}
		}
		if len(e.engine("img").ImageOps()) != before {
			t.Error("a refused request reached the engine")
		}
	})
	t.Run("progress over SSE and a final event", func(t *testing.T) {
		resp, out := gen(`,"stream":true,"steps":2`)
		if resp.StatusCode != 200 || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
			t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, out)
		}
		s := string(out)
		if strings.Count(s, "image_generation.progress") != 2 || !strings.Contains(s, "image_generation.completed") || !strings.Contains(s, "b64_json") || !strings.HasSuffix(strings.TrimSpace(s), "[DONE]") {
			t.Fatalf("%s", s)
		}
		e.waitMediaEmpty("img")
	})
	t.Run("auto picks the image model for this route only", func(t *testing.T) {
		resp, out := e.post("/v1/images/generations", `{"prompt":"a dog"}`)
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		resp, out = e.post("/v1/images/generations", `{"model":"m","prompt":"a dog"}`)
		if resp.StatusCode != 400 {
			t.Fatalf("a chat model drew an image: %d %s", resp.StatusCode, out)
		}
		resp, out = e.post("/v1/chat/completions", `{"model":"img","messages":[{"role":"user","content":"hi"}]}`)
		if resp.StatusCode != 400 {
			t.Fatalf("an image model chatted: %d %s", resp.StatusCode, out)
		}
	})
	t.Run("token scope and the body limit", func(t *testing.T) {
		scoped := bearer(e.mkToken(`{"label":"s","models":["asr2"]}`).secret)
		if resp, out := gen("", scoped); resp.StatusCode != 403 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		small := newExtEnv(t, func(c *config.Config) { c.Server.BodyLimits.Images = 64 })
		resp, _ := small.post("/v1/images/generations", `{"model":"img","prompt":"`+strings.Repeat("a", 200)+`"}`)
		if resp.StatusCode != 413 {
			t.Fatalf("%d", resp.StatusCode)
		}
	})
}

func TestSpeechLanguageAndVoiceMatching(t *testing.T) {
	e := newExtEnv(t, nil)
	t.Run("only a language: the first voice of that language", func(t *testing.T) {
		resp, out := e.speak("clone", `"input":"hallo","language":"de"`)
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		if op := e.engine("clone").Speaks()[0]; op.Voice != "hans" || op.Language != "de" {
			t.Fatalf("%+v", op)
		}
	})
	t.Run("a region and case still match", func(t *testing.T) {
		if resp, out := e.speak("clone", `"input":"hi","language":"EN-us"`); resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
	})
	t.Run("a matching voice passes", func(t *testing.T) {
		if resp, out := e.speak("clone", `"input":"hi","language":"en","voice":"af"`); resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
	})
	t.Run("refusals name the languages and never reach the engine", func(t *testing.T) {
		before := len(e.engine("clone").Speaks())
		resp, out := e.speak("clone", `"input":"privet","language":"ru"`)
		if resp.StatusCode != 400 || errCode(t, out) != "unsupported_language" || !strings.Contains(string(out), "en, de") {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		resp, out = e.speak("clone", `"input":"hi","language":"en","voice":"hans"`)
		if resp.StatusCode != 400 || errCode(t, out) != "unsupported_language" || !strings.Contains(string(out), "de") {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		if len(e.engine("clone").Speaks()) != before {
			t.Fatal("a refused request reached the engine")
		}
	})
}
