package server_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"io"
	"net/http"
	"os"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestTranscriptions(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	audio := wavBytes(100)
	t.Run("json: the engine reads a private random file that is gone afterwards", func(t *testing.T) {
		body, ctype := multipartBody(t, "../../etc/passwd.wav", audio, formField{"model", "asr"}, formField{"language", "en"})
		resp, out := e.transcribe(body, ctype)
		if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "application/json" {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		want(t, out, "text", "transcript of 116 bytes")
		want(t, out, "usage.seconds", 3.5)
		eng := e.engine("asr")
		op := eng.Transcribes()[0]
		if op.Language != "en" || op.Timestamps {
			t.Fatalf("%+v", op)
		}
		seen := eng.Media()[0]
		if seen.Mode != 0o600 || !bytes.Equal(seen.Data, audio) || !strings.HasPrefix(seen.Path, eng.Spec.MediaDir+"/") || strings.Contains(seen.Path, "passwd") || !strings.HasSuffix(seen.Path, ".wav") {
			t.Fatalf("the engine saw %+v", seen)
		}
		st, err := os.Stat(eng.Spec.MediaDir)
		if err != nil || st.Mode().Perm() != 0o700 {
			t.Fatalf("media directory: %v %v", st, err)
		}
		e.waitMediaEmpty("asr")
	})
	t.Run("text and verbose_json", func(t *testing.T) {
		body, ctype := multipartBody(t, "a.wav", audio, formField{"model", "asr"}, formField{"response_format", "text"})
		resp, out := e.transcribe(body, ctype)
		if resp.StatusCode != 200 || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/plain") || string(out) != "transcript of 116 bytes" {
			t.Fatalf("%d %q %v", resp.StatusCode, out, resp.Header)
		}
		body, ctype = multipartBody(t, "a.wav", audio, formField{"model", "asr"}, formField{"response_format", "verbose_json"}, formField{"timestamp_granularities[]", "segment"})
		resp, out = e.transcribe(body, ctype)
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		want(t, out, "task", "transcribe")
		want(t, out, "language", "en")
		want(t, out, "duration", 3.5)
		want(t, out, "segments.0.id", 0)
		want(t, out, "segments.0.end", 3.5)
		ops := e.engine("asr").Transcribes()
		if !ops[len(ops)-1].Timestamps {
			t.Fatal("timestamps were not requested for verbose_json")
		}
	})
	t.Run("validation: nothing is written and the engine is not called", func(t *testing.T) {
		opsBefore := len(e.engine("asr").Transcribes())
		mediaBefore := len(e.engine("asr").Media())
		big := wavBytes(300)
		for name, c := range map[string]struct {
			file   []byte
			fields []formField
			status int
			code   string
		}{
			"file above the model's limit": {big, nil, 413, "audio_too_large"},
			"unknown container":            {[]byte("this is not audio, just text padding"), nil, 415, "unsupported_media"},
			"a png renamed .wav":           {pngBytes(t, 2, 2), nil, 415, "unsupported_media"},
			"container the model rejects":  {[]byte("\x00\x00\x00\x20ftypM4A \x00\x00\x00\x00"), nil, 415, "unsupported_media"},
			"language the model cannot do": {audio, []formField{{"language", "ja"}}, 400, "unsupported_language"},
			"language that is no code":     {audio, []formField{{"language", "../x"}}, 400, ""},
			"prompt":                       {audio, []formField{{"prompt", "hint"}}, 400, "unsupported_feature"},
			"word timestamps":              {audio, []formField{{"timestamp_granularities[]", "word"}}, 400, "unsupported_feature"},
			"translate":                    {audio, []formField{{"task", "translate"}}, 400, "unsupported_feature"},
			"bad task":                     {audio, []formField{{"task", "dance"}}, 400, ""},
			"bad granularity":              {audio, []formField{{"timestamp_granularities[]", "paragraph"}}, 400, ""},
			"bad format":                   {audio, []formField{{"response_format", "docx"}}, 400, "unsupported_format"},
			"no file":                      {nil, nil, 400, ""},
			"empty file":                   {[]byte{}, nil, 400, ""},
		} {
			fields := append([]formField{{"model", "asr"}}, c.fields...)
			body, ctype := multipartBody(t, "f.wav", c.file, fields...)
			resp, out := e.transcribe(body, ctype)
			if resp.StatusCode != c.status || (c.code != "" && errCode(t, out) != c.code) {
				t.Errorf("%s: %d %s", name, resp.StatusCode, out)
			}
		}
		if len(e.engine("asr").Transcribes()) != opsBefore || len(e.engine("asr").Media()) != mediaBefore {
			t.Error("a refused request reached the engine")
		}
		if entries := e.mediaEntries("asr"); len(entries) != 0 {
			t.Errorf("a refused request left files: %v", entries)
		}
	})
	t.Run("not multipart, broken multipart, duplicate file", func(t *testing.T) {
		if resp, _ := e.post("/v1/audio/transcriptions", `{"model":"asr"}`); resp.StatusCode != 400 {
			t.Errorf("JSON body: %d", resp.StatusCode)
		}
		if resp, _ := e.transcribe("--x\r\nbroken", "multipart/form-data; boundary=x"); resp.StatusCode != 400 {
			t.Errorf("broken: %d", resp.StatusCode)
		}
		if resp, _ := e.transcribe("data", "multipart/form-data"); resp.StatusCode != 400 {
			t.Errorf("no boundary: %d", resp.StatusCode)
		}
		two := "--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nRIFF\x00\x00\x00\x00WAVE\r\n--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"b.wav\"\r\n\r\nRIFF\x00\x00\x00\x00WAVE\r\n--b--\r\n"
		if resp, _ := e.transcribe(two, "multipart/form-data; boundary=b"); resp.StatusCode != 400 {
			t.Errorf("two files: %d", resp.StatusCode)
		}
	})
	t.Run("the engine's own refusals pass through", func(t *testing.T) {
		e2 := newModalEnv(t, map[string]enginetest.ModalScript{"asr": {Reject: func(string) *wire.ErrorEvent {
			return &wire.ErrorEvent{Code: "audio_too_long", Status: 400, Message: "61 s"}
		}}}, nil, 0)
		body, ctype := multipartBody(t, "a.wav", audio, formField{"model", "asr"})
		resp, out := e2.transcribe(body, ctype)
		if resp.StatusCode != 400 || errCode(t, out) != "audio_too_long" {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		e2.waitMediaEmpty("asr")
	})
}

func TestTranscriptionBodyLimitIsPerRoute(t *testing.T) {
	e := newModalEnv(t, nil, func(c *config.Config) { c.Server.BodyLimits.Transcriptions = 4096 }, 0)
	body, ctype := multipartBody(t, "a.wav", wavBytes(10000), formField{"model", "asr"})
	resp, out := e.transcribe(body, ctype)
	if resp.StatusCode != 413 || errCode(t, out) != "payload_too_large" {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	if e.started("asr") != 0 {
		t.Fatal("the model was loaded for an oversized upload")
	}
	if resp, _ := chatToModel(e, "m"); resp.StatusCode != 200 {
		t.Fatalf("the other routes keep their own limit: %d", resp.StatusCode)
	}
}

func readHeaderless(t *testing.T, body []byte) ([]byte, []byte) {
	t.Helper()
	if len(body) < 44 || string(body[:4]) != "RIFF" || string(body[8:16]) != "WAVEfmt " || string(body[36:40]) != "data" {
		t.Fatalf("not a WAV: %q", body[:min(len(body), 44)])
	}
	return body[:44], body[44:]
}

func TestSpeechStreamsWithAWAVHeaderOfUnknownLength(t *testing.T) {
	chunks := [][]byte{bytes.Repeat([]byte{1, 2}, 100), bytes.Repeat([]byte{3, 4}, 50), bytes.Repeat([]byte{5, 6}, 10)}
	e := newModalEnv(t, map[string]enginetest.ModalScript{"tts": {Chunks: chunks}}, nil, 0)
	resp, body := e.speak("tts", `"input":"Hello there.","voice":"bm_george","speed":1.5,"language":"en"`)
	if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "audio/wav" || resp.Header.Get("X-Silica-Model") != "tts" {
		t.Fatalf("%d %v", resp.StatusCode, resp.Header)
	}
	head, data := readHeaderless(t, body)
	if binary.LittleEndian.Uint32(head[24:]) != 24000 || binary.LittleEndian.Uint16(head[22:]) != 1 || binary.LittleEndian.Uint16(head[34:]) != 16 ||
		binary.LittleEndian.Uint32(head[40:]) != 0xFFFFFFFF {
		t.Fatalf("header: %x", head)
	}
	if !bytes.Equal(data, bytes.Join(chunks, nil)) {
		t.Fatalf("audio differs: %d bytes", len(data))
	}
	op := e.engine("tts").Speaks()[0]
	if !op.Stream || op.Format != "pcm16" || op.Voice != "bm_george" || op.Text != "Hello there." || op.Language != "en" || op.Speed == nil || *op.Speed != 1.5 {
		t.Fatalf("%+v", op)
	}
	e.waitMediaEmpty("tts")
}

func TestSpeechPCMAndTheDefaultVoice(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	resp, body := e.speak("tts", `"input":"x","response_format":"pcm"`)
	if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "audio/pcm" || len(body) != 1920 {
		t.Fatalf("%d %v %d", resp.StatusCode, resp.Header, len(body))
	}
	if op := e.engine("tts").Speaks()[0]; op.Voice != "" || op.Format != "pcm16" {
		t.Fatalf("%+v", op)
	}
}

func TestSpeechFromAnEngineThatDoesNotStreamIsOneFileWithALength(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	resp, body := e.speak("tts2", `"input":"x"`)
	if resp.StatusCode != 200 || resp.ContentLength != int64(len(body)) || len(body) != 44+1920 {
		t.Fatalf("%d %d %d", resp.StatusCode, resp.ContentLength, len(body))
	}
	head, _ := readHeaderless(t, body)
	if binary.LittleEndian.Uint32(head[40:]) != 1920 {
		t.Fatalf("data length %d", binary.LittleEndian.Uint32(head[40:]))
	}
	if op := e.engine("tts2").Speaks()[0]; op.Stream || op.Format != "wav" {
		t.Fatalf("%+v", op)
	}
	resp, body = e.speak("tts2", `"input":"x","response_format":"pcm"`)
	if resp.StatusCode != 200 || len(body) != 1920 || e.engine("tts2").Speaks()[1].Format != "pcm16" {
		t.Fatalf("%d %d", resp.StatusCode, len(body))
	}
	e.waitMediaEmpty("tts2")
}

func TestSpeechValidation(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	long := strings.Repeat("a", 51)
	for name, c := range map[string]struct{ extra, code string }{
		"unknown voice":     {`"input":"x","voice":"alloy"`, "unknown_voice"},
		"too long":          {`"input":"` + long + `"`, "input_too_long"},
		"speed too high":    {`"input":"x","speed":9`, ""},
		"speed zero":        {`"input":"x","speed":0`, ""},
		"mp3":               {`"input":"x","response_format":"mp3"`, "unsupported_format"},
		"opus":              {`"input":"x","response_format":"opus"`, "unsupported_format"},
		"empty":             {`"input":"  "`, ""},
		"no input":          {``, ""},
		"unsupported lang":  {`"input":"x","language":"fr"`, "unsupported_language"},
		"instructions":      {`"input":"x","instructions":"whisper"`, "unsupported_feature"},
		"bad stream format": {`"input":"x","stream_format":"json"`, "unsupported_parameter"},
	} {
		resp, out := e.speak("tts", c.extra)
		if resp.StatusCode != 400 || (c.code != "" && errCode(t, out) != c.code) {
			t.Errorf("%s: %d %s", name, resp.StatusCode, out)
		}
	}
	if len(e.engine("tts").Speaks()) != 0 {
		t.Fatal("a refused request reached the engine")
	}
}

func TestSpeechFailsCleanlyBeforeAudioAndAbortsAfterIt(t *testing.T) {
	t.Run("before the first byte it is a JSON error", func(t *testing.T) {
		e := newModalEnv(t, map[string]enginetest.ModalScript{"tts": {Reject: func(string) *wire.ErrorEvent {
			return &wire.ErrorEvent{Code: "internal", Status: 500, Message: "boom"}
		}}}, nil, 0)
		resp, body := e.speak("tts", `"input":"x"`)
		if resp.StatusCode != 500 || errCode(t, body) != "internal" {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
	})
	t.Run("after audio the connection is cut, not ended cleanly", func(t *testing.T) {
		e := newModalEnv(t, map[string]enginetest.ModalScript{"tts": {FailAfterChunks: 1}}, nil, 0)
		resp, err := http.Post(e.ts.URL+"/v1/audio/speech", "application/json", strings.NewReader(`{"model":"tts","input":"x"}`))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != 200 {
			t.Fatalf("%d", resp.StatusCode)
		}
		if _, err := io.ReadAll(resp.Body); err == nil {
			t.Fatal("a truncated stream ended like a complete one")
		}
		e.waitMediaEmpty("tts")
	})
	t.Run("a path outside the media directory is never read", func(t *testing.T) {
		secret := t.TempDir() + "/secret.pcm"
		if err := os.WriteFile(secret, []byte("do not leak"), 0o600); err != nil {
			t.Fatal(err)
		}
		e := newModalEnv(t, map[string]enginetest.ModalScript{"tts": {BadPath: secret}}, nil, 0)
		resp, body := e.speak("tts", `"input":"x"`)
		if resp.StatusCode == 200 || strings.Contains(string(body), "do not leak") {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
		if data, err := os.ReadFile(secret); err != nil || string(data) != "do not leak" {
			t.Fatalf("the gateway touched a file outside its directory: %v", err)
		}
	})
}

func TestACancelledClientCancelsTheEngineOp(t *testing.T) {
	hang := func(string) bool { return true }
	e := newModalEnv(t, map[string]enginetest.ModalScript{
		"emb": {Hang: hang}, "rr": {Hang: hang}, "asr": {Hang: hang}, "tts": {Hang: hang},
	}, nil, 0)
	audio, ctype := multipartBody(t, "a.wav", wavBytes(10), formField{"model", "asr"})
	for name, c := range map[string]struct {
		model, path, body, ctype string
	}{
		"embeddings":    {"emb", "/v1/embeddings", `{"model":"emb","input":"x"}`, "application/json"},
		"rerank":        {"rr", "/v1/rerank", `{"model":"rr","query":"q","documents":["a"]}`, "application/json"},
		"transcription": {"asr", "/v1/audio/transcriptions", audio, ctype},
		"speech":        {"tts", "/v1/audio/speech", `{"model":"tts","input":"x"}`, "application/json"},
	} {
		ctx, cancel := context.WithCancel(context.Background())
		req, _ := http.NewRequestWithContext(ctx, http.MethodPost, e.ts.URL+c.path, strings.NewReader(c.body))
		req.Header.Set("Content-Type", c.ctype)
		done := make(chan struct{})
		go func() {
			defer close(done)
			if resp, err := http.DefaultClient.Do(req); err == nil {
				_ = resp.Body.Close()
			}
		}()
		waitFor(t, name+" to be running in the engine", func() bool { eng := e.fake.Last(c.model); return eng != nil && eng.Active() == 1 })
		cancel()
		<-done
		waitFor(t, name+" to be cancelled in the engine", func() bool { return len(e.engine(c.model).Cancels()) == 1 && e.engine(c.model).Active() == 0 })
		waitFor(t, name+" journal entry", func() bool {
			_, body := e.get("/admin/api/requests")
			return strings.Contains(string(body), `"state":"cancelled"`)
		})
	}
	e.waitMediaEmpty("asr")
	if _, m := e.get("/metrics"); metricValue(t, m, `silica:modality_requests_total{kind="embedding",outcome="cancelled",route="embeddings"}`) != 1 {
		t.Fatal("the cancellation was not counted")
	}
}
