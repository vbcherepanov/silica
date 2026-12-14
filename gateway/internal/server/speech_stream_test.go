package server_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
)

type sseEvent struct {
	Type         string `json:"type"`
	Audio        string `json:"audio"`
	SampleRate   int    `json:"sample_rate"`
	Channels     int    `json:"channels"`
	SampleFormat string `json:"sample_format"`
	Usage        struct {
		InputCharacters int     `json:"input_characters"`
		AudioSeconds    float64 `json:"audio_seconds"`
		AudioBytes      int64   `json:"audio_bytes"`
	} `json:"usage"`
}

func parseSSE(t *testing.T, body []byte) []sseEvent {
	t.Helper()
	var out []sseEvent
	for _, line := range strings.Split(string(body), "\n") {
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			continue
		}
		var ev sseEvent
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			t.Fatalf("%q: %v", data, err)
		}
		out = append(out, ev)
	}
	return out
}

func TestSpeechStreamedBodiesDescribeTheirAudio(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	for _, format := range []string{"pcm", "wav"} {
		resp, body := e.speak("tts", `"input":"x","response_format":"`+format+`"`)
		if resp.StatusCode != 200 || len(body) == 0 {
			t.Fatalf("%s: %d", format, resp.StatusCode)
		}
		if resp.Header.Get("X-Audio-Sample-Rate") != "24000" || resp.Header.Get("X-Audio-Channels") != "1" || resp.Header.Get("X-Audio-Sample-Format") != "pcm_s16le" {
			t.Fatalf("%s: %v", format, resp.Header)
		}
		if resp.ContentLength != -1 {
			t.Fatalf("%s: a streamed body has no length: %d", format, resp.ContentLength)
		}
	}
	resp, _ := e.speak("tts2", `"input":"x"`)
	if resp.Header.Get("X-Audio-Sample-Rate") != "24000" {
		t.Fatalf("a buffered body carries the headers too: %v", resp.Header)
	}
}

func TestSpeechSSE(t *testing.T) {
	chunks := [][]byte{bytes.Repeat([]byte{1, 2}, 100), bytes.Repeat([]byte{3, 4}, 50), bytes.Repeat([]byte{5, 6}, 10)}
	e := newModalEnv(t, map[string]enginetest.ModalScript{"tts": {Chunks: chunks}}, nil, 0)
	resp, body := e.speak("tts", `"input":"Hello","stream_format":"sse"`)
	if resp.StatusCode != 200 || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") || resp.Header.Get("X-Audio-Sample-Rate") != "24000" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, body)
	}
	events := parseSSE(t, body)
	if len(events) != len(chunks)+1 {
		t.Fatalf("%d events: %s", len(events), body)
	}
	var audio []byte
	for _, ev := range events[:len(chunks)] {
		if ev.Type != "speech.audio.delta" {
			t.Fatalf("%+v", ev)
		}
		raw, err := base64.StdEncoding.DecodeString(ev.Audio)
		if err != nil {
			t.Fatal(err)
		}
		audio = append(audio, raw...)
	}
	if !bytes.Equal(audio, bytes.Join(chunks, nil)) {
		t.Fatal("the deltas do not add up to the audio")
	}
	done := events[len(chunks)]
	if done.Type != "speech.audio.done" || done.SampleRate != 24000 || done.Channels != 1 || done.SampleFormat != "pcm_s16le" ||
		done.Usage.InputCharacters != 5 || done.Usage.AudioBytes != int64(len(audio)) || done.Usage.AudioSeconds <= 0 {
		t.Fatalf("%+v", done)
	}
	if op := e.engine("tts").Speaks()[0]; !op.Stream || op.Format != "pcm16" {
		t.Fatalf("%+v", op)
	}
	e.waitMediaEmpty("tts")
}

func TestSpeechSSEFromAnEngineThatDoesNotStreamIsOneDelta(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	resp, body := e.speak("tts2", `"input":"x","stream_format":"sse","response_format":"wav"`)
	events := parseSSE(t, body)
	if resp.StatusCode != 200 || len(events) != 2 || events[0].Type != "speech.audio.delta" || events[1].Type != "speech.audio.done" {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if raw, _ := base64.StdEncoding.DecodeString(events[0].Audio); len(raw) != 1920 {
		t.Fatalf("the delta is raw PCM, not a WAV file: %d bytes", len(raw))
	}
	if op := e.engine("tts2").Speaks()[0]; op.Stream || op.Format != "pcm16" {
		t.Fatalf("%+v", op)
	}
}

func TestSpeechSSEFailureIsAnEventNotACutConnection(t *testing.T) {
	e := newModalEnv(t, map[string]enginetest.ModalScript{"tts": {FailAfterChunks: 1}}, nil, 0)
	resp, body := e.speak("tts", `"input":"x","stream_format":"sse"`)
	if resp.StatusCode != 200 || !strings.Contains(string(body), `"error"`) || strings.Contains(string(body), "speech.audio.done") {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
}

func TestSpeechTimeToFirstAudioIsRecorded(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	if resp, _ := e.speak("tts", `"input":"x","response_format":"pcm"`); resp.StatusCode != 200 {
		t.Fatal(resp.StatusCode)
	}
	_, reqs := e.get("/admin/api/requests")
	if jget(t, reqs, "requests.0.ttft_ms") == nil {
		t.Fatalf("the journal lacks the time to first audio: %s", reqs)
	}
	_, m := e.get("/metrics")
	if v, ok := lookupMetric(m, `silica:modality_time_to_first_output_seconds_count{kind="tts",route="speech"}`); !ok || v != 1 {
		t.Fatalf("metric: %v %v", v, ok)
	}
}

func TestSpeechStreamIsNotCutByTheRequestTimeoutWhileItKeepsProducing(t *testing.T) {
	chunks := make([][]byte, 6)
	for i := range chunks {
		chunks[i] = make([]byte, 480)
	}
	e := newModalEnv(t, map[string]enginetest.ModalScript{"tts": {Chunks: chunks, ChunkDelay: 100 * time.Millisecond}},
		func(c *config.Config) { c.Server.RequestTimeout = 300 * time.Millisecond }, 0)
	start := time.Now()
	resp, body := e.speak("tts", `"input":"x","response_format":"pcm"`)
	if resp.StatusCode != 200 || len(body) != 6*480 || time.Since(start) < 550*time.Millisecond {
		t.Fatalf("%d %d bytes after %v", resp.StatusCode, len(body), time.Since(start))
	}
}

func TestSpeechClientDisconnectCancelsTheEngine(t *testing.T) {
	chunks := make([][]byte, 50)
	for i := range chunks {
		chunks[i] = make([]byte, 480)
	}
	e := newModalEnv(t, map[string]enginetest.ModalScript{"tts": {Chunks: chunks, ChunkDelay: 100 * time.Millisecond}}, nil, 0)
	ctx, cancel := context.WithCancel(context.Background())
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, e.ts.URL+"/v1/audio/speech", strings.NewReader(`{"model":"tts","input":"x","response_format":"pcm"}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := resp.Body.Read(make([]byte, 100)); err != nil {
		t.Fatalf("the first audio must arrive while the rest is still being made: %v", err)
	}
	cancel()
	_ = resp.Body.Close()
	waitFor(t, "the engine to be asked to cancel", func() bool { return len(e.engine("tts").Cancels()) > 0 })
	e.waitMediaEmpty("tts")
}
