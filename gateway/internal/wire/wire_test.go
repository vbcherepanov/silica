package wire

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"testing"
)

func TestFrameRoundTrip(t *testing.T) {
	var buf bytes.Buffer
	in := Generate{Op: OpGenerate, ID: "a", Kind: KindChat, Priority: 2}
	if err := WriteMessage(&buf, in); err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	if got := binary.BigEndian.Uint32(raw); int(got) != len(raw)-4 {
		t.Fatalf("length prefix %d, payload %d", got, len(raw)-4)
	}
	payload, err := ReadFrame(&buf)
	if err != nil {
		t.Fatal(err)
	}
	var out Generate
	if err := json.Unmarshal(payload, &out); err != nil {
		t.Fatal(err)
	}
	if out.ID != "a" || out.Priority != 2 || out.Kind != KindChat {
		t.Fatalf("round trip mismatch: %+v", out)
	}
}

func TestReadFrameErrors(t *testing.T) {
	oversize := make([]byte, 4)
	binary.BigEndian.PutUint32(oversize, MaxFrameSize+1)
	truncatedPayload := append([]byte{0, 0, 0, 10}, []byte("abc")...)
	tests := []struct {
		name string
		in   []byte
		want error
	}{
		{"empty stream", nil, io.EOF},
		{"truncated header", []byte{0, 0}, io.ErrUnexpectedEOF},
		{"truncated payload", truncatedPayload, io.ErrUnexpectedEOF},
		{"oversize", oversize, ErrFrameTooLarge},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ReadFrame(bytes.NewReader(tc.in))
			if !errors.Is(err, tc.want) {
				t.Fatalf("got %v, want %v", err, tc.want)
			}
		})
	}
}

func TestWriteFrameOversize(t *testing.T) {
	err := WriteFrame(io.Discard, make([]byte, MaxFrameSize+1))
	if !errors.Is(err, ErrFrameTooLarge) {
		t.Fatalf("got %v", err)
	}
}

func TestMaxFrameAccepted(t *testing.T) {
	var buf bytes.Buffer
	if err := WriteFrame(&buf, make([]byte, MaxFrameSize)); err != nil {
		t.Fatal(err)
	}
	p, err := ReadFrame(&buf)
	if err != nil || len(p) != MaxFrameSize {
		t.Fatalf("len=%d err=%v", len(p), err)
	}
}

func TestDecodeEvent(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want string
	}{
		{"ready", `{"ev":"ready","protocol":1,"model":{"max_model_len":8}}`, EvReady},
		{"accepted", `{"ev":"accepted","id":"x","prompt_tokens":3}`, EvAccepted},
		{"error", `{"ev":"error","id":"x","code":"internal","status":500,"message":"m"}`, EvError},
		{"step", `{"ev":"step","d":[{"id":"x","c":"content","t":"a","n":1,"extra":true}]}`, EvStep},
		{"stats", `{"ev":"stats","running":2,"unknown":1}`, EvStats},
		{"result", `{"ev":"result","id":"t","tokens":[1,2],"count":2}`, EvResult},
		{"bye", `{"ev":"bye"}`, EvBye},
		{"fatal", `{"ev":"fatal","message":"boom"}`, EvFatal},
		{"embeddings", `{"ev":"embeddings","id":"x","count":1,"dimensions":2,"data":"AAAAAAAAAAA=","usage":{"prompt_tokens":3}}`, EvEmbeddings},
		{"scores", `{"ev":"scores","id":"x","scores":[0.5],"usage":{"prompt_tokens":3}}`, EvScores},
		{"transcript", `{"ev":"transcript","id":"x","text":"hi","duration":1.5}`, EvTranscript},
		{"audio start", `{"ev":"audio_start","id":"x","sample_rate":24000,"format":"pcm16"}`, EvAudioStart},
		{"audio chunk", `{"ev":"audio_chunk","id":"x","path":"/m/a","offset":0,"length":4}`, EvAudioChunk},
		{"audio end", `{"ev":"audio_end","id":"x","path":"/m/a","format":"wav"}`, EvAudioEnd},
		{"cancelled", `{"ev":"cancelled","id":"x"}`, EvCancelled},
		{"image progress", `{"ev":"image_progress","id":"x","image":0,"step":1,"steps":4}`, EvImageProgress},
		{"separated", `{"ev":"separated","id":"x","sources":[{"speaker":0,"path":"/m/a.wav","samples":8,"bytes":60,"rms":0.1,"active_seconds":1.5}],"sample_rate":16000,"format":"wav","duration_s":1.5,"gain":0.5,"overlap":{"detected":null,"basis":"stream_correlation","segments":[],"overlap_seconds":0,"both_active_seconds":0,"median_correlation":null},"usage":{"audio_seconds":1.5},"timing":{}}`, EvSeparated},
		{"images", `{"ev":"images","id":"x","images":[{"path":"/m/a.png","width":8,"height":8,"seed":1,"bytes":10}],"timing":{}}`, EvImages},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ev, err := DecodeEvent([]byte(tc.in))
			if err != nil || ev == nil || ev.eventName() != tc.want {
				t.Fatalf("ev=%v err=%v", ev, err)
			}
		})
	}
}

func TestDecodeEventUnknownAndMalformed(t *testing.T) {
	if ev, err := DecodeEvent([]byte(`{"ev":"future"}`)); ev != nil || err != nil {
		t.Fatalf("unknown event must be ignored, got %v %v", ev, err)
	}
	if _, err := DecodeEvent([]byte(`{`)); !errors.Is(err, ErrMalformed) {
		t.Fatalf("got %v", err)
	}
	if _, err := DecodeEvent([]byte(`{"ev":"step","d":"nope"}`)); !errors.Is(err, ErrMalformed) {
		t.Fatalf("got %v", err)
	}
}

func TestGenerateOmitsUnsetSampling(t *testing.T) {
	temp := 0.0
	g := Generate{Op: OpGenerate, ID: "i", Kind: KindCompletion, Prompt: &Prompt{Tokens: []int{1, 2}}, Sampling: &Sampling{Temperature: &temp}}
	b, err := json.Marshal(g)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	if string(m["sampling"]) != `{"temperature":0}` {
		t.Fatalf("sampling = %s", m["sampling"])
	}
	if string(m["prompt"]) != `[1,2]` {
		t.Fatalf("prompt = %s", m["prompt"])
	}
	if _, ok := m["messages"]; ok {
		t.Fatal("messages must be omitted")
	}
}

func TestPromptJSON(t *testing.T) {
	var p Prompt
	if err := json.Unmarshal([]byte(`"hi"`), &p); err != nil || p.Text != "hi" || p.IsTokens() {
		t.Fatalf("%+v %v", p, err)
	}
	if err := json.Unmarshal([]byte(`[3,4]`), &p); err != nil || !p.IsTokens() || len(p.Tokens) != 2 {
		t.Fatalf("%+v %v", p, err)
	}
	if err := json.Unmarshal([]byte(`{}`), &p); err == nil {
		t.Fatal("expected error")
	}
}

func TestReadyWithoutKindIsChat(t *testing.T) {
	ev, err := DecodeEvent([]byte(`{"ev":"ready","protocol":1,"model":{"max_model_len":8}}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := ev.(Ready).Model.EffectiveKind(); got != KindChatModel {
		t.Fatalf("kind %q", got)
	}
	ev, _ = DecodeEvent([]byte(`{"ev":"ready","protocol":1,"model":{"kind":"tts","capabilities":{"operations":["speak"],"tts":{"sample_rate":24000,"streaming":true}}}}`))
	m := ev.(Ready).Model
	if m.EffectiveKind() != KindTTSModel || m.Capabilities == nil || m.Capabilities.TTS == nil || m.Capabilities.TTS.SampleRate != 24000 {
		t.Fatalf("%+v", m)
	}
}

func TestCapabilitiesKeepUnknownFieldsUntouched(t *testing.T) {
	in := `{"operations":["transcribe"],"backend":"whisper.cpp","device":"cpu","future":{"x":1},"asr":{"sample_rate":16000,"beam":5}}`
	var c Capabilities
	if err := json.Unmarshal([]byte(in), &c); err != nil {
		t.Fatal(err)
	}
	if c.Backend != "whisper.cpp" || c.Device != "cpu" || c.ASR == nil || c.ASR.SampleRate != 16000 {
		t.Fatalf("%+v", c)
	}
	out, err := json.Marshal(&c)
	if err != nil || string(out) != in {
		t.Fatalf("%s %v", out, err)
	}
	res, err := DecodeProbe([]byte(`{"kind":"asr","supported":true,"capabilities":` + in + `}`))
	if err != nil || res.Capabilities == nil || res.Capabilities.Backend != "whisper.cpp" {
		t.Fatalf("%+v %v", res, err)
	}
}
