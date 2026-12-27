package wire

import (
	"encoding/json"
	"testing"
)

func TestDecodeLiveEvents(t *testing.T) {
	for payload, want := range map[string]string{
		`{"ev":"transcript_ready","id":"s1","sample_rate":16000,"delay_ms":1120,"incremental":true,"max_pending_seconds":60.0}`:                                 EvTranscriptReady,
		`{"ev":"transcript_delta","id":"s1","turn":0,"text":" hi"}`:                                                                                             EvTranscriptDelta,
		`{"ev":"transcript_turn","id":"s1","turn":0,"text":"hi","language":null,"duration_s":1.5,"usage":{"audio_seconds":1.5},"revised":false}`:                EvTranscriptTurn,
		`{"ev":"transcript_end","id":"s1","turns":1,"usage":{"audio_seconds":1.5},"timing":{"queue_ms":0.1,"compute_ms":4.0},"uncommitted_audio_seconds":0.25}`: EvTranscriptEnd,
	} {
		ev, err := DecodeEvent([]byte(payload))
		if err != nil || ev == nil || ev.eventName() != want {
			t.Fatalf("%s: %v %v", want, ev, err)
		}
	}
	ev, err := DecodeEvent([]byte(`{"ev":"transcript_turn","id":"s1","turn":2,"text":"x","language":"en","duration_s":1,"usage":{"audio_seconds":1},"revised":true}`))
	if err != nil {
		t.Fatal(err)
	}
	turn := ev.(TranscriptTurn)
	if turn.Turn != 2 || turn.Language == nil || *turn.Language != "en" || !turn.Revised || turn.Usage.AudioSeconds != 1 {
		t.Fatalf("%+v", turn)
	}
}

func TestLiveOpsEncode(t *testing.T) {
	lang, delay := "en", 320
	b, err := json.Marshal(TranscribeOpen{Op: OpTranscribeOpen, ID: "s1", SampleRate: 16000, Language: &lang, DelayMS: &delay})
	if err != nil || string(b) != `{"op":"transcribe_open","id":"s1","sample_rate":16000,"language":"en","delay_ms":320}` {
		t.Fatalf("%s %v", b, err)
	}
	b, err = json.Marshal(TranscribeOpen{Op: OpTranscribeOpen, ID: "s1", SampleRate: 16000})
	if err != nil || string(b) != `{"op":"transcribe_open","id":"s1","sample_rate":16000}` {
		t.Fatalf("absent options are left out: %s %v", b, err)
	}
}

func TestServesLive(t *testing.T) {
	live := &Capabilities{Operations: append([]string{OpTranscribe}, LiveOps...), ASR: &ASRCaps{Live: &LiveCaps{SampleRate: 16000}}}
	if !live.ServesLive() {
		t.Fatal("a model with asr.live and the four ops serves live")
	}
	noOps := &Capabilities{Operations: []string{OpTranscribe, OpTranscribeOpen}, ASR: &ASRCaps{Live: &LiveCaps{}}}
	for name, c := range map[string]*Capabilities{"nil": nil, "no asr": {}, "no live": {ASR: &ASRCaps{}}, "ops missing": noOps} {
		if c.ServesLive() {
			t.Errorf("%s serves live", name)
		}
	}
}
