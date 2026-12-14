package wire

import (
	"encoding/json"
	"reflect"
	"testing"
)

// checkFastStep fails when the fast decoder accepts a frame and encoding/json reads it differently.
func checkFastStep(t *testing.T, frame string) (accepted bool) {
	t.Helper()
	fast, ok := decodeStepFast([]byte(frame))
	if !ok {
		return false
	}
	var want Step
	if err := json.Unmarshal([]byte(frame), &want); err != nil {
		t.Fatalf("fast decoder accepted a frame encoding/json rejects: %s: %v", frame, err)
	}
	if !reflect.DeepEqual(fast, want) {
		t.Fatalf("frame %s:\n fast %+v\n json %+v", frame, fast, want)
	}
	return true
}

func TestDecodeStepFastMatchesEncodingJSON(t *testing.T) {
	accepted := []string{
		`{"ev":"step","d":[]}`,
		`{"ev":"step","d":[{}]}`,
		`{"ev":"step","d":[{"id":"s-0","c":"content","t":" word","n":1}]}`,
		`{"ev": "step", "d": [{"id": "s-0", "c": "reasoning", "t": "x", "n": 12}, {"id": "s-1", "c": "content", "t": "", "n": 0}]}`,
		`{"ev":"step","d":[{"n":3,"t":"a","c":"content","id":"x"}]}`,
		`{"ev":"step","d":[{"id":"a","id":"b","t":"1","t":"2"}]}`,
		`{"ev":"step","d":[{"id":"s","c":"content","t":"quote \" back \\ slash \/ nl \n cr \r tab \t bs \b ff \f","n":1}]}`,
		`{"ev":"step","d":[{"id":"s","c":"content","t":"caf\u00e9 \u4e16\u754c \uD83D\uDE00 \u0000 \u001f","n":1}]}`,
		`{"ev":"step","d":[{"id":"s","c":"content","t":"caf\u00e9 \u4e16\u754c \ud83d\ude00 \u00E9","n":1}]}`,
		"{\"ev\":\"step\",\"d\":[{\"id\":\"s\",\"c\":\"content\",\"t\":\"raw caf\u00e9 \u4e16\u754c \U0001F600\",\"n\":1}]}",
	}
	for _, frame := range accepted {
		if !checkFastStep(t, frame) {
			t.Errorf("fast decoder declined %s", frame)
		}
	}
	declined := []string{
		`{"ev":"step","d":[{"id":"s","c":"content","t":"x","n":1,"fin":"stop"}]}`,
		`{"ev":"step","d":[{"id":"s","lp":[]}]}`,
		`{"ev":"step","d":[{"id":"s","t":"\ud800"}]}`,
		`{"ev":"step","d":[{"id":"s","t":"\udc00"}]}`,
		`{"ev":"step","d":[{"id":"s","t":"\ud83d\u0041"}]}`,
		`{"ev":"step","d":[{"id":"s","t":"\x"}]}`,
		`{"ev":"step","d":[{"id":"s","t":"bad` + "\xff" + `"}]}`,
		`{"ev":"step","d":[{"id":"s","t":"ctl` + "\x01" + `"}]}`,
		`{"ev":"step","d":[{"id":"s","n":-1}]}`,
		`{"ev":"step","d":[{"id":"s","n":1.5}]}`,
		`{"ev":"step","d":[{"id":"s","n":01}]}`,
		`{"ev":"step","d":[{"id":"s","n":1234567890}]}`,
		`{"ev":"step","d":[{"id":null}]}`,
		`{"ev":"step","d":[{"id":"s",}]}`,
		`{"ev":"step","d":[{"id":"s"},]}`,
		`{"ev":"step","d":[{"id":"s"}]} x`,
		`{"ev":"step"}`,
		`{"ev":"step","extra":1,"d":[]}`,
		`{"d":[],"ev":"step"}`,
		`{"ev":"step","d":[{"id":"s"}`,
		`{"ev":"step","d":[{"id":"s","t":"open`,
	}
	for _, frame := range declined {
		if _, ok := decodeStepFast([]byte(frame)); ok {
			t.Errorf("fast decoder accepted %s", frame)
		}
	}
}

func TestDecodeEventStepFallsBack(t *testing.T) {
	ev, err := DecodeEvent([]byte(`{"ev":"step","d":[{"id":"s","c":"content","t":"x","n":1,"fin":"stop","usage":{"prompt_tokens":4,"completion_tokens":1,"cached_tokens":2}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	d := ev.(Step).Deltas[0]
	if d.Fin != "stop" || d.Usage == nil || d.Usage.CachedTokens != 2 {
		t.Fatalf("%+v", d)
	}
}

func FuzzDecodeStepFast(f *testing.F) {
	f.Add(`{"ev":"step","d":[{"id":"s-0","c":"content","t":" word","n":1}]}`)
	f.Add(`{"ev":"step","d":[{"id":"s","t":"\ud83d\ude00\n\"","n":2},{}]}`)
	f.Add(`{"ev": "step", "d": []}`)
	f.Fuzz(func(t *testing.T, frame string) {
		checkFastStep(t, frame)
	})
}

func BenchmarkDecodeStepFast(b *testing.B) {
	payload := []byte(benchStepFrame)
	b.ReportAllocs()
	for b.Loop() {
		if _, ok := decodeStepFast(payload); !ok {
			b.Fatal("declined")
		}
	}
}
