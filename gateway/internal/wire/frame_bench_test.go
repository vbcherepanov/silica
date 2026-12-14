package wire

import (
	"bytes"
	"testing"
)

const benchStepFrame = `{"ev":"step","d":[{"id":"chatcmpl-0123456789abcdef0123456789abcdef-0","c":"content","t":" token","n":1}]}`

func benchFrames(count int) []byte {
	var buf bytes.Buffer
	for range count {
		if err := WriteFrame(&buf, []byte(benchStepFrame)); err != nil {
			panic(err)
		}
	}
	return buf.Bytes()
}

// BenchmarkReadDecodeStep is the engine -> gateway cost of one token: read a step frame and decode it.
func BenchmarkReadDecodeStep(b *testing.B) {
	const frames = 1024
	data := benchFrames(frames)
	b.ReportAllocs()
	for b.Loop() {
		fr := NewFrameReader(bytes.NewReader(data))
		for range frames {
			payload, err := fr.Next()
			if err != nil {
				b.Fatal(err)
			}
			if _, err := DecodeEvent(payload); err != nil {
				b.Fatal(err)
			}
		}
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*frames), "ns/frame")
}

func BenchmarkReadFrameUnbuffered(b *testing.B) {
	const frames = 1024
	data := benchFrames(frames)
	b.ReportAllocs()
	for b.Loop() {
		r := bytes.NewReader(data)
		for range frames {
			payload, err := ReadFrame(r)
			if err != nil {
				b.Fatal(err)
			}
			if _, err := DecodeEvent(payload); err != nil {
				b.Fatal(err)
			}
		}
	}
	b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N*frames), "ns/frame")
}

func TestPeekEventName(t *testing.T) {
	tests := []struct {
		in   string
		name string
		ok   bool
	}{
		{`{"ev":"step","d":[]}`, "step", true},
		{`{"ev": "step", "d": []}`, "step", true},
		{`{ "ev" : "accepted","id":"x"}`, "accepted", true},
		{`{"d":[],"ev":"step"}`, "", false},
		{`{"ev":"a\"b"}`, "", false},
		{`{"ev":1}`, "", false},
		{`[]`, "", false},
		{`{"ev":"step`, "", false},
	}
	for _, tc := range tests {
		name, ok := peekEventName([]byte(tc.in))
		if name != tc.name || ok != tc.ok {
			t.Errorf("%s: got %q %v, want %q %v", tc.in, name, ok, tc.name, tc.ok)
		}
	}
}

func TestFrameReaderMatchesReadFrame(t *testing.T) {
	var buf bytes.Buffer
	payloads := []string{`{"a":1}`, `{}`, string(bytes.Repeat([]byte("x"), maxRetainedFrame+10)), `{"b":2}`}
	for _, p := range payloads {
		if err := WriteFrame(&buf, []byte(p)); err != nil {
			t.Fatal(err)
		}
	}
	fr := NewFrameReader(&buf)
	for i, want := range payloads {
		got, err := fr.Next()
		if err != nil || string(got) != want {
			t.Fatalf("frame %d: %v (len %d)", i, err, len(got))
		}
	}
	if _, err := fr.Next(); err == nil || err.Error() != "EOF" {
		t.Fatalf("end of stream: %v", err)
	}
}
