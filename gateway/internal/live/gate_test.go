package live

import (
	"bytes"
	"encoding/binary"
	"testing"
	"time"
)

const testRate = 16000

// pcm makes ms milliseconds of a constant sample value.
func pcm(ms int, sample int16) []byte {
	n := testRate * ms / 1000
	out := make([]byte, n*2)
	for i := range n {
		binary.LittleEndian.PutUint16(out[i*2:], uint16(sample))
	}
	return out
}

const (
	loud  = int16(3000)
	quiet = int16(20)
)

func TestGateDropsSilence(t *testing.T) {
	g := NewEnergyGate(testRate)
	if out := g.Push(pcm(2000, quiet)); len(out) != 0 {
		t.Fatalf("silence passed: %d bytes", len(out))
	}
}

func TestGateKeepsPreRollAndHangover(t *testing.T) {
	g := NewEnergyGate(testRate)
	g.Push(pcm(990, quiet))
	speech := pcm(30, loud)
	out := g.Push(speech)
	preRoll := len(pcm(int(PreRoll/time.Millisecond), 0))
	if want := preRoll + len(speech); len(out) != want {
		t.Fatalf("onset forwarded %d bytes, want pre-roll and the frame %d", len(out), want)
	}
	if !bytes.Equal(out[preRoll:], speech) {
		t.Fatal("the speech frame is not last")
	}
	// silence is forwarded for the hangover and not beyond
	out = g.Push(pcm(2000, quiet))
	hang := int(Hangover/GateFrame) * len(pcm(int(GateFrame/time.Millisecond), 0)) // whole frames up to the hangover
	if len(out) != hang {
		t.Fatalf("hangover forwarded %d bytes, want %d", len(out), hang)
	}
	if out := g.Push(pcm(500, quiet)); len(out) != 0 {
		t.Fatalf("closed gate forwarded %d bytes", len(out))
	}
}

func TestGateSpeechResetsHangover(t *testing.T) {
	g := NewEnergyGate(testRate)
	g.Push(pcm(30, loud))
	g.Push(pcm(600, quiet))
	if out := g.Push(pcm(30, loud)); len(out) != len(pcm(30, 0)) {
		t.Fatalf("speech inside the hangover was cut: %d", len(out))
	}
	out := g.Push(pcm(600, quiet))
	if len(out) != len(pcm(600, 0)) {
		t.Fatalf("hangover did not restart: %d", len(out))
	}
}

func TestGateFramesIndependentOfChunking(t *testing.T) {
	stream := append(append(pcm(500, quiet), pcm(300, loud)...), pcm(1500, quiet)...)
	whole := NewEnergyGate(testRate).Push(stream)
	for _, size := range []int{2, 100, 958, 2720} {
		g := NewEnergyGate(testRate)
		var got []byte
		for rest := stream; len(rest) > 0; {
			n := min(size, len(rest))
			got = append(got, g.Push(rest[:n])...)
			rest = rest[n:]
		}
		if !bytes.Equal(got, whole) {
			t.Fatalf("chunks of %d bytes gave %d bytes, whole stream %d", size, len(got), len(whole))
		}
	}
}

func TestGateFlushEndsTheTurn(t *testing.T) {
	g := NewEnergyGate(testRate)
	g.Push(pcm(30, loud))
	partial := pcm(10, quiet)
	g.Push(partial)
	if tail := g.Flush(); !bytes.Equal(tail, partial) {
		t.Fatalf("the tail of an open gate is %d bytes, want %d", len(tail), len(partial))
	}
	if out := g.Push(pcm(300, quiet)); len(out) != 0 {
		t.Fatalf("the gate stayed open after the flush: %d bytes", len(out))
	}
	if tail := g.Flush(); tail != nil {
		t.Fatalf("a closed gate returned a tail of %d bytes", len(tail))
	}
}

func TestGateOtherSampleRates(t *testing.T) {
	g := NewEnergyGate(8000)
	frame := make([]byte, 8000*30/1000*2)
	for i := range len(frame) / 2 {
		binary.LittleEndian.PutUint16(frame[i*2:], uint16(loud))
	}
	if out := g.Push(frame); len(out) != len(frame) {
		t.Fatalf("one 30 ms frame at 8 kHz: %d bytes", len(out))
	}
}

func BenchmarkGate(b *testing.B) {
	g := NewEnergyGate(testRate)
	chunk := pcm(85, loud)
	for b.Loop() {
		g.Push(chunk)
	}
}
