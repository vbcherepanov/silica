package live

import (
	"encoding/binary"
	"math"
	"time"
)

// Parameters of the energy gate. The speech threshold and the frame length are those of the Cicada client's own
// voice activity detector, so the gate and the client agree on what is silence.
const (
	// SpeechRMS is the root mean square, on a scale of -1 to 1, from which a frame counts as speech.
	SpeechRMS = 0.01
	// GateFrame is the length of one analysed frame (480 samples at 16 kHz).
	GateFrame = 30 * time.Millisecond
	// Hangover is how long the gate stays open after the last speech frame: long enough to carry the pauses
	// inside a sentence and the right context a streaming model needs to finish the last word, which a client
	// that commits after 0.5 s of quiet would otherwise cut.
	Hangover = 800 * time.Millisecond
	// PreRoll is the audio before the first speech frame that is sent with it, so a soft onset is not clipped.
	PreRoll = 300 * time.Millisecond

	bytesPerSample = 2
	pcmScale       = 32768.0
	msPerSecond    = 1000
)

// Gate decides which audio of a stream is worth sending to the model. The implementation here is energy based;
// a model VAD can replace it behind the same interface.
type Gate interface {
	// Push consumes PCM16 little-endian mono audio (a whole number of samples, any length) and returns the part
	// to forward, in order; nil when the audio is silence.
	Push(pcm []byte) []byte
	// Flush ends the turn: it returns the audio still held back when the gate is open (a frame that is not
	// complete) and closes the gate, dropping the pre-roll.
	Flush() []byte
}

// EnergyGate is a Gate that opens on the first frame whose RMS reaches the threshold and closes when the
// frames stay below it for longer than the hangover.
type EnergyGate struct {
	frameBytes   int
	frameDur     time.Duration
	preRollBytes int
	threshold    float64
	hangover     time.Duration
	open         bool
	quiet        time.Duration
	partial      []byte
	preRoll      []byte
}

// NewEnergyGate builds the gate for audio at sampleRate.
func NewEnergyGate(sampleRate int) *EnergyGate {
	frameSamples := int(int64(sampleRate) * GateFrame.Milliseconds() / msPerSecond)
	return &EnergyGate{
		frameBytes:   frameSamples * bytesPerSample,
		frameDur:     GateFrame,
		preRollBytes: int(int64(sampleRate)*PreRoll.Milliseconds()/msPerSecond) * bytesPerSample,
		threshold:    SpeechRMS,
		hangover:     Hangover,
	}
}

// Push implements Gate.
func (g *EnergyGate) Push(pcm []byte) []byte {
	var out []byte
	data := pcm
	if len(g.partial) > 0 {
		need := g.frameBytes - len(g.partial)
		if len(data) < need {
			g.partial = append(g.partial, data...)
			return nil
		}
		frame := make([]byte, 0, g.frameBytes)
		frame = append(append(frame, g.partial...), data[:need]...)
		g.partial = g.partial[:0]
		out = g.frame(out, frame)
		data = data[need:]
	}
	for len(data) >= g.frameBytes {
		out = g.frame(out, data[:g.frameBytes])
		data = data[g.frameBytes:]
	}
	g.partial = append(g.partial, data...)
	return out
}

// frame feeds one complete frame through the gate and appends what it lets pass to out.
func (g *EnergyGate) frame(out, frame []byte) []byte {
	speech := rms(frame) >= g.threshold
	if !g.open {
		if !speech {
			g.keepPreRoll(frame)
			return out
		}
		g.open, g.quiet = true, 0
		out = append(out, g.preRoll...)
		g.preRoll = g.preRoll[:0]
		return append(out, frame...)
	}
	if speech {
		g.quiet = 0
		return append(out, frame...)
	}
	g.quiet += g.frameDur
	if g.quiet > g.hangover {
		g.open = false
		g.keepPreRoll(frame)
		return out
	}
	return append(out, frame...)
}

func (g *EnergyGate) keepPreRoll(frame []byte) {
	g.preRoll = append(g.preRoll, frame...)
	if over := len(g.preRoll) - g.preRollBytes; over > 0 {
		g.preRoll = append(g.preRoll[:0], g.preRoll[over:]...)
	}
}

// Flush implements Gate.
func (g *EnergyGate) Flush() []byte {
	var tail []byte
	if g.open && len(g.partial) > 0 {
		tail = append(tail, g.partial...)
	}
	g.open, g.quiet = false, 0
	g.partial = g.partial[:0]
	g.preRoll = g.preRoll[:0]
	return tail
}

// rms is the root mean square of PCM16 samples on a scale of -1 to 1.
func rms(frame []byte) float64 {
	n := len(frame) / bytesPerSample
	if n == 0 {
		return 0
	}
	var sum float64
	for i := range n {
		v := float64(int16(binary.LittleEndian.Uint16(frame[i*bytesPerSample:]))) / pcmScale
		sum += v * v
	}
	return math.Sqrt(sum / float64(n))
}
