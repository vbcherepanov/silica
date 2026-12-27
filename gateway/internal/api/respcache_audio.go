package api

import (
	"encoding/base64"
	"encoding/binary"
	"errors"
	"io"
	"net/http"
	"strconv"

	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/respcache"
	"github.com/vbcherepanov/silica/gateway/internal/sse"
)

// speechReplayChunkBytes is the size of one audio delta of a replayed SSE speech answer.
const speechReplayChunkBytes = 32 << 10

// pcmCapture writes the raw PCM16 of a live speech answer to the cache while it goes to the client. A failure of
// the cache (an answer over the entry cap) ends the capture and never reaches the client.
type pcmCapture struct {
	p      *respcache.Pending
	n      int64
	closed bool
}

func newPCMCapture(p *respcache.Pending) *pcmCapture {
	if p == nil {
		return nil
	}
	return &pcmCapture{p: p}
}

func (c *pcmCapture) write(b []byte) {
	if c == nil || c.closed {
		return
	}
	if _, err := c.p.Write(b); err != nil {
		c.abort()
		return
	}
	c.n += int64(len(b))
}

// abort discards what was captured; it is safe to call after commit.
func (c *pcmCapture) abort() {
	if c == nil || c.closed {
		return
	}
	c.closed = true
	c.p.Abort()
}

// commit stores the captured answer; an empty one is not stored.
func (c *pcmCapture) commit(run *ModalRun, info modalInfo) {
	if c == nil || c.closed {
		return
	}
	if c.n == 0 {
		c.abort()
		return
	}
	info.Bytes = c.n
	c.closed = true
	run.FinishStore(c.p, info)
}

// capturePCM feeds a whole audio file of the engine to the capture as raw samples.
func (o *speechOutput) capturePCM(file []byte) {
	if o.capture == nil {
		return
	}
	if !o.engineWAV {
		o.capture.write(file)
		return
	}
	pcm, ok := wavPCM(file, o.rate)
	if !ok {
		o.capture.abort()
		return
	}
	o.capture.write(pcm)
}

// RIFF layout of the WAV files the engine writes.
const (
	riffChunkHeaderBytes = 8
	riffHeaderBytes      = 12
	wavFmtOffsetRate     = 4
	wavFmtOffsetBits     = 14
	wavFmtOffsetChannels = 2
	wavFmtMinBytes       = 16
)

// wavPCM returns the samples of a mono 16-bit PCM WAV file of the given rate.
func wavPCM(b []byte, rate int) ([]byte, bool) {
	if len(b) < riffHeaderBytes || string(b[0:4]) != "RIFF" || string(b[8:12]) != "WAVE" {
		return nil, false
	}
	fmtOK := false
	for off := riffHeaderBytes; off+riffChunkHeaderBytes <= len(b); {
		id := string(b[off : off+4])
		size := int(binary.LittleEndian.Uint32(b[off+4 : off+8]))
		body := off + riffChunkHeaderBytes
		switch id {
		case "fmt ":
			if size < wavFmtMinBytes || body+size > len(b) {
				return nil, false
			}
			f := b[body : body+size]
			fmtOK = binary.LittleEndian.Uint16(f[0:2]) == wavFormatPCM &&
				binary.LittleEndian.Uint16(f[wavFmtOffsetChannels:]) == monoChannels &&
				int(binary.LittleEndian.Uint32(f[wavFmtOffsetRate:])) == rate &&
				binary.LittleEndian.Uint16(f[wavFmtOffsetBits:]) == bitsPerSample
		case "data":
			if !fmtOK {
				return nil, false
			}
			return b[body:min(body+size, len(b))], true
		}
		off = body + size + size%2
	}
	return nil, false
}

// replaySpeech answers from stored audio in the format of this request: a WAV file, raw PCM or SSE deltas.
func replaySpeech(w http.ResponseWriter, run *ModalRun, j *speechJob) (Units, error) {
	v, err := cachedValue(run)
	if err != nil {
		return Units{}, err
	}
	info := v.Info
	setAudioHeaders(w.Header(), info.Rate)
	pcm := run.CachePayload()
	switch {
	case j.params.SSE:
		err := replaySpeechSSE(w, pcm, info)
		if errors.Is(err, io.ErrUnexpectedEOF) {
			run.CacheCorrupt()
		}
		return v.Info.Units, err
	case j.params.PCM:
		w.Header().Set("Content-Type", contentTypePCM)
		w.Header().Set("Content-Length", strconv.FormatInt(info.Bytes, 10))
		w.WriteHeader(http.StatusOK)
	default:
		w.Header().Set("Content-Type", contentTypeWAV)
		w.Header().Set("Content-Length", strconv.FormatInt(wavHeaderBytes+info.Bytes, 10))
		w.WriteHeader(http.StatusOK)
		if _, err := w.Write(wavHeader(info.Rate, info.Bytes)); err != nil {
			return Units{}, err
		}
	}
	if _, err := io.Copy(w, pcm); err != nil {
		run.CacheCorrupt()
		return Units{}, err
	}
	return info.Units, nil
}

func replaySpeechSSE(w http.ResponseWriter, pcm io.Reader, info modalInfo) error {
	sw := sse.New(w)
	buf := make([]byte, speechReplayChunkBytes)
	for {
		n, err := pcm.Read(buf)
		if n > 0 {
			if serr := sse.Data(sw, openai.SpeechDelta{Type: openai.SpeechDeltaEvent, Audio: base64.StdEncoding.EncodeToString(buf[:n])}); serr != nil {
				return serr
			}
		}
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
	}
	return sse.Data(sw, openai.SpeechDone{
		Type: openai.SpeechDoneEvent, SampleRate: info.Rate, Channels: monoChannels, SampleFormat: openai.SpeechSampleFormat,
		Usage: openai.SpeechUsage{InputCharacters: info.Units.Chars, AudioSeconds: info.Units.AudioOutSeconds, AudioBytes: info.Bytes},
	})
}

// wavHeader is the header of a mono 16-bit PCM WAV file with the given number of sample bytes.
func wavHeader(rate int, dataBytes int64) []byte {
	h := streamingWAVHeader(rate)
	binary.LittleEndian.PutUint32(h[4:], uint32(wavHeaderBytes-riffChunkHeaderBytes+dataBytes))
	binary.LittleEndian.PutUint32(h[40:], uint32(dataBytes))
	return h
}
