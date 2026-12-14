package media

import (
	"bytes"
	"errors"
)

// Audio container formats the gateway recognises, by content.
const (
	AudioWAV  = "wav"
	AudioFLAC = "flac"
	AudioOGG  = "ogg"
	AudioMP3  = "mp3"
	AudioAAC  = "aac"
	AudioM4A  = "m4a"
	AudioWebM = "webm"
)

// ErrUnknownAudio means the bytes are not a recognised audio container (HTTP 415).
var ErrUnknownAudio = errors.New("not a recognised audio container")

const (
	ftypAt       = 4
	syncMask     = 0xe0
	layerMask    = 0x06
	adtsLayerSet = 0xf6
	adtsLayerVal = 0xf0
	minAudioHead = 12
)

// SniffAudio names the container of an audio upload from its first bytes. File names and declared
// content types are never consulted.
func SniffAudio(data []byte) (string, error) {
	switch {
	case len(data) >= minAudioHead && bytes.Equal(data[:4], []byte("RIFF")) && bytes.Equal(data[8:12], []byte("WAVE")):
		return AudioWAV, nil
	case bytes.HasPrefix(data, []byte("fLaC")):
		return AudioFLAC, nil
	case bytes.HasPrefix(data, []byte("OggS")):
		return AudioOGG, nil
	case bytes.HasPrefix(data, []byte("ID3")):
		return AudioMP3, nil
	case len(data) >= ftypAt+4 && bytes.Equal(data[ftypAt:ftypAt+4], []byte("ftyp")):
		return AudioM4A, nil
	case bytes.HasPrefix(data, []byte{0x1a, 0x45, 0xdf, 0xa3}):
		return AudioWebM, nil
	case len(data) >= 2 && data[0] == 0xff && data[1]&syncMask == syncMask:
		if data[1]&adtsLayerSet == adtsLayerVal {
			return AudioAAC, nil
		}
		if data[1]&layerMask != 0 {
			return AudioMP3, nil
		}
	}
	return "", ErrUnknownAudio
}

const (
	wavHeadLen     = 12
	wavChunkHead   = 8
	wavByteRateAt  = 8
	wavFmtMinLen   = 12
	flacInfoAt     = 8
	flacInfoMinLen = 34
	flacRateAt     = 10
	flacSamplesLow = 0x0f
)

// AudioSeconds is the duration of a wav or flac file, read from its header; ok is false for other
// containers and for headers that do not say.
func AudioSeconds(data []byte, format string) (seconds float64, ok bool) {
	switch format {
	case AudioWAV:
		return wavSeconds(data)
	case AudioFLAC:
		return flacSeconds(data)
	}
	return 0, false
}

func wavSeconds(data []byte) (float64, bool) {
	var byteRate uint32
	for pos := wavHeadLen; pos+wavChunkHead <= len(data); {
		id, size := string(data[pos:pos+4]), int64(le32(data[pos+4:]))
		body := pos + wavChunkHead
		switch id {
		case "fmt ":
			if len(data) < body+wavFmtMinLen {
				return 0, false
			}
			byteRate = le32(data[body+wavByteRateAt:])
		case "data":
			// a streamed file declares an unknown length: take what is there
			if size > int64(len(data)-body) {
				size = int64(len(data) - body)
			}
			if byteRate == 0 {
				return 0, false
			}
			return float64(size) / float64(byteRate), true
		}
		pos = body + int(size) + int(size&1)
		if size < 0 || pos < body {
			return 0, false
		}
	}
	return 0, false
}

func le32(b []byte) uint32 {
	return uint32(b[0]) | uint32(b[1])<<8 | uint32(b[2])<<16 | uint32(b[3])<<24
}

func flacSeconds(data []byte) (float64, bool) {
	if len(data) < flacInfoAt+flacInfoMinLen {
		return 0, false
	}
	info := data[flacInfoAt : flacInfoAt+flacInfoMinLen]
	rate := uint32(info[flacRateAt])<<12 | uint32(info[flacRateAt+1])<<4 | uint32(info[flacRateAt+2])>>4
	samples := uint64(info[flacRateAt+2]&flacSamplesLow)<<32 | uint64(info[flacRateAt+3])<<24 | uint64(info[flacRateAt+4])<<16 |
		uint64(info[flacRateAt+5])<<8 | uint64(info[flacRateAt+6])
	if rate == 0 || samples == 0 {
		return 0, false
	}
	return float64(samples) / float64(rate), true
}
