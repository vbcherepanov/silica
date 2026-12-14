package media

import (
	"bytes"
	"errors"
)

// Video container formats the gateway recognises, by content.
const (
	VideoMP4  = "mp4"
	VideoWebM = "webm"
	VideoAVI  = "avi"
)

// ErrUnknownVideo means the bytes are not a recognised video container (HTTP 415).
var ErrUnknownVideo = errors.New("not a recognised video container")

const (
	videoFtypAt  = 4
	videoAVIAt   = 8
	minVideoHead = 12
)

// SniffVideo names the container of a video from its first bytes: MP4 and QuickTime share one signature,
// Matroska and WebM another. File names and declared content types are never consulted.
func SniffVideo(data []byte) (string, error) {
	switch {
	case len(data) >= videoFtypAt+4 && bytes.Equal(data[videoFtypAt:videoFtypAt+4], []byte("ftyp")):
		return VideoMP4, nil
	case bytes.HasPrefix(data, []byte{0x1a, 0x45, 0xdf, 0xa3}):
		return VideoWebM, nil
	case len(data) >= minVideoHead && bytes.Equal(data[:4], []byte("RIFF")) && bytes.Equal(data[videoAVIAt:videoAVIAt+4], []byte("AVI ")):
		return VideoAVI, nil
	}
	return "", ErrUnknownVideo
}
