package media

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/gif"
	"image/jpeg"
	"image/png"
	"io"
	"strings"
)

// Image formats the gateway recognises, by content.
const (
	FormatPNG  = "png"
	FormatJPEG = "jpeg"
	FormatGIF  = "gif"
	FormatWebP = "webp"
	FormatBMP  = "bmp"
)

var (
	// ErrUnknownFormat means the bytes are not one of the recognised formats (HTTP 415).
	ErrUnknownFormat = errors.New("not a recognised image format")
	// ErrCorrupt means the header of a recognised format is damaged or has no usable size (HTTP 400).
	ErrCorrupt = errors.New("damaged image header")
)

// Image is what the header of an image file says.
type Image struct {
	Format string
	Width  int
	Height int
}

// Pixels is width x height.
func (i Image) Pixels() int64 { return int64(i.Width) * int64(i.Height) }

// Ext is the file extension the gateway gives the file; it depends on the sniffed format only.
func (i Image) Ext() string {
	if i.Format == FormatJPEG {
		return "jpg"
	}
	return i.Format
}

// Magic numbers and header offsets of the formats.
const (
	pngSignature  = "\x89PNG\r\n\x1a\n"
	pngIHDR       = "IHDR"
	pngIHDRAt     = 8
	pngSizeAt     = 16
	gifSizeAt     = 6
	bmpSizeAt     = 18
	bmpCoreHeader = 12
	webpChunkAt   = 12
	webpDataAt    = 20
	riffHeader    = 12
	maxDimension  = 1 << 30
)

// SniffImage identifies the format from the content and reads the pixel size from the header only,
// without decoding any pixels: the size is checked against the cap before anything is decoded.
func SniffImage(data []byte) (Image, error) {
	var (
		img Image
		err error
	)
	switch {
	case bytes.HasPrefix(data, []byte(pngSignature)):
		img.Format = FormatPNG
		img.Width, img.Height, err = decodeConfig(data, png.DecodeConfig)
	case bytes.HasPrefix(data, []byte("\xff\xd8\xff")):
		img.Format = FormatJPEG
		img.Width, img.Height, err = decodeConfig(data, jpeg.DecodeConfig)
	case bytes.HasPrefix(data, []byte("GIF87a")), bytes.HasPrefix(data, []byte("GIF89a")):
		img.Format = FormatGIF
		img.Width, img.Height, err = decodeConfig(data, gif.DecodeConfig)
	case bytes.HasPrefix(data, []byte("BM")):
		img.Format = FormatBMP
		img.Width, img.Height, err = bmpSize(data)
	case len(data) >= riffHeader && bytes.Equal(data[:4], []byte("RIFF")) && bytes.Equal(data[8:12], []byte("WEBP")):
		img.Format = FormatWebP
		img.Width, img.Height, err = webpSize(data)
	default:
		return Image{}, ErrUnknownFormat
	}
	if err != nil {
		return Image{}, err
	}
	if img.Width <= 0 || img.Height <= 0 || img.Width > maxDimension || img.Height > maxDimension {
		return Image{}, fmt.Errorf("%w: size %dx%d", ErrCorrupt, img.Width, img.Height)
	}
	return img, nil
}

func decodeConfig(data []byte, f func(r io.Reader) (image.Config, error)) (width, height int, err error) {
	cfg, err := f(bytes.NewReader(data))
	if err != nil {
		return 0, 0, fmt.Errorf("%w: %w", ErrCorrupt, err)
	}
	return cfg.Width, cfg.Height, nil
}

func bmpSize(data []byte) (width, height int, err error) {
	if len(data) < bmpSizeAt+4 {
		return 0, 0, fmt.Errorf("%w: short bmp", ErrCorrupt)
	}
	if binary.LittleEndian.Uint32(data[bmpSizeAt-4:]) == bmpCoreHeader {
		return int(binary.LittleEndian.Uint16(data[bmpSizeAt:])), int(binary.LittleEndian.Uint16(data[bmpSizeAt+2:])), nil
	}
	if len(data) < bmpSizeAt+8 {
		return 0, 0, fmt.Errorf("%w: short bmp", ErrCorrupt)
	}
	w := int64(int32(binary.LittleEndian.Uint32(data[bmpSizeAt:])))
	h := int64(int32(binary.LittleEndian.Uint32(data[bmpSizeAt+4:])))
	if h < 0 {
		h = -h
	}
	if w < 0 || w > maxDimension || h > maxDimension {
		return 0, 0, fmt.Errorf("%w: bmp size", ErrCorrupt)
	}
	return int(w), int(h), nil
}

func webpSize(data []byte) (width, height int, err error) {
	short := fmt.Errorf("%w: short webp", ErrCorrupt)
	if len(data) < webpDataAt+10 {
		return 0, 0, short
	}
	switch string(data[webpChunkAt : webpChunkAt+4]) {
	case "VP8 ":
		if !bytes.Equal(data[webpDataAt+3:webpDataAt+6], []byte{0x9d, 0x01, 0x2a}) {
			return 0, 0, fmt.Errorf("%w: webp lossy start code", ErrCorrupt)
		}
		w := int(binary.LittleEndian.Uint16(data[webpDataAt+6:]) & 0x3fff)
		h := int(binary.LittleEndian.Uint16(data[webpDataAt+8:]) & 0x3fff)
		return w, h, nil
	case "VP8L":
		if data[webpDataAt] != 0x2f {
			return 0, 0, fmt.Errorf("%w: webp lossless signature", ErrCorrupt)
		}
		b := data[webpDataAt+1 : webpDataAt+5]
		w := 1 + (int(b[0]) | int(b[1]&0x3f)<<8)
		h := 1 + (int(b[1]>>6) | int(b[2])<<2 | int(b[3]&0x0f)<<10)
		return w, h, nil
	case "VP8X":
		if len(data) < webpDataAt+10 {
			return 0, 0, short
		}
		w := 1 + (int(data[webpDataAt+4]) | int(data[webpDataAt+5])<<8 | int(data[webpDataAt+6])<<16)
		h := 1 + (int(data[webpDataAt+7]) | int(data[webpDataAt+8])<<8 | int(data[webpDataAt+9])<<16)
		return w, h, nil
	}
	return 0, 0, fmt.Errorf("%w: webp chunk %q", ErrCorrupt, strings.TrimSpace(string(data[webpChunkAt:webpChunkAt+4])))
}

// FormatAllowed reports whether format is among the engine's accepted formats; jpg/jpeg are one format.
func FormatAllowed(format string, allowed []string) bool {
	for _, a := range allowed {
		if sameFormat(strings.ToLower(a), format) {
			return true
		}
	}
	return false
}

func sameFormat(a, b string) bool {
	return canonicalFormat(a) == canonicalFormat(b)
}

func canonicalFormat(f string) string {
	switch f {
	case "jpg", "jpeg", "jpe":
		return FormatJPEG
	case "mp4", "m4a":
		return "m4a"
	case "mkv", "matroska", "webm":
		return "webm"
	case "oga", "opus":
		return "ogg"
	case "wave":
		return "wav"
	}
	return f
}
