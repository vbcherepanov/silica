// Package wire implements the gateway <-> engine protocol (docs/wire-protocol.md).
package wire

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sync"
)

const (
	// MaxFrameSize is the protocol limit for one frame payload.
	MaxFrameSize = 64 << 20
	// ProtocolVersion is the only protocol version this gateway speaks.
	ProtocolVersion = 1

	headerSize = 4
	// readBufferSize is the socket read buffer of a FrameReader: one read syscall serves every frame already queued.
	readBufferSize = 64 << 10
	// maxRetainedFrame is the largest payload buffer a FrameReader or the write pool keeps for reuse.
	maxRetainedFrame = 1 << 20
)

var (
	ErrFrameTooLarge = errors.New("wire: frame exceeds maximum size")
	ErrMalformed     = errors.New("wire: malformed frame")
)

// WriteFrame writes one length-prefixed frame in a single Write call.
func WriteFrame(w io.Writer, payload []byte) error {
	if len(payload) > MaxFrameSize {
		return fmt.Errorf("%w: %d bytes", ErrFrameTooLarge, len(payload))
	}
	buf := make([]byte, headerSize+len(payload))
	binary.BigEndian.PutUint32(buf, uint32(len(payload)))
	copy(buf[headerSize:], payload)
	if _, err := w.Write(buf); err != nil {
		return fmt.Errorf("wire: write frame: %w", err)
	}
	return nil
}

var writeBuffers = sync.Pool{New: func() any { return new(bytes.Buffer) }}

func getWriteBuffer() *bytes.Buffer {
	if buf, ok := writeBuffers.Get().(*bytes.Buffer); ok {
		return buf
	}
	return new(bytes.Buffer)
}

// WriteMessage marshals msg to JSON and writes it as one frame, in a single Write call.
func WriteMessage[T any](w io.Writer, msg T) error {
	buf := getWriteBuffer()
	defer func() {
		if buf.Cap() <= maxRetainedFrame {
			writeBuffers.Put(buf)
		}
	}()
	buf.Reset()
	buf.Write(make([]byte, headerSize))
	enc := json.NewEncoder(buf)
	if err := enc.Encode(msg); err != nil {
		return fmt.Errorf("wire: marshal message: %w", err)
	}
	// Encode ends the document with a newline, which is not part of the frame.
	frame := bytes.TrimSuffix(buf.Bytes(), []byte{'\n'})
	size := len(frame) - headerSize
	if size > MaxFrameSize {
		return fmt.Errorf("%w: %d bytes", ErrFrameTooLarge, size)
	}
	binary.BigEndian.PutUint32(frame, uint32(size))
	if _, err := w.Write(frame); err != nil {
		return fmt.Errorf("wire: write frame: %w", err)
	}
	return nil
}

// ReadFrame reads one frame payload. A clean end of stream before the header returns io.EOF;
// an end of stream inside a frame returns io.ErrUnexpectedEOF.
func ReadFrame(r io.Reader) ([]byte, error) {
	payload, err := readFrame(r, nil)
	if err != nil {
		return nil, err
	}
	return payload, nil
}

// readFrame reads one frame into buf (grown when too small) and returns the payload slice of it.
func readFrame(r io.Reader, buf []byte) ([]byte, error) {
	var hdr [headerSize]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		if errors.Is(err, io.EOF) {
			return nil, io.EOF
		}
		return nil, fmt.Errorf("wire: read header: %w", err)
	}
	size := binary.BigEndian.Uint32(hdr[:])
	if size > MaxFrameSize {
		return nil, fmt.Errorf("%w: %d bytes", ErrFrameTooLarge, size)
	}
	if uint32(cap(buf)) < size {
		buf = make([]byte, size)
	}
	payload := buf[:size]
	if _, err := io.ReadFull(r, payload); err != nil {
		if errors.Is(err, io.EOF) {
			err = io.ErrUnexpectedEOF
		}
		return nil, fmt.Errorf("wire: read payload: %w", err)
	}
	return payload, nil
}

// FrameReader reads frames from one stream through a read buffer and reuses the payload buffer.
type FrameReader struct {
	r   *bufio.Reader
	buf []byte
}

// NewFrameReader wraps r. Nothing may read r directly afterwards.
func NewFrameReader(r io.Reader) *FrameReader {
	return &FrameReader{r: bufio.NewReaderSize(r, readBufferSize)}
}

// Next reads one frame with the errors of ReadFrame. The payload is only valid until the next call.
func (f *FrameReader) Next() ([]byte, error) {
	payload, err := readFrame(f.r, f.buf)
	if err != nil {
		return nil, err
	}
	if cap(payload) <= maxRetainedFrame {
		f.buf = payload[:0]
	} else {
		f.buf = nil
	}
	return payload, nil
}
