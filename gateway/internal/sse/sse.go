// Package sse writes Server-Sent Events.
package sse

import (
	"encoding/json"
	"fmt"
	"net/http"
)

const (
	// initialBuffer is the room a Writer reserves for queued events.
	initialBuffer = 1 << 10
	// maxRetainedBuffer is the largest event buffer a Writer keeps between flushes.
	maxRetainedBuffer = 64 << 10
)

// Writer streams events to one client. Data, Event, Done and Comment flush at once; Queue holds events
// back until Flush so that events that are ready together leave in one write.
type Writer struct {
	w   http.ResponseWriter
	rc  *http.ResponseController
	buf []byte
}

// New sends the SSE headers and returns a Writer.
func New(w http.ResponseWriter) *Writer {
	h := w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	return &Writer{w: w, rc: http.NewResponseController(w), buf: make([]byte, 0, initialBuffer)}
}

// Flush writes the queued events and pushes them to the client.
func (s *Writer) Flush() error {
	if len(s.buf) > 0 {
		_, err := s.w.Write(s.buf)
		if cap(s.buf) > maxRetainedBuffer {
			s.buf = make([]byte, 0, initialBuffer)
		} else {
			s.buf = s.buf[:0]
		}
		if err != nil {
			return fmt.Errorf("write sse event: %w", err)
		}
	}
	if err := s.rc.Flush(); err != nil {
		return fmt.Errorf("flush sse: %w", err)
	}
	return nil
}

// Queue frames payload (already JSON) as a data event and holds it until Flush.
func (s *Writer) Queue(payload []byte) {
	s.buf = append(s.buf, "data: "...)
	s.buf = append(s.buf, payload...)
	s.buf = append(s.buf, '\n', '\n')
}

// Data writes `data: <json>\n\n`.
func Data[T any](s *Writer, v T) error {
	return s.write("", v)
}

// Event writes `event: <name>\ndata: <json>\n\n`.
func Event[T any](s *Writer, name string, v T) error {
	return s.write(name, v)
}

func (s *Writer) write(name string, v any) error {
	payload, err := json.Marshal(v)
	if err != nil {
		return fmt.Errorf("marshal sse payload: %w", err)
	}
	return s.raw(name, payload)
}

// Done writes the OpenAI stream terminator.
func (s *Writer) Done() error {
	return s.raw("", []byte("[DONE]"))
}

// Comment writes a keep-alive comment line.
func (s *Writer) Comment(text string) error {
	s.buf = append(s.buf, ": "...)
	s.buf = append(s.buf, text...)
	s.buf = append(s.buf, '\n', '\n')
	return s.Flush()
}

func (s *Writer) raw(name string, payload []byte) error {
	if name != "" {
		s.buf = append(s.buf, "event: "...)
		s.buf = append(s.buf, name...)
		s.buf = append(s.buf, '\n')
	}
	s.Queue(payload)
	return s.Flush()
}
