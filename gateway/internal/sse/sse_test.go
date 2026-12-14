package sse

import (
	"net/http/httptest"
	"testing"
)

func TestQueueHoldsEventsUntilFlush(t *testing.T) {
	rec := httptest.NewRecorder()
	w := New(rec)
	w.Queue([]byte(`{"a":1}`))
	w.Queue([]byte(`{"b":2}`))
	if rec.Body.Len() != 0 {
		t.Fatalf("queued events must not be written before Flush: %q", rec.Body.String())
	}
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	if got, want := rec.Body.String(), "data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"; got != want {
		t.Fatalf("got %q want %q", got, want)
	}
	if !rec.Flushed {
		t.Fatal("Flush must reach the client")
	}
}

func TestDataKeepsOrderWithQueuedEvents(t *testing.T) {
	rec := httptest.NewRecorder()
	w := New(rec)
	w.Queue([]byte(`1`))
	if err := Data(w, map[string]int{"x": 2}); err != nil {
		t.Fatal(err)
	}
	if err := Event(w, "ping", 3); err != nil {
		t.Fatal(err)
	}
	if err := w.Comment("keep-alive"); err != nil {
		t.Fatal(err)
	}
	if err := w.Done(); err != nil {
		t.Fatal(err)
	}
	want := "data: 1\n\ndata: {\"x\":2}\n\nevent: ping\ndata: 3\n\n: keep-alive\n\ndata: [DONE]\n\n"
	if got := rec.Body.String(); got != want {
		t.Fatalf("got %q want %q", got, want)
	}
}

func TestFlushDropsOversizedBuffer(t *testing.T) {
	rec := httptest.NewRecorder()
	w := New(rec)
	w.Queue(make([]byte, 2*maxRetainedBuffer))
	if err := w.Flush(); err != nil {
		t.Fatal(err)
	}
	if cap(w.buf) > maxRetainedBuffer {
		t.Fatalf("buffer of %d bytes kept after a large event", cap(w.buf))
	}
}
