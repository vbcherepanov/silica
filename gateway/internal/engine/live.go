package engine

import (
	"context"
	"encoding/base64"
	"fmt"
	"log/slog"
	"sync"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// liveBufferSize is how many events of one live session may wait for its consumer. Deltas are small and
// the consumer forwards them at once; a consumer that falls this far behind fails its session.
const liveBufferSize = 1024

// LiveSession is the gateway end of one live transcription session of an engine: audio goes in with Append and
// Commit, text comes out of C.
type LiveSession struct {
	// C delivers transcript_ready, transcript_delta, transcript_turn and transcript_end; it is closed after the
	// terminal frame or when the session fails, check Err then.
	C <-chan wire.Event

	id string
	c  *Client
	ch chan wire.Event

	mu   sync.Mutex // serialises the numbering with the write, so seq and turn reach the engine in order
	seq  uint64
	turn uint64

	err error // guarded by Client.mu
}

// OpenLive sends transcribe_open; the session is usable at once, the engine confirms it with transcript_ready.
func (c *Client) OpenLive(ctx context.Context, req wire.TranscribeOpen) (*LiveSession, error) {
	req.Op, req.ID = wire.OpTranscribeOpen, c.nextOpID()
	ch := make(chan wire.Event, liveBufferSize)
	s := &LiveSession{C: ch, id: req.ID, c: c, ch: ch}
	c.mu.Lock()
	if c.closeErr != nil {
		err := c.closeErr
		c.mu.Unlock()
		return nil, err
	}
	c.lives[s.id] = s
	c.mu.Unlock()
	if err := ctx.Err(); err != nil {
		s.Close()
		return nil, fmt.Errorf("opening live session: %w", context.Cause(ctx))
	}
	if err := c.write(req); err != nil {
		s.Close()
		return nil, err
	}
	return s, nil
}

// ID is the engine id of the session.
func (s *LiveSession) ID() string { return s.id }

// Append sends PCM16 little-endian mono audio; the engine numbers it by the order of the calls.
func (s *LiveSession) Append(pcm []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	msg := wire.TranscribeAppend{Op: wire.OpTranscribeAppend, ID: s.id, Seq: s.seq, Audio: base64.StdEncoding.EncodeToString(pcm)}
	if err := s.c.write(msg); err != nil {
		return err
	}
	s.seq++
	return nil
}

// Commit ends the current turn; the engine answers with exactly one transcript_turn for it.
func (s *LiveSession) Commit() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.c.write(wire.TranscribeCommit{Op: wire.OpTranscribeCommit, ID: s.id, Turn: s.turn}); err != nil {
		return err
	}
	s.turn++
	return nil
}

// EndInput says no more audio comes; the engine finishes the committed turns and ends with transcript_end.
func (s *LiveSession) EndInput() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.c.write(wire.TranscribeClose{Op: wire.OpTranscribeClose, ID: s.id})
}

// Err explains why the session ended without transcript_end; nil after a normal end.
func (s *LiveSession) Err() error {
	s.c.mu.Lock()
	defer s.c.mu.Unlock()
	return s.err
}

// Close releases the session; one that is still running is cancelled in the engine. Idempotent.
func (s *LiveSession) Close() {
	s.c.mu.Lock()
	active := s.c.lives[s.id] == s
	if active {
		s.c.removeLiveLocked(s)
	}
	s.c.mu.Unlock()
	if active {
		s.c.sendCancel(s.id)
	}
}

// onLive delivers one event of a live session; the terminal one ends it.
func (c *Client) onLive(id string, ev wire.Event, last bool) {
	c.mu.Lock()
	s, ok := c.lives[id]
	if !ok {
		c.mu.Unlock()
		return
	}
	select {
	case s.ch <- ev:
		if last {
			c.removeLiveLocked(s)
		}
		c.mu.Unlock()
	default:
		s.err = ErrSlowConsumer
		c.removeLiveLocked(s)
		c.mu.Unlock()
		c.log.Warn("live session buffer full, cancelling", slog.String("session", id))
		go c.sendCancel(id)
	}
}

// removeLiveLocked unregisters the session and closes its channel; c.mu must be held.
func (c *Client) removeLiveLocked(s *LiveSession) {
	if cur, ok := c.lives[s.id]; ok && cur == s {
		delete(c.lives, s.id)
		close(s.ch)
	}
}

// failLiveLocked ends the live session id with err and reports whether there was one; c.mu must be held.
func (c *Client) failLiveLocked(id string, err error) bool {
	s, ok := c.lives[id]
	if ok {
		s.err = err
		c.removeLiveLocked(s)
	}
	return ok
}
