package engine

import (
	"context"
	"fmt"
	"log/slog"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Embed runs an embedding request.
func (c *Client) Embed(ctx context.Context, req wire.Embed) (wire.Embeddings, error) {
	req.Op, req.ID = wire.OpEmbed, c.nextOpID()
	ev, err := c.exchange(ctx, req.ID, req, true)
	if err != nil {
		return wire.Embeddings{}, err
	}
	return typed[wire.Embeddings](ev)
}

// Rerank scores documents against a query.
func (c *Client) Rerank(ctx context.Context, req wire.Rerank) (wire.Scores, error) {
	req.Op, req.ID = wire.OpRerank, c.nextOpID()
	ev, err := c.exchange(ctx, req.ID, req, true)
	if err != nil {
		return wire.Scores{}, err
	}
	return typed[wire.Scores](ev)
}

// Transcribe transcribes a file inside the media directory.
func (c *Client) Transcribe(ctx context.Context, req wire.Transcribe) (wire.Transcript, error) {
	req.Op, req.ID = wire.OpTranscribe, c.nextOpID()
	ev, err := c.exchange(ctx, req.ID, req, true)
	if err != nil {
		return wire.Transcript{}, err
	}
	return typed[wire.Transcript](ev)
}

// Separate splits a file inside the media directory into one WAV file per speaker. The files named in the
// reply belong to the caller, who must delete them.
func (c *Client) Separate(ctx context.Context, req wire.Separate) (wire.Separated, error) {
	req.Op, req.ID = wire.OpSeparate, c.nextOpID()
	ev, err := c.exchange(ctx, req.ID, req, true)
	if err != nil {
		return wire.Separated{}, err
	}
	return typed[wire.Separated](ev)
}

func typed[T wire.Event](ev wire.Event) (T, error) {
	v, ok := ev.(T)
	if !ok {
		var zero T
		return zero, fmt.Errorf("%w: %T", ErrUnexpectedReply, ev)
	}
	return v, nil
}

func (c *Client) onCancelled(e wire.Cancelled) {
	c.mu.Lock()
	if c.failLiveLocked(e.ID, ErrOpCancelled) {
		c.mu.Unlock()
		return
	}
	if sp, ok := c.speeches[e.ID]; ok {
		sp.err = ErrOpCancelled
		c.removeSpeechLocked(sp)
		c.mu.Unlock()
		return
	}
	c.mu.Unlock()
	c.finishCall(e.ID, callReply{err: ErrOpCancelled})
}

// Speech delivers the audio frames of one speak op: audio_start and audio_chunk when streamed, then
// audio_end.
type Speech struct {
	// C is closed after audio_end or when the op fails; check Err then.
	C <-chan wire.Event

	id  string
	c   *Client
	ch  chan wire.Event
	err error // guarded by Client.mu
}

// Speak submits a speak op. The engine answers with audio frames only; there is no accepted event.
func (c *Client) Speak(ctx context.Context, req wire.Speak) (*Speech, error) {
	req.Op, req.ID = wire.OpSpeak, c.nextOpID()
	return c.startStream(ctx, req.ID, req)
}

// GenerateImage submits a generate_image op; the stream carries image_progress frames and ends with images.
func (c *Client) GenerateImage(ctx context.Context, req wire.GenerateImage) (*Speech, error) {
	req.Op, req.ID = wire.OpGenerateImage, c.nextOpID()
	return c.startStream(ctx, req.ID, req)
}

func (c *Client) startStream(ctx context.Context, id string, req any) (*Speech, error) {
	ch := make(chan wire.Event, c.bufSize)
	s := &Speech{C: ch, id: id, c: c, ch: ch}
	c.mu.Lock()
	if c.closeErr != nil {
		err := c.closeErr
		c.mu.Unlock()
		return nil, err
	}
	c.speeches[id] = s
	c.mu.Unlock()
	if err := ctx.Err(); err != nil {
		s.Close()
		return nil, fmt.Errorf("starting speech: %w", context.Cause(ctx))
	}
	if err := c.write(req); err != nil {
		s.Close()
		return nil, err
	}
	return s, nil
}

// progressReserve is how many buffer slots progress frames leave to the terminal frame.
const progressReserve = 2

// onProgress delivers a progress frame; progress is best effort, so a full buffer drops it.
func (c *Client) onProgress(id string, ev wire.Event) {
	c.mu.Lock()
	defer c.mu.Unlock()
	// the last slots stay free for the terminal frame, which must never be lost to progress
	if s, ok := c.speeches[id]; ok && len(s.ch) < cap(s.ch)-progressReserve {
		s.ch <- ev
	}
}

func (c *Client) onAudio(id string, ev wire.Event, last bool) {
	c.mu.Lock()
	s, ok := c.speeches[id]
	if !ok {
		c.mu.Unlock()
		return
	}
	select {
	case s.ch <- ev:
		if last {
			c.removeSpeechLocked(s)
		}
		c.mu.Unlock()
	default:
		s.err = ErrSlowConsumer
		c.removeSpeechLocked(s)
		c.mu.Unlock()
		c.log.Warn("speech buffer full, cancelling", slog.String("op", id))
		go c.sendCancel(id)
	}
}

// removeSpeechLocked unregisters the speech and closes its channel; c.mu must be held.
func (c *Client) removeSpeechLocked(s *Speech) {
	if cur, ok := c.speeches[s.id]; ok && cur == s {
		delete(c.speeches, s.id)
		close(s.ch)
	}
}

// Err explains why the speech ended without audio_end; nil after a normal finish.
func (s *Speech) Err() error {
	s.c.mu.Lock()
	defer s.c.mu.Unlock()
	return s.err
}

// Close releases the speech; an unfinished op is cancelled in the engine. Idempotent.
func (s *Speech) Close() {
	s.c.mu.Lock()
	active := s.c.speeches[s.id] == s
	if active {
		s.c.removeSpeechLocked(s)
	}
	s.c.mu.Unlock()
	if active {
		s.c.sendCancel(s.id)
	}
}
