package engine

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"sync"
	"sync/atomic"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	// DefaultStreamBuffer is the most deltas one sequence may have pending; overflow cancels the sequence.
	DefaultStreamBuffer = 1024
	writeTimeout        = 10 * time.Second
)

// StatsUpdate is delivered to the stats handler for every stats event.
type StatsUpdate struct {
	Stats wire.Stats
	// Raw is the event frame verbatim, kept for the admin API.
	Raw []byte
}

// StatsHandler must not block: it runs on the reader goroutine.
type StatsHandler func(StatsUpdate)

type acceptResult struct {
	promptTokens int
	err          error
}

// Stream delivers the deltas of one sequence. Pending deltas wait in a queue that grows with use, so an
// idle or short sequence costs no buffer up front.
type Stream struct {
	PromptTokens int

	id       string
	c        *Client
	accepted chan acceptResult
	acked    bool  // guarded by Client.mu
	err      error // guarded by Client.mu

	qmu    sync.Mutex
	queue  []wire.Delta // pending deltas, oldest at head
	head   int
	limit  int
	ended  bool          // no delta will be queued any more
	notify chan struct{} // holds one token while the consumer may have something to read
}

func newStream(c *Client, id string) *Stream {
	return &Stream{
		id: id, c: c, limit: c.bufSize,
		accepted: make(chan acceptResult, 1),
		notify:   make(chan struct{}, 1),
	}
}

// push queues d; false means the queue is full and d was dropped.
func (s *Stream) push(d wire.Delta) bool {
	s.qmu.Lock()
	if len(s.queue)-s.head >= s.limit {
		s.qmu.Unlock()
		return false
	}
	s.queue = append(s.queue, d)
	s.qmu.Unlock()
	s.wake()
	return true
}

// finish marks the end of the stream; queued deltas stay readable.
func (s *Stream) finish() {
	s.qmu.Lock()
	s.ended = true
	s.qmu.Unlock()
	s.wake()
}

func (s *Stream) wake() {
	select {
	case s.notify <- struct{}{}:
	default:
	}
}

// pop returns the oldest pending delta and whether the stream is over and drained.
func (s *Stream) pop() (d wire.Delta, ok, over bool) {
	s.qmu.Lock()
	defer s.qmu.Unlock()
	if s.head < len(s.queue) {
		d = s.queue[s.head]
		s.queue[s.head] = wire.Delta{}
		s.head++
		if s.head == len(s.queue) {
			s.queue, s.head = s.queue[:0], 0
		}
		return d, true, false
	}
	return wire.Delta{}, false, s.ended
}

// Recv returns the next delta, waiting for one. It returns io.EOF once the stream ended and every
// delta was read (see Err for why), and the cause of ctx when ctx is done first.
func (s *Stream) Recv(ctx context.Context) (wire.Delta, error) {
	for {
		if ctx.Err() != nil {
			return wire.Delta{}, context.Cause(ctx)
		}
		d, ok, over := s.pop()
		if ok {
			return d, nil
		}
		if over {
			return wire.Delta{}, io.EOF
		}
		select {
		case <-s.notify:
		case <-ctx.Done():
		}
	}
}

// TryRecv returns the next delta only when one is already pending.
func (s *Stream) TryRecv() (wire.Delta, bool) {
	d, ok, _ := s.pop()
	return d, ok
}

type callReply struct {
	ev  wire.Event
	err error
}

// Client multiplexes sequences over one engine connection.
type Client struct {
	conn    net.Conn
	log     *slog.Logger
	ready   wire.Ready
	onStats StatsHandler
	bufSize int
	media   *media.Dir

	wmu sync.Mutex

	mu       sync.Mutex
	streams  map[string]*Stream
	speeches map[string]*Speech
	lives    map[string]*LiveSession
	calls    map[string]chan callReply
	closeErr error
	statsRaw []byte

	callSeq atomic.Uint64
	done    chan struct{}
	bye     chan struct{}
	byeOnce sync.Once
}

func newClient(conn net.Conn, ready wire.Ready, log *slog.Logger, onStats StatsHandler, bufSize int) *Client {
	if bufSize <= 0 {
		bufSize = DefaultStreamBuffer
	}
	c := &Client{
		conn: conn, log: log, ready: ready, onStats: onStats, bufSize: bufSize,
		streams:  make(map[string]*Stream),
		speeches: make(map[string]*Speech),
		lives:    make(map[string]*LiveSession),
		calls:    make(map[string]chan callReply),
		done:     make(chan struct{}),
		bye:      make(chan struct{}),
	}
	go c.readLoop()
	return c
}

// Ready returns the ready event received during the handshake.
func (c *Client) Ready() wire.Ready { return c.ready }

// Media is the media directory of this engine instance; nil when the supervisor has none.
func (c *Client) Media() *media.Dir { return c.media }

// Done is closed when the connection is gone.
func (c *Client) Done() <-chan struct{} { return c.done }

// Bye is closed when the engine announced a clean shutdown.
func (c *Client) Bye() <-chan struct{} { return c.bye }

// Err returns why the client stopped; nil while it is running.
func (c *Client) Err() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.closeErr
}

// LastStats returns the last stats frame verbatim.
func (c *Client) LastStats() ([]byte, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.statsRaw, c.statsRaw != nil
}

func (c *Client) readLoop() {
	var cause error
	frames := wire.NewFrameReader(c.conn)
	for {
		payload, err := frames.Next()
		if err != nil {
			cause = err
			break
		}
		ev, err := wire.DecodeEvent(payload)
		if err != nil {
			cause = err
			break
		}
		if fatal, ok := ev.(wire.Fatal); ok {
			cause = fmt.Errorf("engine fatal: %s", cleanReason(fatal.Message))
			break
		}
		c.dispatch(ev, payload)
	}
	c.terminate(cause)
}

func (c *Client) dispatch(ev wire.Event, raw []byte) {
	switch e := ev.(type) {
	case wire.Accepted:
		c.onAccepted(e)
	case wire.ErrorEvent:
		c.onError(e)
	case wire.Step:
		c.onStep(e)
	case wire.Result:
		c.finishCall(e.ID, callReply{ev: e})
	case wire.Embeddings:
		c.finishCall(e.ID, callReply{ev: e})
	case wire.Scores:
		c.finishCall(e.ID, callReply{ev: e})
	case wire.Transcript:
		c.finishCall(e.ID, callReply{ev: e})
	case wire.Separated:
		c.finishCall(e.ID, callReply{ev: e})
	case wire.Cancelled:
		c.onCancelled(e)
	case wire.AudioStart:
		c.onAudio(e.ID, e, false)
	case wire.AudioChunk:
		c.onAudio(e.ID, e, false)
	case wire.AudioEnd:
		c.onAudio(e.ID, e, true)
	case wire.ImageProgress:
		c.onProgress(e.ID, e)
	case wire.Images:
		c.onAudio(e.ID, e, true)
	case wire.TranscriptReady:
		c.onLive(e.ID, e, false)
	case wire.TranscriptDelta:
		c.onLive(e.ID, e, false)
	case wire.TranscriptTurn:
		c.onLive(e.ID, e, false)
	case wire.TranscriptEnd:
		c.onLive(e.ID, e, true)
	case wire.Stats:
		c.onStatsEvent(e, raw)
	case wire.Bye:
		c.byeOnce.Do(func() { close(c.bye) })
	case wire.Ready:
		c.log.Warn("unexpected second ready event")
	}
}

func (c *Client) onAccepted(e wire.Accepted) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if s, ok := c.streams[e.ID]; ok && !s.acked {
		s.acked = true
		s.accepted <- acceptResult{promptTokens: e.PromptTokens}
	}
}

func (c *Client) onError(e wire.ErrorEvent) {
	rerr := &RequestError{Code: e.Code, Status: e.Status, Message: e.Message}
	c.mu.Lock()
	if c.failLiveLocked(e.ID, rerr) {
		c.mu.Unlock()
		return
	}
	if sp, ok := c.speeches[e.ID]; ok {
		sp.err = rerr
		c.removeSpeechLocked(sp)
		c.mu.Unlock()
		return
	}
	s, ok := c.streams[e.ID]
	if ok {
		if s.acked {
			s.err = rerr
		} else {
			s.accepted <- acceptResult{err: rerr}
		}
		c.removeLocked(s)
		c.mu.Unlock()
		return
	}
	c.mu.Unlock()
	c.finishCall(e.ID, callReply{err: rerr})
}

func (c *Client) onStep(step wire.Step) {
	var overflowed []string
	c.mu.Lock()
	for _, d := range step.Deltas {
		s, ok := c.streams[d.ID]
		if !ok {
			continue
		}
		if s.push(d) {
			if d.Fin != "" {
				c.removeLocked(s)
			}
			continue
		}
		s.err = ErrSlowConsumer
		c.removeLocked(s)
		overflowed = append(overflowed, d.ID)
	}
	c.mu.Unlock()
	for _, id := range overflowed {
		c.log.Warn("sequence buffer full, cancelling", slog.String("sequence", id))
		go c.sendCancel(id)
	}
}

func (c *Client) onStatsEvent(e wire.Stats, raw []byte) {
	frame := append([]byte(nil), raw...)
	c.mu.Lock()
	c.statsRaw = frame
	c.mu.Unlock()
	if c.onStats != nil {
		c.onStats(StatsUpdate{Stats: e, Raw: frame})
	}
}

func (c *Client) finishCall(id string, r callReply) {
	c.mu.Lock()
	ch, ok := c.calls[id]
	delete(c.calls, id)
	c.mu.Unlock()
	if ok {
		ch <- r
	}
}

// removeLocked unregisters the stream and ends it; c.mu must be held.
func (c *Client) removeLocked(s *Stream) {
	if cur, ok := c.streams[s.id]; ok && cur == s {
		delete(c.streams, s.id)
		s.finish()
	}
}

func (c *Client) terminate(cause error) {
	if cause == nil || errors.Is(cause, io.EOF) {
		cause = errors.New("connection closed")
	}
	err := fmt.Errorf("%w: %w", ErrEngineCrashed, cause)
	if cerr := c.conn.Close(); cerr != nil && !errors.Is(cerr, net.ErrClosed) {
		c.log.Debug("close engine connection", slog.String("error", cerr.Error()))
	}
	c.mu.Lock()
	c.closeErr = err
	c.failPendingLocked(err)
	c.mu.Unlock()
	close(c.done)
}

// failPendingLocked fails every open stream and call with err; c.mu must be held.
func (c *Client) failPendingLocked(err error) {
	for _, s := range c.streams {
		if !s.acked {
			s.accepted <- acceptResult{err: err}
		}
		s.err = err
		c.removeLocked(s)
	}
	for _, sp := range c.speeches {
		sp.err = err
		c.removeSpeechLocked(sp)
	}
	for _, ls := range c.lives {
		ls.err = err
		c.removeLiveLocked(ls)
	}
	for id, ch := range c.calls {
		ch <- callReply{err: err}
		delete(c.calls, id)
	}
}

// Fail ends every in-flight stream and call with cause, reported like an engine crash, while the
// connection stays open so the engine can still be shut down cleanly.
func (c *Client) Fail(cause error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.failPendingLocked(fmt.Errorf("%w: %w", ErrEngineCrashed, cause))
}

// abort closes the connection from outside the reader (process exit, forced stop).
func (c *Client) abort() {
	if err := c.conn.Close(); err != nil && !errors.Is(err, net.ErrClosed) {
		c.log.Debug("abort engine connection", slog.String("error", err.Error()))
	}
}

func (c *Client) write(msg any) error {
	c.wmu.Lock()
	defer c.wmu.Unlock()
	if err := c.conn.SetWriteDeadline(time.Now().Add(writeTimeout)); err != nil {
		return fmt.Errorf("set write deadline: %w", err)
	}
	if err := wire.WriteMessage(c.conn, msg); err != nil {
		c.abort()
		return fmt.Errorf("%w: %w", ErrEngineCrashed, err)
	}
	return nil
}

func (c *Client) sendCancel(id string) {
	if err := c.write(wire.Cancel{Op: wire.OpCancel, ID: id}); err != nil {
		c.log.Debug("cancel not delivered", slog.String("sequence", id), slog.String("error", err.Error()))
	}
}

// Generate submits a sequence and waits for accepted or error. g.Op is set here.
func (c *Client) Generate(ctx context.Context, g wire.Generate) (*Stream, error) {
	g.Op = wire.OpGenerate
	s := newStream(c, g.ID)
	c.mu.Lock()
	if c.closeErr != nil {
		err := c.closeErr
		c.mu.Unlock()
		return nil, err
	}
	if _, dup := c.streams[g.ID]; dup {
		c.mu.Unlock()
		return nil, fmt.Errorf("duplicate sequence id %q", g.ID)
	}
	c.streams[g.ID] = s
	c.mu.Unlock()

	if err := c.write(g); err != nil {
		s.Close()
		return nil, err
	}
	select {
	case r := <-s.accepted:
		if r.err != nil {
			return nil, r.err
		}
		s.PromptTokens = r.promptTokens
		return s, nil
	case <-ctx.Done():
		s.Close()
		return nil, fmt.Errorf("waiting for engine to accept: %w", context.Cause(ctx))
	}
}

// Close releases the stream; an unfinished sequence is cancelled in the engine. Idempotent.
func (s *Stream) Close() {
	s.c.mu.Lock()
	_, active := s.c.streams[s.id]
	if active && s.c.streams[s.id] == s {
		s.c.removeLocked(s)
	} else {
		active = false
	}
	s.c.mu.Unlock()
	if active {
		s.c.sendCancel(s.id)
	}
}

// Err explains why the stream ended without a final delta; nil after a normal finish.
func (s *Stream) Err() error {
	s.c.mu.Lock()
	defer s.c.mu.Unlock()
	return s.err
}

// Cancel asks the engine to stop a sequence; the stream still ends with a cancelled delta.
func (c *Client) Cancel(id string) error {
	return c.write(wire.Cancel{Op: wire.OpCancel, ID: id})
}

func (c *Client) call(ctx context.Context, id string, msg any) (wire.Result, error) {
	ev, err := c.exchange(ctx, id, msg, false)
	if err != nil {
		return wire.Result{}, err
	}
	res, ok := ev.(wire.Result)
	if !ok {
		return wire.Result{}, fmt.Errorf("%w: %T", ErrUnexpectedReply, ev)
	}
	return res, nil
}

// exchange sends one op and waits for its single terminal frame. With cancelOnDone a caller that gives
// up also tells the engine to stop the op.
func (c *Client) exchange(ctx context.Context, id string, msg any, cancelOnDone bool) (wire.Event, error) {
	ch := make(chan callReply, 1)
	c.mu.Lock()
	if c.closeErr != nil {
		err := c.closeErr
		c.mu.Unlock()
		return nil, err
	}
	c.calls[id] = ch
	c.mu.Unlock()
	if err := c.write(msg); err != nil {
		c.dropCall(id)
		return nil, err
	}
	select {
	case r := <-ch:
		return r.ev, r.err
	case <-ctx.Done():
		c.dropCall(id)
		if cancelOnDone {
			go c.sendCancel(id)
		}
		return nil, fmt.Errorf("waiting for engine result: %w", context.Cause(ctx))
	}
}

func (c *Client) dropCall(id string) {
	c.mu.Lock()
	delete(c.calls, id)
	c.mu.Unlock()
}

func (c *Client) nextCallID() string {
	return fmt.Sprintf("t%d", c.callSeq.Add(1))
}

func (c *Client) nextOpID() string {
	return fmt.Sprintf("m%d", c.callSeq.Add(1))
}

// Tokenize converts text or messages to token ids.
func (c *Client) Tokenize(ctx context.Context, req wire.Tokenize) (wire.Result, error) {
	req.Op, req.ID = wire.OpTokenize, c.nextCallID()
	return c.call(ctx, req.ID, req)
}

// Detokenize converts token ids to text.
func (c *Client) Detokenize(ctx context.Context, tokens []int) (wire.Result, error) {
	req := wire.Detokenize{Op: wire.OpDetokenize, ID: c.nextCallID(), Tokens: tokens}
	return c.call(ctx, req.ID, req)
}

// Shutdown asks the engine to stop; wait on Bye or Done for completion.
func (c *Client) Shutdown() error {
	return c.write(wire.Shutdown{Op: wire.OpShutdown})
}
