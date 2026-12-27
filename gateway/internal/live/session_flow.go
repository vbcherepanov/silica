package live

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"

	"github.com/coder/websocket"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// onAudio takes PCM from the client through the gate.
func (s *Session) onAudio(ctx context.Context, pcm []byte) error {
	if len(pcm)%bytesPerSample != 0 {
		return invalid(CodeInvalidAudio, "audio must be whole 16-bit samples, got %d bytes", len(pcm))
	}
	s.received += int64(len(pcm))
	return s.forward(ctx, s.gate.Push(pcm))
}

// forward queues audio that passed the gate for the engine.
func (s *Session) forward(ctx context.Context, audio []byte) error {
	if len(audio) == 0 {
		return nil
	}
	s.forwarded += int64(len(audio))
	s.cur.engineAudio = true
	s.disarmQuiet()
	if n := len(s.ops); n > 0 && s.ops[n-1].kind == opAudio && s.ops[n-1].turn == s.cur && len(s.ops[n-1].audio) < s.appendMax {
		s.ops[n-1].audio = append(s.ops[n-1].audio, audio...)
	} else {
		s.ops = append(s.ops, op{kind: opAudio, audio: append([]byte(nil), audio...), turn: s.cur})
	}
	return s.pump(ctx)
}

// onCommit ends the current turn. A turn whose audio the engine no longer holds (none was forwarded, or the
// parts were closed while it was quiet) completes at once with the text it has.
func (s *Session) onCommit(ctx context.Context) error {
	if err := s.forward(ctx, s.gate.Flush()); err != nil {
		return err
	}
	t := s.cur
	s.cur = s.newTurn()
	t.commitAt = s.d.Clock.Now()
	t.committed = true
	if err := writeJSON(ctx, s, committedEvent{Type: TypeCommitted, ItemID: t.id}); err != nil {
		return err
	}
	s.queue = append(s.queue, t)
	switch {
	case t.engineAudio:
		s.unfinished++
		s.ops = append(s.ops, op{kind: opCommit, turn: t})
		return s.pump(ctx)
	case t.partOut >= 0:
		s.unfinished++ // completes when the part that is being closed answers
		return nil
	}
	t.done, t.text = true, t.joined()
	return s.drainQueue(ctx)
}

// onFinish is the client's request to complete what it committed and then close.
func (s *Session) onFinish() error {
	s.finishing = true
	if s.finishT == nil {
		s.finishT = s.d.Clock.NewTimer(s.tm.FinishTimeout)
	}
	return nil
}

// pump moves queued operations towards the engine: it takes a lease and opens a session when there is none.
func (s *Session) pump(ctx context.Context) error {
	if len(s.ops) == 0 {
		return nil
	}
	switch {
	case s.eng != nil:
		return s.sendOps(false)
	case s.leasing:
		return s.checkBacklog()
	case s.lease != nil:
		if err := s.openEngine(); err != nil {
			return err
		}
		return s.pump(ctx)
	}
	s.beginLease(ctx)
	return s.checkBacklog()
}

// checkBacklog fails a session that holds more audio than the engine would take while it waits for a model.
func (s *Session) checkBacklog() error {
	pending := 0
	for _, o := range s.ops {
		pending += len(o.audio)
	}
	if pending > s.pendingMax {
		return &Failure{
			Code: wire.CodeLiveBacklogExceeded, Type: ErrTypeRateLimit, Close: websocket.StatusTryAgainLater,
			Message: fmt.Sprintf("more than %.0f seconds of audio are waiting for the model", s.cfg.Caps.Live.MaxPendingSeconds),
		}
	}
	return nil
}

func (s *Session) beginLease(parent context.Context) {
	s.leasing = true
	ctx, cancel := context.WithTimeout(parent, s.tm.LeaseTimeout)
	s.leaseStop = cancel
	go func() {
		l, err := s.d.Leaser.Acquire(ctx)
		s.leaseCh <- leaseResult{lease: l, err: err}
	}()
}

func (s *Session) onLease(ctx context.Context, r leaseResult) error {
	s.leasing = false
	s.leaseStop()
	if r.err != nil {
		if ctx.Err() != nil {
			return context.Cause(ctx)
		}
		return s.d.Describe(r.err)
	}
	s.lease = r.lease
	s.clientC, s.drainC = leaseSignals(r.lease)
	s.log.Info("live session leased the model")
	return s.pump(ctx)
}

// openEngine opens the engine session on the lease. An engine that died while the lease was idle is replaced.
func (s *Session) openEngine() error {
	language := s.language
	var lang *string
	if language != "" {
		lang = &language
	}
	eng, err := s.lease.Client.OpenLive(s.ctx, wire.TranscribeOpen{SampleRate: s.rate, Language: lang, DelayMS: s.delay})
	if err != nil {
		if errors.Is(err, engine.ErrEngineCrashed) && s.reopens < maxReopenAttempts {
			s.reopens++
			s.log.Info("the engine of an idle lease is gone, taking the model again")
			s.releaseLease()
			return nil
		}
		return s.engineFailure(err)
	}
	s.reopens = 0
	s.eng, s.engC = eng, eng.C
	s.engTurns = s.engTurns[:0]
	s.log.Debug("live engine session opened", slog.String("engine_session", eng.ID()))
	return nil
}

// sendOps writes the queued operations to the engine. A short audio tail at the end of the queue waits for more
// (for TailFlush, then flushTail sends it), unless force is set.
func (s *Session) sendOps(force bool) error {
	for len(s.ops) > 0 {
		o := &s.ops[0]
		if o.kind == opCommit {
			if err := s.eng.Commit(); err != nil {
				return s.engineFailure(err)
			}
			s.ops = s.ops[1:]
			continue
		}
		if !force && len(s.ops) == 1 && len(o.audio) < s.appendMin {
			break
		}
		if o.turn.engIdx < 0 {
			o.turn.engIdx = len(s.engTurns)
			s.engTurns = append(s.engTurns, engPart{t: o.turn, joint: o.turn.engParts > 0})
			o.turn.engParts++
		}
		for chunk := o.audio; len(chunk) > 0; {
			n := min(len(chunk), s.appendMax)
			if err := s.eng.Append(chunk[:n]); err != nil {
				return s.engineFailure(err)
			}
			chunk = chunk[n:]
		}
		s.ops = s.ops[1:]
	}
	if len(s.ops) == 0 {
		s.ops = nil
	}
	return nil
}

func (s *Session) onEngineEvent(ctx context.Context, ev wire.Event, ok bool) error {
	if !ok {
		return s.onEngineClosed()
	}
	switch e := ev.(type) {
	case wire.TranscriptReady:
		s.log.Debug("live engine session ready", slog.Int("delay_ms", e.DelayMS), slog.Bool("incremental", e.Incremental))
	case wire.TranscriptDelta:
		if p := s.partOf(e.Turn); p != nil && e.Text != "" {
			return s.onDelta(ctx, p, e.Text)
		}
	case wire.TranscriptTurn:
		return s.onTurn(ctx, e)
	case wire.TranscriptEnd:
		s.log.Debug("live engine session ended", slog.Float64("uncommitted_audio_seconds", e.UncommittedAudioSeconds))
	}
	return nil
}

func (s *Session) partOf(engineTurn uint64) *engPart {
	if engineTurn >= uint64(len(s.engTurns)) {
		s.log.Warn("engine event for a turn the gateway never sent audio for", slog.Uint64("turn", engineTurn))
		return nil
	}
	return &s.engTurns[engineTurn]
}

// onDelta forwards a delta. The first one of a part that follows spoken text gets a space in front, so the
// deltas of the turn stay append-only and read as the joined text does.
func (s *Session) onDelta(ctx context.Context, p *engPart, text string) error {
	if p.joint && p.t.emitted && !strings.HasPrefix(text, " ") {
		text = " " + text
	}
	p.joint = false
	p.t.emitted = true
	return writeJSON(ctx, s, deltaEvent{Type: TypeDelta, ItemID: p.t.id, Delta: text})
}

func (s *Session) onTurn(ctx context.Context, e wire.TranscriptTurn) error {
	p := s.partOf(e.Turn)
	if p == nil || p.t.done {
		return nil
	}
	t := p.t
	t.addPart(e.Text, e.Language, e.DurationS, e.Usage.AudioSeconds)
	if t.partOut == int(e.Turn) {
		return s.onPart(ctx, t)
	}
	return s.finishTurn(ctx, t)
}

// finishTurn completes a committed turn whose last part the engine has answered.
func (s *Session) finishTurn(ctx context.Context, t *turn) error {
	t.done, t.text = true, t.joined()
	s.unfinished--
	s.d.Metrics.Turn(s.cfg.Model, s.d.Clock.Now().Sub(t.commitAt))
	return s.drainQueue(ctx)
}

// onPart takes the answer for a part that was closed because its turn went quiet. The model is given back
// unless speech resumed meanwhile; a commit that came in the meantime completes the turn.
func (s *Session) onPart(ctx context.Context, t *turn) error {
	t.partOut = -1
	s.partWait = false
	switch {
	case t.engineAudio || len(s.ops) > 0:
		return nil
	case t.committed:
		return s.finishTurn(ctx, t)
	}
	s.suspend()
	return nil
}

// drainQueue sends the completed event of every finished turn at the head of the queue, so they leave in the
// order of the commits.
func (s *Session) drainQueue(ctx context.Context) error {
	for len(s.queue) > 0 && s.queue[0].done {
		t := s.queue[0]
		s.queue = s.queue[1:]
		s.completed++
		s.billed += t.billed
		if err := writeJSON(ctx, s, completedEvent{
			Type: TypeCompleted, ItemID: t.id, Transcript: t.text, Language: t.language, Duration: t.duration,
		}); err != nil {
			return err
		}
	}
	return nil
}

// onEngineClosed handles the end of the engine session's event stream.
func (s *Session) onEngineClosed() error {
	err := s.eng.Err()
	if err == nil {
		s.engC = nil // transcript_end; the session was closed by us
		return nil
	}
	return s.engineGone(err)
}

// engineGone ends an engine session or lease that is lost. Work in flight fails the socket; an idle session
// just drops its lease and takes the model again at the next speech.
func (s *Session) engineGone(cause error) error {
	inFlight := s.unfinished > 0 || s.cur.engineAudio || s.partWait || len(s.ops) > 0
	s.dropEngine()
	if inFlight {
		return s.engineFailure(cause)
	}
	s.log.Info("the engine was lost while idle, the model is taken again at the next speech", slog.Any("cause", cause))
	return nil
}

// engineFailure is the error a client sees for a failed engine.
func (s *Session) engineFailure(err error) error {
	var re *engine.RequestError
	f := &Failure{Code: CodeEngineUnavailable, Message: "the speech model stopped: " + err.Error(), Type: ErrTypeServer, Close: websocket.StatusInternalError}
	switch {
	case errors.As(err, &re):
		f.Code, f.Message = re.Code, re.Message
		switch re.Code {
		case wire.CodeLiveBacklogExceeded, wire.CodeOverloaded:
			f.Type, f.Close = ErrTypeRateLimit, websocket.StatusTryAgainLater
		case wire.CodeUnsupportedSampleRate, wire.CodeUnsupportedFeature, wire.CodeUnsupportedLanguage, wire.CodeInvalidRequest:
			f.Type, f.Close = ErrTypeInvalidRequest, websocket.StatusPolicyViolation
		}
	case errors.Is(err, engine.ErrSlowConsumer):
		f.Code, f.Message = CodeSlowConsumer, "the client reads too slowly for the transcript"
	}
	return f
}

// busy is true while the engine has work of the client: a committed turn waiting, queued operations, a model
// being taken or a part being closed. An open turn that is quiet does not count; it is suspended.
func (s *Session) busy() bool {
	return s.unfinished > 0 || len(s.ops) > 0 || s.leasing || s.partWait
}

// idleCheck keeps the timers in step with the work in flight: the quiet timer that ends a lease (or suspends an
// open turn), and the timer that sends a held back audio tail. A model that is draining for another one is
// given back at once when nothing is open, and after DrainQuiet of silence when a turn is open.
func (s *Session) idleCheck() error {
	s.syncTail()
	switch {
	case s.lease == nil:
	case s.busy():
		s.disarmQuiet()
	case s.draining && !s.cur.engineAudio:
		s.suspend()
	default:
		s.armQuiet()
	}
	return nil
}

// syncTail runs the tail timer while a short audio tail is held back.
func (s *Session) syncTail() {
	held := s.eng != nil && len(s.ops) == 1 && s.ops[0].kind == opAudio && len(s.ops[0].audio) < s.appendMin
	switch {
	case held && s.tail == nil:
		s.tail = s.d.Clock.NewTimer(s.tm.TailFlush)
	case !held && s.tail != nil:
		s.tail.Stop()
		s.tail = nil
	}
}

// flushTail sends the held back tail on its own: the last syllable of a speaker must not wait for more audio.
func (s *Session) flushTail() error {
	if s.eng == nil || len(s.ops) == 0 {
		return nil
	}
	return s.sendOps(true)
}

// onQuiet is the end of the quiet period. An idle lease goes back. An open turn that has been quiet is closed
// in the engine as a part (its text is kept, the turn goes on if speech resumes) and the lease goes back when
// the part is answered.
func (s *Session) onQuiet(ctx context.Context) error {
	if s.lease == nil || s.busy() {
		return nil
	}
	t := s.cur
	if !t.engineAudio {
		s.suspend()
		return nil
	}
	// the sample frame the gate still holds belongs to this part
	if tail := s.gate.Flush(); len(tail) > 0 {
		if err := s.forward(ctx, tail); err != nil {
			return err
		}
		if err := s.flushTail(); err != nil {
			return err
		}
	}
	if s.eng == nil || t.engIdx < 0 || len(s.ops) > 0 {
		return nil
	}
	if err := s.eng.Commit(); err != nil {
		return s.engineFailure(err)
	}
	t.partOut, t.engIdx, t.engineAudio = t.engIdx, -1, false
	s.partWait = true
	s.log.Info("an open turn went quiet, its part is closed")
	return nil
}

func (s *Session) armQuiet() {
	if s.lease == nil {
		return
	}
	d := s.tm.QuietPeriod
	if s.draining {
		d = s.tm.DrainQuiet
	}
	if s.quiet != nil {
		if s.quietFor <= d {
			return
		}
		s.quiet.Stop()
	}
	s.quiet, s.quietFor = s.d.Clock.NewTimer(d), d
}

func (s *Session) disarmQuiet() {
	if s.quiet != nil {
		s.quiet.Stop()
		s.quiet = nil
	}
}

// suspend ends the engine session and gives the lease back; the next speech takes the model again.
func (s *Session) suspend() {
	if s.eng != nil {
		if err := s.eng.EndInput(); err == nil {
			s.awaitEngineEnd()
		}
	}
	s.dropEngine()
	s.log.Info("live session gave the model back", slog.Bool("draining", s.draining))
}

func (s *Session) awaitEngineEnd() {
	t := s.d.Clock.NewTimer(s.tm.EngineCloseWait)
	defer t.Stop()
	for {
		select {
		case _, ok := <-s.engC:
			if !ok {
				return
			}
		case <-t.C():
			return
		case <-s.ctx.Done():
			return
		}
	}
}

// dropEngine closes the engine session, if any, and releases the lease.
func (s *Session) dropEngine() {
	if s.eng != nil {
		s.eng.Close()
		s.eng, s.engC = nil, nil
	}
	s.releaseLease()
}

func (s *Session) releaseLease() {
	s.disarmQuiet()
	if s.lease != nil {
		s.lease.Release()
		s.lease = nil
	}
	s.clientC, s.drainC, s.draining = nil, nil, false
}
