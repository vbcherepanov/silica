package live

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"time"

	"github.com/coder/websocket"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Defaults of Timing.
const (
	DefaultPingInterval      = 20 * time.Second
	DefaultPongTimeout       = 10 * time.Second
	DefaultWriteTimeout      = 10 * time.Second
	DefaultQuietPeriod       = 5 * time.Second
	DefaultSessionUpdateWait = 300 * time.Millisecond
	DefaultEngineCloseWait   = 5 * time.Second
	DefaultFinishTimeout     = 2 * time.Minute
	DefaultLeaseTimeout      = 5 * time.Minute
	// DefaultDrainQuiet is the pause in the speech of an open turn after which a model that is draining for
	// another one gets its lease back. It bounds how long a drain waits for a turn nobody committed.
	DefaultDrainQuiet = time.Second
	// DefaultTailFlush is how long an audio tail shorter than MinAppend waits for more audio before it is sent.
	DefaultTailFlush = 3 * MinAppend
)

// Limits of one append to the engine. Frames of the client are coalesced up to AppendMax; a held back tail
// shorter than MinAppend waits for more audio or the commit.
const (
	MinAppend = 40 * time.Millisecond
	AppendMax = 500 * time.Millisecond
	// maxReopenAttempts is how often a lease on an engine that died unnoticed is replaced before the session fails.
	maxReopenAttempts = 2
	// base64Ratio is the growth of audio in its base64 form; jsonOverhead covers the rest of such a message.
	base64Numerator   = 4
	base64Denominator = 3
	jsonOverhead      = 1 << 10
	// MinReadLimit is the smallest message the socket accepts.
	MinReadLimit = 64 << 10
	// maxCloseReason is the room a close frame leaves for its reason.
	maxCloseReason = 123
	// ignoredUnknown is the label of the ignored-events metric for an event type the gateway does not know.
	ignoredUnknown = "unknown"
	inboundBuffer  = 1024
)

// Error codes the gateway adds to those of the engine.
const (
	CodeInvalidAudio       = "invalid_audio"
	CodeInvalidMessage     = "invalid_message"
	CodeModelMismatch      = "model_mismatch"
	CodeEngineUnavailable  = "engine_unavailable"
	CodeShuttingDown       = "shutting_down"
	CodePeerTimeout        = "peer_timeout"
	CodeMessageTooBig      = "message_too_big"
	CodeSlowConsumer       = "slow_consumer"
	CodeFinishTimeout      = "finish_timeout"
	CodeInternal           = "internal_error"
	maxEventTypeLabelBytes = 64
)

// Timing holds every duration a session waits on; the zero value of a field takes its default.
type Timing struct {
	// PingInterval is how often the server pings; PongTimeout how long the answer may take before the peer
	// counts as dead.
	PingInterval time.Duration
	PongTimeout  time.Duration
	// WriteTimeout bounds one write to the client.
	WriteTimeout time.Duration
	// QuietPeriod is how long a lease is kept after the last turn finished and no speech came.
	QuietPeriod time.Duration
	// SessionUpdateWait is how long session.created waits for the session.update the client sends first.
	SessionUpdateWait time.Duration
	// EngineCloseWait bounds the wait for the engine to end a session that was closed.
	EngineCloseWait time.Duration
	// FinishTimeout bounds the wait for the committed turns after the client asked to finish.
	FinishTimeout time.Duration
	// LeaseTimeout bounds the wait for a model when a lease is taken again.
	LeaseTimeout time.Duration
	// DrainQuiet is the quiet period that replaces QuietPeriod while the model is draining.
	DrainQuiet time.Duration
	// TailFlush is how long a held back audio tail waits before it is sent on its own.
	TailFlush time.Duration
}

func (t Timing) withDefaults() Timing {
	def := func(v *time.Duration, d time.Duration) {
		if *v <= 0 {
			*v = d
		}
	}
	def(&t.PingInterval, DefaultPingInterval)
	def(&t.PongTimeout, DefaultPongTimeout)
	def(&t.WriteTimeout, DefaultWriteTimeout)
	def(&t.QuietPeriod, DefaultQuietPeriod)
	def(&t.SessionUpdateWait, DefaultSessionUpdateWait)
	def(&t.EngineCloseWait, DefaultEngineCloseWait)
	def(&t.FinishTimeout, DefaultFinishTimeout)
	def(&t.LeaseTimeout, DefaultLeaseTimeout)
	def(&t.DrainQuiet, DefaultDrainQuiet)
	def(&t.TailFlush, DefaultTailFlush)
	return t
}

// ReadLimit is the largest message the socket reads: the audio a session may hold for the engine, as base64 in
// JSON (a binary frame is smaller), never less than MinReadLimit.
func ReadLimit(caps *wire.LiveCaps) int64 {
	audio := int64(caps.MaxPendingSeconds * float64(caps.SampleRate) * bytesPerSample)
	return max(audio*base64Numerator/base64Denominator+jsonOverhead, MinReadLimit)
}

// Leaser takes a lease of the session's model; it blocks while the model loads.
type Leaser interface {
	Acquire(ctx context.Context) (*models.Lease, error)
}

// Config describes one session.
type Config struct {
	// ID is the session id, Model the canonical id of the model that serves it.
	ID    string
	Model string
	// Caps are the capabilities of the model; Caps.Live is set.
	Caps *wire.ASRCaps
	// Language is the normalized language of the query ("" detects it), Delay the delay of the query.
	Language string
	Delay    *int
	Timing   Timing
	// SameModel says whether a model name a client gives is the session's model.
	SameModel func(name string) bool
}

// Deps are the collaborators of a session.
type Deps struct {
	Conn    *websocket.Conn
	Clock   Clock
	Log     *slog.Logger
	Metrics Metrics
	Leaser  Leaser
	// Initial is the lease taken before the upgrade; the session owns it from Run on.
	Initial *models.Lease
	// Stop is closed when the gateway shuts down.
	Stop <-chan struct{}
	// NewGate builds the silence gate for a sample rate.
	NewGate func(sampleRate int) Gate
	// Describe turns a failed lease into the error the client sees.
	Describe func(error) *Failure
}

// Result is what a finished session reports to the journal.
type Result struct {
	// Turns is the number of completed turns, AudioSeconds the audio the engine billed for them.
	Turns        int
	AudioSeconds float64
	// ReceivedSeconds and ForwardedSeconds are the audio the client sent and the part of it that passed the gate.
	ReceivedSeconds  float64
	ForwardedSeconds float64
	// Err is why the session ended abnormally; nil after a clean end.
	Err error
}

var (
	errClientClosed = errors.New("the client closed the connection")
	errClientGone   = errors.New("the connection to the client failed")
	errPeerDead     = errors.New("the client did not answer pings")
	errFinished     = errors.New("the client asked to finish and every turn is done")
)

type inbound struct {
	typ  websocket.MessageType
	data []byte
	err  error
}

// turn is one client turn: the audio between two commits. It may span several engine sessions and several
// engine turns ("parts"): a turn that stays quiet is closed in the engine and goes on when speech resumes.
type turn struct {
	id string
	// engineAudio is true while audio of the turn sits in the engine (or is queued for it) that no part has
	// closed yet.
	engineAudio bool
	// engIdx is the engine turn that takes the audio now, -1 when none; partOut the engine turn of a part
	// that was committed for a suspension and has no answer yet, -1 when none.
	engIdx  int
	partOut int
	// engParts counts the engine turns the audio went to; emitted says a delta was sent.
	engParts  int
	emitted   bool
	committed bool
	commitAt  time.Time
	done      bool
	parts     []string
	text      string
	language  *string
	duration  float64
	billed    float64
}

// addPart records the text the engine finished for one part of the turn.
func (t *turn) addPart(text string, language *string, duration, billed float64) {
	t.parts = append(t.parts, text)
	if language != nil {
		t.language = language
	}
	t.duration += duration
	t.billed += billed
}

// joined is the text of every finished part, one space between parts that said something.
func (t *turn) joined() string {
	var said []string
	for _, p := range t.parts {
		if strings.TrimSpace(p) != "" {
			said = append(said, p)
		}
	}
	if len(said) <= 1 {
		return strings.Join(said, "")
	}
	for i, p := range said {
		said[i] = strings.TrimSpace(p)
	}
	return strings.Join(said, " ")
}

// engPart says which turn an engine turn belongs to and whether its first delta needs a space before it.
type engPart struct {
	t     *turn
	joint bool
}

type opKind int

const (
	opAudio opKind = iota
	opCommit
)

type op struct {
	kind  opKind
	audio []byte
	turn  *turn
}

type leaseResult struct {
	lease *models.Lease
	err   error
}

// Session is one WebSocket connection of live transcription.
type Session struct {
	cfg Config
	d   Deps
	log *slog.Logger
	tm  Timing

	ctx    context.Context
	cancel context.CancelCauseFunc

	rate        int
	language    string
	delay       *int
	appendMin   int
	appendMax   int
	pendingMax  int
	in          chan inbound
	gate        Gate
	created     bool
	updateTimer Timer

	lease     *models.Lease
	leasing   bool
	leaseCh   chan leaseResult
	leaseStop context.CancelFunc
	reopens   int
	clientC   <-chan struct{}
	drainC    <-chan struct{}
	draining  bool

	eng      *engine.LiveSession
	engC     <-chan wire.Event
	engTurns []engPart
	quiet    Timer
	quietFor time.Duration
	tail     Timer
	// partWait is true while a part committed for a suspension waits for its text.
	partWait bool
	finishT  Timer

	ops        []op
	cur        *turn
	turnSeq    int
	queue      []*turn
	unfinished int
	finishing  bool

	completed int
	billed    float64
	received  int64
	forwarded int64
}

// NewSession builds a session on an accepted connection.
func NewSession(cfg Config, d Deps) *Session {
	live := cfg.Caps.Live
	rate := live.SampleRate
	perSecond := rate * bytesPerSample
	s := &Session{
		cfg: cfg, d: d, tm: cfg.Timing.withDefaults(), rate: rate, language: cfg.Language, delay: cfg.Delay,
		appendMin:  int(MinAppend.Milliseconds()) * perSecond / msPerSecond / bytesPerSample * bytesPerSample,
		appendMax:  int(AppendMax.Milliseconds()) * perSecond / msPerSecond / bytesPerSample * bytesPerSample,
		pendingMax: int(live.MaxPendingSeconds * float64(perSecond)),
		in:         make(chan inbound, inboundBuffer), leaseCh: make(chan leaseResult, 1),
		gate: d.NewGate(rate),
	}
	s.log = d.Log.With(slog.String("session", cfg.ID), slog.String("model", cfg.Model))
	s.cur = s.newTurn()
	return s
}

func (s *Session) newTurn() *turn {
	t := &turn{id: fmt.Sprintf("turn_%d", s.turnSeq), engIdx: -1, partOut: -1}
	s.turnSeq++
	return t
}

// Run serves the connection until it ends and reports what it did; it always closes the socket and releases
// the lease and the engine session.
func (s *Session) Run(parent context.Context) Result {
	ctx, cancel := context.WithCancelCause(parent)
	s.ctx, s.cancel = ctx, cancel
	defer cancel(nil)
	s.d.Metrics.SessionOpened(s.cfg.Model)
	readerDone := make(chan struct{})
	go func() {
		defer close(readerDone)
		s.readLoop()
	}()
	pingDone := make(chan struct{})
	go func() {
		defer close(pingDone)
		s.keepalive(ctx)
	}()
	s.adopt(s.d.Initial)
	s.updateTimer = s.d.Clock.NewTimer(s.tm.SessionUpdateWait)
	err := s.loop(ctx)
	res := s.finish(ctx, err)
	cancel(err)
	<-readerDone
	<-pingDone
	s.d.Metrics.SessionClosed(s.cfg.Model)
	s.d.Metrics.Audio(s.cfg.Model, s.seconds(s.received), s.seconds(s.forwarded))
	return res
}

func (s *Session) seconds(bytes int64) float64 {
	return float64(bytes) / float64(s.rate*bytesPerSample)
}

// readLoop hands every message of the client to the loop; its last message carries the error that ended the read.
func (s *Session) readLoop() {
	for {
		typ, data, err := s.d.Conn.Read(s.ctx)
		select {
		case s.in <- inbound{typ: typ, data: data, err: err}:
		case <-s.ctx.Done():
			return
		}
		if err != nil {
			return
		}
	}
}

// keepalive pings the client; a client that does not answer within PongTimeout is dead.
func (s *Session) keepalive(ctx context.Context) {
	for {
		tick := s.d.Clock.NewTimer(s.tm.PingInterval)
		select {
		case <-tick.C():
		case <-ctx.Done():
			tick.Stop()
			return
		}
		if !s.ping(ctx) {
			return
		}
	}
}

func (s *Session) ping(parent context.Context) bool {
	ctx, cancel := context.WithCancel(parent)
	defer cancel()
	result := make(chan error, 1)
	go func() { result <- s.d.Conn.Ping(ctx) }()
	deadline := s.d.Clock.NewTimer(s.tm.PongTimeout)
	defer deadline.Stop()
	select {
	case err := <-result:
		if err != nil && parent.Err() == nil {
			s.cancel(fmt.Errorf("%w: %w", errPeerDead, err))
			return false
		}
		return err == nil
	case <-deadline.C():
		cancel()
		s.logPingEnd(<-result)
		s.cancel(errPeerDead)
		return false
	case <-parent.Done():
		cancel()
		s.logPingEnd(<-result)
		return false
	}
}

// logPingEnd notes how an abandoned ping ended; it is expected to have been cut short.
func (s *Session) logPingEnd(err error) {
	if err != nil {
		s.log.Debug("ping abandoned", slog.String("error", err.Error()))
	}
}

// adopt takes over the lease that was acquired before the upgrade.
func (s *Session) adopt(l *models.Lease) {
	if l == nil {
		return
	}
	s.lease = l
	s.clientC, s.drainC = leaseSignals(l)
	s.armQuiet()
}

func leaseSignals(l *models.Lease) (client, drain <-chan struct{}) {
	if l.Client != nil {
		client = l.Client.Done()
	}
	return client, l.Draining()
}

func (s *Session) loop(ctx context.Context) error {
	for {
		if s.finishing && s.unfinished == 0 {
			return errFinished
		}
		var quietC, updateC, finishC, tailC <-chan time.Time
		if s.quiet != nil {
			quietC = s.quiet.C()
		}
		if s.tail != nil {
			tailC = s.tail.C()
		}
		if s.updateTimer != nil {
			updateC = s.updateTimer.C()
		}
		if s.finishT != nil {
			finishC = s.finishT.C()
		}
		var err error
		select {
		case m := <-s.in:
			err = s.onInbound(ctx, m)
		case ev, ok := <-s.engC:
			err = s.onEngineEvent(ctx, ev, ok)
		case r := <-s.leaseCh:
			err = s.onLease(ctx, r)
		case <-s.clientC:
			err = s.engineGone(s.lease.Client.Err())
		case <-s.drainC:
			s.drainC, s.draining = nil, true
			err = s.idleCheck()
		case <-quietC:
			s.quiet = nil
			err = s.onQuiet(ctx)
		case <-tailC:
			s.tail = nil
			err = s.flushTail()
		case <-updateC:
			s.updateTimer = nil
			err = s.ensureCreated(ctx)
		case <-finishC:
			err = &Failure{Code: CodeFinishTimeout, Message: "the committed turns did not finish in time", Type: ErrTypeServer, Close: websocket.StatusInternalError}
		case <-s.d.Stop:
			err = &Failure{Code: CodeShuttingDown, Message: "the gateway is shutting down", Type: ErrTypeServer, Close: websocket.StatusGoingAway}
		case <-ctx.Done():
			return context.Cause(ctx)
		}
		if err == nil {
			err = s.idleCheck()
		}
		if err != nil {
			return err
		}
	}
}

func (s *Session) onInbound(ctx context.Context, m inbound) error {
	if m.err != nil {
		return s.readFailure(m.err)
	}
	if m.typ == websocket.MessageBinary {
		if err := s.ensureCreated(ctx); err != nil {
			return err
		}
		return s.onAudio(ctx, m.data)
	}
	var msg clientMessage
	if err := json.Unmarshal(m.data, &msg); err != nil {
		return invalid(CodeInvalidMessage, "the message is not valid JSON: %v", err)
	}
	if msg.Type == TypeSessionUpdate {
		if s.created {
			s.d.Metrics.Ignored(TypeSessionUpdate)
			return nil
		}
		if err := s.applyUpdate(msg.Session); err != nil {
			return err
		}
		return s.ensureCreated(ctx)
	}
	if err := s.ensureCreated(ctx); err != nil {
		return err
	}
	switch msg.Type {
	case TypeAudioAppend:
		raw, err := base64.StdEncoding.DecodeString(msg.Audio)
		if err != nil {
			return invalid(CodeInvalidAudio, "audio is not base64: %v", err)
		}
		return s.onAudio(ctx, raw)
	case TypeAudioCommit:
		return s.onCommit(ctx)
	case TypeSessionFinish:
		return s.onFinish()
	default:
		s.ignore(msg.Type)
	}
	return nil
}

// ignore counts an event the gateway does not act on; the label is bounded so a client cannot grow the metric.
func (s *Session) ignore(eventType string) {
	label := ignoredUnknown
	if eventType == TypeAudioClear {
		label = eventType
	}
	s.d.Metrics.Ignored(label)
	s.log.Debug("client event ignored", slog.String("type", truncate(eventType, maxEventTypeLabelBytes)))
}

func (s *Session) readFailure(err error) error {
	switch websocket.CloseStatus(err) {
	case websocket.StatusMessageTooBig:
		return &Failure{Code: CodeMessageTooBig, Message: "the message is larger than the socket accepts", Type: ErrTypeInvalidRequest, Close: websocket.StatusMessageTooBig}
	case websocket.StatusNormalClosure, websocket.StatusGoingAway, websocket.StatusNoStatusRcvd:
		return errClientClosed
	}
	return fmt.Errorf("%w: %w", errClientGone, err)
}

func invalid(code, format string, args ...any) *Failure {
	status := websocket.StatusInvalidFramePayloadData
	return &Failure{Code: code, Message: fmt.Sprintf(format, args...), Type: ErrTypeInvalidRequest, Close: status}
}

// ensureCreated sends session.created once, with the options the client gave in session.update by now.
func (s *Session) ensureCreated(ctx context.Context) error {
	if s.created {
		return nil
	}
	s.created = true
	if s.updateTimer != nil {
		s.updateTimer.Stop()
		s.updateTimer = nil
	}
	live := s.cfg.Caps.Live
	lang := LanguageAuto
	if s.language != "" {
		lang = s.language
	}
	delay := live.DefaultDelayMS
	if s.delay != nil {
		delay = *s.delay
	}
	return writeJSON(ctx, s, sessionCreated{Type: TypeSessionCreated, Session: SessionInfo{
		ID: s.cfg.ID, Model: s.cfg.Model, SampleRate: s.rate, Language: lang, DelayMS: delay, Incremental: live.Incremental,
	}})
}

// applyUpdate applies the session.update the client sent before session.created.
func (s *Session) applyUpdate(c *sessionConfig) error {
	if c == nil {
		return nil
	}
	if c.SampleRate != 0 && c.SampleRate != s.rate {
		return &Failure{
			Code: wire.CodeUnsupportedSampleRate, Type: ErrTypeInvalidRequest, Close: websocket.StatusPolicyViolation,
			Message: fmt.Sprintf("this model takes audio at %d Hz, not %d Hz", s.rate, c.SampleRate),
		}
	}
	if c.Model != "" && s.cfg.SameModel != nil && !s.cfg.SameModel(c.Model) {
		return &Failure{
			Code: CodeModelMismatch, Type: ErrTypeInvalidRequest, Close: websocket.StatusPolicyViolation,
			Message: fmt.Sprintf("the session runs on %s; the model is chosen by the model query parameter of the connection", s.cfg.Model),
		}
	}
	if c.Language != "" || c.DelayMS != nil {
		lang, delay := s.language, s.delay
		if c.Language != "" {
			code, _ := NormalizeLanguage(c.Language)
			lang = code
		}
		if c.DelayMS != nil {
			delay = c.DelayMS
		}
		if oe := CheckOptions(s.cfg.Caps, lang, delay); oe != nil {
			return &Failure{Code: oe.Code, Message: oe.Message, Type: ErrTypeInvalidRequest, Close: websocket.StatusPolicyViolation}
		}
		s.language, s.delay = lang, delay
	}
	return nil
}
