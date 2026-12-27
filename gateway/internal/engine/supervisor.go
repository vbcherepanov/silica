package engine

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/media"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// Defaults from the gateway spec.
const (
	DefaultLoadTimeout       = 5 * time.Minute
	DefaultShutdownGrace     = 20 * time.Second
	DefaultTermGrace         = 5 * time.Second
	DefaultDialRetryInterval = 50 * time.Millisecond
	// DefaultKillWait is how long Stop and Kill wait for the process to be gone after SIGKILL.
	DefaultKillWait = 5 * time.Second
	exitDrainGrace  = 2 * time.Second
	// exitReapGrace is how long a lost engine connection waits for the process to be reaped, so that its exit
	// status and signal can be named: the socket reaches EOF a moment before the kernel reports the exit.
	exitReapGrace   = 2 * time.Second
	socketName      = "engine.sock"
	socketDirPrefix = "silica-"
)

// Dialer connects to an engine socket; tests may inject their own.
type Dialer func(ctx context.Context, socket string) (net.Conn, error)

// UnixDialer dials a Unix domain socket.
func UnixDialer(ctx context.Context, socket string) (net.Conn, error) {
	var d net.Dialer
	return d.DialContext(ctx, "unix", socket)
}

// Options configure a Supervisor; zero values take the defaults above.
type Options struct {
	Starter           Starter
	Dialer            Dialer
	Log               *slog.Logger
	LoadTimeout       time.Duration
	ShutdownGrace     time.Duration
	TermGrace         time.Duration
	DialRetryInterval time.Duration
	KillWait          time.Duration
	// SocketDir is the parent of the per-engine socket directory; default os.TempDir().
	SocketDir    string
	StreamBuffer int
	// Media creates the per-engine media directory for binary payloads; nil means engines get none.
	Media MediaSource
	// Standby is the number of pre-started engines kept per interpreter (see Warm); 0 starts every engine cold.
	Standby int
	// StandbyLogLevel is the log level of standby engines.
	StandbyLogLevel string
	// StandbyIdle is how long a tier nobody loaded a model from keeps its standbys; default DefaultStandbyIdle.
	StandbyIdle time.Duration
	// StandbyRule bounds how far a standby ceiling may be above a model's limit; the zero value is the fixed rule.
	StandbyRule StandbyRule
}

// MediaSource hands out the media directory of one engine instance; *media.Store implements it.
type MediaSource interface {
	NewDir() (*media.Dir, error)
}

// Supervisor launches engine instances.
type Supervisor struct {
	o       Options
	standby *standbyPool
}

func NewSupervisor(o Options) *Supervisor {
	if o.Dialer == nil {
		o.Dialer = UnixDialer
	}
	if o.LoadTimeout <= 0 {
		o.LoadTimeout = DefaultLoadTimeout
	}
	if o.ShutdownGrace <= 0 {
		o.ShutdownGrace = DefaultShutdownGrace
	}
	if o.TermGrace <= 0 {
		o.TermGrace = DefaultTermGrace
	}
	if o.KillWait <= 0 {
		o.KillWait = DefaultKillWait
	}
	if o.DialRetryInterval <= 0 {
		o.DialRetryInterval = DefaultDialRetryInterval
	}
	if o.Log == nil {
		o.Log = slog.New(slog.DiscardHandler)
	}
	s := &Supervisor{o: o}
	if o.Standby > 0 {
		s.standby = newStandbyPool(s, o.Standby)
	}
	return s
}

// SetStandbyTiers sets the standby ceilings of an interpreter (see StandbyTiers). Standbys of a ceiling that is
// no longer listed end. Without Options.Standby it does nothing.
func (s *Supervisor) SetStandbyTiers(python string, ceilings []int64) {
	if s.standby != nil {
		s.standby.setTiers(python, ceilings)
	}
}

// SetStandbySizing sets the --sizing value the standbys of an interpreter are started with; "" passes none, which
// is what an engine without the sizing feature needs. Without Options.Standby it does nothing.
func (s *Supervisor) SetStandbySizing(python, sizing string) {
	if s.standby != nil {
		s.standby.setSizing(python, sizing)
	}
}

// Warm starts the standby of the tier a model with this hard limit would use, except in the largest tier of the
// interpreter. Launch keeps the tier of every loaded model warm on its own.
func (s *Supervisor) Warm(python string, hardLimit int64) {
	if s.standby != nil {
		s.standby.prewarm(python, hardLimit)
	}
}

// StandbyStatus lists the tiers with how many standbys each holds and whether it is kept warm.
func (s *Supervisor) StandbyStatus() []TierStatus {
	if s.standby == nil {
		return nil
	}
	return s.standby.status()
}

// StandbyHeld is the number of standby processes that exist or are starting; each holds memory.
func (s *Supervisor) StandbyHeld() int {
	if s.standby == nil {
		return 0
	}
	return s.standby.held()
}

// Standbys is the number of standby engines that are ready to take a model.
func (s *Supervisor) Standbys() int {
	if s.standby == nil {
		return 0
	}
	return s.standby.ready()
}

// Close ends the standby engines; engines already handed out are not touched.
func (s *Supervisor) Close() {
	if s.standby != nil {
		s.standby.close()
	}
}

// Instance is a running engine: process plus protocol client.
type Instance struct {
	Client *Client

	proc      Process
	sup       *Supervisor
	dir       string
	media     *media.Dir
	hardLimit int64
	done      chan struct{}
	stopOnce  sync.Once
	stopErr   error
}

// Launch starts the process, waits for its socket and the ready event, and returns the instance. A standby engine
// of the model's size class takes the load when one is waiting; otherwise the process starts cold.
func (s *Supervisor) Launch(ctx context.Context, spec Spec, onStats StatsHandler) (*Instance, error) {
	ctx, cancel := context.WithTimeoutCause(ctx, s.o.LoadTimeout, ErrLoadTimeout)
	defer cancel()
	started := time.Now()
	var st launchStages
	if spec.ParentPID == 0 {
		spec.ParentPID = os.Getpid()
	}
	var mdir *media.Dir
	if s.o.Media != nil {
		var err error
		if mdir, err = s.o.Media.NewDir(); err != nil {
			return nil, err
		}
		spec.MediaDir = mdir.Path()
	}
	st.Media = time.Since(started)
	inst, standby, err := s.launch(ctx, spec, onStats, &st)
	if s.standby != nil {
		// The replacement starts only now: its imports would compete with the weights of this load for CPU and disk.
		s.standby.use(spec.Python, spec.HardLimitBytes, spec.Kind) //nolint:contextcheck // the pool outlives the load by design
	}
	if err != nil {
		closeMedia(s.o.Log, mdir)
		return nil, err
	}
	inst.media = mdir
	inst.Client.media = mdir
	s.o.Log.Info("engine launched", slog.String("model", spec.ModelID), slog.Bool("standby", standby),
		slog.Float64("took_ms", ms(time.Since(started))), slog.Float64("engine_load_ms", inst.Client.Ready().LoadMS),
		slog.Float64("media_ms", ms(st.Media)), slog.Float64("take_ms", ms(st.Take)), slog.Float64("send_load_ms", ms(st.Send)),
		slog.Float64("engine_wait_ms", ms(st.Wait)), slog.Float64("start_ms", ms(st.Start)), slog.Float64("handshake_ms", ms(st.Handshake)))
	return inst, nil
}

// launchStages times the steps of one launch, for the log line that attributes where a load spent its time.
type launchStages struct {
	// Media is the media directory; Take the standby lookup; Send the load frame write; Wait the time from the
	// load frame written to the ready frame read (the engine's own work plus the socket), which engine_load_ms
	// should account for. Start and Handshake are the cold path: process start to a connectable socket, and the
	// wait for ready.
	Media, Take, Send, Wait, Start, Handshake time.Duration
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

// launch gives the load to a waiting standby, or starts a process; the bool tells which.
func (s *Supervisor) launch(ctx context.Context, spec Spec, onStats StatsHandler, st *launchStages) (*Instance, bool, error) {
	if s.standby != nil {
		t := time.Now()
		slot := s.standby.take(spec.Python, spec.HardLimitBytes)
		st.Take = time.Since(t)
		if slot != nil {
			inst, err := s.launchStandby(ctx, slot, spec, onStats, st)
			if !errors.Is(err, errStandbyFallback) {
				return inst, true, err
			}
		}
	}
	inst, err := s.launchCold(ctx, spec, onStats, st)
	return inst, false, err
}

func (s *Supervisor) launchCold(ctx context.Context, spec Spec, onStats StatsHandler, st *launchStages) (*Instance, error) {
	dir, err := os.MkdirTemp(s.o.SocketDir, socketDirPrefix)
	if err != nil {
		return nil, fmt.Errorf("create socket directory: %w", err)
	}
	spec.Socket = filepath.Join(dir, socketName)
	t := time.Now()
	proc, err := s.o.Starter.Start(ctx, spec)
	st.Start = time.Since(t)
	if err != nil {
		removeDir(s.o.Log, dir)
		return nil, err
	}
	inst := &Instance{proc: proc, sup: s, dir: dir, hardLimit: spec.HardLimitBytes, done: make(chan struct{})}
	t = time.Now()
	conn, ready, err := s.handshake(ctx, proc, spec.Socket, spec.HardLimitBytes)
	st.Handshake = time.Since(t)
	if err != nil {
		if kerr := inst.killProcess(); kerr != nil {
			s.o.Log.Error("engine survived the kill after a failed load", slog.String("model", spec.ModelID), slog.String("error", kerr.Error()))
		}
		removeDir(s.o.Log, dir)
		return nil, fmt.Errorf("load model %s: %w", spec.ModelID, err)
	}
	log := s.o.Log.With(slog.String("model", spec.ModelID))
	inst.Client = newClient(conn, ready, log, onStats, s.o.StreamBuffer)
	go inst.watch()
	return inst, nil
}

func (s *Supervisor) handshake(ctx context.Context, proc Process, socket string, hardLimit int64) (net.Conn, wire.Ready, error) {
	conn, err := s.dialUntilReady(ctx, proc, socket, hardLimit)
	if err != nil {
		return nil, wire.Ready{}, err
	}
	ready, err := s.readReady(ctx, proc, conn, hardLimit)
	if err != nil {
		return nil, wire.Ready{}, err
	}
	return conn, ready, nil
}

// readReady reads the ready frame from conn; the connection is closed on every failure and when ctx ends.
func (s *Supervisor) readReady(ctx context.Context, proc Process, conn net.Conn, hardLimit int64) (wire.Ready, error) {
	stop := context.AfterFunc(ctx, func() { s.closeConn(conn) })
	defer stop()
	go func() {
		select {
		case <-proc.Done():
			// Frames the engine wrote before dying (its fatal reason) still sit in the socket buffer: let the
			// read drain them; the connection is only closed if the read is still blocked after the grace.
			t := time.NewTimer(exitDrainGrace)
			defer t.Stop()
			select {
			case <-t.C:
				s.closeConn(conn)
			case <-ctx.Done():
			}
		case <-ctx.Done():
		}
	}()
	payload, err := wire.ReadFrame(conn)
	if err != nil {
		s.closeConn(conn)
		return wire.Ready{}, s.handshakeFailure(ctx, proc, err, hardLimit)
	}
	ev, err := wire.DecodeEvent(payload)
	if err != nil {
		s.closeConn(conn)
		return wire.Ready{}, err
	}
	switch e := ev.(type) {
	case wire.Ready:
		if e.Protocol != wire.ProtocolVersion {
			s.closeConn(conn)
			return wire.Ready{}, fmt.Errorf("unsupported engine protocol %d", e.Protocol)
		}
		return e, nil
	case wire.Fatal:
		s.closeConn(conn)
		return wire.Ready{}, fmt.Errorf("engine fatal: %s", cleanReason(e.Message))
	case wire.Refused:
		return wire.Ready{}, &RefusedError{Reason: e.Reason}
	default:
		s.closeConn(conn)
		return wire.Ready{}, fmt.Errorf("first engine frame was not ready: %s", describeFrame(payload))
	}
}

// frameExcerptBytes is how much of an unexpected frame an error message quotes.
const frameExcerptBytes = 200

// describeFrame names an unexpected frame for an error message: its event name and the start of its payload.
func describeFrame(payload []byte) string {
	var head struct {
		Ev string `json:"ev"`
	}
	if json.Unmarshal(payload, &head) != nil {
		head.Ev = "?"
	}
	excerpt := payload[:min(len(payload), frameExcerptBytes)]
	return fmt.Sprintf("ev %q, %d bytes, starts %s", head.Ev, len(payload), strconv.Quote(string(excerpt)))
}

// RefusedError is a standby engine declining a load; the engine keeps waiting for another.
type RefusedError struct{ Reason string }

func (e *RefusedError) Error() string { return "standby engine refused the load: " + e.Reason }

func (s *Supervisor) dialUntilReady(ctx context.Context, proc Process, socket string, hardLimit int64) (net.Conn, error) {
	ticker := time.NewTicker(s.o.DialRetryInterval)
	defer ticker.Stop()
	for {
		conn, err := s.o.Dialer(ctx, socket)
		if err == nil {
			return conn, nil
		}
		select {
		case <-proc.Done():
			return nil, fmt.Errorf("engine exited before accepting connections: %w", exitReason(proc, hardLimit))
		case <-ctx.Done():
			return nil, fmt.Errorf("engine socket not available: %w", context.Cause(ctx))
		case <-ticker.C:
		}
	}
}

func (s *Supervisor) handshakeFailure(ctx context.Context, proc Process, err error, hardLimit int64) error {
	if cause := context.Cause(ctx); cause != nil {
		return fmt.Errorf("waiting for ready: %w", cause)
	}
	t := time.NewTimer(exitReapGrace)
	defer t.Stop()
	select {
	case <-proc.Done():
		reason := exitReason(proc, hardLimit)
		s.o.Log.Error("engine exited during load", slog.String("error", reason.Error()),
			slog.String("connection", err.Error()))
		return fmt.Errorf("engine exited during load: %w", reason)
	case <-t.C:
		return fmt.Errorf("waiting for ready: %w (the engine closed the connection and is still running)", err)
	case <-ctx.Done():
		return fmt.Errorf("waiting for ready: %w", context.Cause(ctx))
	}
}

func (s *Supervisor) closeConn(conn net.Conn) {
	if err := conn.Close(); err != nil && !errors.Is(err, net.ErrClosed) {
		s.o.Log.Debug("close engine connection", slog.String("error", err.Error()))
	}
}

func exitReason(p Process, hardLimit int64) error {
	if err := p.Err(); err != nil {
		return withExitDetail(classifyExit(err, hardLimit), p)
	}
	return withExitDetail(errors.New("exit status 0"), p)
}

// watch ties the process lifetime to the connection.
func (i *Instance) watch() {
	defer close(i.done)
	select {
	case <-i.proc.Done():
		// Frames the engine wrote before dying still sit in the socket buffer: let the reader
		// drain them up to EOF instead of closing the connection under it. The abort is only a
		// safety net for a descendant that keeps the socket open.
		t := time.NewTimer(exitDrainGrace)
		defer t.Stop()
		select {
		case <-i.Client.Done():
		case <-t.C:
			i.Client.abort()
			<-i.Client.Done()
		}
	case <-i.Client.Done():
	}
}

// Done is closed when the process exited or the connection was lost.
func (i *Instance) Done() <-chan struct{} { return i.done }

// KernelKill returns a KernelKillError when the process died from a SIGKILL the gateway did not
// send (the kernel enforcing the hard memory limit); nil otherwise. Valid after Exited is closed.
func (i *Instance) KernelKill() error {
	select {
	case <-i.proc.Done():
	default:
		return nil
	}
	if err := classifyExit(i.proc.Err(), i.hardLimit); errors.Is(err, ErrKernelKilled) {
		return err
	}
	return nil
}

// ExitError is how the process ended (nil while it runs or when it exited cleanly).
func (i *Instance) ExitError() error {
	select {
	case <-i.proc.Done():
		return i.proc.Err()
	default:
		return nil
	}
}

// Exited is closed when the process itself has exited.
func (i *Instance) Exited() <-chan struct{} { return i.proc.Done() }

// Stop shuts the engine down: shutdown op, SIGTERM after the grace period, SIGKILL after that.
func (i *Instance) Stop() error {
	i.stopOnce.Do(func() { i.stopErr = i.stop() })
	return i.stopErr
}

func (i *Instance) stop() error {
	defer i.cleanup()
	if err := i.Client.Shutdown(); err != nil {
		i.sup.o.Log.Debug("shutdown op not delivered", slog.String("error", err.Error()))
	}
	if i.waitExit(i.sup.o.ShutdownGrace, i.Client.Bye()) {
		return nil
	}
	i.sup.o.Log.Warn("engine ignored shutdown, sending SIGTERM")
	if err := i.proc.Terminate(); err != nil {
		i.sup.o.Log.Debug("terminate engine", slog.String("error", err.Error()))
	}
	if i.waitExit(i.sup.o.TermGrace, nil) {
		return nil
	}
	i.sup.o.Log.Warn("engine ignored SIGTERM, killing")
	return i.killProcess()
}

// waitExit waits for process exit; a bye event closes the connection to let the engine finish.
func (i *Instance) waitExit(d time.Duration, bye <-chan struct{}) bool {
	timer := time.NewTimer(d)
	defer timer.Stop()
	for {
		select {
		case <-i.proc.Done():
			return true
		case <-bye:
			i.Client.abort()
			bye = nil
		case <-timer.C:
			return false
		}
	}
}

// killProcess sends SIGKILL and waits for the exit, but not longer than KillWait: a process that
// cannot be killed must not hang the caller (and with it the model's memory reservation) forever.
func (i *Instance) killProcess() error {
	if err := i.proc.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
		i.sup.o.Log.Debug("kill engine", slog.String("error", err.Error()))
	}
	t := time.NewTimer(i.sup.o.KillWait)
	defer t.Stop()
	select {
	case <-i.proc.Done():
		return nil
	case <-t.C:
		return errors.New("engine process did not exit after SIGKILL")
	}
}

// Kill terminates the process immediately and cleans up; used after crashes.
func (i *Instance) Kill() {
	i.stopOnce.Do(func() {
		if err := i.killProcess(); err != nil {
			i.sup.o.Log.Error("kill engine", slog.String("error", err.Error()))
		}
		i.cleanup()
	})
}

// cleanup removes the socket directory and the media directory; the process is gone (or unkillable).
func (i *Instance) cleanup() {
	removeDir(i.sup.o.Log, i.dir)
	closeMedia(i.sup.o.Log, i.media)
}

func closeMedia(log *slog.Logger, d *media.Dir) {
	if d == nil {
		return
	}
	if err := d.Close(); err != nil {
		log.Warn("remove media directory", slog.String("error", err.Error()))
	}
}

func removeDir(log *slog.Logger, dir string) {
	if err := os.RemoveAll(dir); err != nil {
		log.Warn("remove socket directory", slog.String("dir", dir), slog.String("error", err.Error()))
	}
}
