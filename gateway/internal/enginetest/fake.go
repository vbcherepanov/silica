// Package enginetest provides a scriptable in-process engine that speaks the wire protocol over
// a real Unix socket, so higher-level tests never need Python.
package enginetest

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net"
	"path/filepath"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	defaultMaxModelLen   = 32768
	defaultPromptTokens  = 5
	defaultCachedTokens  = 3
	defaultStatsInterval = time.Hour
	acceptTimeout        = 30 * time.Second
)

// Step is one scripted engine iteration for a sequence.
type Step struct {
	Delay    time.Duration
	Channel  string
	Text     string
	Tokens   int
	Logprobs []wire.TokenLogprob
}

// Script scripts one sequence.
type Script struct {
	Reject *wire.ErrorEvent
	// AcceptDelay holds back both the accepted frame and a rejection, like a vision engine that accepts
	// when its first token is ready.
	AcceptDelay  time.Duration
	PromptTokens int
	CachedTokens int
	Steps        []Step
	Fin          string
	ToolCalls    []wire.ToolCall
	Err          *wire.DeltaError
	// Hang keeps the sequence running after its steps until cancelled or shut down.
	Hang bool
	// CrashAfter kills the engine before step index CrashAfter is sent (requires Crash).
	Crash      bool
	CrashAfter int
}

// Behavior scripts a whole engine process.
type Behavior struct {
	LoadDelay time.Duration
	// LoadFatal makes the engine send fatal instead of ready and exit 1.
	LoadFatal string
	// RefuseStandby makes a standby engine answer a load of this model with a refused frame carrying this reason.
	RefuseStandby string
	// FirstFrame, when set, is sent instead of ready (a raw JSON frame).
	FirstFrame string
	// NoSocket makes the process exit before ever listening.
	NoSocket bool
	// ExitStderr is what a NoSocket process wrote to stderr before it exited.
	ExitStderr string
	// ExitKernelKill makes a NoSocket process die like a kernel SIGKILL instead of exit status 2.
	ExitKernelKill bool
	// IgnoreShutdown makes the engine ignore shutdown and SIGTERM (only SIGKILL works).
	IgnoreShutdown bool
	// IgnoreKill makes SIGKILL have no effect: the process stays "running" until Crash is called.
	IgnoreKill    bool
	ModelInfo     wire.ModelInfo
	StatsInterval time.Duration
	Stats         func() wire.Stats
	Script        func(wire.Generate) Script
	Modal         ModalScript
}

// TextScript returns a script that streams the chunks and stops.
func TextScript(chunks ...string) Script {
	steps := make([]Step, len(chunks))
	for i, c := range chunks {
		steps[i] = Step{Channel: wire.ChannelContent, Text: c, Tokens: 1}
	}
	return Script{Steps: steps, Fin: wire.FinStop}
}

// Fake is a set of scripted engines, one per started process.
type Fake struct {
	mu        sync.Mutex
	behaviors func(engine.Spec) Behavior
	engines   []*Engine
	starts    map[string]int
}

// New builds a Fake; behaviors chooses the behaviour per launched spec (nil = defaults).
func New(behaviors func(engine.Spec) Behavior) *Fake {
	if behaviors == nil {
		behaviors = func(engine.Spec) Behavior { return Behavior{} }
	}
	return &Fake{behaviors: behaviors, starts: make(map[string]int)}
}

// Start implements engine.Starter.
func (f *Fake) Start(_ context.Context, spec engine.Spec) (engine.Process, error) {
	var b Behavior
	if !spec.Standby {
		b = f.behaviors(spec)
	}
	e := &Engine{
		Spec: spec, b: b, fake: f,
		done: make(chan struct{}),
		seqs: make(map[string]chan struct{}),
	}
	f.mu.Lock()
	f.engines = append(f.engines, e)
	if !spec.Standby {
		f.starts[spec.ModelID]++
	}
	f.mu.Unlock()
	go e.run()
	return e, nil
}

// Starts returns how many processes were started for a model id.
func (f *Fake) Starts(model string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.starts[model]
}

// Engines returns every engine started for a model id, oldest first.
func (f *Fake) Engines(model string) []*Engine {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []*Engine
	for _, e := range f.engines {
		if e.Spec.ModelID == model {
			out = append(out, e)
		}
	}
	return out
}

// Last returns the newest engine for a model id, or nil.
func (f *Fake) Last(model string) *Engine {
	all := f.Engines(model)
	if len(all) == 0 {
		return nil
	}
	return all[len(all)-1]
}

// Engine is one fake process; it implements engine.Process.
type Engine struct {
	Spec engine.Spec
	b    Behavior
	fake *Fake
	// ceiling is the kernel limit a standby engine was started under; ready reports it, as the real engine does.
	ceiling int64

	done     chan struct{}
	exitOnce sync.Once
	// lateKill makes the engine wait for a kernel kill to be reported instead of exiting when its connection closes.
	lateKill atomic.Bool
	exitErr  error

	wmu  sync.Mutex
	conn net.Conn

	// loadKeys is the load frame a standby engine received, key by key.
	loadKeys map[string]json.RawMessage

	mu       sync.Mutex
	requests []wire.Generate
	cancels  []string

	embeds      []wire.Embed
	reranks     []wire.Rerank
	transcribes []wire.Transcribe
	speaks      []wire.Speak
	imageOps    []wire.GenerateImage
	media       []MediaFile
	outSeq      atomic.Int64
	seqs        map[string]chan struct{}
	active      atomic.Int64
	ln          net.Listener
}

// LoadKeys returns the keys of the load frame this engine received as a standby; nil when it was started
// with a command line. Only keys that were sent are present.
func (e *Engine) LoadKeys() map[string]json.RawMessage {
	e.fake.mu.Lock()
	defer e.fake.mu.Unlock()
	return maps.Clone(e.loadKeys)
}

func (e *Engine) Done() <-chan struct{} { return e.done }
func (e *Engine) Err() error            { return e.exitErr }

// StderrTail implements engine.StderrTailer.
func (e *Engine) StderrTail() []byte { return []byte(e.b.ExitStderr) }

func (e *Engine) Terminate() error {
	if !e.b.IgnoreShutdown {
		e.exit(errors.New("terminated"))
	}
	return nil
}

func (e *Engine) Kill() error {
	if e.b.IgnoreKill {
		return nil
	}
	e.exit(errors.New("killed"))
	return nil
}

func (e *Engine) exit(err error) {
	e.exitOnce.Do(func() {
		e.exitErr = err
		e.mu.Lock()
		ln, conn := e.ln, e.conn
		e.mu.Unlock()
		if ln != nil {
			_ = ln.Close() // fake teardown: a close error carries no information
		}
		if conn != nil {
			_ = conn.Close() // fake teardown: a close error carries no information
		}
		close(e.done)
	})
}

// Crash simulates the process dying.
func (e *Engine) Crash() { e.exit(errors.New("exit status 139")) }

// KernelKill simulates the kernel killing the process with SIGKILL at its memory limit.
func (e *Engine) KernelKill() {
	e.exit(&engine.SignalExit{Signal: syscall.SIGKILL, Err: errors.New("signal: killed")})
}

// KernelKillLate simulates the kernel killing the process while it is still being torn down: the connection
// is closed at once, the exit is reported delay later.
func (e *Engine) KernelKillLate(delay time.Duration) {
	e.lateKill.Store(true)
	e.mu.Lock()
	conn := e.conn
	e.mu.Unlock()
	if conn != nil {
		_ = conn.Close() // fake teardown: a close error carries no information
	}
	time.AfterFunc(delay, e.KernelKill)
}

// Requests returns the generate ops received so far.
func (e *Engine) Requests() []wire.Generate {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]wire.Generate(nil), e.requests...)
}

// Cancels returns the cancelled sequence ids received so far.
func (e *Engine) Cancels() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]string(nil), e.cancels...)
}

// Active returns the number of sequences currently being played.
func (e *Engine) Active() int { return int(e.active.Load()) }

// SendStats pushes a stats event now.
func (e *Engine) SendStats(s wire.Stats) { e.sendStats(s) }

// sendRaw writes one frame with the given JSON payload.
func (e *Engine) sendRaw(payload []byte) bool {
	e.wmu.Lock()
	defer e.wmu.Unlock()
	if e.conn == nil {
		return false
	}
	return wire.WriteFrame(e.conn, payload) == nil
}

func (e *Engine) send(v any) bool {
	e.wmu.Lock()
	defer e.wmu.Unlock()
	if e.conn == nil {
		return false
	}
	return wire.WriteMessage(e.conn, v) == nil
}

type readyFrame struct {
	Ev string `json:"ev"`
	wire.Ready
}

func (e *Engine) run() {
	if e.b.NoSocket {
		if e.b.ExitKernelKill {
			e.KernelKill()
			return
		}
		e.exit(errors.New("exit status 2"))
		return
	}
	ln, err := net.Listen("unix", e.Spec.Socket)
	if err != nil {
		e.exit(fmt.Errorf("listen: %w", err))
		return
	}
	e.mu.Lock()
	e.ln = ln
	e.mu.Unlock()
	var conn net.Conn
	if e.Spec.Standby {
		if conn = e.awaitLoad(ln); conn == nil {
			return
		}
	}
	select {
	case <-time.After(e.b.LoadDelay):
	case <-e.done:
		return
	}
	if conn == nil {
		var err error
		if conn, err = acceptOne(ln); err != nil {
			e.exit(err)
			return
		}
		e.mu.Lock()
		e.conn = conn
		e.mu.Unlock()
	}
	if e.b.LoadFatal != "" {
		e.send(struct {
			Ev      string `json:"ev"`
			Message string `json:"message"`
		}{wire.EvFatal, e.b.LoadFatal})
		e.exit(errors.New("exit status 1"))
		return
	}
	if e.b.FirstFrame != "" {
		e.sendRaw([]byte(e.b.FirstFrame))
		e.exit(errors.New("exit status 1"))
		return
	}
	e.send(readyFrame{Ev: wire.EvReady, Ready: e.readyEvent()})
	go e.statsLoop()
	e.serve(conn)
	if e.lateKill.Load() {
		<-e.done
		return
	}
	e.exit(nil)
}

// awaitLoad plays the standby engine: it accepts the connection, announces itself, waits for the load op and
// turns into the engine of the model the op names. It returns nil when the process ended instead.
func (e *Engine) awaitLoad(ln net.Listener) net.Conn {
	conn, err := acceptOne(ln)
	if err != nil {
		e.exit(err)
		return nil
	}
	e.mu.Lock()
	e.conn = conn
	e.mu.Unlock()
	e.send(struct {
		Ev            string `json:"ev"`
		Protocol      int    `json:"protocol"`
		EngineVersion string `json:"engine_version"`
	}{wire.EvStandby, wire.ProtocolVersion, "fake"})
	for {
		switch e.loadFrom(conn) {
		case loadTaken:
			return conn
		case loadEnded:
			return nil
		case loadRefused:
		}
	}
}

type loadOutcome int

const (
	loadTaken loadOutcome = iota
	loadRefused
	loadEnded
)

// loadFrom handles one frame of a standby engine: the engine takes the model, refuses it and keeps waiting
// (Behavior.RefuseStandby), or the process ends.
func (e *Engine) loadFrom(conn net.Conn) loadOutcome {
	payload, err := wire.ReadFrame(conn)
	if err != nil {
		e.exit(nil)
		return loadEnded
	}
	var load map[string]json.RawMessage
	if err := json.Unmarshal(payload, &load); err != nil {
		e.exit(fmt.Errorf("bad load frame: %w", err))
		return loadEnded
	}
	var op string
	if err := json.Unmarshal(load["op"], &op); err != nil || op != wire.OpLoad {
		e.send(struct {
			Ev string `json:"ev"`
		}{wire.EvBye})
		e.exit(nil)
		return loadEnded
	}
	spec := e.Spec
	var path string
	if err := json.Unmarshal(load["model"], &path); err != nil || path == "" {
		e.exit(errors.New("exit status 1"))
		return loadEnded
	}
	spec.Standby, spec.ModelPath, spec.ModelID = false, path, filepath.Base(path)
	text := func(key string, dst *string) {
		if raw, ok := load[key]; ok && json.Unmarshal(raw, dst) != nil {
			*dst = ""
		}
	}
	text("compute_dtype", &spec.ComputeDtype)
	text("vision_dtype", &spec.VisionDtype)
	text("moe_rescale", &spec.MoeRescale)
	text("draft", &spec.Draft)
	if raw, ok := load["draft_seeded"]; ok {
		var seeded bool
		if json.Unmarshal(raw, &seeded) == nil {
			spec.DraftSeeded = &seeded
		}
	}
	if raw, ok := load["moe_active_experts"]; ok && json.Unmarshal(raw, &spec.MoeActiveExperts) != nil {
		spec.MoeActiveExperts = 0
	}
	num := func(key string, dst *int64) {
		if raw, ok := load[key]; ok && json.Unmarshal(raw, dst) != nil {
			*dst = 0
		}
	}
	num("memory_limit_bytes", &spec.MemoryLimitBytes)
	num("swap_limit_bytes", &spec.SwapLimitBytes)
	num("kv_budget_bytes", &spec.KVBudgetBytes)
	ceiling := spec.HardLimitBytes
	num("hard_limit_bytes", &spec.HardLimitBytes)
	if spec.HardLimitBytes > ceiling {
		e.send(struct {
			Ev      string `json:"ev"`
			Message string `json:"message"`
		}{wire.EvFatal, "hard_limit_bytes above the installed ceiling"})
		e.exit(errors.New("exit status 1"))
		return loadEnded
	}
	b := e.fake.behaviors(spec)
	if b.RefuseStandby != "" {
		e.send(struct {
			Ev     string `json:"ev"`
			Reason string `json:"reason"`
		}{wire.EvRefused, b.RefuseStandby})
		return loadRefused
	}
	e.fake.mu.Lock()
	e.Spec, e.ceiling, e.loadKeys = spec, ceiling, load
	e.fake.starts[spec.ModelID]++
	e.fake.mu.Unlock()
	e.b = b
	return loadTaken
}

func acceptOne(ln net.Listener) (net.Conn, error) {
	if ul, ok := ln.(*net.UnixListener); ok {
		if err := ul.SetDeadline(time.Now().Add(acceptTimeout)); err != nil {
			return nil, err
		}
	}
	return ln.Accept()
}

func (e *Engine) readyEvent() wire.Ready {
	info := e.b.ModelInfo
	if info.Path == "" {
		info.Path = e.Spec.ModelPath
	}
	if info.MaxModelLen == 0 {
		info.MaxModelLen = defaultMaxModelLen
	}
	info.HasChatTemplate, info.HasThinking, info.HasToolCalling = true, true, true
	return wire.Ready{
		Protocol: wire.ProtocolVersion, EngineVersion: "fake", Model: info,
		Limits: wire.Limits{
			MemoryLimitBytes: e.Spec.MemoryLimitBytes, HardLimitBytes: e.Spec.HardLimitBytes, KernelCeilingBytes: cmp.Or(e.ceiling, e.Spec.HardLimitBytes), SwapLimitBytes: e.Spec.SwapLimitBytes, KVBudgetBytes: e.Spec.KVBudgetBytes, MaxNumSeqs: 32, MaxLanes: 2},
		LoadMS: float64(e.b.LoadDelay.Milliseconds()),
	}
}

func (e *Engine) statsLoop() {
	interval := e.b.StatsInterval
	if interval <= 0 {
		interval = defaultStatsInterval
	}
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-t.C:
			var s wire.Stats
			if e.b.Stats != nil {
				s = e.b.Stats()
			}
			e.sendStats(s)
		case <-e.done:
			return
		}
	}
}

type statsFrame struct {
	Ev string `json:"ev"`
	wire.Stats
}

func (e *Engine) sendStats(s wire.Stats) { e.send(statsFrame{Ev: wire.EvStats, Stats: s}) }

func (e *Engine) serve(conn net.Conn) {
	for {
		payload, err := wire.ReadFrame(conn)
		if err != nil {
			return
		}
		if !e.handle(payload) {
			return
		}
	}
}
