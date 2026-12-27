package server_test

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/live"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	livePath       = "/v1/audio/transcriptions/realtime"
	liveRate       = 16000
	liveBytesPerMS = liveRate * 2 / 1000
	// modelLive streams, modelBatch re-transcribes, modelPlain has no live support.
	modelLive  = "live"
	modelBatch = "livebatch"
	modelPlain = "plain"
)

// liveZoo is the models of the live tests: id -> kind.
var liveZoo = map[string]string{modelLive: wire.KindASRModel, modelBatch: wire.KindASRModel, modelPlain: wire.KindASRModel, "chat": ""}

func liveCaps(id string) (string, *wire.Capabilities) {
	ops := append([]string{wire.OpTranscribe}, wire.LiveOps...)
	switch id {
	case modelLive:
		return wire.KindASRModel, &wire.Capabilities{Operations: ops, ASR: &wire.ASRCaps{
			SampleRate: liveRate, MaxAudioSeconds: 60, MaxAudioBytes: 1 << 20, Formats: []string{"wav"}, Languages: []string{"en", "de"}, LanguageDetection: true,
			Live: &wire.LiveCaps{Incremental: true, SampleRate: liveRate, DelaysMS: []int{320, 1120}, DefaultDelayMS: 1120, MaxSessions: 2, MaxPendingSeconds: 2},
		}}
	case modelBatch:
		return wire.KindASRModel, &wire.Capabilities{Operations: ops, ASR: &wire.ASRCaps{
			SampleRate: liveRate, MaxAudioSeconds: 60, MaxAudioBytes: 1 << 20, Formats: []string{"wav"}, LanguageDetection: true,
			Live: &wire.LiveCaps{SampleRate: liveRate, DefaultDelayMS: 1500, MaxSessions: 4, MaxPendingSeconds: 60},
		}}
	case modelPlain:
		return wire.KindASRModel, &wire.Capabilities{Operations: []string{wire.OpTranscribe}, ASR: &wire.ASRCaps{
			SampleRate: liveRate, MaxAudioSeconds: 60, MaxAudioBytes: 1 << 20, Formats: []string{"wav"}}}
	}
	return "", nil
}

// liveEnv is a gateway with the live test models.
type liveEnv struct {
	*env
}

type liveOpts struct {
	ids    []string
	script enginetest.LiveScript
	// loadDelay slows the engine start of every model.
	loadDelay time.Duration
	clock     live.Clock
	timing    live.Timing
	cfg       func(*config.Config)
}

func newLiveEnv(t *testing.T, o liveOpts) *liveEnv {
	t.Helper()
	if o.ids == nil {
		o.ids = []string{modelLive, modelBatch, modelPlain, "chat"}
	}
	e := newEnv(t, envOptions{
		ids: o.ids, limit: modalLimit, liveClock: o.clock, liveTiming: o.timing,
		behavior: func(s engine.Spec) enginetest.Behavior {
			kind, caps := liveCaps(s.ModelID)
			b := enginetest.Behavior{Live: o.script, LoadDelay: o.loadDelay}
			b.ModelInfo.Kind, b.ModelInfo.Capabilities = kind, caps
			return b
		},
		cfg: func(c *config.Config) {
			for i := range c.Models {
				c.Models[i].Kind = liveZoo[c.Models[i].ID]
			}
			if o.cfg != nil {
				o.cfg(c)
			}
		},
	})
	return &liveEnv{e}
}

func (e *liveEnv) engine(id string) *enginetest.Engine {
	e.t.Helper()
	eng := e.fake.Last(id)
	if eng == nil {
		e.t.Fatalf("no engine was started for %s", id)
	}
	return eng
}

// leased is the number of leases held on a model.
func (e *liveEnv) leased(id string) int { return e.srv.Manager.Names()[id].Inflight }

// liveEvent is every event the server sends, with the fields of its type.
type liveEvent struct {
	Type         string  `json:"type"`
	ItemID       string  `json:"item_id"`
	ContentIndex int     `json:"content_index"`
	Delta        string  `json:"delta"`
	Transcript   string  `json:"transcript"`
	Language     *string `json:"language"`
	Duration     float64 `json:"duration"`
	Message      string  `json:"message"`
	Code         string  `json:"code"`
	Error        struct {
		Message string `json:"message"`
		Code    string `json:"code"`
		Type    string `json:"type"`
	} `json:"error"`
	Session struct {
		ID          string `json:"id"`
		Model       string `json:"model"`
		SampleRate  int    `json:"sample_rate"`
		Language    string `json:"language"`
		DelayMS     int    `json:"delay_ms"`
		Incremental bool   `json:"incremental"`
	} `json:"session"`
}

// liveConn is a client socket.
type liveConn struct {
	t *testing.T
	c *websocket.Conn
}

func (e *liveEnv) wsURL(query string) string {
	return "ws" + strings.TrimPrefix(e.ts.URL, "http") + livePath + query
}

// dialRaw connects and returns the HTTP response of a refused handshake.
func (e *liveEnv) dialRaw(query string, header http.Header) (*liveConn, *http.Response, []byte) {
	e.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), testWait)
	defer cancel()
	c, resp, err := websocket.Dial(ctx, e.wsURL(query), &websocket.DialOptions{HTTPHeader: header})
	if err != nil {
		var body []byte
		if resp != nil {
			body, _ = io.ReadAll(resp.Body)
			resp.Body.Close()
		}
		return nil, resp, body
	}
	c.SetReadLimit(4 << 20)
	e.t.Cleanup(func() { c.CloseNow() })
	return &liveConn{t: e.t, c: c}, resp, nil
}

func (e *liveEnv) dial(query string, opts ...reqOpt) *liveConn {
	e.t.Helper()
	h := http.Header{}
	for _, o := range opts {
		r := &http.Request{Header: h}
		o(r)
	}
	c, resp, body := e.dialRaw(query, h)
	if c == nil {
		status := 0
		if resp != nil {
			status = resp.StatusCode
		}
		e.t.Fatalf("handshake refused: %d %s", status, body)
	}
	return c
}

func (c *liveConn) sendText(s string) {
	c.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), testWait)
	defer cancel()
	if err := c.c.Write(ctx, websocket.MessageText, []byte(s)); err != nil {
		c.t.Fatalf("write: %v", err)
	}
}

func (c *liveConn) sendPCM(pcm []byte) {
	c.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), testWait)
	defer cancel()
	if err := c.c.Write(ctx, websocket.MessageBinary, pcm); err != nil {
		c.t.Fatalf("write: %v", err)
	}
}

func (c *liveConn) update(rate int, language string) {
	c.t.Helper()
	c.sendText(fmt.Sprintf(`{"type":"session.update","session":{"sample_rate":%d,"language":%q}}`, rate, language))
}

func (c *liveConn) commit() { c.t.Helper(); c.sendText(`{"type":"input_audio_buffer.commit"}`) }

func (c *liveConn) appendB64(pcm []byte) {
	c.t.Helper()
	c.sendText(`{"type":"input_audio_buffer.append","audio":"` + base64.StdEncoding.EncodeToString(pcm) + `"}`)
}

// next reads the next event.
func (c *liveConn) next() liveEvent {
	c.t.Helper()
	ev, err := c.tryNext(testWait)
	if err != nil {
		c.t.Fatalf("reading an event: %v", err)
	}
	return ev
}

func (c *liveConn) tryNext(wait time.Duration) (liveEvent, error) {
	ctx, cancel := context.WithTimeout(context.Background(), wait)
	defer cancel()
	typ, data, err := c.c.Read(ctx)
	if err != nil {
		return liveEvent{}, err
	}
	if typ != websocket.MessageText {
		c.t.Fatalf("a binary message from the server")
	}
	var ev liveEvent
	if err := json.Unmarshal(data, &ev); err != nil {
		c.t.Fatalf("bad event %q: %v", data, err)
	}
	return ev, nil
}

// until reads events until one of the type arrives, and returns all of them, that one last.
func (c *liveConn) until(typ string) []liveEvent {
	c.t.Helper()
	var out []liveEvent
	for {
		ev := c.next()
		out = append(out, ev)
		if ev.Type == typ {
			return out
		}
		if ev.Type == live.TypeError {
			c.t.Fatalf("error event while waiting for %s: %+v", typ, ev)
		}
	}
}

// closeStatus waits for the socket to end and returns its close status (-1 for none).
func (c *liveConn) closeStatus() websocket.StatusCode {
	c.t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), testWait)
	defer cancel()
	for {
		_, _, err := c.c.Read(ctx)
		if err != nil {
			return websocket.CloseStatus(err)
		}
	}
}

// closeClean sends a close frame and waits for the answer.
func (c *liveConn) closeClean() {
	c.t.Helper()
	if err := c.c.Close(websocket.StatusNormalClosure, ""); err != nil {
		c.t.Logf("close handshake: %v", err)
	}
}

// tone is ms milliseconds of a loud square wave: speech for the gate.
func tone(ms int) []byte { return constant(ms, 3000) }

// hush is ms milliseconds of near silence.
func hush(ms int) []byte { return constant(ms, 10) }

func constant(ms int, amp int16) []byte {
	out := make([]byte, ms*liveBytesPerMS)
	for i := 0; i+1 < len(out); i += 2 {
		v := amp
		if (i/2)%2 == 1 {
			v = -amp
		}
		binary.LittleEndian.PutUint16(out[i:], uint16(v))
	}
	return out
}

// fakeClock is a clock tests advance by hand.
type fakeClock struct {
	mu     sync.Mutex
	now    time.Time
	timers []*fakeTimer
}

type fakeTimer struct {
	c    chan time.Time
	at   time.Time
	done bool
	clk  *fakeClock
}

func newFakeClock() *fakeClock { return &fakeClock{now: time.Unix(1_700_000_000, 0)} }

func (f *fakeClock) Now() time.Time {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.now
}

func (f *fakeClock) NewTimer(d time.Duration) live.Timer {
	f.mu.Lock()
	defer f.mu.Unlock()
	t := &fakeTimer{c: make(chan time.Time, 1), at: f.now.Add(d), clk: f}
	f.timers = append(f.timers, t)
	return t
}

func (t *fakeTimer) C() <-chan time.Time { return t.c }

func (t *fakeTimer) Stop() bool {
	t.clk.mu.Lock()
	defer t.clk.mu.Unlock()
	was := !t.done
	t.done = true
	return was
}

// Advance moves the time and fires the timers that are due.
func (f *fakeClock) Advance(d time.Duration) {
	f.mu.Lock()
	f.now = f.now.Add(d)
	var due []*fakeTimer
	for _, t := range f.timers {
		if !t.done && !t.at.After(f.now) {
			t.done = true
			due = append(due, t)
		}
	}
	now := f.now
	f.mu.Unlock()
	for _, t := range due {
		t.c <- now
	}
}
