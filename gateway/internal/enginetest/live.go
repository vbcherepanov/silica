package enginetest

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	// LiveBytesPerSecond is the PCM16 mono audio of one second at 16 kHz, which the fake live sessions measure.
	LiveBytesPerSecond = 32000
	fakeLiveLanguage   = "en"
)

// LiveScript scripts the live transcription sessions of a fake engine.
type LiveScript struct {
	// Text is the text of a turn that was given audioBytes of audio; the default is "heard N bytes". An empty
	// turn (no audio) always has an empty text.
	Text func(turn, audioBytes int) string
	// Language is the language a turn reports; nil reports "en".
	Language *string
	// CommitDelay pauses before the engine answers a commit.
	CommitDelay time.Duration
	// Fail answers an op with an error frame, which ends the session; it is called with the op name and the
	// number of that op (appends from 0, commits from 0) and returns nil to carry on.
	Fail func(op string, n int) *wire.ErrorEvent
	// SilentDeltas leaves out the delta the engine sends when the first audio of a turn arrives.
	SilentDeltas bool
}

// LiveOp is one live op the fake engine received.
type LiveOp struct {
	Op      string
	Session string
	Seq     uint64
	Turn    uint64
	Audio   []byte
	// Open is the transcribe_open that started the session; set for that op only.
	Open *wire.TranscribeOpen
}

type liveState struct {
	open      wire.TranscribeOpen
	nextSeq   uint64
	nextTurn  uint64
	turnBytes int
	appends   int
	commits   int
	turns     int
	billed    float64
}

// LiveOps returns every live op received so far, in arrival order.
func (e *Engine) LiveOps() []LiveOp {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]LiveOp(nil), e.liveLog...)
}

// LiveOpened is how many live sessions this engine has opened.
func (e *Engine) LiveOpened() int {
	n := 0
	for _, o := range e.LiveOps() {
		if o.Op == wire.OpTranscribeOpen {
			n++
		}
	}
	return n
}

// LiveActive is the number of live sessions that are open now.
func (e *Engine) LiveActive() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.lives)
}

func (e *Engine) liveCaps() *wire.LiveCaps {
	if c := e.b.ModelInfo.Capabilities; c != nil && c.ASR != nil {
		return c.ASR.Live
	}
	return nil
}

func (e *Engine) liveError(id, code string, status int, format string, args ...any) {
	e.send(errorFrame{Ev: wire.EvError, ErrorEvent: wire.ErrorEvent{ID: id, Code: code, Status: status, Message: fmt.Sprintf(format, args...)}})
}

// handleLive serves the four live ops of the protocol.
func (e *Engine) handleLive(op string, payload []byte) {
	var head struct {
		ID string `json:"id"`
	}
	if !decode(payload, &head) {
		return
	}
	e.mu.Lock()
	if e.lives == nil {
		e.lives = map[string]*liveState{}
	}
	st := e.lives[head.ID]
	e.mu.Unlock()
	if op == wire.OpTranscribeOpen {
		e.liveOpen(payload)
		return
	}
	if st == nil {
		e.liveError(head.ID, wire.CodeUnknownSession, 404, "no live session %q", head.ID)
		return
	}
	switch op {
	case wire.OpTranscribeAppend:
		var v wire.TranscribeAppend
		if decode(payload, &v) {
			e.liveAppend(st, v)
		}
	case wire.OpTranscribeCommit:
		var v wire.TranscribeCommit
		if decode(payload, &v) {
			e.liveCommit(st, v)
		}
	case wire.OpTranscribeClose:
		e.liveClose(st, head.ID)
	}
}

func (e *Engine) logLive(o LiveOp) {
	e.mu.Lock()
	e.liveLog = append(e.liveLog, o)
	e.mu.Unlock()
}

func (e *Engine) liveOpen(payload []byte) {
	var v wire.TranscribeOpen
	if !decode(payload, &v) {
		return
	}
	e.logLive(LiveOp{Op: wire.OpTranscribeOpen, Session: v.ID, Open: &v})
	caps := e.liveCaps()
	switch {
	case caps == nil:
		e.liveError(v.ID, wire.CodeUnsupportedFeature, 400, "live transcription is not served")
		return
	case v.SampleRate != caps.SampleRate:
		e.liveError(v.ID, wire.CodeUnsupportedSampleRate, 400, "sample_rate must be %d", caps.SampleRate)
		return
	}
	if fail := e.b.Live.Fail; fail != nil {
		if rej := fail(wire.OpTranscribeOpen, 0); rej != nil {
			e.liveError(v.ID, rej.Code, rej.Status, "%s", rej.Message)
			return
		}
	}
	e.mu.Lock()
	if len(e.lives) >= caps.MaxSessions && caps.MaxSessions > 0 {
		e.mu.Unlock()
		e.liveError(v.ID, wire.CodeOverloaded, 503, "all %d live sessions are open", caps.MaxSessions)
		return
	}
	e.lives[v.ID] = &liveState{open: v}
	e.mu.Unlock()
	delay := caps.DefaultDelayMS
	if v.DelayMS != nil {
		delay = *v.DelayMS
	}
	e.send(transcriptReadyFrame{Ev: wire.EvTranscriptReady, TranscriptReady: wire.TranscriptReady{
		ID: v.ID, SampleRate: caps.SampleRate, DelayMS: delay, Incremental: caps.Incremental, MaxPendingSeconds: caps.MaxPendingSeconds,
	}})
}

// failLive ends a session with the scripted error.
func (e *Engine) failLive(st *liveState, rej *wire.ErrorEvent) {
	e.mu.Lock()
	delete(e.lives, st.open.ID)
	e.mu.Unlock()
	e.liveError(st.open.ID, rej.Code, rej.Status, "%s", rej.Message)
}

func (e *Engine) liveAppend(st *liveState, v wire.TranscribeAppend) {
	audio, err := decodeAudio(v.Audio)
	e.logLive(LiveOp{Op: v.Op, Session: v.ID, Seq: v.Seq, Audio: audio})
	if err != nil || v.Seq != st.nextSeq {
		e.failLive(st, &wire.ErrorEvent{Code: wire.CodeLiveProtocolError, Status: 400, Message: fmt.Sprintf("seq %d, want %d", v.Seq, st.nextSeq)})
		return
	}
	st.nextSeq++
	if fail := e.b.Live.Fail; fail != nil {
		if rej := fail(wire.OpTranscribeAppend, st.appends); rej != nil {
			e.failLive(st, rej)
			return
		}
	}
	st.appends++
	first := st.turnBytes == 0 && len(audio) > 0
	st.turnBytes += len(audio)
	if first && !e.b.Live.SilentDeltas {
		e.send(deltaFrame{Ev: wire.EvTranscriptDelta, TranscriptDelta: wire.TranscriptDelta{ID: v.ID, Turn: st.nextTurn, Text: firstWord(e.liveText(st))}})
	}
}

func (e *Engine) liveText(st *liveState) string {
	if st.turnBytes == 0 {
		return ""
	}
	if t := e.b.Live.Text; t != nil {
		return t(int(st.nextTurn), st.turnBytes)
	}
	return fmt.Sprintf("heard %d bytes", st.turnBytes)
}

// firstWord is the text of the first delta: the first word, as the engine sends words.
func firstWord(text string) string {
	word, _, _ := strings.Cut(text, " ")
	return word
}

func (e *Engine) liveCommit(st *liveState, v wire.TranscribeCommit) {
	e.logLive(LiveOp{Op: v.Op, Session: v.ID, Turn: v.Turn})
	if v.Turn != st.nextTurn {
		e.failLive(st, &wire.ErrorEvent{Code: wire.CodeLiveProtocolError, Status: 400, Message: fmt.Sprintf("turn %d, want %d", v.Turn, st.nextTurn)})
		return
	}
	if fail := e.b.Live.Fail; fail != nil {
		if rej := fail(wire.OpTranscribeCommit, st.commits); rej != nil {
			e.failLive(st, rej)
			return
		}
	}
	st.commits++
	if d := e.b.Live.CommitDelay; d > 0 {
		time.Sleep(d)
	}
	text := e.liveText(st)
	if rest := strings.TrimPrefix(text, firstWord(text)); rest != "" {
		for _, w := range strings.SplitAfter(rest, " ") {
			if w = strings.TrimSpace(w); w != "" {
				e.send(deltaFrame{Ev: wire.EvTranscriptDelta, TranscriptDelta: wire.TranscriptDelta{ID: v.ID, Turn: v.Turn, Text: " " + w}})
			}
		}
	}
	if st.turnBytes > 0 && e.b.Live.SilentDeltas {
		e.send(deltaFrame{Ev: wire.EvTranscriptDelta, TranscriptDelta: wire.TranscriptDelta{ID: v.ID, Turn: v.Turn, Text: text}})
	}
	lang := e.b.Live.Language
	if lang == nil {
		l := fakeLiveLanguage
		lang = &l
	}
	dur := float64(st.turnBytes) / LiveBytesPerSecond
	st.billed += dur
	st.turns++
	e.send(turnFrame{Ev: wire.EvTranscriptTurn, TranscriptTurn: wire.TranscriptTurn{
		ID: v.ID, Turn: v.Turn, Text: text, Language: lang, DurationS: dur, Usage: wire.AudioUsage{AudioSeconds: dur},
	}})
	st.nextTurn++
	st.turnBytes = 0
}

func (e *Engine) liveClose(st *liveState, id string) {
	e.logLive(LiveOp{Op: wire.OpTranscribeClose, Session: id})
	e.mu.Lock()
	delete(e.lives, id)
	e.mu.Unlock()
	e.send(endFrame{Ev: wire.EvTranscriptEnd, TranscriptEnd: wire.TranscriptEnd{
		ID: id, Turns: st.turns, Usage: wire.AudioUsage{AudioSeconds: st.billed},
		UncommittedAudioSeconds: float64(st.turnBytes) / LiveBytesPerSecond,
	}})
}

// cancelLive ends a live session at the gateway's request; it reports whether id was one.
func (e *Engine) cancelLive(id string) bool {
	e.mu.Lock()
	_, ok := e.lives[id]
	delete(e.lives, id)
	e.mu.Unlock()
	if ok {
		e.send(cancelledFrame{Ev: wire.EvCancelled, Cancelled: wire.Cancelled{ID: id}})
	}
	return ok
}

type transcriptReadyFrame struct {
	Ev string `json:"ev"`
	wire.TranscriptReady
}

type deltaFrame struct {
	Ev string `json:"ev"`
	wire.TranscriptDelta
}

type turnFrame struct {
	Ev string `json:"ev"`
	wire.TranscriptTurn
}

type endFrame struct {
	Ev string `json:"ev"`
	wire.TranscriptEnd
}

func decode(payload []byte, v any) bool { return json.Unmarshal(payload, v) == nil }

func decodeAudio(b64 string) ([]byte, error) { return base64.StdEncoding.DecodeString(b64) }
