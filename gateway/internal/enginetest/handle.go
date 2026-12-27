package enginetest

import (
	"encoding/json"
	"strings"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

type acceptedFrame struct {
	Ev string `json:"ev"`
	wire.Accepted
}

type errorFrame struct {
	Ev string `json:"ev"`
	wire.ErrorEvent
}

type stepFrame struct {
	Ev string `json:"ev"`
	wire.Step
}

type resultFrame struct {
	Ev string `json:"ev"`
	wire.Result
}

type byeFrame struct {
	Ev string `json:"ev"`
}

// handle processes one gateway op; it returns false when the engine should stop serving.
func (e *Engine) handle(payload []byte) bool {
	var head struct {
		Op string `json:"op"`
	}
	if err := json.Unmarshal(payload, &head); err != nil {
		return false
	}
	switch head.Op {
	case wire.OpGenerate:
		var g wire.Generate
		if json.Unmarshal(payload, &g) != nil {
			return false
		}
		e.startSequence(g)
	case wire.OpCancel:
		var c wire.Cancel
		if json.Unmarshal(payload, &c) == nil {
			e.cancel(c.ID)
		}
	case wire.OpTokenize:
		var t wire.Tokenize
		if json.Unmarshal(payload, &t) == nil {
			e.tokenize(t)
		}
	case wire.OpDetokenize:
		var d wire.Detokenize
		if json.Unmarshal(payload, &d) == nil {
			e.detokenize(d)
		}
	case wire.OpTranscribeOpen, wire.OpTranscribeAppend, wire.OpTranscribeCommit, wire.OpTranscribeClose:
		e.handleLive(head.Op, payload)
	case wire.OpEmbed, wire.OpRerank, wire.OpTranscribe, wire.OpSpeak, wire.OpGenerateImage, wire.OpSeparate:
		e.handleModal(head.Op, payload)
	case wire.OpShutdown:
		return e.handleShutdown()
	}
	return true
}

func (e *Engine) handleModal(op string, payload []byte) {
	switch op {
	case wire.OpEmbed:
		var v wire.Embed
		if json.Unmarshal(payload, &v) == nil {
			e.embed(v)
		}
	case wire.OpRerank:
		var v wire.Rerank
		if json.Unmarshal(payload, &v) == nil {
			e.rerank(v)
		}
	case wire.OpTranscribe:
		var v wire.Transcribe
		if json.Unmarshal(payload, &v) == nil {
			e.transcribe(v)
		}
	case wire.OpSpeak:
		var v wire.Speak
		if json.Unmarshal(payload, &v) == nil {
			e.speak(v)
		}
	case wire.OpSeparate:
		var v wire.Separate
		if json.Unmarshal(payload, &v) == nil {
			e.separate(v)
		}
	case wire.OpGenerateImage:
		var v wire.GenerateImage
		if json.Unmarshal(payload, &v) == nil {
			e.generateImage(v)
		}
	}
}

func (e *Engine) handleShutdown() bool {
	if e.b.IgnoreShutdown {
		return true
	}
	e.mu.Lock()
	for _, c := range e.seqs {
		select {
		case <-c:
		default:
			close(c)
		}
	}
	e.mu.Unlock()
	deadline := time.Now().Add(time.Second)
	for e.active.Load() > 0 && time.Now().Before(deadline) {
		time.Sleep(time.Millisecond)
	}
	e.send(byeFrame{Ev: wire.EvBye})
	return false
}

func (e *Engine) cancel(id string) {
	e.mu.Lock()
	e.cancels = append(e.cancels, id)
	e.mu.Unlock()
	if e.cancelLive(id) {
		return
	}
	e.mu.Lock()
	c, ok := e.seqs[id]
	if ok {
		select {
		case <-c:
		default:
			close(c)
		}
	}
	e.mu.Unlock()
}

func (e *Engine) tokenize(t wire.Tokenize) {
	var tokens []int
	switch {
	case t.Text != nil:
		for _, r := range *t.Text {
			tokens = append(tokens, int(r))
		}
	default:
		tokens = make([]int, len(t.Messages)%97+1)
	}
	e.send(resultFrame{Ev: wire.EvResult, Result: wire.Result{ID: t.ID, Tokens: tokens, Count: len(tokens), MaxModelLen: e.readyEvent().Model.MaxModelLen}})
}

func (e *Engine) detokenize(d wire.Detokenize) {
	var sb strings.Builder
	for _, t := range d.Tokens {
		sb.WriteRune(rune(t))
	}
	e.send(resultFrame{Ev: wire.EvResult, Result: wire.Result{ID: d.ID, Text: sb.String()}})
}

func (e *Engine) startSequence(g wire.Generate) {
	for _, p := range imagePaths(g.Messages) {
		if _, rej := e.readMedia(p); rej != nil {
			rej.ID = g.ID
			e.send(errorFrame{Ev: wire.EvError, ErrorEvent: *rej})
			return
		}
	}
	sc := e.script(g)
	if sc.AcceptDelay > 0 {
		time.Sleep(sc.AcceptDelay)
	}
	e.mu.Lock()
	e.requests = append(e.requests, g)
	if sc.Reject != nil {
		e.mu.Unlock()
		rej := *sc.Reject
		rej.ID = g.ID
		e.send(errorFrame{Ev: wire.EvError, ErrorEvent: rej})
		return
	}
	cancel := make(chan struct{})
	e.seqs[g.ID] = cancel
	e.mu.Unlock()
	e.active.Add(1)
	e.send(acceptedFrame{Ev: wire.EvAccepted, Accepted: wire.Accepted{ID: g.ID, PromptTokens: sc.PromptTokens}})
	go func() {
		defer e.active.Add(-1)
		e.play(g.ID, sc, cancel)
		e.mu.Lock()
		delete(e.seqs, g.ID)
		e.mu.Unlock()
	}()
}

func (e *Engine) script(g wire.Generate) Script {
	var sc Script
	if e.b.Script != nil {
		sc = e.b.Script(g)
	} else {
		sc = TextScript("Hello", " world")
	}
	if sc.PromptTokens == 0 {
		sc.PromptTokens = defaultPromptTokens
	}
	if sc.CachedTokens == 0 && sc.Reject == nil && e.b.Script == nil {
		sc.CachedTokens = defaultCachedTokens
	}
	if sc.Fin == "" {
		sc.Fin = wire.FinStop
	}
	return sc
}

func (e *Engine) play(id string, sc Script, cancel <-chan struct{}) {
	generated := 0
	for i, st := range sc.Steps {
		if sc.Crash && i == sc.CrashAfter {
			e.Crash()
			return
		}
		if !wait(st.Delay, cancel) {
			e.finish(id, sc, generated, wire.FinCancelled)
			return
		}
		ch := st.Channel
		if ch == "" {
			ch = wire.ChannelContent
		}
		generated += st.Tokens
		e.send(stepFrame{Ev: wire.EvStep, Step: wire.Step{Deltas: []wire.Delta{{
			ID: id, Channel: ch, Text: st.Text, Tokens: st.Tokens, Logprobs: st.Logprobs,
		}}}})
	}
	if sc.Crash && sc.CrashAfter >= len(sc.Steps) {
		e.Crash()
		return
	}
	if sc.Hang {
		<-cancel
		e.finish(id, sc, generated, wire.FinCancelled)
		return
	}
	e.finish(id, sc, generated, sc.Fin)
}

func (e *Engine) finish(id string, sc Script, generated int, fin string) {
	d := wire.Delta{
		ID: id, Channel: wire.ChannelContent, Fin: fin,
		Usage: &wire.Usage{
			PromptTokens: sc.PromptTokens, CompletionTokens: generated, CachedTokens: sc.CachedTokens,
			ReasoningTokens: sc.Reasoning.Tokens, ThinkingBudget: sc.Reasoning.Budget, ThinkingBudgetAuto: sc.Reasoning.Auto, ThinkingCut: sc.Reasoning.Cut,
		},
		Timing: &wire.Timing{QueueMS: 3, PrefillMS: 40, DecodeMS: 1000},
	}
	if fin != wire.FinCancelled {
		d.ToolCalls = sc.ToolCalls
		d.Err = sc.Err
	}
	e.send(stepFrame{Ev: wire.EvStep, Step: wire.Step{Deltas: []wire.Delta{d}}})
}

func wait(d time.Duration, cancel <-chan struct{}) bool {
	if d <= 0 {
		select {
		case <-cancel:
			return false
		default:
			return true
		}
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-cancel:
		return false
	}
}
