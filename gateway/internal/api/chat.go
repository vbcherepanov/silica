package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"

	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/sse"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	toolCallIDPrefix = "call_"
	// chunkScratchSize is the room reserved for one encoded text chunk.
	chunkScratchSize = 512
)

// StartChat submits a validated chat request.
func (g *Generator) StartChat(parent context.Context, req *openai.ChatRequest, p openai.Params) (*Run, error) {
	imgs, oerr := g.planImages(parent, req)
	if oerr != nil {
		return nil, oerr
	}
	tools := req.EffectiveTools()
	spec := RunSpec{
		ID: NewID("chatcmpl-"), Route: RouteChat, Model: req.Model, Params: p, Prompts: 1,
		Facts: routing.ChatFacts(req, ClientOf(parent)), Need: models.NeedChat,
		Build: func(id string, _, _, i int) wire.Generate {
			messages := req.Messages
			if imgs != nil {
				messages = imgs.messages()
			}
			return wire.Generate{
				ID: id, Kind: wire.KindChat, Messages: messages, Tools: tools, MaxTokens: p.MaxTokens,
				Sampling: openai.SamplingFor(p.Sampling, i), Stop: p.Stop, Logprobs: p.Logprobs, TopLogprobs: p.TopLogprobs,
				ChatTemplateKwargs: req.ChatTemplateKwargs, ReasoningEffort: p.ReasoningEffort, ThinkingBudget: p.ThinkingBudget, AddGenerationPrompt: req.AddGenerationPrompt,
				ContinueFinalMessage: req.ContinueFinalMessage, Priority: req.Priority,
				ResponseFormat: p.Structured.ResponseFormat, Grammar: p.Structured.Grammar, ToolChoice: p.Structured.ToolChoice,
			}
		},
		Check: checkStructured(p.Structured),
		Cache: g.chatCacheSpec(req, p, imgs),
	}
	if imgs != nil {
		spec.Need, spec.Attach, spec.Images = models.NeedVision, imgs.attach, len(imgs.refs)
	}
	return g.Start(parent, spec)
}

type chatAgg struct {
	content   strings.Builder
	reasoning strings.Builder
	logprobs  []wire.TokenLogprob
	fin       string
	tools     []wire.ToolCall
}

// ChatResponse drains the run and builds the non-streaming response.
func ChatResponse(run *Run) (openai.ChatResponse, error) {
	aggs := make([]chatAgg, run.Choices())
	for {
		ev, err := run.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return openai.ChatResponse{}, err
		}
		a := &aggs[ev.Seq]
		d := ev.Delta
		if d.Channel == wire.ChannelReasoning {
			a.reasoning.WriteString(d.Text)
		} else {
			a.content.WriteString(d.Text)
		}
		a.logprobs = append(a.logprobs, d.Logprobs...)
		if d.Fin != "" {
			a.fin, a.tools = d.Fin, d.ToolCalls
		}
	}
	resp := openai.ChatResponse{ID: run.ID(), Object: openai.ObjectChatCompletion, Created: run.Created, Model: run.Model, Usage: run.Usage()}
	for i := range aggs {
		resp.Choices = append(resp.Choices, chatChoice(i, &aggs[i]))
	}
	return resp, nil
}

func chatChoice(i int, a *chatAgg) openai.ChatChoice {
	msg := openai.ChatMessage{Role: openai.RoleAssistant}
	if a.content.Len() > 0 || len(a.tools) == 0 {
		text := a.content.String()
		msg.Content = &text
	}
	if a.reasoning.Len() > 0 {
		text := a.reasoning.String()
		msg.ReasoningContent, msg.Reasoning = &text, &text
	}
	for _, tc := range a.tools {
		msg.ToolCalls = append(msg.ToolCalls, openaiToolCall(tc, nil))
	}
	return openai.ChatChoice{Index: i, Message: msg, Logprobs: openai.ChatLogprobsFrom(a.logprobs), FinishReason: a.fin}
}

func openaiToolCall(tc wire.ToolCall, index *int) openai.ToolCall {
	return openai.ToolCall{
		Index: index, ID: NewID(toolCallIDPrefix), Type: openai.ToolTypeFunction,
		Function: openai.ToolFunction{Name: tc.Name, Arguments: tc.Arguments},
	}
}

// maxCoalescedEvents bounds how many ready deltas leave in one write; it only caps a burst, a delta is
// never held back to wait for another.
const maxCoalescedEvents = 64

// chatStream writes the chunks of one chat response.
type chatStream struct {
	sw      *sse.Writer
	run     *Run
	enc     *openai.ChunkEncoder
	scratch []byte
}

// StreamChat writes the SSE response; the run is closed by the caller.
func StreamChat(w http.ResponseWriter, run *Run, includeUsage bool) {
	cs := &chatStream{
		sw: sse.New(w), run: run, enc: openai.NewChunkEncoder(run.ID(), run.Created, run.Model),
		scratch: make([]byte, 0, chunkScratchSize),
	}
	empty := ""
	for i := range run.Choices() {
		role := openai.ChatChunkChoice{Index: i, Delta: openai.ChatDelta{Role: openai.RoleAssistant, Content: &empty}}
		if cs.queueChoice(role) != nil {
			return
		}
	}
	if cs.sw.Flush() != nil {
		return
	}
	for {
		ev, err := run.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			streamFailure(cs.sw, run, err)
			return
		}
		if cs.queueEvent(ev) != nil {
			return
		}
		if !cs.drainReady() {
			return
		}
		if cs.sw.Flush() != nil {
			return
		}
	}
	if includeUsage {
		u := run.Usage()
		usage := openai.ChatChunk{ID: run.ID(), Object: openai.ObjectChatChunk, Created: run.Created, Model: run.Model, Choices: []openai.ChatChunkChoice{}, Usage: &u}
		if sse.Data(cs.sw, usage) != nil {
			return
		}
	}
	endStream(cs.sw, run)
}

// drainReady queues the deltas that are ready right now, so a burst leaves in one write. It reports false
// when the response is over (the failure, if any, has been sent).
func (cs *chatStream) drainReady() bool {
	for range maxCoalescedEvents - 1 {
		ev, ok, err := cs.run.TryNext()
		if err != nil {
			streamFailure(cs.sw, cs.run, err)
			return false
		}
		if !ok {
			return true
		}
		if cs.queueEvent(ev) != nil {
			return false
		}
	}
	return true
}

// queueEvent queues the chunks of one delta without flushing.
func (cs *chatStream) queueEvent(ev Event) error {
	d := ev.Delta
	if d.Fin == "" && len(d.Logprobs) == 0 {
		if d.Text != "" {
			cs.scratch = cs.enc.AppendText(cs.scratch[:0], ev.Seq, d.Channel == wire.ChannelReasoning, d.Text)
			cs.sw.Queue(cs.scratch)
		}
		return nil
	}
	for _, c := range chatChunks(ev) {
		if err := cs.queueChoice(c); err != nil {
			return err
		}
	}
	return nil
}

// queueChoice encodes the general chunk shape (role, logprobs, tool calls, finish) and queues it.
func (cs *chatStream) queueChoice(c openai.ChatChunkChoice) error {
	payload, err := json.Marshal(openai.ChatChunk{
		ID: cs.run.ID(), Object: openai.ObjectChatChunk, Created: cs.run.Created, Model: cs.run.Model,
		Choices: []openai.ChatChunkChoice{c},
	})
	if err != nil {
		return fmt.Errorf("marshal chat chunk: %w", err)
	}
	cs.sw.Queue(payload)
	return nil
}

func chatChunks(ev Event) []openai.ChatChunkChoice {
	d := ev.Delta
	var out []openai.ChatChunkChoice
	if d.Text != "" || len(d.Logprobs) > 0 {
		text := d.Text
		delta := openai.ChatDelta{}
		if d.Channel == wire.ChannelReasoning {
			delta.ReasoningContent, delta.Reasoning = &text, &text
		} else {
			delta.Content = &text
		}
		out = append(out, openai.ChatChunkChoice{Index: ev.Seq, Delta: delta, Logprobs: openai.ChatLogprobsFrom(d.Logprobs)})
	}
	if d.Fin == "" {
		return out
	}
	for i, tc := range d.ToolCalls {
		idx := i
		out = append(out, openai.ChatChunkChoice{Index: ev.Seq, Delta: openai.ChatDelta{ToolCalls: []openai.ToolCall{openaiToolCall(tc, &idx)}}})
	}
	fin := d.Fin
	return append(out, openai.ChatChunkChoice{Index: ev.Seq, FinishReason: &fin})
}

// streamFailure delivers an error after the SSE headers are out, then the terminator.
func streamFailure(sw *sse.Writer, run *Run, err error) {
	run.Fail(err)
	if errors.Is(err, context.Canceled) {
		return
	}
	if sse.Data(sw, openai.ErrorBody{Error: *ToError(err)}) != nil {
		return
	}
	endStream(sw, run)
}

// endStream writes the SSE terminator. A client that vanished after the last data event has nothing left to
// receive, so a failure here is only logged.
func endStream(sw *sse.Writer, run *Run) {
	err := sw.Done()
	if err == nil || run.g.log == nil {
		return
	}
	run.g.log.Debug("sse terminator not delivered",
		slog.String("request_id", infoFrom(run.ctx).id), slog.String("response_id", run.ID()), slog.String("error", err.Error()))
}

// replayUsage is the usage of an answer from the response cache: the token counts of the answer that was stored, with
// the whole prompt reported as cached. That is the field OpenAI clients already read for tokens that were not
// computed, so the hit is visible without a field they do not know.
func replayUsage(res *genResult) openai.Usage {
	u := res.Usage
	u.PromptTokensDetails = &openai.PromptTokensDetails{CachedTokens: u.PromptTokens}
	return u
}

// ReplayChat answers a chat request from a stored result with the writers of a live answer: the same chunks in
// the same order, with a fresh response id and creation time.
func ReplayChat(w http.ResponseWriter, run *Run, includeUsage bool) {
	res, ok := run.cache.value.(*genResult)
	if !ok {
		run.Fail(errCacheValue)
		WriteError(w, ToError(errCacheValue))
		return
	}
	if !run.Stream() {
		resp := openai.ChatResponse{ID: run.ID(), Object: openai.ObjectChatCompletion, Created: run.Created, Model: run.Model, Usage: replayUsage(res)}
		for i, c := range res.Choices {
			var a chatAgg
			a.content.WriteString(c.Content)
			a.reasoning.WriteString(c.Reasoning)
			a.logprobs, a.fin, a.tools = c.Logprobs, c.Finish, c.Tools
			resp.Choices = append(resp.Choices, chatChoice(i, &a))
		}
		WriteJSON(w, http.StatusOK, resp)
		return
	}
	cs := &chatStream{sw: sse.New(w), run: run, enc: openai.NewChunkEncoder(run.ID(), run.Created, run.Model), scratch: make([]byte, 0, chunkScratchSize)}
	empty := ""
	for i := range res.Choices {
		if err := cs.queueChoice(openai.ChatChunkChoice{Index: i, Delta: openai.ChatDelta{Role: openai.RoleAssistant, Content: &empty}}); err != nil {
			run.Fail(clientGone(err))
			return
		}
	}
	for i, c := range res.Choices {
		for _, d := range replayDeltas(c) {
			if err := cs.queueEvent(Event{Seq: i, Delta: d}); err != nil {
				run.Fail(clientGone(err))
				return
			}
		}
	}
	if err := cs.sw.Flush(); err != nil {
		run.Fail(clientGone(err))
		return
	}
	if includeUsage {
		u := replayUsage(res)
		usage := openai.ChatChunk{ID: run.ID(), Object: openai.ObjectChatChunk, Created: run.Created, Model: run.Model, Choices: []openai.ChatChunkChoice{}, Usage: &u}
		if err := sse.Data(cs.sw, usage); err != nil {
			run.Fail(clientGone(err))
			return
		}
	}
	endStream(cs.sw, run)
}

// replayDeltas are the deltas a stored choice is replayed as: its reasoning, its text with the log probabilities,
// and the end with the tool calls.
func replayDeltas(c genChoice) []wire.Delta {
	var out []wire.Delta
	if c.Reasoning != "" {
		out = append(out, wire.Delta{Channel: wire.ChannelReasoning, Text: c.Reasoning})
	}
	if c.Content != "" || len(c.Logprobs) > 0 {
		out = append(out, wire.Delta{Text: c.Content, Logprobs: c.Logprobs})
	}
	return append(out, wire.Delta{Fin: c.Finish, ToolCalls: c.Tools})
}
