package api

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"unicode/utf8"

	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/routing"
	"github.com/vbcherepanov/silica/gateway/internal/sse"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// StartCompletion submits a validated completions request: one prompt group per prompt, n choices each.
func (g *Generator) StartCompletion(parent context.Context, req *openai.CompletionRequest, p openai.Params) (*Run, error) {
	return g.Start(parent, RunSpec{
		ID: NewID("cmpl-"), Route: RouteCompletion, Model: req.Model, Params: p, Prompts: len(req.Prompt),
		Facts: routing.CompletionFacts(req, ClientOf(parent)),
		Build: func(id string, pi, _, i int) wire.Generate {
			prompt := req.Prompt[pi]
			return wire.Generate{
				ID: id, Kind: wire.KindCompletion, Prompt: &prompt, MaxTokens: p.MaxTokens,
				Sampling: openai.SamplingFor(p.Sampling, i), Stop: p.Stop, Logprobs: p.Logprobs, TopLogprobs: p.TopLogprobs,
				Echo: req.Echo, Priority: req.Priority,
				ResponseFormat: p.Structured.ResponseFormat, Grammar: p.Structured.Grammar,
			}
		},
		Check: checkStructured(p.Structured),
		Cache: g.completionCacheSpec(req, p),
	})
}

type completionAgg struct {
	text strings.Builder
	lp   *openai.CompletionLogprobsBuilder
	fin  string
}

func newCompletionAggs(run *Run, req *openai.CompletionRequest) []completionAgg {
	aggs := make([]completionAgg, run.Choices())
	for i := range aggs {
		base := 0
		if pr := req.Prompt[run.PromptIndex(i)]; req.Echo && !pr.IsTokens() {
			base = utf8.RuneCountInString(pr.Text)
		}
		aggs[i].lp = openai.NewCompletionLogprobsBuilder(base)
	}
	return aggs
}

// CompletionResponse drains the run and builds the non-streaming response.
func CompletionResponse(run *Run, req *openai.CompletionRequest) (openai.CompletionResponse, error) {
	aggs := newCompletionAggs(run, req)
	for {
		ev, err := run.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return openai.CompletionResponse{}, err
		}
		a := &aggs[ev.Seq]
		if ev.Delta.Channel != wire.ChannelReasoning {
			a.text.WriteString(ev.Delta.Text)
		}
		a.lp.Add(ev.Delta.Logprobs)
		if ev.Delta.Fin != "" {
			a.fin = ev.Delta.Fin
		}
	}
	u := run.Usage()
	resp := openai.CompletionResponse{ID: run.ID(), Object: openai.ObjectCompletion, Created: run.Created, Model: run.Model, Usage: &u}
	for i := range aggs {
		fin := aggs[i].fin
		resp.Choices = append(resp.Choices, openai.CompletionChoice{Index: i, Text: aggs[i].text.String(), Logprobs: aggs[i].lp.Result(), FinishReason: &fin})
	}
	return resp, nil
}

// StreamCompletion writes the SSE response; the run is closed by the caller.
func StreamCompletion(w http.ResponseWriter, run *Run, req *openai.CompletionRequest, includeUsage bool) {
	sw := sse.New(w)
	aggs := newCompletionAggs(run, req)
	send := func(c openai.CompletionChoice, usage *openai.Usage, choices []openai.CompletionChoice) error {
		if choices == nil {
			choices = []openai.CompletionChoice{c}
		}
		return sse.Data(sw, openai.CompletionResponse{ID: run.ID(), Object: openai.ObjectCompletion, Created: run.Created, Model: run.Model, Choices: choices, Usage: usage})
	}
	for {
		ev, err := run.Next()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			streamFailure(sw, run, err)
			return
		}
		d := ev.Delta
		text := d.Text
		if d.Channel == wire.ChannelReasoning {
			text = ""
		}
		lp := aggs[ev.Seq].lp.Add(d.Logprobs)
		if text != "" || lp != nil {
			if send(openai.CompletionChoice{Index: ev.Seq, Text: text, Logprobs: lp}, nil, nil) != nil {
				return
			}
		}
		if d.Fin != "" {
			fin := d.Fin
			if send(openai.CompletionChoice{Index: ev.Seq, FinishReason: &fin}, nil, nil) != nil {
				return
			}
		}
	}
	if includeUsage {
		u := run.Usage()
		if send(openai.CompletionChoice{}, &u, []openai.CompletionChoice{}) != nil {
			return
		}
	}
	endStream(sw, run)
}

// ReplayCompletion answers a completions request from a stored result with the writers of a live answer.
func ReplayCompletion(w http.ResponseWriter, run *Run, req *openai.CompletionRequest, includeUsage bool) {
	res, ok := run.cache.value.(*genResult)
	if !ok {
		run.Fail(errCacheValue)
		WriteError(w, ToError(errCacheValue))
		return
	}
	u := replayUsage(res)
	builders := make([]*openai.CompletionLogprobsBuilder, len(res.Choices))
	for i, c := range res.Choices {
		base := 0
		if pr := req.Prompt[c.Prompt]; req.Echo && !pr.IsTokens() {
			base = utf8.RuneCountInString(pr.Text)
		}
		builders[i] = openai.NewCompletionLogprobsBuilder(base)
	}
	if !run.Stream() {
		resp := openai.CompletionResponse{ID: run.ID(), Object: openai.ObjectCompletion, Created: run.Created, Model: run.Model, Usage: &u}
		for i, c := range res.Choices {
			builders[i].Add(c.Logprobs)
			fin := c.Finish
			resp.Choices = append(resp.Choices, openai.CompletionChoice{Index: i, Text: c.Content, Logprobs: builders[i].Result(), FinishReason: &fin})
		}
		WriteJSON(w, http.StatusOK, resp)
		return
	}
	sw := sse.New(w)
	send := func(choices []openai.CompletionChoice, usage *openai.Usage) error {
		return sse.Data(sw, openai.CompletionResponse{ID: run.ID(), Object: openai.ObjectCompletion, Created: run.Created, Model: run.Model, Choices: choices, Usage: usage})
	}
	for i, c := range res.Choices {
		lp := builders[i].Add(c.Logprobs)
		if c.Content != "" || lp != nil {
			if err := send([]openai.CompletionChoice{{Index: i, Text: c.Content, Logprobs: lp}}, nil); err != nil {
				run.Fail(clientGone(err))
				return
			}
		}
		fin := c.Finish
		if err := send([]openai.CompletionChoice{{Index: i, FinishReason: &fin}}, nil); err != nil {
			run.Fail(clientGone(err))
			return
		}
	}
	if includeUsage {
		if err := send([]openai.CompletionChoice{}, &u); err != nil {
			run.Fail(clientGone(err))
			return
		}
	}
	endStream(sw, run)
}
