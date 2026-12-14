package openai

import (
	"math"
	"unicode/utf8"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// minLogprob replaces -Inf, which JSON cannot carry (same sentinel OpenAI uses).
const minLogprob = -9999.0

func finite(v float64) float64 {
	if math.IsInf(v, -1) || math.IsNaN(v) {
		return minLogprob
	}
	return min(v, 0)
}

func tokenBytes(tok string) []int {
	b := []byte(tok)
	out := make([]int, len(b))
	for i, c := range b {
		out[i] = int(c)
	}
	return out
}

// ChatLogprobsFrom converts engine logprobs to the chat shape.
func ChatLogprobsFrom(lp []wire.TokenLogprob) *ChatLogprobs {
	if len(lp) == 0 {
		return nil
	}
	out := &ChatLogprobs{Content: make([]TokenLogprob, len(lp))}
	for i, t := range lp {
		top := make([]TopLogprob, len(t.Top))
		for j, c := range t.Top {
			top[j] = TopLogprob{Token: c.Token, Logprob: finite(c.Logp), Bytes: tokenBytes(c.Token)}
		}
		out.Content[i] = TokenLogprob{Token: t.Token, Logprob: finite(t.Logp), Bytes: tokenBytes(t.Token), TopLogprobs: top}
	}
	return out
}

// CompletionLogprobsBuilder accumulates completions-style logprobs with running text offsets.
type CompletionLogprobsBuilder struct {
	offset int
	out    CompletionLogprobs
}

// NewCompletionLogprobsBuilder starts offsets at base (the echoed prompt length, in characters).
func NewCompletionLogprobsBuilder(base int) *CompletionLogprobsBuilder {
	return &CompletionLogprobsBuilder{offset: base}
}

// Add appends engine logprobs and returns the delta view for streaming chunks.
func (b *CompletionLogprobsBuilder) Add(lp []wire.TokenLogprob) *CompletionLogprobs {
	if len(lp) == 0 {
		return nil
	}
	part := CompletionLogprobs{}
	for _, t := range lp {
		top := make(map[string]float64, len(t.Top)+1)
		for _, c := range t.Top {
			top[c.Token] = finite(c.Logp)
		}
		if _, ok := top[t.Token]; !ok {
			top[t.Token] = finite(t.Logp)
		}
		part.Tokens = append(part.Tokens, t.Token)
		part.TokenLogprobs = append(part.TokenLogprobs, finite(t.Logp))
		part.TopLogprobs = append(part.TopLogprobs, top)
		part.TextOffset = append(part.TextOffset, b.offset)
		b.offset += utf8.RuneCountInString(t.Token)
	}
	b.out.Tokens = append(b.out.Tokens, part.Tokens...)
	b.out.TokenLogprobs = append(b.out.TokenLogprobs, part.TokenLogprobs...)
	b.out.TopLogprobs = append(b.out.TopLogprobs, part.TopLogprobs...)
	b.out.TextOffset = append(b.out.TextOffset, part.TextOffset...)
	return &part
}

// Result returns everything accumulated so far, or nil when no logprobs were seen.
func (b *CompletionLogprobsBuilder) Result() *CompletionLogprobs {
	if len(b.out.Tokens) == 0 {
		return nil
	}
	out := b.out
	return &out
}
