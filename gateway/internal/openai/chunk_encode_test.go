package openai

import (
	"encoding/json"
	"strings"
	"testing"
)

func marshalChunk(t *testing.T, id string, created int64, model string, index int, reasoning bool, text string) string {
	t.Helper()
	delta := ChatDelta{Content: &text}
	if reasoning {
		delta = ChatDelta{ReasoningContent: &text, Reasoning: &text}
	}
	b, err := json.Marshal(ChatChunk{
		ID: id, Object: ObjectChatChunk, Created: created, Model: model,
		Choices: []ChatChunkChoice{{Index: index, Delta: delta}},
	})
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func TestChunkEncoderMatchesEncodingJSON(t *testing.T) {
	texts := []string{
		"", "Hello", " world", "line\nbreak\r\ttab", `quote " and \ backslash`, "<html> & </html>",
		"\x00\x01\x08\x0c\x1f\x7f", "caf\u00e9 \u4e16\u754c \U0001F600", "sep\u2028\u2029end", "bad\xffutf8\xc3(",
		strings.Repeat("a", 5000),
	}
	for _, text := range texts {
		for _, reasoning := range []bool{false, true} {
			enc := NewChunkEncoder("chatcmpl-abc\"1", 1700000000, "m<odel>&")
			got := string(enc.AppendText(nil, 3, reasoning, text))
			want := marshalChunk(t, "chatcmpl-abc\"1", 1700000000, "m<odel>&", 3, reasoning, text)
			if got != want {
				t.Fatalf("text %q reasoning=%v:\n got %s\nwant %s", text, reasoning, got, want)
			}
		}
	}
}

func TestChunkEncoderEveryRuneEscapesLikeEncodingJSON(t *testing.T) {
	for r := rune(0); r < 0x3000; r++ {
		text := "a" + string(r) + "b"
		got := string(appendJSONString(nil, text))
		want, err := json.Marshal(text)
		if err != nil {
			t.Fatal(err)
		}
		if got != string(want) {
			t.Fatalf("rune %U: got %s want %s", r, got, want)
		}
	}
}

func FuzzChunkEncoder(f *testing.F) {
	f.Add("hello", true)
	f.Add("\xff\u2028<&>\"", false)
	f.Fuzz(func(t *testing.T, text string, reasoning bool) {
		enc := NewChunkEncoder("id", 1, "m")
		got := string(enc.AppendText(nil, 0, reasoning, text))
		if want := marshalChunk(t, "id", 1, "m", 0, reasoning, text); got != want {
			t.Fatalf("got %s want %s", got, want)
		}
	})
}

func BenchmarkChunkEncoder(b *testing.B) {
	enc := NewChunkEncoder("chatcmpl-0123456789abcdef0123456789abcdef", 1700000000, "qwen3-30b")
	buf := make([]byte, 0, 512)
	b.ReportAllocs()
	for b.Loop() {
		buf = enc.AppendText(buf[:0], 0, false, " token")
	}
}

func BenchmarkChunkMarshal(b *testing.B) {
	text := " token"
	chunk := ChatChunk{
		ID: "chatcmpl-0123456789abcdef0123456789abcdef", Object: ObjectChatChunk, Created: 1700000000, Model: "qwen3-30b",
		Choices: []ChatChunkChoice{{Delta: ChatDelta{Content: &text}}},
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := json.Marshal(chunk); err != nil {
			b.Fatal(err)
		}
	}
}
