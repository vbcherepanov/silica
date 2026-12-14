package openai

import (
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestStopList(t *testing.T) {
	tests := []struct {
		in   string
		want []string
		bad  bool
	}{
		{`"x"`, []string{"x"}, false},
		{`["a","b"]`, []string{"a", "b"}, false},
		{`null`, nil, false},
		{`5`, nil, true},
		{`[1]`, nil, true},
	}
	for _, tc := range tests {
		var s StopList
		err := json.Unmarshal([]byte(tc.in), &s)
		if (err != nil) != tc.bad || strings.Join(s, ",") != strings.Join(tc.want, ",") {
			t.Errorf("%s: got %v, %v", tc.in, s, err)
		}
	}
}

func TestPromptInputShapes(t *testing.T) {
	tests := []struct {
		in     string
		count  int
		tokens bool
		bad    bool
	}{
		{`"hi"`, 1, false, false},
		{`["a","b"]`, 2, false, false},
		{`[1,2,3]`, 1, true, false},
		{`[[1],[2,3]]`, 2, true, false},
		{`{"a":1}`, 0, false, true},
		{`7`, 0, false, true},
	}
	for _, tc := range tests {
		var p PromptInput
		err := json.Unmarshal([]byte(tc.in), &p)
		if (err != nil) != tc.bad {
			t.Errorf("%s: err=%v", tc.in, err)
			continue
		}
		if !tc.bad && (len(p) != tc.count || p[0].IsTokens() != tc.tokens) {
			t.Errorf("%s: %+v", tc.in, p)
		}
	}
}

func TestToolChoice(t *testing.T) {
	var tc ToolChoice
	if err := json.Unmarshal([]byte(`"auto"`), &tc); err != nil || tc.Mode != "auto" || tc.Named {
		t.Fatalf("%+v %v", tc, err)
	}
	if err := json.Unmarshal([]byte(`{"type":"function","function":{"name":"f"}}`), &tc); err != nil || !tc.Named {
		t.Fatalf("%+v %v", tc, err)
	}
	if err := json.Unmarshal([]byte(`3`), &tc); err == nil {
		t.Fatal("number accepted")
	}
}

func TestDecodeErrors(t *testing.T) {
	if _, err := Decode[ChatRequest]([]byte(`{"temperature":"hot"}`)); err == nil || err.Status != 400 || !strings.Contains(err.Message, "temperature") {
		t.Fatalf("%+v", err)
	}
	if _, err := Decode[ChatRequest]([]byte(`nope`)); err == nil {
		t.Fatal("garbage accepted")
	}
	if req, err := Decode[ChatRequest]([]byte(`{"model":"m","unknown_field":1}`)); err != nil || req.Model != "m" {
		t.Fatalf("unknown fields must be ignored: %v", err)
	}
}

func TestErrorJSONShape(t *testing.T) {
	b, err := json.Marshal(ErrorBody{Error: *BadRequest("n", "bad %s", "n")})
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != `{"error":{"message":"bad n","type":"invalid_request_error","param":"n","code":null}}` {
		t.Fatalf("%s", b)
	}
}

func TestNormalizeDefaultsAndSeed(t *testing.T) {
	req, _ := Decode[ChatRequest]([]byte(`{"model":"m","messages":[{"role":"user","content":"x"}],"seed":7,"max_completion_tokens":9,"max_tokens":3}`))
	p, err := req.Normalize()
	if err != nil {
		t.Fatal(err)
	}
	if p.N != 1 || *p.MaxTokens != 9 || p.Stream || p.Logprobs {
		t.Fatalf("%+v", p)
	}
	if s := SamplingFor(p.Sampling, 0); *s.Seed != 7 {
		t.Fatal("sequence 0 keeps the seed")
	}
	if s := SamplingFor(p.Sampling, 3); *s.Seed != 10 || *p.Sampling.Seed != 7 {
		t.Fatalf("sequence 3 seed %d, base mutated: %d", *s.Seed, *p.Sampling.Seed)
	}
	if SamplingFor(&wire.Sampling{}, 2).Seed != nil {
		t.Fatal("no seed must stay unset")
	}
}

func TestChatLogprobsBytesAndInfinity(t *testing.T) {
	lp := ChatLogprobsFrom([]wire.TokenLogprob{{Token: "é", Logp: math.Inf(-1), Top: []wire.TopLogprob{{Token: "a", Logp: math.NaN()}}}})
	got := lp.Content[0]
	if got.Logprob != -9999 || got.TopLogprobs[0].Logprob != -9999 || len(got.Bytes) != 2 || got.Bytes[0] != 0xC3 {
		t.Fatalf("%+v", got)
	}
	if _, err := json.Marshal(lp); err != nil {
		t.Fatalf("must be JSON-encodable: %v", err)
	}
	if ChatLogprobsFrom(nil) != nil {
		t.Fatal("no logprobs must give nil")
	}
	empty := ChatLogprobsFrom([]wire.TokenLogprob{{Token: "x", Logp: -1}})
	b, _ := json.Marshal(empty)
	if !strings.Contains(string(b), `"top_logprobs":[]`) {
		t.Fatalf("top_logprobs must be [] not null: %s", b)
	}
}

func TestCompletionLogprobsOffsets(t *testing.T) {
	b := NewCompletionLogprobsBuilder(10)
	first := b.Add([]wire.TokenLogprob{{Token: "ab", Logp: -1}, {Token: "é", Logp: -2}})
	second := b.Add([]wire.TokenLogprob{{Token: "z", Logp: -3, Top: []wire.TopLogprob{{Token: "y", Logp: -4}}}})
	if got := first.TextOffset; got[0] != 10 || got[1] != 12 {
		t.Fatalf("offsets %v", got)
	}
	if second.TextOffset[0] != 13 || second.TopLogprobs[0]["y"] != -4 || second.TopLogprobs[0]["z"] != -3 {
		t.Fatalf("%+v", second)
	}
	res := b.Result()
	if len(res.Tokens) != 3 || res.TokenLogprobs[2] != -3 {
		t.Fatalf("%+v", res)
	}
	if b.Add(nil) != nil || NewCompletionLogprobsBuilder(0).Result() != nil {
		t.Fatal("empty input must give nil")
	}
}

func TestUsageShape(t *testing.T) {
	b, err := json.Marshal(NewUsage(10, 5, 4))
	if err != nil {
		t.Fatal(err)
	}
	if string(b) != `{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,"prompt_tokens_details":{"cached_tokens":4}}` {
		t.Fatalf("%s", b)
	}
}

func normalizeEmbedding(t *testing.T, body string) (EmbeddingParams, *Error) {
	t.Helper()
	req, err := Decode[EmbeddingRequest]([]byte(body))
	if err != nil {
		t.Fatal(err)
	}
	return req.Normalize()
}

func TestEmbeddingInputShapes(t *testing.T) {
	p, err := normalizeEmbedding(t, `{"model":"m","input":["a",{"text":"b"},{"image":"data:x"},{"text":"c","image":"http://h/i.png"}],"dimensions":256,"encoding_format":"base64","truncate":true}`)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Inputs) != 4 || p.Dimensions != 256 || !p.Base64 || !p.Truncate || !p.HasImages() {
		t.Fatalf("%+v", p)
	}
	if got := p.Inputs[3].Parts; len(got) != 2 || !got[0].Image || got[0].URL != "http://h/i.png" || got[1].Text != "c" {
		t.Fatalf("image first, then the caption: %+v", got)
	}
	if _, plain := p.Texts(); plain {
		t.Fatal("images are not plain texts")
	}
	p, err = normalizeEmbedding(t, `{"model":"m","input":"one"}`)
	if texts, plain := p.Texts(); err != nil || !plain || len(texts) != 1 || texts[0] != "one" || p.HasImages() {
		t.Fatalf("%+v %v", p, err)
	}
	p, err = normalizeEmbedding(t, `{"model":"m","input":["a",{"text":"b"}]}`)
	if texts, plain := p.Texts(); err != nil || !plain || len(texts) != 2 || texts[1] != "b" {
		t.Fatalf("text objects stay plain: %+v %v", p, err)
	}
}

func TestEmbeddingMessagesForm(t *testing.T) {
	p, err := normalizeEmbedding(t, `{"model":"m","messages":[{"role":"system","content":"sys"},{"role":"user","content":[{"type":"text","text":"hi"},{"type":"image_url","image_url":{"url":"data:y"}}]},{"role":"user","content":"more"}]}`)
	if err != nil || len(p.Inputs) != 1 {
		t.Fatalf("%+v %v", p, err)
	}
	in := p.Inputs[0]
	if in.System != "sys" || len(in.Parts) != 3 || in.Parts[0].Text != "hi" || !in.Parts[1].Image || in.Parts[1].URL != "data:y" || in.Parts[2].Text != "more" {
		t.Fatalf("%+v", in)
	}
}

func TestEmbeddingRequestRefusals(t *testing.T) {
	const img = `{"type":"image_url","image_url":"data:z"}`
	for name, c := range map[string]struct{ body, code string }{
		"nothing":            {`{"model":"m"}`, ""},
		"null input":         {`{"model":"m","input":null}`, ""},
		"both forms":         {`{"model":"m","input":"a","messages":[{"role":"user","content":"b"}]}`, ""},
		"token ids":          {`{"model":"m","input":[1,2]}`, ""},
		"empty list":         {`{"model":"m","input":[]}`, ""},
		"empty text item":    {`{"model":"m","input":[{"text":""}]}`, ""},
		"empty object":       {`{"model":"m","input":[{}]}`, ""},
		"unknown key":        {`{"model":"m","input":[{"text":"a","note":"b"}]}`, ""},
		"file key":           {`{"model":"m","input":[{"file":"x"}]}`, "unsupported_feature"},
		"file part":          {`{"model":"m","messages":[{"role":"user","content":[{"type":"file","file":{}}]}]}`, "unsupported_feature"},
		"audio and video":    {`{"model":"m","input":[{"audio":"x","video":"y"}]}`, "unsupported_feature"},
		"image and audio":    {`{"model":"m","input":[{"image":"x","audio":"y"}]}`, "unsupported_feature"},
		"two audio parts":    {`{"model":"m","messages":[{"role":"user","content":[{"type":"audio_url","audio_url":"x"},{"type":"input_audio","input_audio":{"data":"x","format":"wav"}}]}]}`, "unsupported_feature"},
		"empty audio":        {`{"model":"m","input":[{"audio":""}]}`, ""},
		"audio without data": {`{"model":"m","messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav"}}]}]}`, ""},
		"bad video_url":      {`{"model":"m","messages":[{"role":"user","content":[{"type":"video_url","video_url":5}]}]}`, ""},
		"unknown part":       {`{"model":"m","messages":[{"role":"user","content":[{"type":"refusal"}]}]}`, ""},
		"assistant":          {`{"model":"m","messages":[{"role":"assistant","content":"a"}]}`, ""},
		"tool":               {`{"model":"m","messages":[{"role":"tool","content":"a"}]}`, ""},
		"no user message":    {`{"model":"m","messages":[{"role":"system","content":"a"}]}`, ""},
		"late system":        {`{"model":"m","messages":[{"role":"user","content":"u"},{"role":"system","content":"a"}]}`, ""},
		"two systems":        {`{"model":"m","messages":[{"role":"system","content":"a"},{"role":"system","content":"b"},{"role":"user","content":"u"}]}`, ""},
		"image in system":    {`{"model":"m","messages":[{"role":"system","content":[` + img + `]},{"role":"user","content":"u"}]}`, ""},
		"bad image_url":      {`{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":5}]}]}`, ""},
		"bad dimensions":     {`{"model":"m","input":"a","dimensions":0}`, ""},
		"bad encoding":       {`{"model":"m","input":"a","encoding_format":"int8"}`, ""},
		"empty messages":     {`{"model":"m","messages":[]}`, ""},
		"empty content part": {`{"model":"m","messages":[{"role":"user","content":[]}]}`, ""},
	} {
		_, err := normalizeEmbedding(t, c.body)
		if err == nil || err.Status != 400 {
			t.Errorf("%s: %+v", name, err)
			continue
		}
		if c.code != "" && (err.Code == nil || *err.Code != c.code) {
			t.Errorf("%s: code %v, want %s", name, err.Code, c.code)
		}
	}
}
