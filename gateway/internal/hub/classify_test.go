package hub

import (
	"errors"
	"slices"
	"testing"
)

func TestKindOf(t *testing.T) {
	for _, tc := range []struct {
		id, pipeline, want string
	}{
		{"mlx-community/Qwen3-1.7B-4bit", "text-generation", "chat"},
		{"mlx-community/Qwen3-VL-4B-Instruct-4bit", "image-text-to-text", "vision"},
		{"mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ", "text-generation", "embedding"},
		{"x/bge-small", "feature-extraction", "embedding"},
		{"kerncore/Qwen3-Reranker-0.6B-MLX-4bit", "text-generation", "rerank"},
		{"x/ranker", "text-ranking", "rerank"},
		{"mlx-community/whisper-large-v3-turbo", "automatic-speech-recognition", "asr"},
		{"mlx-community/Kokoro-82M-bf16", "text-to-speech", "tts"},
		{"x/flux", "text-to-image", "image"},
		{"x/sepformer-whamr16k-mlx", "audio-to-audio", "separation"},
		{"x/other", "reinforcement-learning", "unknown"},
		{"x/none", "", "unknown"},
	} {
		if got := KindOf(RepoInfo{ID: tc.id, PipelineTag: tc.pipeline}); got != tc.want {
			t.Errorf("%s (%s) = %s, want %s", tc.id, tc.pipeline, got, tc.want)
		}
	}
}

func TestFormatOf(t *testing.T) {
	gguf := RepoInfo{Files: []RepoFile{{Path: "a/Model-Q4_K_M.GGUF"}}}
	for _, tc := range []struct {
		r    RepoInfo
		want string
	}{
		{RepoInfo{Tags: []string{"mlx"}}, FormatMLX},
		{RepoInfo{Library: "mlx-audio"}, FormatMLX},
		{RepoInfo{Tags: []string{"gguf"}}, FormatGGUF},
		{gguf, FormatGGUF},
		{RepoInfo{Tags: []string{"safetensors"}}, FormatOther},
	} {
		if got := FormatOf(tc.r); got != tc.want {
			t.Errorf("%+v = %s, want %s", tc.r, got, tc.want)
		}
	}
}

func TestQuantizationOf(t *testing.T) {
	for _, tc := range []struct {
		tags  []string
		names []string
		want  string
	}{
		{[]string{"transformers", "4-bit"}, []string{"Qwen3-1.7B-4bit"}, "4-bit"},
		{nil, []string{"Qwen3-8B-Q4_K_M.gguf", "Qwen3-8B-GGUF"}, "Q4_K_M"},
		{nil, []string{"model-IQ3_XS.gguf"}, "IQ3_XS"},
		{nil, []string{"model-Q8_0.gguf"}, "Q8_0"},
		{nil, []string{"model-BF16.gguf"}, "bf16"},
		{nil, []string{"Kokoro-82M-bf16"}, "bf16"},
		{nil, []string{"Qwen3-Embedding-0.6B-4bit-DWQ"}, "4-bit"},
		{nil, []string{"flux1-schnell-q4"}, "Q4"},
		{nil, []string{"Qwen3-8B"}, ""},
		{nil, []string{"Qwen3-VL-4B-Instruct"}, ""},
	} {
		if got := QuantizationOf(tc.tags, tc.names...); got != tc.want {
			t.Errorf("%v %v = %q, want %q", tc.tags, tc.names, got, tc.want)
		}
	}
}

func ggufRepo() []RepoFile {
	return []RepoFile{
		{Path: ".gitattributes", Size: 10}, {Path: "README.md", Size: 20},
		{Path: "Model-Q8_0.gguf", Size: 800}, {Path: "Model-Q4_K_M.gguf", Size: 400},
		{Path: "Model-Q6_K-00001-of-00002.gguf", Size: 300}, {Path: "Model-Q6_K-00002-of-00002.gguf", Size: 300},
		{Path: "mmproj-Model-f16.gguf", Size: 50},
	}
}

func TestGGUFVariantsGroupShardsAndSkipProjectors(t *testing.T) {
	vs := GGUFVariants(ggufRepo())
	var ids []string
	for _, v := range vs {
		ids = append(ids, v.ID)
	}
	if !slices.Equal(ids, []string{"Q4_K_M", "Q6_K", "Q8_0"}) {
		t.Fatalf("variants %v", ids)
	}
	if len(vs[1].Files) != 2 || variantSize(vs[1]) != 600 {
		t.Fatalf("sharded variant %+v", vs[1])
	}
}

func TestSelect(t *testing.T) {
	files := ggufRepo()
	paths := func(fs []RepoFile) []string {
		var out []string
		for _, f := range fs {
			out = append(out, f.Path)
		}
		return out
	}
	if _, _, err := Select("a/b", files, Selection{}); !errors.Is(err, ErrVariantRequired) {
		t.Fatalf("no choice: %v", err)
	}
	got, v, err := Select("a/b", files, Selection{Variant: "q6_k"})
	if err != nil || v != "Q6_K" || !slices.Equal(paths(got), []string{"README.md", "Model-Q6_K-00001-of-00002.gguf", "Model-Q6_K-00002-of-00002.gguf"}) {
		t.Fatalf("variant: %v %q %v", paths(got), v, err)
	}
	got, _, err = Select("a/b", files, Selection{Files: []string{"mmproj-*.gguf"}})
	if err != nil || !slices.Equal(paths(got), []string{"mmproj-Model-f16.gguf"}) {
		t.Fatalf("glob: %v %v", paths(got), err)
	}
	got, _, err = Select("a/b", files, Selection{Variant: "Q8_0", Files: []string{"mmproj-*"}})
	if err != nil || len(got) != 3 {
		t.Fatalf("union: %v %v", paths(got), err)
	}
	if _, _, err := Select("a/b", files, Selection{Files: []string{"nothing*"}}); err == nil {
		t.Fatal("a pattern without matches was accepted")
	}
	var ve *VariantError
	if _, _, err := Select("a/b", files, Selection{Variant: "Q1"}); !errors.As(err, &ve) || !errors.Is(err, ErrUnknownVariant) || len(ve.Variants) != 3 {
		t.Fatalf("unknown variant: %v", err)
	}
	plain := []RepoFile{{Path: ".gitattributes"}, {Path: "config.json"}, {Path: "model.safetensors"}}
	got, v, err = Select("a/b", plain, Selection{})
	if err != nil || v != "" || len(got) != 2 {
		t.Fatalf("plain repo: %v %q %v", paths(got), v, err)
	}
	single := []RepoFile{{Path: "m-Q4_K_M.gguf"}, {Path: "README.md"}}
	if got, _, err = Select("a/b", single, Selection{}); err != nil || len(got) != 2 {
		t.Fatalf("single gguf: %v %v", paths(got), err)
	}
	if _, _, err := Select("a/b", []RepoFile{{Path: ".gitattributes"}}, Selection{}); !errors.Is(err, ErrNoFiles) {
		t.Fatalf("empty: %v", err)
	}
}

func TestSumSizes(t *testing.T) {
	total, weights, ok := SumSizes([]RepoFile{{Path: "a.safetensors", Size: 10}, {Path: "c.json", Size: 1}, {Path: "m.gguf", Size: 5}})
	if !ok || total != 16 || weights != 15 {
		t.Fatalf("%d %d %v", total, weights, ok)
	}
	if _, _, ok := SumSizes([]RepoFile{{Path: "a", Size: -1}}); ok {
		t.Fatal("unknown size reported as known")
	}
}

func TestNamesValidation(t *testing.T) {
	for _, ok := range []string{"mlx-community/Qwen3-1.7B-4bit", "a/b", "Qwen/Qwen3-8B-GGUF"} {
		if err := ValidRepo(ok); err != nil {
			t.Errorf("%q: %v", ok, err)
		}
	}
	for _, bad := range []string{"", "a", "a/b/c", "/a/b", "../x/y", "a/..", "a/b c", "a/.hidden", "a/b?x=1", "a/b%2e", "-a/b", "a//b"} {
		if err := ValidRepo(bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
	for _, bad := range []string{"", "a..b", "a/b", ".hidden", "-x", "a b"} {
		if err := validTargetName(bad); err == nil {
			t.Errorf("name %q accepted", bad)
		}
	}
	for _, bad := range []string{"", "-x", "a..b", "a b", "a/", "x?y"} {
		if err := validRevision(bad); err == nil {
			t.Errorf("revision %q accepted", bad)
		}
	}
	if err := validRevision("refs/pr/1"); err != nil {
		t.Errorf("revision with slashes: %v", err)
	}
}
