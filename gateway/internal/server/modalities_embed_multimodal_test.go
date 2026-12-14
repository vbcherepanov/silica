package server_test

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// embedCalls is how many embed requests the model's engine has received; 0 while no engine was started.
func (e *modalEnv) embedCalls(id string) int {
	if eng := e.fake.Last(id); eng != nil {
		return len(eng.Embeds())
	}
	return 0
}

// embedImage is a data: URL of a small PNG that fits the limits of the "memb" model.
func embedImage(t *testing.T, side int) string {
	t.Helper()
	return dataURL("image/png", pngBytes(t, side, side))
}

func TestMultimodalEmbeddingItemsGoToTheEngineAsFilesAndKeepTheirOrder(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	img := embedImage(t, 20)
	input := fmt.Sprintf(`"input":["plain",{"text":"caption"},{"image":%[1]s},{"text":"both","image":%[1]s}],"dimensions":4`, jsonString(img))
	resp, body := e.embed("memb", input)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	for i := range 4 {
		want(t, body, fmt.Sprintf("data.%d.index", i), i)
	}
	want(t, body, "data.0.embedding.1", 0.125)
	want(t, body, "usage.prompt_tokens", 12)
	if n := len(jget(t, body, "data.3.embedding").([]any)); n != 4 {
		t.Fatalf("dimensions: %d", n)
	}
	eng := e.engine("memb")
	ops := eng.Embeds()
	if len(ops) != 2 {
		t.Fatalf("MaxBatch 2 splits four inputs into two engine requests, got %d", len(ops))
	}
	for _, op := range ops {
		if len(op.Input) != 0 || len(op.Items) != 2 || op.Dimensions != 4 {
			t.Fatalf("%+v", op)
		}
	}
	first, second := ops[0].Items, ops[1].Items
	if first[0].Parts[0].Type != "text" { // the two batches run in parallel and may arrive in either order
		first, second = second, first
	}
	if len(first[0].Parts) != 1 || first[0].Parts[0] != (wire.EmbedPart{Type: "text", Text: "plain"}) {
		t.Fatalf("%+v", first[0])
	}
	if first[1].Parts[0].Text != "caption" {
		t.Fatalf("%+v", first[1])
	}
	if len(second[0].Parts) != 1 || second[0].Parts[0].Type != "image" {
		t.Fatalf("%+v", second[0])
	}
	both := second[1].Parts
	if len(both) != 2 || both[0].Type != "image" || both[1] != (wire.EmbedPart{Type: "text", Text: "both"}) {
		t.Fatalf("the image comes before the caption: %+v", both)
	}
	dir := eng.Spec.MediaDir + "/"
	for _, p := range []string{second[0].Parts[0].Path, both[0].Path} {
		if !strings.HasPrefix(p, dir) || !strings.HasSuffix(p, ".png") || p == "" {
			t.Fatalf("image path %q is not a file of the media directory", p)
		}
	}
	if strings.Contains(string(body), "base64") {
		t.Fatal("the response holds the payload")
	}
	e.waitMediaEmpty("memb")
}

func TestTextOnlyBatchesStillUseTheInputField(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	resp, body := e.embed("memb", `"input":["a",{"text":"b"}]`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	op := e.engine("memb").Embeds()[0]
	if len(op.Items) != 0 || len(op.Input) != 2 || op.Input[1] != "b" {
		t.Fatalf("%+v", op)
	}
}

func TestEmbeddingMessagesGiveOneVector(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	img := jsonString(embedImage(t, 20))
	messages := `"messages":[{"role":"system","content":"find documents"},{"role":"user","content":[{"type":"image_url","image_url":{"url":` + img +
		`}},{"type":"text","text":"an invoice"}]}]`
	resp, body := e.embed("memb", messages)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if n := len(jget(t, body, "data").([]any)); n != 1 {
		t.Fatalf("one conversation is one vector, got %d", n)
	}
	item := e.engine("memb").Embeds()[0].Items[0]
	if item.System != "find documents" || len(item.Parts) != 2 || item.Parts[0].Type != "image" || item.Parts[1].Text != "an invoice" {
		t.Fatalf("%+v", item)
	}
	e.waitMediaEmpty("memb")
	resp, body = e.embed("memb", `"messages":[{"role":"user","content":"just text"}]`)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	if ops := e.engine("memb").Embeds(); len(ops[len(ops)-1].Input) != 1 {
		t.Fatalf("a single text message is a plain input: %+v", ops[len(ops)-1])
	}
}

func TestMultimodalEmbeddingRefusalsNeverReachTheEngine(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	img := jsonString(embedImage(t, 20))
	big := jsonString(embedImage(t, 200))
	aud := jsonString(dataURL("audio/wav", wavSeconds(1)))
	longAud := jsonString(dataURL("audio/wav", wavSeconds(3)))
	vid := jsonString(dataURL("video/mp4", mp4Bytes(10)))
	bigVid := jsonString(dataURL("video/mp4", mp4Bytes(2000)))
	cases := map[string]struct {
		model, extra string
		status       int
		code         string
	}{
		"dimensions off the matryoshka list": {"memb", `"input":"a","dimensions":3`, 400, ""},
		"dimension in the list":              {"memb", `"input":"a","dimensions":8`, 200, ""},
		"image on a text-only model":         {"emb", `"input":[{"image":` + img + `}]`, 400, wire.CodeUnsupportedFeature},
		"image message on a text-only model": {"emb", `"messages":[{"role":"user","content":[{"type":"image_url","image_url":` + img + `}]}]`, 400, wire.CodeUnsupportedFeature},
		"system message on a text-only one":  {"emb", `"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"}]`, 400, wire.CodeUnsupportedFeature},
		"audio on a text-only model":         {"emb", `"input":[{"audio":` + aud + `}]`, 400, wire.CodeUnsupportedFeature},
		"video on a text-only model":         {"emb2", `"input":[{"video":` + vid + `}]`, 400, wire.CodeUnsupportedFeature},
		"not an audio file":                  {"memb", `"input":[{"audio":"data:audio/wav;base64,AAAAAAAA"}]`, 415, wire.CodeUnsupportedMedia},
		"not a video file":                   {"memb", `"input":[{"video":"data:video/mp4;base64,AAAAAAAA"}]`, 415, wire.CodeUnsupportedMedia},
		"audio above the length limit":       {"memb", `"input":[{"audio":` + longAud + `}]`, 413, wire.CodeAudioTooLong},
		"audio format the model lacks":       {"memb", `"input":[{"audio":` + jsonString(dataURL("audio/ogg", append([]byte("OggS"), make([]byte, 8)...))) + `}]`, 415, wire.CodeUnsupportedMedia},
		"video above the byte limit":         {"memb", `"input":[{"video":` + bigVid + `}]`, 413, wire.CodeVideoTooLarge},
		"remote video while disabled":        {"memb", `"input":[{"video":"https://example.com/a.mp4"}]`, 400, "remote_images_disabled"},
		"path instead of a video URL":        {"memb", `"input":[{"video":"/etc/passwd"}]`, 400, "invalid_media_url"},
		"audio and image in one item":        {"memb", `"input":[{"audio":` + aud + `,"image":` + img + `}]`, 400, wire.CodeUnsupportedFeature},
		"two videos in one item":             {"memb", `"messages":[{"role":"user","content":[{"type":"video_url","video_url":` + vid + `},{"type":"video_url","video_url":` + vid + `}]}]`, 400, wire.CodeUnsupportedFeature},
		"audio and video keys together":      {"memb", `"input":[{"audio":` + aud + `,"video":` + vid + `}]`, 400, wire.CodeUnsupportedFeature},
		"file part":                          {"memb", `"messages":[{"role":"user","content":[{"type":"file","file":{}}]}]`, 400, wire.CodeUnsupportedFeature},
		"input_audio without data":           {"memb", `"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"format":"wav"}}]}]`, 400, ""},
		"input and messages":                 {"memb", `"input":"a","messages":[{"role":"user","content":"b"}]`, 400, ""},
		"assistant role":                     {"memb", `"messages":[{"role":"assistant","content":"b"}]`, 400, ""},
		"unknown object key":                 {"memb", `"input":[{"text":"a","caption":"b"}]`, 400, ""},
		"empty object":                       {"memb", `"input":[{}]`, 400, ""},
		"not an image":                       {"memb", `"input":[{"image":"data:image/png;base64,aGVsbG8="}]`, 415, wire.CodeUnsupportedMedia},
		"remote image while disabled":        {"memb", `"input":[{"image":"https://example.com/a.png"}]`, 400, "remote_images_disabled"},
		"path instead of a URL":              {"memb", `"input":[{"image":"/etc/passwd"}]`, 400, "invalid_image_url"},
		"image above the pixel limit":        {"memb", `"input":[{"image":` + big + `}]`, 413, wire.CodeImageTooLarge},
		"too many images in one item": {"memb", `"messages":[{"role":"user","content":[{"type":"image_url","image_url":` + img +
			`},{"type":"image_url","image_url":` + img + `},{"type":"image_url","image_url":` + img + `}]}]`, 400, wire.CodeTooManyImages},
	}
	for name, c := range cases {
		before := e.embedCalls(c.model)
		resp, body := e.embed(c.model, c.extra)
		if resp.StatusCode != c.status || (c.code != "" && errCode(t, body) != c.code) {
			t.Errorf("%s: %d %s", name, resp.StatusCode, body)
		}
		if c.status != 200 && e.embedCalls(c.model) != before {
			t.Errorf("%s: the engine was called", name)
		}
	}
	e.waitMediaEmpty("memb")
	if entries := e.mediaEntries("emb"); len(entries) != 0 {
		t.Fatalf("a text-only model got files: %v", entries)
	}
}

func TestMultimodalCapabilitiesAreAdvertisedLikeTheOthers(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	if resp, body := e.embed("memb", `"input":"load it"`); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	_, body := e.get("/v1/models")
	var list struct {
		Data []struct {
			ID     string
			Silica struct {
				Kind         string
				Capabilities struct {
					Embedding struct {
						Inputs               []string `json:"inputs"`
						MatryoshkaDimensions []int    `json:"matryoshka_dimensions"`
						Image                struct {
							MaxImages int `json:"max_images"`
						} `json:"image"`
					}
				}
			}
		}
	}
	if err := json.Unmarshal(body, &list); err != nil {
		t.Fatal(err)
	}
	var found bool
	for _, m := range list.Data {
		if m.ID != "memb" {
			continue
		}
		found = true
		emb := m.Silica.Capabilities.Embedding
		if m.Silica.Kind != "embedding" || strings.Join(emb.Inputs, ",") != "text,image,audio,video" || len(emb.MatryoshkaDimensions) != 3 || emb.Image.MaxImages != 2 {
			t.Fatalf("%s", body)
		}
	}
	if !found {
		t.Fatalf("memb is not listed: %s", body)
	}
}

func TestAudioAndVideoGoToTheEngineAsFilesInPartOrder(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	aud := jsonString(dataURL("audio/wav", wavSeconds(1)))
	vid := jsonString(dataURL("video/mp4", mp4Bytes(10)))
	pcm := base64.StdEncoding.EncodeToString(wavSeconds(1))
	input := `"input":[{"audio":` + aud + `},{"text":"clip","video":` + vid + `}],"dimensions":4`
	resp, body := e.embed("memb", input)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	messages := `"messages":[{"role":"system","content":"find sound"},{"role":"user","content":[` +
		`{"type":"input_audio","input_audio":{"data":"` + pcm + `","format":"wav"}},{"type":"text","text":"a pause"}]}]`
	if resp, body := e.embed("memb", messages); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, body)
	}
	eng := e.engine("memb")
	dir := eng.Spec.MediaDir + "/"
	var items []wire.EmbedItem
	for _, op := range eng.Embeds() {
		items = append(items, op.Items...)
	}
	if len(items) != 3 {
		t.Fatalf("%+v", items)
	}
	byFirst := map[string]wire.EmbedItem{}
	for _, it := range items {
		byFirst[it.Parts[0].Type+fmt.Sprint(len(it.Parts))+it.System] = it
	}
	audio, ok := byFirst["audio1"]
	if !ok || !strings.HasPrefix(audio.Parts[0].Path, dir) || !strings.HasSuffix(audio.Parts[0].Path, ".wav") {
		t.Fatalf("%+v", items)
	}
	clip, ok := byFirst["video2"]
	if !ok || clip.Parts[1] != (wire.EmbedPart{Type: "text", Text: "clip"}) || !strings.HasSuffix(clip.Parts[0].Path, ".mp4") {
		t.Fatalf("the video comes before its text: %+v", items)
	}
	chat, ok := byFirst["audio2find sound"]
	if !ok || chat.Parts[1].Text != "a pause" {
		t.Fatalf("%+v", items)
	}
	e.waitMediaEmpty("memb")
}
