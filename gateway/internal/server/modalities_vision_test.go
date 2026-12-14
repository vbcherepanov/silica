package server_test

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/gif"
	"image/jpeg"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestChatWithAnImageGoesToAVisionModelAsAFile(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	img := pngBytes(t, 20, 20)
	resp, body := e.post("/v1/chat/completions", visionBody("vis", dataURL("image/png", img)))
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "vis" {
		t.Fatalf("%d %s %v", resp.StatusCode, body, resp.Header)
	}
	want(t, body, "choices.0.message.content", "Hello world")
	eng := e.engine("vis")
	var msgs []struct {
		Role    string
		Content []map[string]string
	}
	if err := json.Unmarshal(eng.Requests()[0].Messages, &msgs); err != nil {
		t.Fatal(err)
	}
	parts := msgs[0].Content
	if len(parts) != 2 || parts[0]["type"] != "text" || parts[0]["text"] != "what is this" || parts[1]["type"] != "image" || len(parts[1]) != 2 {
		t.Fatalf("parts sent to the engine: %v", parts)
	}
	seen := eng.Media()[0]
	if seen.Path != parts[1]["path"] || !bytes.Equal(seen.Data, img) || seen.Mode != 0o600 || !strings.HasSuffix(seen.Path, ".png") ||
		!strings.HasPrefix(seen.Path, eng.Spec.MediaDir+"/") {
		t.Fatalf("the engine saw %+v", seen)
	}
	if strings.Contains(string(eng.Requests()[0].Messages), "base64") {
		t.Fatal("the image bytes travelled inside the frame")
	}
	e.waitMediaEmpty("vis")
	_, journal := e.get("/admin/api/requests")
	want(t, journal, "requests.0.modality", "vision")
	if strings.Contains(string(journal), "base64") {
		t.Fatal("the journal holds the payload")
	}
	_, m := e.get("/metrics")
	if v := metricValue(t, m, `silica:modality_requests_total{kind="vision",outcome="ok",route="chat"}`); v != 1 {
		t.Fatalf("%v", v)
	}
	if v := metricValue(t, m, `silica:modality_items_total{model_name="vis",route="chat"}`); v != 1 {
		t.Fatalf("%v", v)
	}
}

func TestImageFormatsAndTheOtherMessageFields(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	var jpg bytes.Buffer
	if err := jpeg.Encode(&jpg, image.NewRGBA(image.Rect(0, 0, 10, 10)), nil); err != nil {
		t.Fatal(err)
	}
	body := `{"model":"vis","messages":[{"role":"system","content":"be brief"},{"role":"user","name":"ann","content":[{"type":"image_url","image_url":` +
		jsonString(dataURL("application/octet-stream", jpg.Bytes())) + `},{"type":"text","text":"and?"}]},{"role":"assistant","content":"ok"},` +
		`{"role":"user","content":[{"type":"image_url","image_url":"` + dataURL("image/png", pngBytes(t, 5, 5)) + `"}]}]}`
	resp, out := e.post("/v1/chat/completions", body)
	if resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	eng := e.engine("vis")
	if len(eng.Media()) != 2 || !strings.HasSuffix(eng.Media()[0].Path, ".jpg") || !strings.HasSuffix(eng.Media()[1].Path, ".png") {
		t.Fatalf("%+v", eng.Media())
	}
	var msgs []map[string]json.RawMessage
	if err := json.Unmarshal(eng.Requests()[0].Messages, &msgs); err != nil || len(msgs) != 4 {
		t.Fatalf("%v %s", err, eng.Requests()[0].Messages)
	}
	if string(msgs[0]["content"]) != `"be brief"` || string(msgs[1]["name"]) != `"ann"` || string(msgs[2]["content"]) != `"ok"` {
		t.Fatalf("other message fields changed: %s", eng.Requests()[0].Messages)
	}
}

func TestImageLimitsAreEnforcedBeforeAnythingIsWritten(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	small := dataURL("image/png", pngBytes(t, 10, 10))
	var g bytes.Buffer
	if err := gif.Encode(&g, image.NewPaletted(image.Rect(0, 0, 4, 4), nil), nil); err != nil {
		// an empty palette is invalid; fall back to a GIF header only
		g.Reset()
		g.WriteString("GIF89a\x04\x00\x04\x00\x00\x00\x00")
	}
	for name, c := range map[string]struct {
		urls   []string
		status int
		code   string
	}{
		"three images, the model takes two": {[]string{small, small, small}, 400, "too_many_images"},
		"a gif the model does not take":     {[]string{dataURL("image/gif", g.Bytes())}, 415, "unsupported_media"},
		"more pixels than the model takes":  {[]string{dataURL("image/png", pngBytes(t, 200, 200))}, 413, "image_too_large"},
		"more bytes than the model takes":   {[]string{dataURL("image/png", append(pngBytes(t, 10, 10), make([]byte, 6000)...))}, 413, "image_too_large"},
	} {
		resp, out := e.post("/v1/chat/completions", visionBody("vis", c.urls...))
		if resp.StatusCode != c.status || errCode(t, out) != c.code {
			t.Errorf("%s: %d %s", name, resp.StatusCode, out)
		}
	}
	if len(e.engine("vis").Media()) != 0 || len(e.engine("vis").Requests()) != 0 {
		t.Fatal("the engine heard of a refused request")
	}
	if entries := e.mediaEntries("vis"); len(entries) != 0 {
		t.Fatalf("refused requests left files: %v", entries)
	}
}

func TestImagesAreSniffedByContentBeforeAModelIsLoaded(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	bomb := pngBytes(t, 4, 4)
	binary.BigEndian.PutUint32(bomb[16:], 1<<30)
	binary.BigEndian.PutUint32(bomb[20:], 1<<30)
	truncated := pngBytes(t, 4, 4)[:20]
	for name, c := range map[string]struct {
		url    string
		status int
		code   string
	}{
		"text declared as png":      {dataURL("image/png", []byte("just some text, not an image at all")), 415, "unsupported_media"},
		"svg":                       {dataURL("image/svg+xml", []byte("<svg xmlns='http://www.w3.org/2000/svg'/>")), 415, "unsupported_media"},
		"html":                      {dataURL("image/png", []byte("<html><body>x</body></html>")), 415, "unsupported_media"},
		"empty":                     {"data:image/png;base64,", 415, "unsupported_media"},
		"a decompression bomb":      {dataURL("image/png", bomb), 400, ""},
		"truncated header":          {dataURL("image/png", truncated), 400, "invalid_media"},
		"no base64 marker":          {"data:image/png,AAAA", 400, "invalid_image_url"},
		"bad base64":                {"data:image/png;base64,!!!!not base64!!!!", 400, "invalid_image_url"},
		"file url":                  {"file:///etc/passwd", 400, "invalid_image_url"},
		"absolute path":             {"/etc/passwd", 400, "invalid_image_url"},
		"relative path":             {"../../etc/passwd", 400, "invalid_image_url"},
		"ftp":                       {"ftp://example.com/a.png", 400, "invalid_image_url"},
		"remote while switched off": {"https://example.com/a.png", 400, "remote_images_disabled"},
		"remote metadata address":   {"http://169.254.169.254/latest/meta-data/", 400, "remote_images_disabled"},
	} {
		resp, out := e.post("/v1/chat/completions", visionBody("vis", c.url))
		if resp.StatusCode != c.status || (c.code != "" && errCode(t, out) != c.code) {
			t.Errorf("%s: %d %.200s", name, resp.StatusCode, out)
		}
	}
	if e.started("vis") != 0 {
		t.Fatalf("a model was loaded for %d requests with unusable images", e.started("vis"))
	}
}

func TestRemoteImagesAreBlockedByDefaultAndForPrivateRangesWhenEnabled(t *testing.T) {
	var hits atomic.Int32
	local := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		_, _ = w.Write(pngBytes(t, 4, 4))
	}))
	defer local.Close()
	on := newModalEnv(t, nil, func(c *config.Config) { c.Modalities.RemoteImages.Enabled = true }, 0)
	for name, url := range map[string]string{
		"loopback server": local.URL + "/a.png", "localhost": strings.Replace(local.URL, "127.0.0.1", "localhost", 1) + "/a.png",
		"metadata": "http://169.254.169.254/latest/meta-data/", "private": "http://10.1.2.3/a.png", "ipv6 loopback": "http://[::1]:8080/a.png",
	} {
		resp, out := on.post("/v1/chat/completions", visionBody("vis", url))
		if resp.StatusCode != 400 || errCode(t, out) != "image_url_not_allowed" {
			t.Errorf("%s: %d %s", name, resp.StatusCode, out)
		}
	}
	if hits.Load() != 0 {
		t.Fatal("the gateway connected to a loopback server")
	}
	if on.started("vis") != 0 {
		t.Fatal("a model was loaded")
	}
	resp, out := on.post("/v1/chat/completions", visionBody("vis", "file:///etc/passwd"))
	if resp.StatusCode != 400 || errCode(t, out) != "invalid_image_url" {
		t.Errorf("%d %s", resp.StatusCode, out)
	}
	var urls []string
	for range 9 {
		urls = append(urls, "http://10.1.2.3/a.png")
	}
	resp, out = on.post("/v1/chat/completions", visionBody("vis", urls...))
	if resp.StatusCode != 400 || errCode(t, out) != "too_many_images" {
		t.Errorf("fetches per request are bounded: %d %s", resp.StatusCode, out)
	}
}

func TestImageRoutingGoesToVisionModelsOnly(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	img := dataURL("image/png", pngBytes(t, 8, 8))
	t.Run("a named chat model is refused without loading it", func(t *testing.T) {
		resp, out := e.post("/v1/chat/completions", visionBody("emb", img))
		if resp.StatusCode != 400 || errCode(t, out) != "unsupported_modality" {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
	})
	t.Run("auto with an image picks the vision model, not the default chat one", func(t *testing.T) {
		resp, out := e.post("/v1/chat/completions", visionBody("auto", img))
		if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "vis" {
			t.Fatalf("%d %s %v", resp.StatusCode, out, resp.Header)
		}
		if resp, _ := chatToModel(e, "auto"); resp.Header.Get("X-Silica-Model") != "m" {
			t.Fatalf("a text request keeps the default model: %v", resp.Header)
		}
	})
	t.Run("a model that turns out to be plain chat refuses the images after loading", func(t *testing.T) {
		resp, out := e.post("/v1/chat/completions", visionBody("m", img))
		if resp.StatusCode != 400 || errCode(t, out) != "unsupported_modality" {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		if len(e.engine("m").Media()) != 0 {
			t.Fatal("an image was written for a chat model")
		}
	})
}

func TestRoutingRulesSkipModelsOfTheWrongKind(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	resp, out := e.post("/admin/api/routing/rules", `{"name":"everything to the embedder","when":{"route":"chat"},"use":["emb","m"]}`)
	if resp.StatusCode != 201 {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	resp, out = chatToModel(e, "auto")
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "m" {
		t.Fatalf("%d %s %v", resp.StatusCode, out, resp.Header)
	}
	if e.started("emb") != 0 {
		t.Fatal("a rule loaded an embedding model for a chat request")
	}
	e.post("/admin/api/routing/rules", `{"name":"images to the chat model","when":{"has_images":true},"use":["m"],"priority":99}`)
	resp, _ = e.post("/v1/chat/completions", visionBody("auto", dataURL("image/png", pngBytes(t, 8, 8))))
	if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "vis" {
		t.Fatalf("a rule must not send images to a non-vision model: %d %v", resp.StatusCode, resp.Header)
	}
}

func TestEngineSideImageRefusalsPassThroughAndTheFilesAreStillRemoved(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"vis"}, limit: modalLimit, behavior: func(engine.Spec) enginetest.Behavior {
		kind, caps := zooCaps("vis")
		b := enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			return enginetest.Script{Reject: &wire.ErrorEvent{Code: "invalid_media", Status: 400, Message: "cannot decode the image"}}
		}}
		b.ModelInfo.Kind, b.ModelInfo.Capabilities = kind, caps
		return b
	}})
	resp, out := e.post("/v1/chat/completions", visionBody("vis", dataURL("image/png", pngBytes(t, 8, 8))))
	if resp.StatusCode != 400 || errCode(t, out) != "invalid_media" {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	dir := e.fake.Last("vis").Spec.MediaDir
	waitFor(t, "the media directory to be empty", func() bool {
		entries, _ := os.ReadDir(dir)
		return len(entries) == 0
	})
}

func TestVisionErrorsAfterAWaitAreStillPlainHTTPErrorsEvenWhenStreaming(t *testing.T) {
	e := newEnv(t, envOptions{ids: []string{"vis"}, limit: modalLimit, behavior: func(engine.Spec) enginetest.Behavior {
		kind, caps := zooCaps("vis")
		b := enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			return enginetest.Script{AcceptDelay: 300 * time.Millisecond, Reject: &wire.ErrorEvent{Code: "invalid_media", Status: 400, Message: "cannot decode the image"}}
		}}
		b.ModelInfo.Kind, b.ModelInfo.Capabilities = kind, caps
		return b
	}})
	body := strings.Replace(visionBody("vis", dataURL("image/png", pngBytes(t, 8, 8))), `{"model"`, `{"stream":true,"model"`, 1)
	resp, out := e.post("/v1/chat/completions", body)
	if resp.StatusCode != 400 || errCode(t, out) != "invalid_media" || !strings.HasPrefix(resp.Header.Get("Content-Type"), "application/json") {
		t.Fatalf("headers must not be sent before accepted: %d %v %s", resp.StatusCode, resp.Header, out)
	}
}

func TestTokenizeRefusesImagePartsClearly(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	body := `{"model":"vis","messages":[{"role":"user","content":[{"type":"text","text":"x"},{"type":"image_url","image_url":{"url":"` + dataURL("image/png", pngBytes(t, 4, 4)) + `"}}]}]}`
	resp, out := e.post("/tokenize", body)
	if resp.StatusCode != 400 || !strings.Contains(string(out), "image") {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	if e.started("vis") != 0 {
		t.Fatal("a model was loaded for a refused request")
	}
	resp, out = e.post("/tokenize", `{"model":"vis","messages":[{"role":"user","content":"plain text"}]}`)
	if resp.StatusCode != 200 {
		t.Fatalf("text-only tokenize on a vision model: %d %s", resp.StatusCode, out)
	}
}
