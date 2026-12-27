package server_test

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/openai"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func sendSeparation(t *testing.T, e *modalEnv, audio []byte, opts []reqOpt, fields ...formField) (*http.Response, []byte) {
	t.Helper()
	body, ctype := multipartBody(t, "mix.wav", audio, fields...)
	return e.separate(body, ctype, opts...)
}

func decodeSeparation(t *testing.T, raw []byte) openai.SeparationResponse {
	t.Helper()
	var out openai.SeparationResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("not a separation response: %v\n%s", err, raw)
	}
	return out
}

func TestSeparations(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	audio := wavBytes(100)
	t.Run("two streams decode to the files the engine wrote and the media directory is empty afterwards", func(t *testing.T) {
		resp, raw := sendSeparation(t, e, audio, nil, formField{"model", "sep"}, formField{"speakers", "2"}, formField{"response_format", "json"})
		if resp.StatusCode != 200 || resp.Header.Get("Content-Type") != "application/json" {
			t.Fatalf("%d %s", resp.StatusCode, raw)
		}
		if resp.ContentLength != int64(len(raw)) {
			t.Fatalf("Content-Length %d, body %d bytes", resp.ContentLength, len(raw))
		}
		out := decodeSeparation(t, raw)
		if !strings.HasPrefix(out.ID, "separation-") || out.Object != "audio.separation" || out.Model != "sep" || out.SampleRate != enginetest.SeparatedSampleRate {
			t.Fatalf("%+v", out.SeparationHead)
		}
		if out.Overlap.Detected == nil || !*out.Overlap.Detected || out.Overlap.Basis != "stream_correlation" || len(out.Overlap.Segments) != 1 {
			t.Fatalf("overlap: %+v", out.Overlap)
		}
		if len(out.Sources) != 2 || out.Usage.AudioSeconds != out.Duration || out.Duration <= 0 {
			t.Fatalf("%+v", out)
		}
		for i, s := range out.Sources {
			wav, err := base64.StdEncoding.DecodeString(s.Audio)
			if err != nil || !bytes.Equal(wav, enginetest.SeparatedWAV(enginetest.DefaultSeparatedPCM(i))) {
				t.Fatalf("source %d: %v", i, err)
			}
			if s.Speaker != i || s.Format != "wav" || s.Samples != enginetest.SeparatedDefaultBytes/2 || s.RMS <= 0 {
				t.Fatalf("source %d: %+v", i, s.SeparationSourceInfo)
			}
		}
		if op := e.engine("sep").Separates()[0]; op.Speakers != 2 || !strings.HasSuffix(op.Path, ".wav") {
			t.Fatalf("%+v", op)
		}
		e.waitMediaEmpty("sep")
	})
	t.Run("no model picks the one of the kind", func(t *testing.T) {
		resp, raw := sendSeparation(t, e, audio, nil)
		if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "sep" {
			t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, raw)
		}
		if op := e.engine("sep").Separates(); op[len(op)-1].Speakers != 0 {
			t.Fatalf("an omitted speakers field was sent as %d", op[len(op)-1].Speakers)
		}
		resp, _ = sendSeparation(t, e, audio, nil, formField{"model", "auto"})
		if resp.StatusCode != 200 || resp.Header.Get("X-Silica-Model") != "sep" {
			t.Fatalf("auto: %d", resp.StatusCode)
		}
	})
	t.Run("validation: the engine is not called and nothing is left behind", func(t *testing.T) {
		before := len(e.engine("sep").Separates())
		for name, c := range map[string]struct {
			file   []byte
			fields []formField
			status int
			code   string
		}{
			"other number of speakers":   {audio, []formField{{"speakers", "3"}}, 400, "unsupported_feature"},
			"speakers is no number":      {audio, []formField{{"speakers", "two"}}, 400, ""},
			"speakers below one":         {audio, []formField{{"speakers", "0"}}, 400, ""},
			"another response format":    {audio, []formField{{"response_format", "wav"}}, 400, "unsupported_format"},
			"no file":                    {nil, nil, 400, ""},
			"empty file":                 {[]byte{}, nil, 400, ""},
			"not audio":                  {[]byte("this is not audio, just text padding"), nil, 415, "unsupported_media"},
			"a png renamed .wav":         {pngBytes(t, 2, 2), nil, 415, "unsupported_media"},
			"file above the model limit": {wavBytes(300), nil, 413, "audio_too_large"},
			"a transcription model":      {audio, []formField{{"model", "asr"}}, 400, "unsupported_modality"},
		} {
			fields := c.fields
			if name != "a transcription model" {
				fields = append([]formField{{"model", "sep"}}, c.fields...)
			}
			resp, out := sendSeparation(t, e, c.file, nil, fields...)
			if resp.StatusCode != c.status || (c.code != "" && errCode(t, out) != c.code) {
				t.Errorf("%s: %d %s", name, resp.StatusCode, out)
			}
		}
		if len(e.engine("sep").Separates()) != before {
			t.Error("a refused request reached the engine")
		}
		e.waitMediaEmpty("sep")
	})
	t.Run("the error names the supported number of speakers", func(t *testing.T) {
		_, out := sendSeparation(t, e, audio, nil, formField{"model", "sep"}, formField{"speakers", "3"})
		if !strings.Contains(string(out), "2 speakers") {
			t.Fatalf("%s", out)
		}
	})
	t.Run("not multipart", func(t *testing.T) {
		if resp, _ := e.post("/v1/audio/separations", `{"model":"sep"}`); resp.StatusCode != 400 {
			t.Errorf("JSON body: %d", resp.StatusCode)
		}
	})
}

func TestSeparationBodyLimitIsPerRoute(t *testing.T) {
	e := newModalEnv(t, nil, func(c *config.Config) { c.Server.BodyLimits.Separations = 4096 }, 0)
	resp, out := sendSeparation(t, e, wavBytes(10000), nil, formField{"model", "sep"})
	if resp.StatusCode != 413 || errCode(t, out) != "payload_too_large" {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	if e.started("sep") != 0 {
		t.Fatal("the model was loaded for an oversized upload")
	}
	if resp, _ := sendSeparation(t, e, wavBytes(100), nil, formField{"model", "sep"}); resp.StatusCode != 200 {
		t.Fatalf("a small upload: %d", resp.StatusCode)
	}
}

func TestSeparationEngineFailures(t *testing.T) {
	audio := wavBytes(100)
	t.Run("the engine's refusal passes through and the media directory is empty", func(t *testing.T) {
		e := newModalEnv(t, map[string]enginetest.ModalScript{"sep": {Reject: func(string) *wire.ErrorEvent {
			return &wire.ErrorEvent{Code: "audio_too_long", Status: 400, Message: "61 s"}
		}}}, nil, 0)
		resp, out := sendSeparation(t, e, audio, nil, formField{"model", "sep"})
		if resp.StatusCode != 400 || errCode(t, out) != "audio_too_long" {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		e.waitMediaEmpty("sep")
	})
	t.Run("a stream outside the media directory fails the request and the other stream is deleted", func(t *testing.T) {
		e := newModalEnv(t, map[string]enginetest.ModalScript{"sep": {BadPath: "/etc/hosts"}}, nil, 0)
		resp, out := sendSeparation(t, e, audio, nil, formField{"model", "sep"})
		if resp.StatusCode < 500 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		e.waitMediaEmpty("sep")
	})
	t.Run("a stream of another size than announced fails the request and the files are deleted", func(t *testing.T) {
		e := newModalEnv(t, map[string]enginetest.ModalScript{"sep": {SeparatedBytesDelta: 5}}, nil, 0)
		resp, out := sendSeparation(t, e, audio, nil, formField{"model", "sep"})
		if resp.StatusCode < 500 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		e.waitMediaEmpty("sep")
	})
	t.Run("one stream where the model has two is refused", func(t *testing.T) {
		e := newModalEnv(t, map[string]enginetest.ModalScript{"sep": {SeparatedPCM: [][]byte{enginetest.DefaultSeparatedPCM(0)}}}, nil, 0)
		resp, out := sendSeparation(t, e, audio, nil, formField{"model", "sep"})
		if resp.StatusCode < 500 {
			t.Fatalf("%d %s", resp.StatusCode, out)
		}
		e.waitMediaEmpty("sep")
	})
	t.Run("an undecided verdict is null", func(t *testing.T) {
		e := newModalEnv(t, map[string]enginetest.ModalScript{"sep": {Overlap: &wire.Overlap{Basis: "stream_correlation"}}}, nil, 0)
		resp, raw := sendSeparation(t, e, audio, nil, formField{"model", "sep"})
		if resp.StatusCode != 200 {
			t.Fatalf("%d %s", resp.StatusCode, raw)
		}
		want(t, raw, "overlap.detected", nil)
		want(t, raw, "overlap.median_correlation", nil)
		if !strings.Contains(string(raw), `"segments":[]`) {
			t.Fatalf("segments must be an empty array: %s", raw)
		}
	})
}

func TestResponseCacheSeparations(t *testing.T) {
	e := cacheModalEnv(t, nil)
	audio := wavBytes(100)
	send := func(a []byte, fields ...formField) (*http.Response, []byte) {
		return sendSeparation(t, e, a, nil, append([]formField{{"model", "sep"}}, fields...)...)
	}
	resp, first := send(audio)
	if resp.StatusCode != 200 || resp.Header.Get(cacheHeader) != "stored" {
		t.Fatalf("%d %v %s", resp.StatusCode, resp.Header, first)
	}
	calls := len(e.engine("sep").Separates())
	resp, second := send(audio)
	if resp.Header.Get(cacheHeader) != "hit" || len(e.engine("sep").Separates()) != calls || !bytes.Equal(first, second) {
		t.Fatalf("%v\n%s\n%s", resp.Header, first, second)
	}
	if resp.ContentLength != int64(len(second)) {
		t.Fatalf("Content-Length %d, body %d", resp.ContentLength, len(second))
	}
	if resp, _ := send(audio, formField{"speakers", "2"}); resp.Header.Get(cacheHeader) == "hit" {
		t.Fatal("another speakers value hit")
	}
	if resp, _ := send(wavBytes(101)); resp.Header.Get(cacheHeader) == "hit" {
		t.Fatal("other audio hit")
	}
	if resp, _ := sendSeparation(t, e, audio, []reqOpt{header(cacheHeader, "no-store")}, formField{"model", "sep"}); resp.Header.Get(cacheHeader) == "hit" || len(e.engine("sep").Separates()) == calls {
		t.Fatal("no-store was answered from the cache")
	}
	e.waitMediaEmpty("sep")
}

func TestResponseCacheSeparationsKindSwitch(t *testing.T) {
	e := cacheModalEnv(t, func(c *config.ResponseCache) { c.Kinds.Separations = false })
	audio := wavBytes(100)
	for range 2 {
		if resp, _ := sendSeparation(t, e, audio, nil, formField{"model", "sep"}); resp.StatusCode != 200 || resp.Header.Get(cacheHeader) == "hit" || resp.Header.Get(cacheHeader) == "stored" {
			t.Fatalf("separations are switched off: %v", resp.Header)
		}
	}
	if resp, out := e.do(http.MethodPut, "/admin/api/response-cache/settings", `{"kinds":{"separations":true}}`); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	sendSeparation(t, e, audio, nil, formField{"model", "sep"})
	if resp, _ := sendSeparation(t, e, audio, nil, formField{"model", "sep"}); resp.Header.Get(cacheHeader) != "hit" {
		t.Fatal("the runtime switch did not apply")
	}
	_, stats := e.get("/admin/api/response-cache")
	want(t, stats, "kinds.separations.hits", 1)
}

func TestSeparationTokenScope(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	onlyEmb := e.mkToken(`{"label":"only-emb","models":["emb"]}`)
	onlySep := e.mkToken(`{"label":"only-sep","models":["sep"]}`)
	audio := wavBytes(100)
	resp, out := sendSeparation(t, e, audio, []reqOpt{bearer(onlyEmb.secret)}, formField{"model", "sep"})
	if resp.StatusCode != 403 || errCode(t, out) != "model_not_allowed" {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	if resp, out = sendSeparation(t, e, audio, []reqOpt{bearer(onlyEmb.secret)}); resp.StatusCode != 403 {
		t.Fatalf("auto for a token without a separation model: %d %s", resp.StatusCode, out)
	}
	if e.started("sep") != 0 {
		t.Fatal("the model was loaded for a token that may not use it")
	}
	if resp, out = sendSeparation(t, e, audio, []reqOpt{bearer(onlySep.secret)}); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
}

func TestSeparationIsInTheJournalAndTheMetrics(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	if resp, out := sendSeparation(t, e, wavBytes(100), nil, formField{"model", "sep"}); resp.StatusCode != 200 {
		t.Fatalf("%d %s", resp.StatusCode, out)
	}
	_, journal := e.get("/admin/api/requests")
	var list struct {
		Requests []struct {
			Route, Modality, State string
			Items                  int
			AudioIn                float64 `json:"audio_in_seconds"`
			AudioOut               float64 `json:"audio_out_seconds"`
		}
	}
	if err := json.Unmarshal(journal, &list); err != nil {
		t.Fatal(err)
	}
	found := false
	for _, r := range list.Requests {
		if r.Route != "separation" {
			continue
		}
		found = true
		if r.Modality != "separation" || r.State != "done" || r.Items != 1 || r.AudioIn <= 0 || r.AudioOut != 2*r.AudioIn {
			t.Errorf("%+v", r)
		}
	}
	if !found {
		t.Fatalf("no separation in the journal: %s", journal)
	}
	_, m := e.get("/metrics")
	for sel, min := range map[string]float64{
		`silica:modality_requests_total{kind="separation",outcome="ok",route="separation"}`: 1,
		`silica:modality_items_total{model_name="sep",route="separation"}`:                  1,
		`silica:model_kind{kind="separation",model_name="sep"}`:                             1,
	} {
		if v := metricValue(t, m, sel); v < min {
			t.Errorf("%s = %v, want at least %v", sel, v, min)
		}
	}
	if v := metricValue(t, m, `silica:modality_audio_seconds_total{direction="out",model_name="sep"}`); v <= 0 {
		t.Errorf("no audio out: %v", v)
	}
	if v := metricValue(t, m, `silica:modality_request_duration_seconds_count{kind="separation",route="separation"}`); v != 1 {
		t.Errorf("histogram count = %v", v)
	}
}

func TestSeparationCapabilitiesAreListed(t *testing.T) {
	e := newModalEnv(t, nil, nil, 0)
	sendSeparation(t, e, wavBytes(100), nil, formField{"model", "sep"})
	_, out := e.get("/v1/models")
	var list struct {
		Data []struct {
			ID     string
			Silica struct {
				Kind         string
				Capabilities wire.Capabilities
			}
		}
	}
	if err := json.Unmarshal(out, &list); err != nil {
		t.Fatal(err)
	}
	for _, m := range list.Data {
		if m.ID == "sep" {
			c := m.Silica.Capabilities.Separation
			if m.Silica.Kind != "separation" || c == nil || c.Speakers != 2 || c.SampleRate != 16000 {
				t.Fatalf("%+v", m)
			}
			return
		}
	}
	t.Fatalf("sep is not listed: %s", out)
}
