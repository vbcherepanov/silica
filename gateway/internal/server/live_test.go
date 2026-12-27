package server_test

import (
	"encoding/json"
	"fmt"
	"net/http"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/vbcherepanov/silica/gateway/internal/config"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/live"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

// stream sends PCM in frames of 85 ms like the Cicada client.
func (c *liveConn) stream(pcm []byte) {
	c.t.Helper()
	const frame = 85 * liveBytesPerMS
	for len(pcm) > 0 {
		n := min(frame, len(pcm))
		c.sendPCM(pcm[:n])
		pcm = pcm[n:]
	}
}

func joinDeltas(evs []liveEvent) string {
	var b strings.Builder
	for _, ev := range evs {
		if ev.Type == live.TypeDelta {
			b.WriteString(ev.Delta)
		}
	}
	return b.String()
}

func (e *liveEnv) liveOps(id string, n int) []enginetest.LiveOp {
	e.t.Helper()
	var ops []enginetest.LiveOp
	waitFor(e.t, fmt.Sprintf("%d live ops on %s", n, id), func() bool {
		ops = e.engine(id).LiveOps()
		return len(ops) >= n
	})
	return ops
}

func (e *liveEnv) metric(prefix string) float64 {
	e.t.Helper()
	_, body := e.get("/metrics")
	for _, line := range strings.Split(string(body), "\n") {
		if strings.HasPrefix(line, prefix+" ") {
			v, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimPrefix(line, prefix)), 64)
			if err != nil {
				e.t.Fatalf("%q: %v", line, err)
			}
			return v
		}
	}
	return 0
}

func (e *liveEnv) waitUnleased(id string) {
	e.t.Helper()
	waitFor(e.t, id+" to have no lease", func() bool { return e.leased(id) == 0 })
}

func (e *liveEnv) waitSessions(model string, n int) {
	e.t.Helper()
	waitFor(e.t, fmt.Sprintf("%d live sessions on %s", n, model), func() bool {
		return jget(e.t, e.modelJSON(model), "live_sessions") == float64(n)
	})
}

// modelJSON is the admin view of one model.
func (e *liveEnv) modelJSON(id string) []byte {
	e.t.Helper()
	_, body := e.get("/admin/api/models")
	var list struct {
		Models []json.RawMessage `json:"models"`
	}
	if err := json.Unmarshal(body, &list); err != nil {
		e.t.Fatalf("%v: %s", err, body)
	}
	for _, m := range list.Models {
		if jget(e.t, m, "id") == id {
			return m
		}
	}
	e.t.Fatalf("no model %s in %s", id, body)
	return nil
}

func TestLiveHappyPath(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	created := c.next()
	if created.Type != live.TypeSessionCreated || created.Session.Model != modelLive || created.Session.SampleRate != liveRate ||
		created.Session.Language != "en" || created.Session.DelayMS != 1120 || !created.Session.Incremental || created.Session.ID == "" {
		t.Fatalf("%+v", created)
	}
	c.sendPCM(tone(480))
	first := c.next()
	if first.Type != live.TypeDelta || first.Delta != "heard" || first.ItemID != "turn_0" || first.ContentIndex != 0 {
		t.Fatalf("the first delta comes before the commit: %+v", first)
	}
	c.commit()
	evs := c.until(live.TypeCompleted)
	if evs[0].Type != live.TypeCommitted || evs[0].ItemID != "turn_0" {
		t.Fatalf("committed comes first: %+v", evs)
	}
	done := evs[len(evs)-1]
	if done.ItemID != "turn_0" || done.Transcript != "heard 15360 bytes" || done.Language == nil || *done.Language != "en" || done.Duration != 0.48 || done.ContentIndex != 0 {
		t.Fatalf("%+v", done)
	}
	if got := first.Delta + joinDeltas(evs); got != done.Transcript {
		t.Fatalf("deltas %q, completed %q", got, done.Transcript)
	}
	ops := e.liveOps(modelLive, 3)
	if o := ops[0].Open; ops[0].Op != wire.OpTranscribeOpen || o.SampleRate != liveRate || o.Language == nil || *o.Language != "en" || o.DelayMS != nil {
		t.Fatalf("open: %+v", ops[0])
	}
	if ops[1].Op != wire.OpTranscribeAppend || ops[1].Seq != 0 || len(ops[1].Audio) != 480*liveBytesPerMS {
		t.Fatalf("append: %+v", ops[1])
	}
	if ops[2].Op != wire.OpTranscribeCommit || ops[2].Turn != 0 {
		t.Fatalf("commit: %+v", ops[2])
	}
}

func TestLiveWithoutSessionUpdate(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	c := e.dial("?model=live&language=de&delay_ms=320")
	c.sendPCM(tone(200))
	created := c.next()
	if created.Type != live.TypeSessionCreated || created.Session.Language != "de" || created.Session.DelayMS != 320 {
		t.Fatalf("the query is the default of the session: %+v", created)
	}
	c.commit()
	c.until(live.TypeCompleted)
	o := e.liveOps(modelLive, 1)[0].Open
	if o.Language == nil || *o.Language != "de" || o.DelayMS == nil || *o.DelayMS != 320 {
		t.Fatalf("%+v", o)
	}
}

func TestLiveSessionCreatedWaitsForTheUpdateOnlyBriefly(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	c := e.dial("")
	ev, err := c.tryNext(testWait)
	if err != nil || ev.Type != live.TypeSessionCreated || ev.Session.Language != "auto" || ev.Session.DelayMS != 1120 {
		t.Fatalf("a client that says nothing still gets session.created: %+v %v", ev, err)
	}
	c.update(8000, "")
	c.sendPCM(tone(100))
	c.commit()
	if ev := c.next(); ev.Type != live.TypeCommitted {
		t.Fatalf("a late session.update is ignored, not an error: %+v", ev)
	}
}

func TestLiveSessionUpdate(t *testing.T) {
	t.Run("delay and language", func(t *testing.T) {
		e := newLiveEnv(t, liveOpts{})
		c := e.dial("?model=live")
		c.sendText(`{"type":"session.update","session":{"sample_rate":16000,"language":"auto","model":"live","delay_ms":320}}`)
		if ev := c.next(); ev.Session.DelayMS != 320 || ev.Session.Language != "auto" {
			t.Fatalf("%+v", ev)
		}
	})
	t.Run("another model is refused, the model belongs to the query", func(t *testing.T) {
		e := newLiveEnv(t, liveOpts{})
		c := e.dial("?model=live")
		c.sendText(`{"type":"session.update","session":{"model":"livebatch"}}`)
		ev := c.next()
		if ev.Type != live.TypeError || ev.Code != "model_mismatch" || ev.Error.Code != "model_mismatch" || ev.Message == "" || ev.Error.Message != ev.Message {
			t.Fatalf("%+v", ev)
		}
		if st := c.closeStatus(); st != websocket.StatusPolicyViolation {
			t.Fatalf("close %d", st)
		}
	})
	t.Run("wrong sample rate", func(t *testing.T) {
		e := newLiveEnv(t, liveOpts{})
		c := e.dial("?model=live")
		c.update(8000, "en")
		ev := c.next()
		if ev.Type != live.TypeError || ev.Code != wire.CodeUnsupportedSampleRate || !strings.Contains(ev.Message, "16000") || ev.Error.Type != live.ErrTypeInvalidRequest {
			t.Fatalf("%+v", ev)
		}
		if st := c.closeStatus(); st != websocket.StatusPolicyViolation {
			t.Fatalf("close %d", st)
		}
	})
	t.Run("language the model cannot do", func(t *testing.T) {
		e := newLiveEnv(t, liveOpts{})
		c := e.dial("?model=live")
		c.update(liveRate, "ja")
		if ev := c.next(); ev.Code != wire.CodeUnsupportedLanguage {
			t.Fatalf("%+v", ev)
		}
	})
}

func TestLiveBase64AppendForm(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.appendB64(tone(300))
	c.commit()
	done := c.until(live.TypeCompleted)
	if got := done[len(done)-1].Transcript; got != "heard 9600 bytes" {
		t.Fatalf("%q", got)
	}
	c.sendText(`{"type":"input_audio_buffer.append","audio":"%%%"}`)
	if ev := c.next(); ev.Code != "invalid_audio" {
		t.Fatalf("%+v", ev)
	}
}

func TestLiveQueuedCommitsKeepTheirOrder(t *testing.T) {
	e := newLiveEnv(t, liveOpts{script: enginetest.LiveScript{CommitDelay: 40 * time.Millisecond}})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	for range 3 {
		c.sendPCM(tone(100))
		c.commit()
	}
	var committed, completed []string
	for len(completed) < 3 {
		ev := c.next()
		switch ev.Type {
		case live.TypeCommitted:
			committed = append(committed, ev.ItemID)
		case live.TypeCompleted:
			if len(committed) <= len(completed) {
				t.Fatalf("%s completed before it was committed", ev.ItemID)
			}
			if ev.Transcript != "heard 3200 bytes" {
				t.Fatalf("%+v", ev)
			}
			completed = append(completed, ev.ItemID)
		case live.TypeSessionCreated, live.TypeDelta:
		default:
			t.Fatalf("%+v", ev)
		}
	}
	if strings.Join(completed, ",") != "turn_0,turn_1,turn_2" || strings.Join(committed, ",") != "turn_0,turn_1,turn_2" {
		t.Fatalf("committed %v, completed %v", committed, completed)
	}
	var commits []uint64
	for _, o := range e.engine(modelLive).LiveOps() {
		if o.Op == wire.OpTranscribeCommit {
			commits = append(commits, o.Turn)
		}
	}
	if fmt.Sprint(commits) != "[0 1 2]" {
		t.Fatalf("the engine saw commits %v", commits)
	}
}

func TestLiveEmptyTurn(t *testing.T) {
	e := newLiveEnv(t, liveOpts{script: enginetest.LiveScript{CommitDelay: 100 * time.Millisecond}})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.commit()
	evs := c.until(live.TypeCompleted)
	last := evs[len(evs)-1]
	if evs[1].Type != live.TypeCommitted || last.Transcript != "" || last.Language != nil || last.Duration != 0 || last.ItemID != "turn_0" {
		t.Fatalf("an empty turn is committed and completed with no text: %+v", evs)
	}
	// An empty turn waits for the turns before it.
	c.sendPCM(tone(200))
	c.commit()
	c.commit()
	var done []string
	for len(done) < 2 {
		if ev := c.next(); ev.Type == live.TypeCompleted {
			done = append(done, ev.ItemID+":"+ev.Transcript)
		}
	}
	if done[0] != "turn_1:heard 6400 bytes" || done[1] != "turn_2:" {
		t.Fatalf("%v", done)
	}
	if n := e.engine(modelLive).LiveOpened(); n != 1 {
		t.Fatalf("%d engine sessions", n)
	}
	for _, o := range e.engine(modelLive).LiveOps() {
		if o.Op == wire.OpTranscribeCommit && o.Turn == 1 {
			t.Fatal("an empty turn was committed to the engine")
		}
	}
}

func TestLiveSilenceGate(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.stream(hush(3000))
	c.commit()
	evs := c.until(live.TypeCompleted)
	if got := evs[len(evs)-1]; got.Transcript != "" {
		t.Fatalf("%+v", got)
	}
	if ops := e.engine(modelLive).LiveOps(); len(ops) != 0 {
		t.Fatalf("silence reached the engine: %+v", ops)
	}
	// 990 ms of quiet, 300 ms of speech, 2010 ms of quiet: the engine gets the 300 ms before the speech, the
	// speech and 26 frames of 30 ms of hangover.
	c.stream(hush(990))
	c.stream(tone(300))
	c.stream(hush(2010))
	c.commit()
	evs = c.until(live.TypeCompleted)
	want := (300 + 300 + 26*30) * liveBytesPerMS
	if got := evs[len(evs)-1].Transcript; got != fmt.Sprintf("heard %d bytes", want) {
		t.Fatalf("%q, want %d bytes", got, want)
	}
}

func TestLiveAudioErrors(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	t.Run("odd byte count", func(t *testing.T) {
		c := e.dial("?model=live")
		c.update(liveRate, "en")
		c.sendPCM([]byte{1, 2, 3})
		ev := c.until(live.TypeError)
		if got := ev[len(ev)-1]; got.Code != "invalid_audio" || got.Error.Code != "invalid_audio" || got.Message == "" {
			t.Fatalf("%+v", got)
		}
		if st := c.closeStatus(); st != websocket.StatusInvalidFramePayloadData {
			t.Fatalf("close %d", st)
		}
	})
	t.Run("not JSON", func(t *testing.T) {
		c := e.dial("?model=live")
		c.sendText("{nope")
		if ev := c.until(live.TypeError); ev[len(ev)-1].Code != "invalid_message" {
			t.Fatalf("%+v", ev)
		}
	})
	t.Run("a message above the read limit", func(t *testing.T) {
		c := e.dial("?model=live")
		c.sendPCM(make([]byte, int(live.ReadLimit(&wire.LiveCaps{SampleRate: liveRate, MaxPendingSeconds: 2}))+2))
		if st := c.closeStatus(); st != websocket.StatusMessageTooBig {
			t.Fatalf("close %d", st)
		}
	})
}

func TestLiveRefusalsBeforeTheUpgrade(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	for name, tc := range map[string]struct {
		query  string
		status int
		code   string
	}{
		"unknown model":            {"?model=nope", 404, "model_not_found"},
		"model without live":       {"?model=plain", 400, "model_not_live"},
		"model of another kind":    {"?model=chat", 400, "unsupported_modality"},
		"delay of a model with no": {"?model=livebatch&delay_ms=320", 400, "unsupported_feature"},
		"delay it does not offer":  {"?model=live&delay_ms=500", 400, "unsupported_feature"},
		"delay that is no number":  {"?model=live&delay_ms=soon", 400, ""},
		"language it cannot do":    {"?model=live&language=ja", 400, "unsupported_language"},
		"language that is no code": {"?language=../x", 400, ""},
	} {
		t.Run(name, func(t *testing.T) {
			c, resp, body := e.dialRaw(tc.query, nil)
			if c != nil {
				t.Fatal("the socket was opened")
			}
			if resp == nil || resp.StatusCode != tc.status || (tc.code != "" && errCode(t, body) != tc.code) {
				t.Fatalf("%v %s", resp, body)
			}
			if resp.Header.Get("Content-Type") != "application/json" {
				t.Fatalf("not the gateway's error format: %v", resp.Header)
			}
		})
	}
	t.Run("a plain GET is told to upgrade", func(t *testing.T) {
		resp, body := e.get(livePath)
		if resp.StatusCode != 426 || errCode(t, body) != "upgrade_required" {
			t.Fatalf("%d %s", resp.StatusCode, body)
		}
	})
	if n := e.engine(modelLive).LiveOpened(); n != 0 {
		t.Fatalf("a refused request opened %d engine sessions", n)
	}
	e.waitSessions(modelLive, 0)
}

func TestLiveAuth(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	other := e.mkToken(`{"label":"plain-only","models":["plain"]}`)
	all := e.mkToken(`{"label":"all"}`)
	check := func(name, query string, h http.Header, status int, code string) {
		t.Helper()
		c, resp, body := e.dialRaw(query, h)
		if c != nil {
			c.c.CloseNow()
		}
		if status == 101 {
			if c == nil {
				t.Fatalf("%s: refused: %v %s", name, resp, body)
			}
			return
		}
		if c != nil || resp.StatusCode != status || errCode(t, body) != code {
			t.Fatalf("%s: %v %s", name, resp, body)
		}
	}
	auth := func(secret string) http.Header { return http.Header{"Authorization": {"Bearer " + secret}} }
	check("no token", "?model=live", nil, 401, "invalid_api_key")
	check("wrong token", "?model=live", auth("sk-silica-nope"), 401, "invalid_api_key")
	check("token of other models", "?model=live", auth(other.secret), 403, "model_not_allowed")
	check("token of models without live, model chosen by the gateway", "", auth(other.secret), 400, "model_not_live")
	check("token that may", "?model=live", auth(all.secret), 101, "")
	t.Run("the key is not taken from the URL", func(*testing.T) {
		check("query key", "?model=live&api_key="+all.secret, nil, 401, "invalid_api_key")
	})
}

func TestLiveOrigin(t *testing.T) {
	e := newLiveEnv(t, liveOpts{cfg: func(c *config.Config) { c.Server.AllowedHosts = []string{"app.example"} }})
	refuse := func(origin string) {
		t.Helper()
		c, resp, body := e.dialRaw("?model=live", http.Header{"Origin": {origin}})
		if c != nil || resp == nil || resp.StatusCode != 403 || errCode(t, body) != "origin_not_allowed" {
			t.Fatalf("%s: %v %s", origin, resp, body)
		}
	}
	allow := func(origin string) {
		t.Helper()
		c, resp, body := e.dialRaw("?model=live", http.Header{"Origin": {origin}})
		if c == nil {
			t.Fatalf("%s: %v %s", origin, resp, body)
		}
		c.c.CloseNow()
	}
	refuse("http://evil.example")
	refuse("https://localhost:3000")
	refuse("null")
	allow(e.ts.URL)
	allow("http://app.example")
	allow("https://app.example:8443")
	if n := e.engine(modelLive).LiveOpened(); n != 0 {
		t.Fatalf("%d", n)
	}
}

func TestLiveModelChoice(t *testing.T) {
	t.Run("a ready streaming model is preferred", func(t *testing.T) {
		e := newLiveEnv(t, liveOpts{ids: []string{modelBatch, modelPlain, modelLive}})
		e.dial("?model=livebatch")
		e.dial("?model=live")
		c := e.dial("")
		if ev := c.next(); ev.Session.Model != modelLive || !ev.Session.Incremental {
			t.Fatalf("%+v", ev)
		}
	})
	t.Run("a ready model wins over one that is not loaded", func(t *testing.T) {
		e := newLiveEnv(t, liveOpts{ids: []string{modelLive, modelBatch}})
		e.dial("?model=livebatch")
		c := e.dial("")
		if ev := c.next(); ev.Session.Model != modelBatch {
			t.Fatalf("%+v", ev)
		}
		if n := e.fake.Starts(modelLive); n != 0 {
			t.Fatalf("the other model was started %d times", n)
		}
	})
	t.Run("a model that re-transcribes serves when nothing streams", func(t *testing.T) {
		e := newLiveEnv(t, liveOpts{ids: []string{modelBatch, modelPlain}})
		c := e.dial("")
		ev := c.next()
		if ev.Session.Model != modelBatch || ev.Session.Incremental || ev.Session.DelayMS != 1500 {
			t.Fatalf("%+v", ev)
		}
	})
	t.Run("a model known to have no live support is never chosen", func(t *testing.T) {
		e := newLiveEnv(t, liveOpts{ids: []string{modelPlain, modelBatch}})
		if c, resp, body := e.dialRaw("?model=plain", nil); c != nil || resp.StatusCode != 400 {
			t.Fatalf("%v %s", resp, body)
		}
		c := e.dial("")
		if ev := c.next(); ev.Session.Model != modelBatch {
			t.Fatalf("%+v", ev)
		}
	})
}

func TestLiveLeasePerActivePeriod(t *testing.T) {
	e := newLiveEnv(t, liveOpts{timing: live.Timing{QuietPeriod: 40 * time.Millisecond}})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	e.waitUnleased(modelLive)
	if n := e.engine(modelLive).LiveOpened(); n != 0 {
		t.Fatalf("a connection that says nothing opened %d engine sessions", n)
	}
	c.sendPCM(tone(200))
	waitFor(t, "the lease to be taken at the first audio", func() bool { return e.leased(modelLive) == 1 })
	c.commit()
	c.until(live.TypeCompleted)
	e.waitUnleased(modelLive)
	waitFor(t, "the engine session to be closed", func() bool { return e.engine(modelLive).LiveActive() == 0 })
	ops := e.engine(modelLive).LiveOps()
	if last := ops[len(ops)-1]; last.Op != wire.OpTranscribeClose {
		t.Fatalf("the session ends with transcribe_close: %+v", last)
	}
	e.waitSessions(modelLive, 1)
	c.sendPCM(tone(200))
	c.commit()
	done := c.until(live.TypeCompleted)
	if got := done[len(done)-1]; got.ItemID != "turn_1" || got.Transcript != "heard 6400 bytes" {
		t.Fatalf("a new engine session takes the next speech: %+v", got)
	}
	if n := e.engine(modelLive).LiveOpened(); n != 2 {
		t.Fatalf("%d engine sessions", n)
	}
	e.waitUnleased(modelLive)
}

func TestLiveModelGoneBetweenTurns(t *testing.T) {
	e := newLiveEnv(t, liveOpts{timing: live.Timing{QuietPeriod: 30 * time.Millisecond}})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.sendPCM(tone(200))
	c.commit()
	c.until(live.TypeCompleted)
	e.waitUnleased(modelLive)
	if err := e.srv.Manager.Unload(modelLive, false); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the model to unload", func() bool { return e.srv.Manager.Names()[modelLive].State == models.StateUnloaded })
	c.sendPCM(tone(200))
	c.commit()
	done := c.until(live.TypeCompleted)
	if got := done[len(done)-1]; got.ItemID != "turn_1" || got.Transcript != "heard 6400 bytes" {
		t.Fatalf("%+v", got)
	}
	if n := e.fake.Starts(modelLive); n != 2 {
		t.Fatalf("the model was started %d times", n)
	}
}

func TestLiveEngineCrashWhileIdleIsTransparent(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.sendPCM(tone(200))
	c.commit()
	c.until(live.TypeCompleted)
	e.engine(modelLive).Crash()
	c.sendPCM(tone(200))
	c.commit()
	done := c.until(live.TypeCompleted)
	if got := done[len(done)-1]; got.ItemID != "turn_1" {
		t.Fatalf("%+v", got)
	}
	if n := e.fake.Starts(modelLive); n != 2 {
		t.Fatalf("%d starts", n)
	}
}

func TestLiveDrainingModelGivesTheLeaseBack(t *testing.T) {
	e := newLiveEnv(t, liveOpts{timing: live.Timing{QuietPeriod: time.Hour}})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.sendPCM(tone(200))
	c.commit()
	c.until(live.TypeCompleted)
	if e.leased(modelLive) != 1 {
		t.Fatal("the session keeps the model between turns for the quiet period")
	}
	if err := e.srv.Manager.Unload(modelLive, false); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the draining model to stop", func() bool { return e.srv.Manager.Names()[modelLive].State == models.StateUnloaded })
	c.sendPCM(tone(200))
	c.commit()
	done := c.until(live.TypeCompleted)
	if got := done[len(done)-1]; got.ItemID != "turn_1" || got.Transcript != "heard 6400 bytes" {
		t.Fatalf("%+v", got)
	}
	if n := e.fake.Starts(modelLive); n != 2 {
		t.Fatalf("%d starts", n)
	}
}

func TestLiveDrainWaitsForTheTurnInFlight(t *testing.T) {
	e := newLiveEnv(t, liveOpts{script: enginetest.LiveScript{CommitDelay: 250 * time.Millisecond}, timing: live.Timing{QuietPeriod: time.Hour}})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.sendPCM(tone(200))
	c.commit()
	c.until(live.TypeCommitted)
	if err := e.srv.Manager.Unload(modelLive, false); err != nil {
		t.Fatal(err)
	}
	done := c.until(live.TypeCompleted)
	if got := done[len(done)-1]; got.Transcript != "heard 6400 bytes" {
		t.Fatalf("the turn in flight finishes before the model stops: %+v", got)
	}
	waitFor(t, "the model to stop after the turn", func() bool { return e.srv.Manager.Names()[modelLive].State == models.StateUnloaded })
}

func TestLiveBacklogOverflowWhileTheModelReloads(t *testing.T) {
	e := newLiveEnv(t, liveOpts{timing: live.Timing{QuietPeriod: 30 * time.Millisecond}, loadDelay: 300 * time.Millisecond})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	e.waitUnleased(modelLive)
	if err := e.srv.Manager.Unload(modelLive, false); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the model to unload", func() bool { return e.srv.Manager.Names()[modelLive].State == models.StateUnloaded })
	c.stream(tone(2600)) // the model takes 2 s of pending audio and needs 300 ms to load
	ev := c.next()
	if ev.Type != live.TypeError || ev.Code != wire.CodeLiveBacklogExceeded || ev.Error.Type != live.ErrTypeRateLimit {
		t.Fatalf("%+v", ev)
	}
	if st := c.closeStatus(); st != websocket.StatusTryAgainLater {
		t.Fatalf("close %d", st)
	}
	e.waitUnleased(modelLive)
	if got := e.metric(`silica:live_errors_total{code="live_backlog_exceeded"}`); got != 1 {
		t.Fatalf("errors by code: %v", got)
	}
}

func TestLiveAudioWaitsForTheModelToReload(t *testing.T) {
	e := newLiveEnv(t, liveOpts{timing: live.Timing{QuietPeriod: 30 * time.Millisecond}, loadDelay: 200 * time.Millisecond})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	e.waitUnleased(modelLive)
	if err := e.srv.Manager.Unload(modelLive, false); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the model to unload", func() bool { return e.srv.Manager.Names()[modelLive].State == models.StateUnloaded })
	c.sendPCM(tone(500))
	c.commit()
	done := c.until(live.TypeCompleted)
	if got := done[len(done)-1]; got.Transcript != "heard 16000 bytes" {
		t.Fatalf("audio that arrived during the reload is not lost: %+v", got)
	}
}

func TestLiveEngineFailureMidTurn(t *testing.T) {
	fail := func(op string, _ int) *wire.ErrorEvent {
		if op == wire.OpTranscribeCommit {
			return &wire.ErrorEvent{Code: wire.CodeInternal, Status: 500, Message: "the model failed"}
		}
		return nil
	}
	e := newLiveEnv(t, liveOpts{script: enginetest.LiveScript{Fail: fail}})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.sendPCM(tone(200))
	c.commit()
	evs := c.until(live.TypeError)
	got := evs[len(evs)-1]
	if got.Code != wire.CodeInternal || got.Message != "the model failed" || got.Error.Type != live.ErrTypeServer {
		t.Fatalf("%+v", got)
	}
	if st := c.closeStatus(); st != websocket.StatusInternalError {
		t.Fatalf("close %d", st)
	}
	e.waitUnleased(modelLive)
	e.waitSessions(modelLive, 0)
	_, body := e.get("/admin/api/requests")
	want(t, body, "requests.0.route", "transcription_live")
	want(t, body, "requests.0.state", "error")
}

func TestLiveEngineOverloadedAtOpen(t *testing.T) {
	e := newLiveEnv(t, liveOpts{script: enginetest.LiveScript{Fail: func(op string, _ int) *wire.ErrorEvent {
		if op == wire.OpTranscribeOpen {
			return &wire.ErrorEvent{Code: wire.CodeOverloaded, Status: 503, Message: "all sessions are open"}
		}
		return nil
	}}})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.sendPCM(tone(200))
	ev := c.until(live.TypeError)
	if got := ev[len(ev)-1]; got.Code != wire.CodeOverloaded {
		t.Fatalf("%+v", got)
	}
	if st := c.closeStatus(); st != websocket.StatusTryAgainLater {
		t.Fatalf("close %d", st)
	}
}

func TestLiveEngineCrashMidTurn(t *testing.T) {
	e := newLiveEnv(t, liveOpts{script: enginetest.LiveScript{CommitDelay: 500 * time.Millisecond}})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.sendPCM(tone(200))
	c.commit()
	c.until(live.TypeCommitted)
	e.engine(modelLive).Crash()
	ev := c.until(live.TypeError)
	if got := ev[len(ev)-1]; got.Code != live.CodeEngineUnavailable || got.Error.Type != live.ErrTypeServer {
		t.Fatalf("%+v", got)
	}
	if st := c.closeStatus(); st != websocket.StatusInternalError {
		t.Fatalf("close %d", st)
	}
}

func TestLiveShutdownClosesSessions(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.sendPCM(tone(200))
	c.next()
	e.srv.BeginShutdown()
	ev := c.until(live.TypeError)
	if got := ev[len(ev)-1]; got.Code != live.CodeShuttingDown {
		t.Fatalf("%+v", got)
	}
	if st := c.closeStatus(); st != websocket.StatusGoingAway {
		t.Fatalf("close %d", st)
	}
	e.waitUnleased(modelLive)
	e.waitSessions(modelLive, 0)
}

func TestLiveFinishFlushesPendingTurns(t *testing.T) {
	e := newLiveEnv(t, liveOpts{script: enginetest.LiveScript{CommitDelay: 150 * time.Millisecond}})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.sendPCM(tone(200))
	c.commit()
	c.commit()
	c.sendText(`{"type":"session.finish"}`)
	var done []string
	for len(done) < 2 {
		if ev := c.next(); ev.Type == live.TypeCompleted {
			done = append(done, ev.ItemID)
		}
	}
	if st := c.closeStatus(); st != websocket.StatusNormalClosure {
		t.Fatalf("close %d", st)
	}
	e.waitUnleased(modelLive)
	e.waitSessions(modelLive, 0)
	_, body := e.get("/admin/api/requests")
	want(t, body, "requests.0.state", "done")
	want(t, body, "requests.0.items", 2)
}

func TestLiveCloseFrameEndsTheSession(t *testing.T) {
	e := newLiveEnv(t, liveOpts{script: enginetest.LiveScript{CommitDelay: time.Second}})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.sendPCM(tone(200))
	c.commit()
	c.until(live.TypeCommitted)
	c.closeClean()
	e.waitUnleased(modelLive)
	e.waitSessions(modelLive, 0)
	waitFor(t, "the engine session to be cancelled", func() bool { return e.engine(modelLive).LiveActive() == 0 })
}

func TestLiveIgnoredEvents(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	c.sendText(`{"type":"input_audio_buffer.clear"}`)
	c.sendText(`{"type":"response.create"}`)
	c.sendText(`{"type":"session.update","session":{"language":"de"}}`)
	c.sendPCM(tone(200))
	c.commit()
	for _, ev := range c.until(live.TypeCompleted) {
		if ev.Type == live.TypeError {
			t.Fatalf("%+v", ev)
		}
	}
	if got := e.metric(`silica:live_ignored_events_total{kind="input_audio_buffer.clear"}`); got != 1 {
		t.Fatalf("clear: %v", got)
	}
	if got := e.metric(`silica:live_ignored_events_total{kind="unknown"}`); got != 1 {
		t.Fatalf("unknown: %v", got)
	}
	if got := e.metric(`silica:live_ignored_events_total{kind="session.update"}`); got != 1 {
		t.Fatalf("late update: %v", got)
	}
}

func TestLiveLimits(t *testing.T) {
	t.Run("sessions per model", func(t *testing.T) {
		e := newLiveEnv(t, liveOpts{})
		a := e.dial("?model=live")
		e.dial("?model=live")
		c, resp, body := e.dialRaw("?model=live", nil)
		if c != nil || resp.StatusCode != 429 || errCode(t, body) != "overloaded" {
			t.Fatalf("%v %s", resp, body)
		}
		a.closeClean()
		e.waitSessions(modelLive, 1)
		e.dial("?model=live")
	})
	t.Run("a live socket does not hold the parallel slot of its token", func(t *testing.T) {
		e := newLiveEnv(t, liveOpts{})
		tok := e.mkToken(`{"label":"meeting","max_parallel":1}`)
		hdr := http.Header{"Authorization": {"Bearer " + tok.secret}}
		first, resp, body := e.dialRaw("?model=live", hdr)
		if first == nil {
			t.Fatalf("%v %s", resp, body)
		}
		if resp, body := e.get("/v1/models", bearer(tok.secret)); resp.StatusCode != 200 {
			t.Fatalf("the socket starves the token's other calls: %d %s", resp.StatusCode, body)
		}
		second, resp, body := e.dialRaw("?model=live", hdr)
		if second != nil || resp.StatusCode != 429 || errCode(t, body) != "too_many_parallel_requests" {
			t.Fatalf("live sessions have their own limit, the token's max_parallel: %v %s", resp, body)
		}
		first.closeClean()
		e.waitSessions(modelLive, 0)
		third, resp, body := e.dialRaw("?model=live", hdr)
		if third == nil {
			t.Fatalf("%v %s", resp, body)
		}
	})
}

func TestLiveKeepalive(t *testing.T) {
	timing := live.Timing{PingInterval: 20 * time.Second, PongTimeout: 10 * time.Second}
	t.Run("a client that answers stays", func(t *testing.T) {
		clk := newFakeClock()
		e := newLiveEnv(t, liveOpts{clock: clk, timing: timing})
		c := e.dial("?model=live")
		c.update(liveRate, "en")
		c.next()
		events := make(chan liveEvent, 8)
		go func() {
			for {
				ev, err := c.tryNext(testWait)
				if err != nil {
					close(events)
					return
				}
				events <- ev
			}
		}()
		for range 3 {
			clk.waitTimer(t, timing.PingInterval)
			clk.Advance(timing.PingInterval)
			clk.waitTimer(t, timing.PingInterval) // the next ping is scheduled once the pong came
		}
		c.sendPCM(tone(200))
		c.commit()
		for ev := range events {
			if ev.Type == live.TypeCompleted {
				return
			}
		}
		t.Fatal("the session ended")
	})
	t.Run("a client that does not answer is dropped", func(t *testing.T) {
		clk := newFakeClock()
		e := newLiveEnv(t, liveOpts{clock: clk, timing: timing})
		e.dial("?model=live")
		e.waitSessions(modelLive, 1)
		clk.waitTimer(t, timing.PingInterval)
		clk.Advance(timing.PingInterval)
		clk.waitTimer(t, timing.PongTimeout)
		clk.Advance(timing.PongTimeout)
		e.waitSessions(modelLive, 0)
		e.waitUnleased(modelLive)
		if got := e.metric(`silica:live_errors_total{code="peer_timeout"}`); got != 1 {
			t.Fatalf("peer_timeout: %v", got)
		}
	})
}

func (f *fakeClock) waitTimer(t *testing.T, d time.Duration) {
	t.Helper()
	waitFor(t, fmt.Sprintf("a timer of %v", d), func() bool {
		f.mu.Lock()
		defer f.mu.Unlock()
		for _, tm := range f.timers {
			if !tm.done && tm.at.Equal(f.now.Add(d)) {
				return true
			}
		}
		return false
	})
}

func TestLiveSocketOutlivesTheWriteTimeout(t *testing.T) {
	e := newLiveEnv(t, liveOpts{cfg: func(c *config.Config) { c.Server.WriteTimeout = 150 * time.Millisecond }})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	time.Sleep(500 * time.Millisecond)
	c.sendPCM(tone(200))
	c.commit()
	if done := c.until(live.TypeCompleted); done[len(done)-1].Transcript != "heard 6400 bytes" {
		t.Fatalf("%+v", done)
	}
}

func TestLiveJournalAndMetrics(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	e.waitSessions(modelLive, 1)
	view := e.modelJSON(modelLive)
	want(t, view, "modality.asr.live.incremental", true)
	want(t, view, "modality.asr.live.max_sessions", 2)
	if got := e.metric(`silica:live_sessions{model_name="live"}`); got != 1 {
		t.Fatalf("gauge: %v", got)
	}
	c.stream(hush(500))
	c.stream(tone(1000))
	c.commit()
	c.until(live.TypeCompleted)
	c.sendText(`{"type":"session.finish"}`)
	c.closeStatus()
	e.waitSessions(modelLive, 0)
	waitFor(t, "the journal entry", func() bool {
		_, body := e.get("/admin/api/requests")
		return jget(t, body, "requests.0.state") == "done"
	})
	_, body := e.get("/admin/api/requests")
	want(t, body, "requests.0.route", "transcription_live")
	want(t, body, "requests.0.model", modelLive)
	want(t, body, "requests.0.modality", "asr")
	want(t, body, "requests.0.stream", true)
	want(t, body, "requests.0.items", 1)
	if v, _ := jget(t, body, "requests.0.audio_in_seconds").(float64); v < 1.0 {
		t.Fatalf("audio seconds %v", v)
	}
	if got := e.metric(`silica:live_turns_total{model_name="live"}`); got != 1 {
		t.Fatalf("turns: %v", got)
	}
	if got := e.metric(`silica:live_sessions{model_name="live"}`); got != 0 {
		t.Fatalf("gauge after the end: %v", got)
	}
	if got := e.metric(`silica:live_audio_seconds_total{direction="received",model_name="live"}`); got < 1.5 {
		t.Fatalf("received: %v", got)
	}
	if got, recv := e.metric(`silica:live_audio_seconds_total{direction="forwarded",model_name="live"}`), e.metric(`silica:live_audio_seconds_total{direction="received",model_name="live"}`); got <= 0 || got > recv {
		t.Fatalf("forwarded %v of %v", got, recv)
	}
	if got := e.metric(`silica:live_commit_latency_seconds_count{model_name="live"}`); got != 1 {
		t.Fatalf("latency samples: %v", got)
	}
	if got := e.metric(`silica:modality_requests_total{kind="asr",outcome="ok",route="transcription_live"}`); got != 1 {
		t.Fatalf("modality requests: %v", got)
	}
}

func TestLiveLeavesNoGoroutines(t *testing.T) {
	before := runtime.NumGoroutine()
	t.Run("scenario", func(t *testing.T) {
		e := newLiveEnv(t, liveOpts{timing: live.Timing{QuietPeriod: 30 * time.Millisecond}})
		for range 3 {
			c := e.dial("?model=live")
			c.update(liveRate, "en")
			c.sendPCM(tone(300))
			c.commit()
			c.until(live.TypeCompleted)
			c.closeClean()
		}
		bad := e.dial("?model=live")
		bad.sendPCM([]byte{1})
		bad.closeStatus()
		e.waitSessions(modelLive, 0)
		e.waitUnleased(modelLive)
	})
	http.DefaultClient.CloseIdleConnections()
	deadline := time.Now().Add(testWait)
	for runtime.NumGoroutine() > before {
		if time.Now().After(deadline) {
			buf := make([]byte, 1<<16)
			t.Fatalf("goroutines: %d before, %d after\n%s", before, runtime.NumGoroutine(), buf[:runtime.Stack(buf, true)])
		}
		time.Sleep(20 * time.Millisecond)
	}
}
