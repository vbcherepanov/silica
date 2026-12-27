package server_test

import (
	"strings"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/live"
	"github.com/vbcherepanov/silica/gateway/internal/models"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const (
	suspendQuiet = 5 * time.Second
	suspendDrain = time.Second
	// partOne and partTwo are what the fake engine says of 200 ms and 100 ms of audio.
	partOne = "heard 6400 bytes"
	partTwo = "heard 3200 bytes"
)

func suspendEnv(t *testing.T) (*liveEnv, *fakeClock) {
	t.Helper()
	clk := newFakeClock()
	e := newLiveEnv(t, liveOpts{clock: clk, timing: live.Timing{QuietPeriod: suspendQuiet, DrainQuiet: suspendDrain}})
	return e, clk
}

// deltasUntil reads events until the deltas of the turn add up to want; it fails on any other event.
func (c *liveConn) deltasUntil(want string) {
	c.t.Helper()
	var got strings.Builder
	for got.String() != want {
		ev := c.next()
		if ev.Type != live.TypeDelta {
			c.t.Fatalf("event %+v while waiting for the deltas %q (have %q)", ev, want, got.String())
		}
		got.WriteString(ev.Delta)
		if !strings.HasPrefix(want, got.String()) {
			c.t.Fatalf("deltas %q are not a prefix of %q", got.String(), want)
		}
	}
}

// goQuiet makes the session see d of quiet and waits until the engine session of the model is gone.
func (e *liveEnv) goQuiet(clk *fakeClock, d time.Duration) {
	e.t.Helper()
	clk.waitTimer(e.t, d)
	clk.Advance(d)
	e.waitUnleased(modelLive)
	waitFor(e.t, "the engine session to close", func() bool { return e.engine(modelLive).LiveActive() == 0 })
}

func TestLiveOpenTurnSuspendsWhenQuietAndResumes(t *testing.T) {
	e, clk := suspendEnv(t)
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	c.sendPCM(tone(200))
	waitFor(t, "the audio to reach the engine", func() bool { return len(e.engine(modelLive).LiveOps()) >= 2 })
	e.goQuiet(clk, suspendQuiet)
	c.deltasUntil(partOne)
	opened := e.engine(modelLive).LiveOpened()
	c.sendPCM(tone(100))
	c.deltasUntil(" heard") // the rest of the part follows the commit
	c.commit()
	events := c.until(live.TypeCompleted)
	done := events[len(events)-1]
	if done.ItemID != "turn_0" || done.Transcript != partOne+" "+partTwo {
		t.Fatalf("the parts are stitched with one space: %+v", done)
	}
	if done.Duration < 0.29 || done.Duration > 0.31 {
		t.Fatalf("the duration adds up: %v", done.Duration)
	}
	if n := e.engine(modelLive).LiveOpened(); n != opened+1 {
		t.Fatalf("speech after the suspension opens one more engine session: %d -> %d", opened, n)
	}
	e.goQuiet(clk, suspendQuiet)
}

func TestLiveCommitWhileSuspendedCompletesAtOnce(t *testing.T) {
	e, clk := suspendEnv(t)
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	c.sendPCM(tone(200))
	waitFor(t, "the audio to reach the engine", func() bool { return len(e.engine(modelLive).LiveOps()) >= 2 })
	e.goQuiet(clk, suspendQuiet)
	c.deltasUntil(partOne)
	before := e.engine(modelLive).LiveOpened()
	c.commit()
	events := c.until(live.TypeCompleted)
	if got := events[len(events)-2]; got.Type != live.TypeCommitted {
		t.Fatalf("committed comes first: %+v", events)
	}
	if done := events[len(events)-1]; done.Transcript != partOne || done.ItemID != "turn_0" || done.Duration < 0.19 || done.Duration > 0.21 {
		t.Fatalf("the stored text completes the turn: %+v", done)
	}
	if n := e.engine(modelLive).LiveOpened(); n != before || e.leased(modelLive) != 0 {
		t.Fatalf("the commit of a suspended turn does not touch the model: %d sessions, %d leases", n, e.leased(modelLive))
	}
}

func TestLiveModelUnloadsBetweenTheParts(t *testing.T) {
	e, clk := suspendEnv(t)
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	c.sendPCM(tone(200))
	waitFor(t, "the audio to reach the engine", func() bool { return len(e.engine(modelLive).LiveOps()) >= 2 })
	e.goQuiet(clk, suspendQuiet)
	c.deltasUntil(partOne)
	if err := e.srv.Manager.Unload(modelLive, false); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the model to unload", func() bool { return e.srv.Manager.Names()[modelLive].State == models.StateUnloaded })
	c.sendPCM(tone(100))
	c.deltasUntil(" heard") // the rest of the part follows the commit
	c.commit()
	events := c.until(live.TypeCompleted)
	if done := events[len(events)-1]; done.Transcript != partOne+" "+partTwo {
		t.Fatalf("%+v", done)
	}
	if n := e.fake.Starts(modelLive); n != 2 {
		t.Fatalf("the model started %d times", n)
	}
}

func TestLiveSilentOpenTurnDoesNotBlockADrain(t *testing.T) {
	e, clk := suspendEnv(t)
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	c.sendPCM(tone(200))
	waitFor(t, "the audio to reach the engine", func() bool { return len(e.engine(modelLive).LiveOps()) >= 2 })
	unloaded := make(chan error, 1)
	go func() { unloaded <- e.srv.Manager.Unload(modelLive, false) }()
	// the drain shortens the quiet period of the open turn from QuietPeriod to DrainQuiet
	clk.waitTimer(t, suspendDrain)
	clk.Advance(suspendDrain)
	waitFor(t, "the draining model to stop", func() bool { return e.srv.Manager.Names()[modelLive].State == models.StateUnloaded })
	if err := <-unloaded; err != nil {
		t.Fatal(err)
	}
	c.deltasUntil(partOne)
	c.sendPCM(tone(100))
	c.deltasUntil(" heard") // the rest of the part follows the commit
	c.commit()
	events := c.until(live.TypeCompleted)
	if done := events[len(events)-1]; done.Transcript != partOne+" "+partTwo {
		t.Fatalf("%+v", done)
	}
}

func TestLiveCommitWhilePartIsClosing(t *testing.T) {
	clk := newFakeClock()
	e := newLiveEnv(t, liveOpts{
		clock: clk, timing: live.Timing{QuietPeriod: suspendQuiet, DrainQuiet: suspendDrain},
		script: enginetest.LiveScript{CommitDelay: 150 * time.Millisecond},
	})
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	c.sendPCM(tone(200))
	waitFor(t, "the audio to reach the engine", func() bool { return len(e.engine(modelLive).LiveOps()) >= 2 })
	clk.waitTimer(t, suspendQuiet)
	clk.Advance(suspendQuiet)
	waitFor(t, "the part commit", func() bool {
		for _, o := range e.engine(modelLive).LiveOps() {
			if o.Op == wire.OpTranscribeCommit {
				return true
			}
		}
		return false
	})
	c.commit()
	events := c.until(live.TypeCompleted)
	if done := events[len(events)-1]; done.Transcript != partOne || done.ItemID != "turn_0" {
		t.Fatalf("the commit completes with the part that was being closed: %+v", done)
	}
	e.goQuiet(clk, suspendQuiet)
}

func TestLiveHeldTailIsFlushedByTimer(t *testing.T) {
	e, clk := suspendEnv(t)
	c := e.dial("?model=live")
	c.update(liveRate, "en")
	c.next()
	c.sendPCM(tone(30)) // one gate frame, shorter than the coalescing unit
	waitFor(t, "the engine session to open", func() bool { return e.engine(modelLive).LiveOpened() == 1 })
	appends := func() int {
		n := 0
		for _, o := range e.engine(modelLive).LiveOps() {
			if o.Op == wire.OpTranscribeAppend {
				n++
			}
		}
		return n
	}
	clk.waitTimer(t, live.DefaultTailFlush)
	if appends() != 0 {
		t.Fatal("a tail shorter than the unit is held back")
	}
	clk.Advance(live.DefaultTailFlush)
	waitFor(t, "the tail to be sent without more audio", func() bool { return appends() == 1 })
	if got := e.engine(modelLive).LiveOps(); len(got[len(got)-1].Audio) != 30*liveBytesPerMS {
		t.Fatalf("the whole tail was sent: %d bytes", len(got[len(got)-1].Audio))
	}
}

func TestLiveKnownNonLiveModelIsRefusedBeforeTheLease(t *testing.T) {
	e := newLiveEnv(t, liveOpts{})
	if _, resp, _ := e.dialRaw("?model="+modelPlain, nil); resp == nil || resp.StatusCode != 400 {
		t.Fatalf("%v", resp)
	}
	waitFor(t, "the probe to learn the capabilities", func() bool { return e.srv.Manager.Names()[modelPlain].Modal != nil })
	e.waitUnleased(modelPlain)
	if err := e.srv.Manager.Unload(modelPlain, false); err != nil {
		t.Fatal(err)
	}
	waitFor(t, "the model to unload", func() bool { return e.srv.Manager.Names()[modelPlain].State == models.StateUnloaded })
	starts := e.fake.Starts(modelPlain)
	c, resp, body := e.dialRaw("?model="+modelPlain, nil)
	if c != nil || resp == nil || resp.StatusCode != 400 || errCode(t, body) != "model_not_live" {
		t.Fatalf("%v %s", resp, body)
	}
	if n := e.fake.Starts(modelPlain); n != starts {
		t.Fatalf("a model known not to serve live was loaded for the refusal: %d -> %d starts", starts, n)
	}
}
