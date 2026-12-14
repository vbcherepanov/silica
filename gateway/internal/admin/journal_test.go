package admin

import (
	"fmt"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/api"
)

func TestJournalKeepsLastFiveHundred(t *testing.T) {
	j := NewJournal()
	for i := range 620 {
		r := j.Begin(fmt.Sprintf("r%d", i), "m", api.RouteChat, false)
		r.Running(0)
		r.Finish(api.Outcome{State: api.StateDone, FinishReason: "stop", PromptTokens: 2, CompletionTokens: 3})
	}
	all := j.List(0)
	if len(all) != JournalCapacity {
		t.Fatalf("kept %d", len(all))
	}
	if all[0].ID != "r619" || all[JournalCapacity-1].ID != "r120" {
		t.Fatalf("order: first %s last %s", all[0].ID, all[JournalCapacity-1].ID)
	}
	if got := j.List(5); len(got) != 5 || got[4].ID != "r615" {
		t.Fatalf("limit: %+v", got)
	}
	tot := j.Totals()
	if tot.Requests != 620 || tot.PromptTokens != 1240 || tot.CompletionTokens != 1860 || tot.Errors != 0 {
		t.Fatalf("%+v", tot)
	}
}

func TestJournalActiveFirstAndFields(t *testing.T) {
	j := NewJournal()
	now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	j.now = func() time.Time { return now }
	done := j.Begin("done", "m", api.RouteChat, true)
	done.Running(5 * time.Millisecond)
	now = now.Add(100 * time.Millisecond)
	done.FirstToken()
	now = now.Add(900 * time.Millisecond)
	done.Finish(api.Outcome{State: api.StateError, FinishReason: "abort", CompletionTokens: 10, EngineQueueMS: 3, Error: "engine crashed"})
	now = now.Add(time.Second)
	live := j.Begin("live", "m", api.RouteCompletion, false)
	live.Running(0)
	live.Tokens(4)
	now = now.Add(2 * time.Second)

	got := j.List(10)
	if len(got) != 2 || got[0].ID != "live" || got[0].State != api.StateRunning || got[0].CompletionTokens != 4 || got[0].TokensPerSecond != 2 {
		t.Fatalf("active entry: %+v", got[0])
	}
	d := got[1]
	if d.State != api.StateError || *d.Error != "engine crashed" || *d.FinishReason != "abort" || d.DurationMS != 1000 ||
		*d.TTFTMS != 100 || *d.QueueMS != 8 || d.TokensPerSecond != 10 || !d.Stream {
		t.Fatalf("finished entry: %+v", d)
	}
	if j.Totals().Errors != 1 {
		t.Fatal("error not counted")
	}
	if rps := j.RequestsPerSecond(); rps != 0.2 {
		t.Fatalf("rps %v", rps)
	}
	now = now.Add(time.Minute)
	if j.RequestsPerSecond() != 0 {
		t.Fatal("old requests must leave the rate window")
	}
}
