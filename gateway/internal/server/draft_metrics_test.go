package server_test

import (
	"encoding/json"
	"testing"

	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

func TestDraftStatsBecomeCounters(t *testing.T) {
	e := newEnv(t, envOptions{})
	e.post("/v1/chat/completions", chatBody(""))
	eng := e.fake.Last("m")
	const (
		tokens   = `silica:draft_tokens_total{model_name="m"}`
		accepted = `silica:draft_accepted_tokens_total{model_name="m"}`
		passes   = `silica:draft_passes_total{model_name="m"}`
	)
	read := func(series string) float64 {
		_, m := e.get("/metrics")
		v, _ := lookupMetric(m, series)
		return v
	}
	steps := []struct {
		name  string
		stats wire.Stats
		want  map[string]float64
	}{
		{"first totals", wire.Stats{DraftTokensTotal: 50, DraftAcceptedTotal: 30, DraftPassesTotal: 10},
			map[string]float64{tokens: 50, accepted: 30, passes: 10}},
		{"increase adds the difference", wire.Stats{DraftTokensTotal: 80, DraftAcceptedTotal: 45, DraftPassesTotal: 16},
			map[string]float64{tokens: 80, accepted: 45, passes: 16}},
		{"unchanged adds nothing", wire.Stats{DraftTokensTotal: 80, DraftAcceptedTotal: 45, DraftPassesTotal: 16},
			map[string]float64{tokens: 80, accepted: 45, passes: 16}},
		{"engine restart counts the new total as new work", wire.Stats{DraftTokensTotal: 7, DraftAcceptedTotal: 4, DraftPassesTotal: 2},
			map[string]float64{tokens: 87, accepted: 49, passes: 18}},
	}
	for _, st := range steps {
		eng.SendStats(st.stats)
		waitFor(t, st.name, func() bool {
			for series, want := range st.want {
				if read(series) != want {
					return false
				}
			}
			return true
		})
	}
}

func TestDraftStatsInAdminModelView(t *testing.T) {
	e := newEnv(t, envOptions{})
	e.post("/v1/chat/completions", chatBody(""))
	e.fake.Last("m").SendStats(wire.Stats{DraftTokensTotal: 12, DraftAcceptedTotal: 9, DraftPassesTotal: 3})
	waitFor(t, "stats in the admin view", func() bool {
		_, body := e.get("/admin/api/models")
		var list struct {
			Models []struct {
				Engine map[string]any `json:"engine"`
			} `json:"models"`
		}
		if json.Unmarshal(body, &list) != nil || len(list.Models) != 1 {
			return false
		}
		eng := list.Models[0].Engine
		return eng["draft_tokens_total"] == float64(12) && eng["draft_accepted_total"] == float64(9) && eng["draft_passes_total"] == float64(3)
	})
}
