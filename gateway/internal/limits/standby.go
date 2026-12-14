package limits

import (
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/models"
)

func standbyViews(tiers []models.StandbyTier) []StandbyTierView {
	out := make([]StandbyTierView, 0, len(tiers))
	for _, t := range tiers {
		v := StandbyTierView{
			Interpreter: t.Interpreter, CeilingBytes: t.CeilingBytes, Ready: t.Ready, Held: t.Held, Warm: t.Warm, Models: t.Models,
		}
		if !t.LastUsed.IsZero() {
			at := t.LastUsed.UTC().Format(time.RFC3339)
			v.LastUsedAt = &at
		}
		out = append(out, v)
	}
	return out
}
