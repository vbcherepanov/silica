package hub

import "time"

// Observer receives the hub's operational numbers; *metrics.Metrics implements it.
type Observer interface {
	// HubRequest records one request to the hub: op (search, info, tree, file), outcome (ok, error, rate_limited, not_found).
	HubRequest(op, outcome string, d time.Duration)
	// HubDownloadFinished records a download that ended: outcome is completed, failed or cancelled.
	HubDownloadFinished(outcome string, d time.Duration)
	// HubDownloadBytes records bytes received for downloads.
	HubDownloadBytes(n int64)
	// HubDownloadRetry records one retried attempt, by reason (network, server, rate_limited, stalled, checksum).
	HubDownloadRetry(reason string)
}

// Outcomes of a hub request.
const (
	outcomeOK          = "ok"
	outcomeError       = "error"
	outcomeRateLimited = "rate_limited"
	outcomeNotFound    = "not_found"
)

type nopObserver struct{}

func (nopObserver) HubRequest(string, string, time.Duration)  {}
func (nopObserver) HubDownloadFinished(string, time.Duration) {}
func (nopObserver) HubDownloadBytes(int64)                    {}
func (nopObserver) HubDownloadRetry(string)                   {}
