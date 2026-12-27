package admin

import (
	"context"
	"encoding/json"
	"log/slog"
	"sync"
	"time"
)

const (
	// SnapshotInterval is how often snapshot events are pushed.
	SnapshotInterval = time.Second
	frameBuffer      = 8

	eventSnapshot  = "snapshot"
	eventModel     = "model"
	eventDownloads = "downloads"
)

// Frame is one pre-encoded SSE event.
type Frame struct {
	Event string
	Data  json.RawMessage
}

// Hub fans snapshots and model state changes out to SSE clients.
type Hub struct {
	svc      *Service
	log      *slog.Logger
	interval time.Duration

	mu   sync.Mutex
	subs map[chan Frame]struct{}

	downloads   DownloadSource
	lastVersion uint64
}

// DownloadSource is what the hub needs to stream download progress.
type DownloadSource interface {
	// Version changes whenever a download changes state.
	Version() uint64
	List() []hubDownload
	Active() []hubDownload
}

// SetDownloads makes the hub publish download progress; call it before Run.
func (h *Hub) SetDownloads(src DownloadSource) { h.downloads = src }

// publishDownloads sends the download list while something is running and once after every state change.
func (h *Hub) publishDownloads() {
	if h.downloads == nil {
		return
	}
	v := h.downloads.Version()
	if len(h.downloads.Active()) == 0 && v == h.lastVersion {
		return
	}
	h.lastVersion = v
	h.publish(eventDownloads, DownloadsEvent{Downloads: h.downloads.List()})
}

func NewHub(svc *Service, log *slog.Logger, interval time.Duration) *Hub {
	if interval <= 0 {
		interval = SnapshotInterval
	}
	return &Hub{svc: svc, log: log, interval: interval, subs: make(map[chan Frame]struct{})}
}

// Subscribe registers a client; call the returned function when it leaves.
func (h *Hub) Subscribe() (frames <-chan Frame, cancel func()) {
	ch := make(chan Frame, frameBuffer)
	h.mu.Lock()
	h.subs[ch] = struct{}{}
	h.mu.Unlock()
	return ch, func() {
		h.mu.Lock()
		delete(h.subs, ch)
		h.mu.Unlock()
	}
}

func (h *Hub) clients() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	return len(h.subs)
}

func (h *Hub) publish(event string, v any) {
	data, err := json.Marshal(v)
	if err != nil {
		h.log.Error("encode sse frame", slog.String("event", event), slog.String("error", err.Error()))
		return
	}
	f := Frame{Event: event, Data: data}
	h.mu.Lock()
	defer h.mu.Unlock()
	for ch := range h.subs {
		select {
		case ch <- f:
		default: // a slow client misses a frame; the next snapshot catches it up
		}
	}
}

// Run drives the hub until ctx ends.
func (h *Hub) Run(ctx context.Context) {
	changes, unsubscribe := h.svc.Subscribe()
	defer unsubscribe()
	t := time.NewTicker(h.interval)
	defer t.Stop()
	for {
		select {
		case <-t.C:
			if h.clients() > 0 {
				h.publish(eventSnapshot, h.svc.Snapshot())
				h.publishDownloads()
			}
		case info := <-changes:
			if h.clients() > 0 {
				h.publish(eventModel, h.svc.ModelView(info))
			}
		case <-ctx.Done():
			return
		}
	}
}
