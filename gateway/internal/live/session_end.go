package live

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"

	"github.com/coder/websocket"
)

// writeJSON sends one event to the client.
func writeJSON[T any](parent context.Context, s *Session, v T) error {
	b, err := json.Marshal(v)
	if err != nil {
		return fmt.Errorf("encoding an event: %w", err)
	}
	ctx, cancel := context.WithTimeout(parent, s.tm.WriteTimeout)
	defer cancel()
	if err := s.d.Conn.Write(ctx, websocket.MessageText, b); err != nil {
		return fmt.Errorf("%w: %w", errClientGone, err)
	}
	return nil
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n]
}

// finish releases the model and closes the socket the way err asks for.
func (s *Session) finish(ctx context.Context, err error) Result {
	if s.leasing {
		s.leaseStop()
		if r := <-s.leaseCh; r.lease != nil {
			r.lease.Release()
		}
		s.leasing = false
	}
	if s.finishT != nil {
		s.finishT.Stop()
	}
	if s.updateTimer != nil {
		s.updateTimer.Stop()
	}
	if s.tail != nil {
		s.tail.Stop()
	}
	lost := s.unfinished
	s.dropEngine()
	res := Result{
		Turns: s.completed, AudioSeconds: s.billed,
		ReceivedSeconds: s.seconds(s.received), ForwardedSeconds: s.seconds(s.forwarded),
	}
	var f *Failure
	switch {
	case err == nil, errors.Is(err, errFinished):
		s.closeSocket(websocket.StatusNormalClosure, "")
	case errors.Is(err, errClientClosed):
		if lost > 0 {
			s.log.Warn("the client closed the socket with turns still in flight", slog.Int("turns", lost))
		}
		s.closeNow()
	case errors.As(err, &f):
		s.d.Metrics.Error(f.Code)
		s.log.Warn("live session failed", slog.String("code", f.Code), slog.String("message", f.Message))
		if werr := writeJSON(ctx, s, f.event()); werr != nil {
			s.log.Debug("error event not delivered", slog.String("error", werr.Error()))
		}
		s.closeSocket(f.Close, truncate(f.Message, maxCloseReason))
		res.Err = f
	case errors.Is(err, errPeerDead):
		s.d.Metrics.Error(CodePeerTimeout)
		s.log.Warn("live session ended: the client stopped answering pings")
		s.closeNow()
		res.Err = err
	default:
		s.log.Info("live session ended", slog.String("reason", err.Error()))
		s.closeNow()
		res.Err = context.Canceled
	}
	return res
}

func (s *Session) closeSocket(code websocket.StatusCode, reason string) {
	if err := s.d.Conn.Close(code, reason); err != nil {
		s.log.Debug("closing the socket", slog.String("error", err.Error()))
	}
}

func (s *Session) closeNow() {
	if err := s.d.Conn.CloseNow(); err != nil {
		s.log.Debug("closing the socket", slog.String("error", err.Error()))
	}
}
