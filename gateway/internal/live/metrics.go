package live

import "time"

// Metrics receives what the live sessions measure.
type Metrics interface {
	// SessionOpened and SessionClosed move the gauge of open sessions of a model.
	SessionOpened(model string)
	SessionClosed(model string)
	// Turn records a completed turn and the time from its commit to its completed event.
	Turn(model string, commitToCompleted time.Duration)
	// Audio adds seconds of audio received from the client and forwarded to the engine.
	Audio(model string, received, forwarded float64)
	// Error counts a fatal error by its code.
	Error(code string)
	// Ignored counts a client event the gateway does not act on, by its type.
	Ignored(eventType string)
}
