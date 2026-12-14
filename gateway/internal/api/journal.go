package api

import "time"

// Request states shown in the admin journal.
const (
	StateQueued    = "queued"
	StateRunning   = "running"
	StateDone      = "done"
	StateError     = "error"
	StateCancelled = "cancelled"
)

// Route names used in the journal and metrics.
const (
	RouteChat          = "chat"
	RouteCompletion    = "completion"
	RouteEmbeddings    = "embeddings"
	RouteRerank        = "rerank"
	RouteTranscription = "transcription"
	RouteSpeech        = "speech"
	RouteTranslation   = "translation"
	RouteVoices        = "voices"
	RouteImages        = "images"
	RouteTokenize      = "tokenize"
	RouteDetokenize    = "detokenize"
)

// Outcome is the final result of a request for the journal.
type Outcome struct {
	State            string
	FinishReason     string
	PromptTokens     int
	CachedTokens     int
	CompletionTokens int
	EngineQueueMS    float64
	Error            string
	// Units are the modality measures of the request; zero for plain chat.
	Units Units
}

// Units are what a modality request processed: texts, pairs, images or audio files (Items), input
// tokens, seconds of audio in and out, and characters of speech text.
type Units struct {
	Items           int
	InputTokens     int
	AudioInSeconds  float64
	AudioOutSeconds float64
	Chars           int
}

// RequestRecord tracks one request in the admin journal (metadata only).
type RequestRecord interface {
	Running(wait time.Duration)
	FirstToken()
	Tokens(total int)
	Finish(Outcome)
	// Routed records the model that actually serves the request and the rule that chose it ("" for none).
	Routed(model, rule string)
	// Authed records the token that made the request (id and label; empty when no token is needed).
	Authed(tokenID, label string)
	// Modality records the kind of the model that serves the request.
	Modality(kind string)
}

// Journal creates records; implemented by the admin package.
type Journal interface {
	Begin(id, model, route string, stream bool) RequestRecord
	// Active is the number of requests in flight (queued or running).
	Active() int
}
