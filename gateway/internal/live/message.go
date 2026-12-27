package live

import "github.com/coder/websocket"

// Event types the client sends.
const (
	TypeSessionUpdate = "session.update"
	TypeAudioAppend   = "input_audio_buffer.append"
	TypeAudioCommit   = "input_audio_buffer.commit"
	TypeAudioClear    = "input_audio_buffer.clear"
	// TypeSessionFinish asks the server to complete the committed turns and then close the socket; a close
	// frame cannot do that, because the WebSocket library answers it at once and ends the connection.
	TypeSessionFinish = "session.finish"
)

// Event types the server sends.
const (
	TypeSessionCreated = "session.created"
	TypeDelta          = "conversation.item.input_audio_transcription.delta"
	TypeCompleted      = "conversation.item.input_audio_transcription.completed"
	TypeCommitted      = "input_audio_buffer.committed"
	TypeError          = "error"
)

// Error types of the nested error object, the same as the rest of the API.
const (
	ErrTypeInvalidRequest = "invalid_request_error"
	ErrTypeServer         = "server_error"
	ErrTypeRateLimit      = "rate_limit_error"
)

// LanguageAuto asks the model to detect the language.
const LanguageAuto = "auto"

// clientMessage is every text message of the client; the fields that do not belong to its type stay empty.
type clientMessage struct {
	Type    string         `json:"type"`
	Session *sessionConfig `json:"session,omitempty"`
	Audio   string         `json:"audio,omitempty"`
}

// sessionConfig is the session object of session.update.
type sessionConfig struct {
	SampleRate int    `json:"sample_rate"`
	Language   string `json:"language"`
	Model      string `json:"model"`
	DelayMS    *int   `json:"delay_ms"`
}

// SessionInfo is the session object of session.created.
type SessionInfo struct {
	ID          string `json:"id"`
	Model       string `json:"model"`
	SampleRate  int    `json:"sample_rate"`
	Language    string `json:"language"`
	DelayMS     int    `json:"delay_ms"`
	Incremental bool   `json:"incremental"`
}

type sessionCreated struct {
	Type    string      `json:"type"`
	Session SessionInfo `json:"session"`
}

type deltaEvent struct {
	Type         string `json:"type"`
	ItemID       string `json:"item_id"`
	ContentIndex int    `json:"content_index"`
	Delta        string `json:"delta"`
}

type completedEvent struct {
	Type         string  `json:"type"`
	ItemID       string  `json:"item_id"`
	ContentIndex int     `json:"content_index"`
	Transcript   string  `json:"transcript"`
	Language     *string `json:"language"`
	Duration     float64 `json:"duration"`
}

type committedEvent struct {
	Type   string `json:"type"`
	ItemID string `json:"item_id"`
}

type errorBody struct {
	Message string `json:"message"`
	Code    string `json:"code"`
	Type    string `json:"type"`
}

// errorEvent carries the error twice, flat as the Cicada client reads it and nested as OpenAI clients do.
type errorEvent struct {
	Type    string    `json:"type"`
	Message string    `json:"message"`
	Code    string    `json:"code"`
	Error   errorBody `json:"error"`
}

// Failure is a fatal condition of a session: it is sent as an error event and ends the socket with Close.
type Failure struct {
	Code    string
	Message string
	// Type is the nested error type, one of the ErrType constants.
	Type  string
	Close websocket.StatusCode
}

func (f *Failure) Error() string { return f.Code + ": " + f.Message }

func (f *Failure) event() errorEvent {
	return errorEvent{
		Type: TypeError, Message: f.Message, Code: f.Code,
		Error: errorBody{Message: f.Message, Code: f.Code, Type: f.Type},
	}
}
