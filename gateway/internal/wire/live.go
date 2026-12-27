package wire

import "slices"

// Live transcription ops (gateway -> engine) and events (engine -> gateway).
const (
	OpTranscribeOpen   = "transcribe_open"
	OpTranscribeAppend = "transcribe_append"
	OpTranscribeCommit = "transcribe_commit"
	OpTranscribeClose  = "transcribe_close"

	EvTranscriptReady = "transcript_ready"
	EvTranscriptDelta = "transcript_delta"
	EvTranscriptTurn  = "transcript_turn"
	EvTranscriptEnd   = "transcript_end"
)

// Error codes of live sessions.
const (
	CodeUnsupportedSampleRate = "unsupported_sample_rate"
	CodeLiveProtocolError     = "live_protocol_error"
	CodeLiveBacklogExceeded   = "live_backlog_exceeded"
	CodeUnknownSession        = "unknown_session"
)

// LiveCaps is asr.live: what an engine offers for live transcription.
type LiveCaps struct {
	// Incremental is true for a model that takes audio as it comes; false when the engine re-transcribes.
	Incremental bool `json:"incremental"`
	SampleRate  int  `json:"sample_rate"`
	// DelaysMS are the values transcribe_open.delay_ms may take; empty when the delay is not selectable.
	DelaysMS       []int `json:"delays_ms"`
	DefaultDelayMS int   `json:"default_delay_ms"`
	MaxSessions    int   `json:"max_sessions"`
	// MaxPendingSeconds is the audio a session may hold that the engine has not taken into the model yet.
	MaxPendingSeconds float64 `json:"max_pending_seconds"`
}

// LiveOps are the operations an engine must list to serve live transcription.
var LiveOps = []string{OpTranscribeOpen, OpTranscribeAppend, OpTranscribeCommit, OpTranscribeClose}

// ServesLive reports whether the capabilities describe a model that serves live transcription: the asr.live
// object and all four ops.
func (c *Capabilities) ServesLive() bool {
	if c == nil || c.ASR == nil || c.ASR.Live == nil {
		return false
	}
	for _, op := range LiveOps {
		if !slices.Contains(c.Operations, op) {
			return false
		}
	}
	return true
}

// TranscribeOpen opens a live session; the id of the session is the id of the op.
type TranscribeOpen struct {
	Op         string  `json:"op"`
	ID         string  `json:"id"`
	SampleRate int     `json:"sample_rate"`
	Language   *string `json:"language,omitempty"`
	DelayMS    *int    `json:"delay_ms,omitempty"`
}

// TranscribeAppend carries base64 PCM16 little-endian mono audio.
type TranscribeAppend struct {
	Op    string `json:"op"`
	ID    string `json:"id"`
	Seq   uint64 `json:"seq"`
	Audio string `json:"audio"`
}

// TranscribeCommit ends the current turn.
type TranscribeCommit struct {
	Op   string `json:"op"`
	ID   string `json:"id"`
	Turn uint64 `json:"turn"`
}

// TranscribeClose ends the input of a session.
type TranscribeClose struct {
	Op string `json:"op"`
	ID string `json:"id"`
}

// TranscriptReady says the session exists in the model.
type TranscriptReady struct {
	ID                string  `json:"id"`
	SampleRate        int     `json:"sample_rate"`
	DelayMS           int     `json:"delay_ms"`
	Incremental       bool    `json:"incremental"`
	MaxPendingSeconds float64 `json:"max_pending_seconds"`
}

// TranscriptDelta is text added to a turn.
type TranscriptDelta struct {
	ID   string `json:"id"`
	Turn uint64 `json:"turn"`
	Text string `json:"text"`
}

// TranscriptTurn is the final text of one committed turn.
type TranscriptTurn struct {
	ID        string     `json:"id"`
	Turn      uint64     `json:"turn"`
	Text      string     `json:"text"`
	Language  *string    `json:"language"`
	DurationS float64    `json:"duration_s"`
	Usage     AudioUsage `json:"usage"`
	Revised   bool       `json:"revised"`
}

// TranscriptEnd is the terminal frame of a closed session.
type TranscriptEnd struct {
	ID                      string     `json:"id"`
	Turns                   int        `json:"turns"`
	Usage                   AudioUsage `json:"usage"`
	Timing                  OpTimes    `json:"timing"`
	UncommittedAudioSeconds float64    `json:"uncommitted_audio_seconds"`
}

func (TranscriptReady) eventName() string { return EvTranscriptReady }
func (TranscriptDelta) eventName() string { return EvTranscriptDelta }
func (TranscriptTurn) eventName() string  { return EvTranscriptTurn }
func (TranscriptEnd) eventName() string   { return EvTranscriptEnd }
