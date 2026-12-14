package engine

// MarkUnsolicitedKill exposes markUnsolicitedKill to the external tests.
var MarkUnsolicitedKill = markUnsolicitedKill

// RelayLogs exposes relayLogs to the external tests.
var RelayLogs = relayLogs

// StderrMaxLineBytes is the longest engine stderr line that is kept whole.
const StderrMaxLineBytes = stderrMaxLineBytes

// SummarizeStderr exposes summarizeStderr to the external tests.
var SummarizeStderr = summarizeStderr

// MaxExitDetailBytes is the bound of the stderr summary in an exit error.
const MaxExitDetailBytes = maxExitDetailBytes
