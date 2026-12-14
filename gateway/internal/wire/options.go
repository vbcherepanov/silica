package wire

import "slices"

// Values of --compute-dtype and --vision-dtype.
const (
	DtypeNative  = "native"
	DtypeFloat16 = "float16"
	DtypeAuto    = "auto"
)

// Values of --moe-rescale.
const (
	MoeRescaleNone       = "none"
	MoeRescaleTokenAlpha = "token-alpha"
)

// Values of --draft.
const (
	DraftOff    = "off"
	DraftLookup = "lookup"
)

// Defaults of the engine for the options above; an unset option behaves as these.
const (
	DefaultComputeDtype = DtypeAuto
	DefaultVisionDtype  = DtypeAuto
	DefaultMoeRescale   = MoeRescaleNone
	// DefaultDraft is the engine's --draft default; the engine is the source (config.py DEFAULT_DRAFT).
	DefaultDraft = DraftLookup
	// DefaultDraftSeeded is the engine's --draft-seeded default.
	DefaultDraftSeeded = false
)

// Dtypes lists the values --compute-dtype and --vision-dtype take.
var Dtypes = []string{DtypeNative, DtypeFloat16, DtypeAuto}

// MoeRescaleModes lists the values --moe-rescale takes.
var MoeRescaleModes = []string{MoeRescaleNone, MoeRescaleTokenAlpha}

// DraftModes lists the values --draft takes.
var DraftModes = []string{DraftOff, DraftLookup}

// ValidDraft reports whether v is a draft mode.
func ValidDraft(v string) bool { return slices.Contains(DraftModes, v) }

// ValidDtype reports whether v is a dtype mode.
func ValidDtype(v string) bool { return slices.Contains(Dtypes, v) }

// ValidMoeRescale reports whether v is a rescale mode.
func ValidMoeRescale(v string) bool { return slices.Contains(MoeRescaleModes, v) }
