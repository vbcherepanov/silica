package hub

import "math/rand/v2"

func randFloat() float64 { return rand.Float64() } //nolint:gosec // retry jitter needs no cryptographic randomness
