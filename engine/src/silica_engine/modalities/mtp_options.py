"""The values of the engine options that tune MTP decoding. No MLX here: option parsing uses it."""

from __future__ import annotations

from typing import Final

# How a sampled answer treats the head's guesses: "speculative" draws them from the head's
# distribution and checks them against the model's (the answer keeps the model's distribution);
# "match" guesses the best token and keeps it only if the model draws that very token.
SAMPLING_MATCH: Final = "match"
SAMPLING_SPECULATIVE: Final = "speculative"
SAMPLING_MODES: Final = (SAMPLING_SPECULATIVE, SAMPLING_MATCH)
DEFAULT_SAMPLING: Final = SAMPLING_SPECULATIVE
# Run a verify pass at long context through the indexed attention kernel once, not in pairs.
DEFAULT_WIDE_VERIFY: Final = True
# Keep the raw index keys of Qwen4's attention layers in a buffer written in place.
DEFAULT_PREALLOC_INDEX: Final = True
# What the head multiplies with when it guesses a greedy request's token: "full" the whole output
# matrix; "short" only the first token ids, the ids of the recent context and the stop tokens (the
# model still checks every guess over its whole vocabulary).
DRAFT_VOCAB_FULL: Final = "full"
DRAFT_VOCAB_SHORT: Final = "short"
DRAFT_VOCAB_MODES: Final = (DRAFT_VOCAB_FULL, DRAFT_VOCAB_SHORT)
DEFAULT_DRAFT_VOCAB: Final = DRAFT_VOCAB_FULL
# Let the head read the end of the prompt before the first guess of an answer.
DEFAULT_HEAD_PREFILL: Final = True
# Let the price of deeper guesses drift back to its prior while passes of one guess say nothing
# about it, so one slow pass cannot keep the depth at 1 for good.
DEFAULT_COST_RECOVERY: Final = True
# A request with a seed may use the head: its guesses and their checks draw from the request's
# own keys, and its choices of when to guess do not depend on timing.
DEFAULT_SEEDED: Final = True
