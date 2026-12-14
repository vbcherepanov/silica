"""Exit codes of the engine process; the gateway tells failures apart by them."""

from typing import Final

EXIT_OK: Final = 0
EXIT_FATAL: Final = 1
EXIT_USAGE: Final = 2
