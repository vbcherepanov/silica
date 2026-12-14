"""Silica inference engine: one MLX model behind a Unix socket."""

import time

__version__ = "0.1.0"
# First thing the process does once Python is up; a standby reports its warm-up from here.
PROCESS_STARTED = time.perf_counter()
