"""Keep PyTorch out of engine processes that do not use it.

`transformers` pulls torch in on import whenever it is installed (0.4-0.9 s and about 170 MB
of resident memory), and the text path never touches it. transformers 5 has no switch for this:
it asks `importlib.util.find_spec("torch")`, which answers None for a name whose entry in
`sys.modules` is None. Image generation (mflux) and vision keep torch.
"""

from __future__ import annotations

import sys


def hide_torch() -> bool:
    """Make `import torch` fail and torch look uninstalled; False when it is already imported."""
    if "torch" in sys.modules:
        return sys.modules["torch"] is None
    sys.modules["torch"] = None  # type: ignore[assignment]
    return True
