"""Where the time of a Qwen4 forward pass goes, by component, for diagnosis.

Only exists under `SILICA_STEP_TIMING` (see `step_timing`): nothing is patched until `install`,
and `step_timing.timer()` calls that only when the switch is set, so an engine without it runs
mlx-vlm's and silica's code untouched.

To time a part the pass has to wait for the GPU at its edges, which also stops the work of one
layer overlapping the next: the figures say how a pass divides, not how fast it is. Time is
charged to the innermost component that is open, so a component holds its own work and not that
of the ones inside it; what runs between components is `other`.

Components:
- `hyper`: the hyper-connections of the layers (norm, mixing matmuls, injection).
- `moe_routing`: router and shared gate, top-k, scores. On the stock path (no merged weights)
  also the glue of the block: its combine, which the merged path counts under `moe_gather`.
- `moe_gather`: the merged path's row preparation (expand, sort by expert), restoring the order,
  and the combine of routed and shared outputs. The stock path gathers inside the expert
  kernels, so it reads 0 there.
- `moe_experts`: the gather matmuls of the routed experts and the shared expert's matmuls.
- `gdn`: GatedDeltaNet layers; `attention`: QSA attention layers.
- `ngram_wait`: the n-gram (PLE) block of a layer: the row lookup, which waits for the table,
  and its projections and short convolution.
- `final`: the last hyper-connection mixer and the output head, when the pass computes logits.
"""

from __future__ import annotations

import functools
import importlib
import time
from collections import defaultdict
from collections.abc import Callable
from typing import Any, Final

import mlx.core as mx
from mlx import nn

from silica_engine import log

HYPER: Final = "hyper"
MOE_ROUTING: Final = "moe_routing"
MOE_GATHER: Final = "moe_gather"
MOE_EXPERTS: Final = "moe_experts"
GDN: Final = "gdn"
ATTENTION: Final = "attention"
NGRAM_WAIT: Final = "ngram_wait"
FINAL: Final = "final"
OTHER: Final = "other"
COMPONENTS: Final = (
    HYPER,
    MOE_ROUTING,
    MOE_GATHER,
    MOE_EXPERTS,
    GDN,
    ATTENTION,
    NGRAM_WAIT,
    FINAL,
    OTHER,
)
# The key of the passes of a plain step; a verify pass is keyed by its number of guesses.
PLAIN: Final = "plain"
MS: Final = 1000.0
INSTALLED: Final = "silica_component_timing_installed"
LANGUAGE_MODULE: Final = "mlx_vlm.models.qwen4_exp.language"
FORWARD_CLASS: Final = "Qwen4ExpBatchInvariantForward"
_log = log.get("fastpath")


def _arrays(value: Any) -> list[mx.array]:
    """The arrays in `value`, looking into lists and tuples only: modules and caches are left
    alone, so that timing never evaluates weights that are meant to stay lazy."""
    if isinstance(value, mx.array):
        return [value]
    if isinstance(value, list | tuple):
        return [array for item in value for array in _arrays(item)]
    if isinstance(value, dict) and not isinstance(value, nn.Module):
        return [array for item in value.values() for array in _arrays(item)]
    return []


class Recorder:
    """Seconds per component of the forward passes seen, by the kind of pass."""

    def __init__(self) -> None:
        self.key = PLAIN
        self._open = False
        self._stack: list[str] = []
        self._mark = 0.0
        self._seconds: dict[tuple[str, str], float] = defaultdict(float)
        self._passes: dict[str, int] = defaultdict(int)

    @property
    def active(self) -> bool:
        return self._open

    @property
    def empty(self) -> bool:
        return not self._passes

    def reset(self) -> None:
        self._seconds.clear()
        self._passes.clear()
        self.abort()

    def abort(self) -> None:
        self._open = False
        self._stack = []

    def _charge(self) -> None:
        now = time.perf_counter()
        self._seconds[self.key, self._stack[-1]] += now - self._mark
        self._mark = now

    def begin_pass(self) -> None:
        self._open = True
        self._stack = [OTHER]
        self._mark = time.perf_counter()

    def begin(self, name: str, inputs: Any) -> None:
        """Open `name`: what was queued before it is charged to the component around it."""
        mx.eval(_arrays(inputs))
        self._charge()
        self._stack.append(name)

    def end(self, output: Any) -> None:
        mx.eval(_arrays(output))
        self._charge()
        self._stack.pop()

    def layers_done(self, hidden: mx.array) -> None:
        """The layers are over: the rest of the pass is the final mixer and the head."""
        mx.eval(hidden)
        self._charge()
        self._stack = [FINAL]

    def end_pass(self, output: Any) -> None:
        mx.eval(_arrays(output))
        self._charge()
        self._passes[self.key] += 1
        self.abort()

    def report(self) -> dict[str, dict[str, Any]]:
        """Per kind of pass: its count and the mean milliseconds of each component."""
        rows: dict[str, dict[str, Any]] = {}
        for key, count in sorted(self._passes.items()):
            parts = {name: self._seconds[key, name] * MS / count for name in COMPONENTS}
            rows[key] = {
                "forward_passes": count,
                "total_ms": round(sum(parts.values()), 3),
                "components_ms": {name: round(ms, 3) for name, ms in parts.items()},
            }
        return rows


RECORDER: Final = Recorder()


def _scoped(original: Callable[..., Any], name_of: Callable[..., str]) -> Callable[..., Any]:
    @functools.wraps(original)
    def timed(*args: Any, **kwargs: Any) -> Any:
        if not RECORDER.active:
            return original(*args, **kwargs)
        RECORDER.begin(name_of(*args, **kwargs), (args, kwargs))
        try:
            output = original(*args, **kwargs)
        except BaseException:
            RECORDER.abort()
            raise
        RECORDER.end(output)
        return output

    return timed


def _fixed(name: str) -> Callable[..., str]:
    return lambda *args, **kwargs: name


def _hyper_name(_forward: Any, module: Any, *_rest: Any) -> str:
    # The mixer in front of the head has no injection gate; the layers' hyper-connections do.
    return FINAL if "block_inject_weight" not in module else HYPER


def _feed_forward_name(_forward: Any, block: Any, *_rest: Any) -> str:
    return MOE_ROUTING if hasattr(block, "switch_mlp") else MOE_EXPERTS


def _wrap_pass(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def timed(*args: Any, **kwargs: Any) -> Any:
        if RECORDER.active:
            return original(*args, **kwargs)
        RECORDER.begin_pass()
        try:
            output = original(*args, **kwargs)
        except BaseException:
            RECORDER.abort()
            raise
        RECORDER.end_pass((output.logits, output.hidden_states))
        return output

    return timed


def _wrap_layers(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    def timed(*args: Any, **kwargs: Any) -> Any:
        hidden = original(*args, **kwargs)
        if RECORDER.active:
            RECORDER.layers_done(hidden)
        return hidden

    return timed


# What `install` replaced, as it was in the owner's own namespace (a staticmethod stays one);
# _INHERITED where the owner had no entry of its own.
_INHERITED: Final = object()
_REPLACED: list[tuple[Any, str, Any]] = []


def _replace(owner: Any, name: str, timed: Callable[..., Any], *, static: bool = False) -> None:
    _REPLACED.append((owner, name, vars(owner).get(name, _INHERITED)))
    setattr(owner, name, staticmethod(timed) if static else timed)


def _scope_attribute(
    owner: Any, name: str, name_of: Callable[..., str], *, static: bool = False
) -> None:
    """Replace `owner.name` with a timed one that opens the component `name_of` picks."""
    _replace(owner, name, _scoped(getattr(owner, name), name_of), static=static)


def install() -> bool:
    """Wrap the forward and the MoE stages with timers; once per process. False, with a warning,
    when this mlx-vlm lacks something the wrappers read."""
    try:
        decode = importlib.import_module("silica_engine.fastpath.qwen4.decode")
        modules = importlib.import_module("silica_engine.fastpath.qwen4.modules")
        forward = getattr(importlib.import_module(LANGUAGE_MODULE), FORWARD_CLASS)
    except (ImportError, AttributeError) as exc:
        _log.warning("component_timing_unavailable", reason=str(exc))
        return False
    if getattr(forward, INSTALLED, False):
        return True
    # The merged-weight hooks wrap the same methods and must sit below the timers.
    if not decode.install_forward_hooks():
        return False
    scoped: dict[str, Callable[..., str]] = {
        "_hyper_connection": _hyper_name,
        "_gated_delta": _fixed(GDN),
        "_qsa_attention": _fixed(ATTENTION),
        "_feed_forward": _feed_forward_name,
        "_switch_glu": _fixed(MOE_EXPERTS),
        "_ple": _fixed(NGRAM_WAIT),
    }
    for name, name_of in scoped.items():
        _scope_attribute(forward, name, name_of)
    _scope_attribute(forward, "_inject", _fixed(HYPER), static=True)
    _replace(forward, "_model", _wrap_layers(forward._model))
    _replace(forward, "__call__", _wrap_pass(forward.__call__))
    stages = {
        "route_stage": MOE_ROUTING,
        "shared_stage": MOE_EXPERTS,
        "rows_stage": MOE_GATHER,
        "experts_stage": MOE_EXPERTS,
        "restore_stage": MOE_GATHER,
        "combine_stage": MOE_GATHER,
    }
    for name, component in stages.items():
        _scope_attribute(modules, name, _fixed(component))
    setattr(forward, INSTALLED, True)
    return True


def uninstall() -> None:
    """Put back what `install` replaced (for tests; an engine keeps the timers for its life)."""
    while _REPLACED:
        owner, name, original = _REPLACED.pop()
        if original is _INHERITED:
            delattr(owner, name)
        else:
            setattr(owner, name, original)
        if hasattr(owner, INSTALLED):
            delattr(owner, INSTALLED)
    RECORDER.reset()
