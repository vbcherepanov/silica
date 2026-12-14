"""Architecture-agnostic rewrites found by tracing a decode step, not by knowing the model."""

from silica_engine.fastpath.generic.projections import merge_projections

__all__ = ["merge_projections"]
