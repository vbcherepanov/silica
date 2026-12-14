"""Architecture-specific rewrites that make decoding cheaper without changing results."""

from silica_engine.fastpath.registry import Accelerator, accelerate
from silica_engine.fastpath.report import Report

__all__ = ["Accelerator", "Report", "accelerate"]
