"""Preparatory research primitives for the Luonnotar MoE branch.

These modules are intentionally model-aware but weight-free: they can be tested
and used for planning while the large GGUF download is still in progress.
"""

from .gguf_index import GGUFIndex, TensorInfo, read_gguf_index
from .model_layout import NemoChonkLayout

__all__ = ["GGUFIndex", "TensorInfo", "read_gguf_index", "NemoChonkLayout"]
