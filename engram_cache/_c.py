# engram_embedding/_c.py
# Stub file for the compiled PyTorch extension

from __future__ import annotations
from typing import List

import torch


class EngramEmbeddingEngine:
    """
    High-performance embedding gather engine with static GPU hot cache.

    Stores embedding tables in paged CPU memory. Top-K hot rows are
    cached on GPU with bitmap + open-addressing hash table for O(1) lookup.
    Miss rate monitoring supports on-demand cache rebuild.
    """

    def __init__(
        self,
        layer_ids: List[int],
        num_rows_per_layer: int,
        row_dim: int = 64,
        num_heads: int = 16,
        num_threads: int = 8,
        device_id: int = 0,
        use_huge_pages: bool = False,
        pinned_buf_mb: int = 16,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        """
        Args:
            layer_ids: Engram layer IDs (e.g. [2, 15]).
            num_rows_per_layer: Number of embedding rows per layer (same for all layers).
            row_dim: Embedding dimension per head.
            num_heads: Number of hash heads per token.
            num_threads: CPU gather thread count.
            device_id: CUDA device ID.
            use_huge_pages: Use 2MB huge pages for table storage.
            pinned_buf_mb: Pinned buffer size (MB) for async transfer.
            dtype: Element type of embedding table (e.g. torch.float16, torch.bfloat16).
        """
        ...

    def load_table(self, layer_id: int, data: torch.Tensor) -> None:
        """Load embedding weights for a layer. data: [num_rows, row_dim] CPU FP16."""
        ...

    def setup_hot_cache(self, hot_row_ids: torch.Tensor) -> None:
        """Load static hot cache. hot_row_ids: 1D CPU int64 of global row IDs."""
        ...

    def rebuild_hot_cache(self, hot_row_ids: torch.Tensor) -> None:
        """Rebuild hot cache with new hot rows after distribution drift."""
        ...

    def hot_cache_miss_rate(self) -> float:
        """Get current miss rate of hot cache."""
        ...

    def hot_cache_should_rebuild(self, threshold: float = 0.15) -> bool:
        """Check if miss rate exceeds threshold."""
        ...

    def reset_hot_cache_stats(self) -> None:
        """Reset miss rate counters."""
        ...

    def gather(self, layer_id: int, hash_ids: torch.Tensor) -> torch.Tensor:
        """
        Synchronous gather. hash_ids: [num_tokens, num_heads] CPU int64.
        Returns: [num_tokens, num_heads, row_dim] CUDA FP16.
        """
        ...

    def gather_decode(self, layer_id: int, hash_ids: torch.Tensor, gpu_output: torch.Tensor) -> None:
        """Decode fast path: 1 sync, no chunking. Requires hot cache."""
        ...

    def prefetch_async(self, layer_id: int, hash_ids: torch.Tensor, gpu_output: torch.Tensor) -> None:
        """Async prefetch for a layer into existing GPU tensor. Queue-based, returns immediately."""
        ...

    def wait(self) -> None:
        """Wait for all pending prefetch_async to complete."""
        ...

    def wait_one(self) -> None:
        """Wait for the next prefetch_async to complete (in submission order)."""
        ...

    def get_layer_offset(self, layer_id: int) -> int:
        """Get global row offset for a layer."""
        ...
