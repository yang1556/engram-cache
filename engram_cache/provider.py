"""
EngramProvider: high-level async embedding provider for Engram layers.

Usage:
    provider = EngramProvider(config)
    provider.load_weights(layer_id=2, data=weight_tensor)
    provider.load_weights(layer_id=15, data=weight_tensor)
    provider.setup_hot_cache(hot_row_ids)

    # When input_ids arrive, start prefetching all layers
    provider.prefetch(hash_ids_per_layer)

    # In the forward loop, get embedding when needed
    emb2 = provider.get_embedding(layer_id=2)    # waits if not ready
    emb15 = provider.get_embedding(layer_id=15)   # waits if not ready
"""

from __future__ import annotations
from typing import Dict, List, Optional
from dataclasses import dataclass

import torch

from .ffi import EngramLib


@dataclass
class EngramProviderConfig:
    layer_ids: List[int]
    num_rows_per_layer: int
    row_dim: int = 64
    num_heads: int = 16
    num_threads: int = 8
    device_id: int = 0
    use_huge_pages: bool = False
    pinned_buf_mb: int = 16
    dtype: torch.dtype = torch.float16


class EngramProvider:
    """
    Async embedding provider for Engram layers.

    Wraps EngramEmbeddingEngine with a simple prefetch/get interface.
    Internally manages per-layer GPU buffers and serializes prefetch requests
    through the engine's async dispatch thread.
    """

    def __init__(self, config: EngramProviderConfig):
        self.config = config
        self.layer_ids = config.layer_ids
        self.device = torch.device("cuda", config.device_id)

        self._engine = EngramLib.create_engine(
            layer_ids=config.layer_ids,
            num_rows_per_layer=config.num_rows_per_layer,
            row_dim=config.row_dim,
            num_heads=config.num_heads,
            num_threads=config.num_threads,
            device_id=config.device_id,
            use_huge_pages=config.use_huge_pages,
            pinned_buf_mb=config.pinned_buf_mb,
            dtype=config.dtype,
        )

        # per-layer output buffers (lazily allocated on first prefetch)
        self._buffers: Dict[int, torch.Tensor] = {}
        # track which layer is currently being prefetched
        self._prefetch_queue: List[int] = []
        self._prefetch_idx: int = 0
        self._prefetching: bool = False

    def load_weights(self, layer_id: int, data: torch.Tensor) -> None:
        """Load embedding weights for a layer. data: [num_rows, row_dim] CPU."""
        self._engine.load_table(layer_id, data)

    def setup_hot_cache(self, hot_row_ids: torch.Tensor) -> None:
        """Setup static hot cache with global row IDs."""
        self._engine.setup_hot_cache(hot_row_ids)

    def rebuild_hot_cache(self, hot_row_ids: torch.Tensor) -> None:
        """Rebuild hot cache after distribution drift."""
        self._engine.rebuild_hot_cache(hot_row_ids)

    def get_layer_offset(self, layer_id: int) -> int:
        """Get global row offset for a layer (for building global hot_row_ids)."""
        return self._engine.get_layer_offset(layer_id)

    @property
    def miss_rate(self) -> float:
        return self._engine.hot_cache_miss_rate()

    def reset_stats(self) -> None:
        self._engine.reset_hot_cache_stats()

    def prefetch(self, hash_ids_per_layer: Dict[int, torch.Tensor]) -> None:
        """
        Start prefetching embeddings for all Engram layers.

        Call this as soon as input_ids / hash_ids are available.
        All prefetch_async calls return immediately (queue-based).
        The engine's dispatch thread executes them serially in the background.

        Args:
            hash_ids_per_layer: {layer_id: hash_ids [num_tokens, num_heads] CPU int64}
        """
        # wait for any previous prefetch to finish
        self._wait_all()

        num_tokens = None
        for lid in self.layer_ids:
            if lid not in hash_ids_per_layer:
                continue
            h = hash_ids_per_layer[lid]
            if num_tokens is None:
                num_tokens = h.size(0)
            self._ensure_buffer(lid, num_tokens)

        # submit all layers to the async dispatch queue (all return immediately)
        self._prefetch_queue = []
        for lid in self.layer_ids:
            if lid not in hash_ids_per_layer:
                continue
            self._engine.prefetch_async(lid, hash_ids_per_layer[lid], self._buffers[lid])
            self._prefetch_queue.append(lid)

        self._prefetch_idx = 0
        self._prefetching = True

    def get_embedding(self, layer_id: int) -> torch.Tensor:
        """
        Get the prefetched embedding for a layer.

        Blocks until the embedding is ready. Must be called after prefetch().
        Layers must be retrieved in the same order as layer_ids.

        Args:
            layer_id: Engram layer ID

        Returns:
            [num_tokens, num_heads, row_dim] CUDA tensor
        """
        if not self._prefetching:
            raise RuntimeError("Must call prefetch() before get_embedding()")

        if layer_id not in self._buffers:
            raise RuntimeError(f"Layer {layer_id} was not prefetched")

        # wait until this layer's prefetch is done
        target_idx = self._prefetch_queue.index(layer_id)
        while self._prefetch_idx <= target_idx:
            self._engine.wait_one()
            self._prefetch_idx += 1

        return self._buffers[layer_id]

    def gather_sync(self, layer_id: int, hash_ids: torch.Tensor) -> torch.Tensor:
        """
        Synchronous gather (fallback, no async).

        Args:
            layer_id: Engram layer ID
            hash_ids: [num_tokens, num_heads] CPU int64

        Returns:
            [num_tokens, num_heads, row_dim] CUDA tensor
        """
        self._wait_all()
        return self._engine.gather(layer_id, hash_ids)

    def gather_decode(self, layer_id: int, hash_ids: torch.Tensor) -> torch.Tensor:
        """
        Decode fast path: 1 sync, single-thread cold handling.

        Optimized for small batch decode (1-256 tokens × num_heads).
        Requires hot cache to be set up.

        Args:
            layer_id: Engram layer ID
            hash_ids: [num_tokens, num_heads] CPU int64

        Returns:
            [num_tokens, num_heads, row_dim] CUDA tensor
        """
        self._wait_all()
        num_tokens = hash_ids.size(0)
        self._ensure_buffer(layer_id, num_tokens)
        self._engine.gather_decode(layer_id, hash_ids, self._buffers[layer_id])
        return self._buffers[layer_id]

    def _ensure_buffer(self, layer_id: int, num_tokens: int) -> None:
        """Allocate or resize per-layer GPU buffer."""
        cfg = self.config
        shape = (num_tokens, cfg.num_heads, cfg.row_dim)
        buf = self._buffers.get(layer_id)
        if buf is None or buf.shape != shape:
            self._buffers[layer_id] = torch.empty(
                shape, dtype=cfg.dtype, device=self.device)

    def _wait_all(self) -> None:
        """Wait for all pending prefetches to complete."""
        if self._prefetching:
            self._engine.wait()
            self._prefetching = False
            self._prefetch_queue = []
            self._prefetch_idx = 0
