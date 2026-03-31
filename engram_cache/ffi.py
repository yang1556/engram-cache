import os
from typing import List

import torch
from torch.utils.cpp_extension import load

from ._c import EngramEmbeddingEngine

SOURCE_DIR = "csrc"
PROGRAM_NAME = "engram_embedding"


class __CompileHelper__:
    def __init__(self) -> None:
        self._pid = str(os.getpid())
        self._root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.BUILD_DIR = os.path.join(self._root, "build", f"build_{self._pid}")
        os.makedirs(self.BUILD_DIR, exist_ok=True)
        self.__ext__ = None

    def compile(self):
        sources = self._find_sources(os.path.join(self._root, SOURCE_DIR))

        lock_file = os.path.join(self.BUILD_DIR, "lock")
        if os.path.exists(lock_file):
            try:
                os.remove(lock_file)
            except Exception:
                pass

        self.__ext__ = load(
            name=PROGRAM_NAME,
            sources=sources,
            extra_include_paths=[os.path.join(self._root, SOURCE_DIR)],
            build_directory=self.BUILD_DIR,
            with_cuda=True,
            extra_cuda_cflags=["-O3", "-use_fast_math"],
            extra_cflags=["-O3", "-std=c++17"],
        )
        return self.__ext__

    def _find_sources(self, directory: str) -> List[str]:
        sources = []
        for root, _, files in os.walk(directory):
            for f in files:
                if f.endswith((".c", ".cc", ".cpp", ".cu")):
                    sources.append(os.path.join(root, f))
        return sources

    @property
    def ext(self):
        if self.__ext__ is None:
            self.compile()
        return self.__ext__


_helper = __CompileHelper__()


class EngramLib:
    """Helper class for creating engine instances."""

    @staticmethod
    def create_engine(
        layer_ids: List[int],
        num_rows_per_layer: int,
        row_dim: int = 64,
        num_heads: int = 16,
        num_threads: int = 8,
        device_id: int = 0,
        use_huge_pages: bool = False,
        pinned_buf_mb: int = 16,
        dtype: torch.dtype = torch.float16,
    ) -> EngramEmbeddingEngine:
        return _helper.ext.EngramEmbeddingEngine(
            layer_ids, num_rows_per_layer, row_dim, num_heads,
            num_threads, device_id, use_huge_pages, pinned_buf_mb, dtype
        )


__all__ = ["EngramLib", "EngramEmbeddingEngine"]
