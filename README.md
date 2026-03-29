# Engram Embedding Offload Engine

高性能 Engram embedding 离线查表引擎，将 embedding 表 offload 到 CPU 内存，通过多线程 gather + 异步 DMA 传输到 GPU。

## 架构

```
┌──────────────────────────────────────────────────────┐
│                  EngramEmbeddingEngine                │
│                                                      │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────┐ │
│  │EmbeddingTable│  │  ThreadPool  │  │AsyncTransfer │ │
│  │ (分页存储)   │  │(多线程gather)│  │ (异步DMA)    │ │
│  └──────┬──────┘  └──────┬───────┘  └──────┬──────┘ │
│         │                │                  │        │
│  ┌──────┴──────────────────────────────────┴──────┐ │
│  │              HotCache (GPU 热点缓存)            │ │
│  │     bitmap 预过滤 + 开放寻址哈希表 O(1) 查找    │ │
│  └─────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────┘
```

## 核心组件

- **EmbeddingTable** — 2MB 大页分页存储，减少 TLB miss
- **HotCache** — 静态 GPU 热点缓存，bitmap + 开放寻址哈希表，支持 miss rate 监控和在线 rebuild
- **ThreadPool** — CPU 多线程 gather，带 prefetch 指令隐藏内存延迟
- **AsyncTransfer** — 双缓冲 pinned memory + 异步 DMA，分批流水线传输
- **kernel.cu** — GPU scatter copy kernel，uint4 向量化读写

## 数据流

```
input_ids [B, T]
    → NgramHashMapping (numpy, CPU)
    → hash_ids [B, T, num_heads=16]  (加 per-head offset)
    → reshape [B*T, num_heads]
    → engine.gather(layer_id, hash_ids)
        → hot/cold 分类
        → hot: GPU cache 直接 gather
        → cold: CPU 多线程读 → pinned buffer → DMA → GPU
    → output [B*T, num_heads, row_dim=64] CUDA FP16
```

## 快速开始

```python
import torch
from engram_embedding.ffi import EngramLib

# 构造引擎
engine = EngramLib.create_engine(
    layer_ids=[2, 15],
    num_rows_per_layer=10_000_000,
    row_dim=64,
    num_heads=16,
    num_threads=4,
    device_id=0,
    use_huge_pages=False,
    pinned_buf_mb=16,
    dtype=torch.float16,
)

# 加载权重
for lid in [2, 15]:
    weights = torch.randn(10_000_000, 64, dtype=torch.float16)
    engine.load_table(lid, weights)

# 设置热点缓存（可选）
hot_ids = torch.tensor([...], dtype=torch.int64)  # 全局行号
engine.setup_hot_cache(hot_ids)

# 同步 gather
hash_ids = torch.randint(0, 10_000_000, (32768, 16), dtype=torch.int64)
output = engine.gather(layer_id=2, hash_ids=hash_ids)
# output: [32768, 16, 64] CUDA FP16

# 异步 prefetch
gpu_buf = torch.empty(32768, 16, 64, dtype=torch.float16, device="cuda:0")
engine.prefetch_async(layer_id=15, hash_ids=hash_ids, gpu_output=gpu_buf)
# ... 其他计算 ...
engine.wait()
```

## 项目结构

```
engram_embedding/
├── csrc/
│   ├── common.h            # torch/pybind11 公共头文件
│   ├── EmbeddingTable.h    # 分页 embedding 表
│   ├── HotCache.h          # GPU 热点缓存
│   ├── ThreadPool.h        # 轻量线程池
│   ├── AsyncTransfer.h     # 双缓冲异步传输
│   ├── engine.h            # 顶层引擎
│   ├── kernel.cu           # GPU scatter kernel
│   └── export.cc           # pybind11 绑定
├── engram_embedding/
│   ├── __init__.py
│   ├── _c.py               # Python type stub
│   └── ffi.py              # JIT 编译入口
└── example.py              # 使用示例
```

## 编译

首次 import 时自动 JIT 编译，需要：
- PyTorch (with CUDA)
- CUDA toolkit (nvcc)
- ninja

```python
from engram_embedding.ffi import EngramLib  # 触发编译
```

## API

| 方法 | 说明 |
|------|------|
| `load_table(layer_id, data)` | 加载某层 embedding 权重，data: [num_rows, row_dim] CPU |
| `setup_hot_cache(hot_row_ids)` | 设置静态热点缓存，hot_row_ids: 1D CPU int64 全局行号 |
| `rebuild_hot_cache(hot_row_ids)` | 重建热点缓存 |
| `hot_cache_miss_rate()` | 查询 miss 率 |
| `hot_cache_should_rebuild(threshold)` | miss 率是否超过阈值 |
| `reset_hot_cache_stats()` | 重置 miss 率计数器 |
| `gather(layer_id, hash_ids)` | 同步 gather，返回 CUDA tensor |
| `prefetch_async(layer_id, hash_ids, gpu_output)` | 异步预取到已分配的 GPU tensor |
| `wait()` | 等待异步预取完成 |
| `get_layer_offset(layer_id)` | 获取某层的全局行偏移 |
