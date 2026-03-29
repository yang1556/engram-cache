"""
Engram Embedding Engine 使用示例
展示完整的 构造 → 加载权重 → 设置热点缓存 → gather → 正确性验证 流程
"""
import torch
import numpy as np
from engram_cache.ffi import EngramLib

# ============================================================
# 1. 配置参数（和 demo 对齐）
# ============================================================
layer_ids = [2, 15]
n_head_per_ngram = 8
max_ngram_size = 3
num_heads = (max_ngram_size - 1) * n_head_per_ngram  # = 16
per_head_dim = 64
dtype = torch.float16
num_rows_per_layer = 1000  # 小规模用于验证正确性

# ============================================================
# 2. 构造引擎
# ============================================================
engine = EngramLib.create_engine(
    layer_ids=layer_ids,
    num_rows_per_layer=num_rows_per_layer,
    row_dim=per_head_dim,
    num_heads=num_heads,
    num_threads=4,
    device_id=0,
    use_huge_pages=False,
    pinned_buf_mb=16,
    dtype=dtype,
)
print("engine created")

# ============================================================
# 3. 加载每层的 embedding 权重（保留引用用于验证）
# ============================================================
weights = {}
for lid in layer_ids:
    w = torch.randn(num_rows_per_layer, per_head_dim, dtype=dtype)
    engine.load_table(lid, w)
    weights[lid] = w
    print(f"layer {lid} loaded: {w.shape}")

# ============================================================
# 4. 正确性验证（无 hot cache）
# ============================================================
hash_ids = torch.randint(0, num_rows_per_layer, (8, num_heads), dtype=torch.int64)

for lid in layer_ids:
    out = engine.gather(lid, hash_ids)  # [8, 16, 64] CUDA
    ref = weights[lid][hash_ids.flatten()].reshape(8, num_heads, per_head_dim).cuda()
    diff = (out - ref).abs().max().item()
    print(f"layer {lid} max diff (no hot cache): {diff}")
    assert diff == 0.0, f"MISMATCH: {diff}"

print("correctness verified (no hot cache)")

# ============================================================
# 5. 设置热点缓存
# ============================================================
# layer 2 offset=0, layer 15 offset=1000
hot_row_ids = list(range(0, 500)) + list(range(1000, 1500))
engine.setup_hot_cache(torch.tensor(hot_row_ids, dtype=torch.int64))
print(f"hot cache setup: {len(hot_row_ids)} rows")

# ============================================================
# 6. 正确性验证（有 hot cache，混合 hot/cold 路径）
# ============================================================
for lid in layer_ids:
    out = engine.gather(lid, hash_ids)
    ref = weights[lid][hash_ids.flatten()].reshape(8, num_heads, per_head_dim).cuda()
    diff = (out - ref).abs().max().item()
    print(f"layer {lid} max diff (with hot cache): {diff}")
    assert diff == 0.0, f"MISMATCH: {diff}"

print(f"correctness verified (with hot cache), miss_rate={engine.hot_cache_miss_rate():.4f}")

# ============================================================
# 7. prefetch_async 正确性验证
# ============================================================
for lid in layer_ids:
    gpu_buf = torch.empty(8, num_heads, per_head_dim, dtype=dtype, device="cuda:0")
    engine.prefetch_async(lid, hash_ids, gpu_buf)
    engine.wait()
    ref = weights[lid][hash_ids.flatten()].reshape(8, num_heads, per_head_dim).cuda()
    diff = (gpu_buf - ref).abs().max().item()
    print(f"layer {lid} prefetch max diff: {diff}")
    assert diff == 0.0, f"MISMATCH: {diff}"

print("prefetch correctness verified")

# ============================================================
# 8. 监控热点缓存
# ============================================================
miss_rate = engine.hot_cache_miss_rate()
print(f"miss_rate={miss_rate:.4f}")
if engine.hot_cache_should_rebuild(threshold=0.15):
    engine.rebuild_hot_cache(torch.tensor(hot_row_ids, dtype=torch.int64))
    engine.reset_hot_cache_stats()
    print("hot cache rebuilt")

print("ALL TESTS PASSED")
