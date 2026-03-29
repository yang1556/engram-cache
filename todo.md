当前实现的缺陷
1. 分类阶段是单线程的


for (int64_t i = 0; i < total; ++i) {
    int32_t loc = hot_cache_.lookup(ids[i]);
    // ...
}
8 batch × 32k tokens × 16 heads = 4M 次循环，单线程遍历。这个循环本身很快（每次只是数组查找），但在超大 batch 下可能成为瓶颈。可以并行化，但需要处理 hot/cold 两个 vector 的并发写入。

2. HotCache 的 remap 表太大


remap_.assign(max_id + 1, -1);  // 全局行号 → local index
如果 max_id 是 4400 万，这个数组就是 4400 万 × 4 字节 = 176MB。只为了缓存几十万行的热点，浪费了大量内存。应该用 hash map 或者分段映射。

3. 混合模式下 cold 传输效率低

有 hot cache 时，cold 条目在输出中的位置是不连续的。当前方案是 DMA 到 GPU staging buffer，再用 scatter kernel 写到正确位置。这多了一次 GPU 内存拷贝。更好的做法是在 CPU 端直接按目标 offset 写入 pinned buffer，然后整块传输覆盖 GPU 输出（hot 部分已经写好的不会被覆盖，因为 pinned buffer 对应位置是零或无关数据）。但这需要更精细的设计。

4. 没有 NUMA 感知

多 socket 机器上，线程可能跨 NUMA node 访问内存，延迟翻倍。应该用 mbind() 把 page 绑定到对应 NUMA node，并让 ThreadPool 的线程亲和到对应 CPU 核。

5. 没有错误处理和日志

CUDA 调用全部忽略了返回值（除了 init 阶段）。do_gather 里的 cudaMemcpyAsync、cudaMalloc 如果失败，会静默出错。生产环境需要检查每个 CUDA 调用。

6. prefetch_async 不是真正异步的


void prefetch_async(...) {
    do_gather(...);  // 内部 CPU gather 是同步阻塞的
}
void wait() { transfer_.sync(); }  // 只等 DMA
CPU gather 阶段（多线程 memcpy）是阻塞主线程的。真正的异步应该是 prefetch_async 立即返回，CPU gather 也在后台线程完成。需要一个额外的"调度线程"来编排 gather → DMA 流水线。

7. 双缓冲没有完全流水线化

当前实现在每个 chunk 内是串行的：先 gather 完，再发起 DMA。理想情况应该是：chunk N 的 DMA 和 chunk N+1 的 gather 同时进行。当前只在 chunk 间做了 swap，但 gather 和 DMA 没有真正重叠——因为 gather 写的是当前 buffer，DMA 读的也是当前 buffer，必须 gather 完才能 DMA。双缓冲的价值在于：gather 写 buffer A 的同时，buffer B 的上一轮 DMA 还在传输。当前代码在 c > 0 时先 sync 再 swap，实际上 sync 会等上一轮 DMA 完成，然后才开始本轮 gather，没有完全重叠。

8. 线程池的 std::function 有堆分配开销


tasks_.push({[&fn, b, e]{ fn(b, e); }});
每次 parallel_for 都会创建 std::function 对象，涉及堆分配。高频调用时（每个 chunk 一次）这个开销不可忽略。可以用固定大小的 task slot 或者无锁队列替代。

9. 没有指标统计

没有 hot cache 命中率、gather 延迟、DMA 延迟等统计。生产环境需要这些数据来调优 hot cache 大小和线程数。

功能上的缺陷有哪些，比如没有支持多层
功能缺陷
1. 不支持多层 Engram

论文用 layer 2 + layer 15 两个 Engram 层，每层有独立的 embedding 表。当前只有一张表，一个 Engine 实例只能服务一层。要么创建两个 Engine 实例（浪费线程池和 pinned buffer），要么改成内部管理多张表：


// 当前：单层
EngramEmbeddingEngine engine(total_rows, ...);

// 需要：多层，共享线程池和传输资源
EngramEmbeddingEngine engine({
    {layer_id=2,  total_rows=22M},
    {layer_id=15, total_rows=22M}
}, ...);
engine.gather(layer_id=2,  hash_ids);
engine.gather(layer_id=15, hash_ids);
2. 不支持多分支 (mHC)

论文的 backbone 有 4 个并行分支，每个分支有独立的 Key 投影但共享 Value 投影和 embedding 表。当前 Engine 只输出原始 embedding，不感知分支结构。这部分可以留给推理引擎做，但如果 Engine 能直接输出 [B, T, hc_mult, D] 会减少一次 reshape。

3. 不支持 decode 阶段的增量查询

Prefill 是一次性处理整个序列，decode 是每步只新增 1 个 token。当前 gather 接口每次都处理完整的 hash_ids，没有针对单 token 的快速路径。decode 时 1 个 token × 16 heads = 16 次查表 = 2KB，走完整的分类 → gather → DMA 流程开销太重。应该有一个轻量的 gather_single_token 接口。

4. 不支持投机预取 (Speculative Prefetch)

Decode 阶段可以根据当前 logits 的 top-K 候选 token，提前预取下一步可能需要的 embedding。当前没有这个接口。

5. 没有 hash 计算

N-gram 哈希计算（tokenizer 压缩 → N-gram 构造 → 多头哈希）完全不在组件内。推理引擎需要自己实现这部分，或者调用 Python 侧的 NgramHashMapping。如果 hash 计算也在 C++ 侧完成，可以省掉 Python → C++ 的 hash_ids 传递开销，并且在拿到 input_ids 的瞬间就开始预取。

6. 不支持动态热点更新

setup_hot_cache 只能在初始化时调用一次。如果输入分布漂移（比如从英文切到中文），热点表就不准了。缺少运行时统计访问频率、动态替换冷热行的机制。

7. 不支持多级缓存 (SSD 层)

论文提到三级缓存：GPU HBM → CPU DRAM → NVMe SSD。当前只有前两级。超大表（200GB）放不进 CPU 内存时，需要把冷 page mmap 到 SSD 文件，OS 按需换入。PagedEmbeddingTable 的 mmap 架构天然支持这个扩展，但还没实现。

8. 不支持分布式 (多卡分片)

论文训练时用 All-to-All 把表分片到多 GPU。推理时如果单机多卡，也可以把表分片到多张卡的 host memory，各卡只负责自己那部分的 gather。当前是单卡单表。