#pragma once

#include "common.h"
#include <vector>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <queue>
#include <functional>
#include <cstring>
#include <unordered_map>
#include <sys/mman.h>

#include "ThreadPool.h"
#include "EmbeddingTable.h"
#include "HotCache.h"
#include "AsyncTransfer.h"
namespace engram {

// ============================================================
// EngramEmbeddingEngine: 顶层引擎（多层支持）
// ============================================================
class EngramEmbeddingEngine {
public:
    // layer_ids: 各层 ID, num_rows_per_layer: 每层行数（各层相同）
    EngramEmbeddingEngine(std::vector<int64_t> layer_ids,
                          int64_t num_rows_per_layer,
                          int64_t row_dim, int64_t num_heads,
                          int64_t num_threads, int64_t device_id,
                          bool use_huge_pages, int64_t pinned_buf_mb,
                          torch::ScalarType dtype = torch::kFloat16) 
        : row_dim_(row_dim), num_heads_(num_heads), dtype_(dtype), device_id_(device_id), rows_per_layer_(num_rows_per_layer)
        {
        TORCH_CHECK(!layer_ids.empty(), "must have at least one layer");
        TORCH_CHECK(num_rows_per_layer > 0, "num_rows_per_layer must be positive");

        
        row_bytes_ = row_dim * torch::elementSize(dtype);

        for (size_t i = 0; i < layer_ids.size(); ++i) {
            int lid = static_cast<int>(layer_ids[i]);
            layer_offsets_[lid] = i * rows_per_layer_;
        }

        total_rows_ = static_cast<int64_t>(layer_ids.size() * rows_per_layer_);

        table_.init(total_rows_, row_bytes_, 2 * 1024 * 1024, use_huge_pages);
        pool_ = std::make_unique<ThreadPool>(num_threads);
        transfer_.init(pinned_buf_mb * 1024 * 1024, device_id_);
    }

    ~EngramEmbeddingEngine() { free_classify_buf(); free_cold_scatter(); }

    // 按层加载 embedding 权重
    void load_table(int64_t layer_id, torch::Tensor data) {
        TORCH_CHECK(data.is_cpu(), "data must be on CPU");
        TORCH_CHECK(data.dim() == 2, "data must be 2D [num_rows, row_dim]");
        TORCH_CHECK(data.dtype() == dtype_, "data dtype mismatch");
        TORCH_CHECK(data.is_contiguous(), "data must be contiguous");

        int lid = static_cast<int>(layer_id);
        TORCH_CHECK(layer_offsets_.count(lid), "unknown layer_id: ", layer_id);

        size_t start_row = layer_offsets_[lid];
        TORCH_CHECK(static_cast<size_t>(data.size(0)) == rows_per_layer_,
                    "row count mismatch for layer ", layer_id,
                    ": got ", data.size(0), ", expected ", rows_per_layer_);

        table_.load(data.data_ptr(), rows_per_layer_, start_row);
    }

    // 设置静态热点缓存（离线统计的 top-K 高频行）
    void setup_hot_cache(torch::Tensor hot_row_ids) {
        TORCH_CHECK(hot_row_ids.is_cpu() && hot_row_ids.dim() == 1, "hot_row_ids: 1D CPU int64");
        TORCH_CHECK(hot_row_ids.dtype() == torch::kInt64, "hot_row_ids must be int64");

        hot_cache_.init(hot_row_ids.size(0), row_bytes_,
                        hot_row_ids.data_ptr<int64_t>(), table_, device_id_);
    }

    // 重建缓存（分布漂移时调用，用新的热点行替换）
    void rebuild_hot_cache(torch::Tensor hot_row_ids) {
        setup_hot_cache(hot_row_ids);
    }

    // 查询 miss 率（推理引擎定期检查，超过阈值触发 rebuild）
    float hot_cache_miss_rate() const { return hot_cache_.miss_rate(); }
    bool hot_cache_should_rebuild(float threshold = 0.15f) const {
        return hot_cache_.should_rebuild(threshold);
    }
    void reset_hot_cache_stats() { hot_cache_.reset_stats(); }

    // 按层 gather: hash_ids 是层内局部行号，内部加 offset 转全局
    torch::Tensor gather(int64_t layer_id, torch::Tensor hash_ids) {
        TORCH_CHECK(hash_ids.is_cpu() && hash_ids.dtype() == torch::kInt64, "hash_ids: CPU int64");
        TORCH_CHECK(hash_ids.dim() == 2 && hash_ids.size(1) == num_heads_,
                     "hash_ids shape must be [num_tokens, num_heads]");

        int lid = static_cast<int>(layer_id);
        TORCH_CHECK(layer_offsets_.count(lid), "unknown layer_id: ", layer_id);
        int64_t offset = static_cast<int64_t>(layer_offsets_[lid]);

        int64_t num_tokens = hash_ids.size(0);
        int64_t total = num_tokens * num_heads_;
        auto* ids = hash_ids.data_ptr<int64_t>();

        // 加 offset 转全局行号
        offset_ids_.resize(total);
        for (int64_t i = 0; i < total; ++i)
            offset_ids_[i] = ids[i] + offset;

        auto opts = torch::TensorOptions().dtype(dtype_).device(torch::kCUDA, device_id_);
        torch::Tensor output = torch::empty({num_tokens, num_heads_, row_dim_}, opts);

        do_gather(offset_ids_.data(), total, output.data_ptr());
        return output;
    }

    // 按层异步预取
    void prefetch_async(int64_t layer_id, torch::Tensor hash_ids, torch::Tensor gpu_output) {
        TORCH_CHECK(hash_ids.is_cpu() && hash_ids.dtype() == torch::kInt64, "hash_ids: CPU int64");
        TORCH_CHECK(gpu_output.is_cuda() && gpu_output.dtype() == dtype_, "gpu_output: CUDA dtype mismatch");

        int lid = static_cast<int>(layer_id);
        TORCH_CHECK(layer_offsets_.count(lid), "unknown layer_id: ", layer_id);
        int64_t offset = static_cast<int64_t>(layer_offsets_[lid]);

        int64_t total = hash_ids.numel();
        auto* ids = hash_ids.data_ptr<int64_t>();

        offset_ids_.resize(total);
        for (int64_t i = 0; i < total; ++i)
            offset_ids_[i] = ids[i] + offset;

        do_gather(offset_ids_.data(), total, gpu_output.data_ptr());
    }

    void wait() { transfer_.sync(); }

    // 查询某层的 offset（构建全局 hot_row_ids 时需要）
    int64_t get_layer_offset(int64_t layer_id) {
        int lid = static_cast<int>(layer_id);
        TORCH_CHECK(layer_offsets_.count(lid), "unknown layer_id: ", layer_id);
        return static_cast<int64_t>(layer_offsets_[lid]);
    }

private:
    void do_gather(const int64_t* ids, int64_t total, void* gpu_out) {
        bool has_hot = hot_cache_.valid();
        cudaStream_t stream = transfer_.stream();

        if (has_hot) {
            // ====== GPU 侧分类 + hot gather ======
            ensure_classify_buf(total);

            // 上传 ids 到 GPU
            cudaMemcpyAsync(d_ids_, ids, total * sizeof(int64_t),
                            cudaMemcpyHostToDevice, stream);

            // 清零 cold_count
            cudaMemsetAsync(d_cold_count_, 0, sizeof(int32_t), stream);

            // GPU kernel: 分类 + hot gather (hot 行直接写到 gpu_out)
            hot_cache_.classify_gather(
                d_ids_, total,
                static_cast<uint8_t*>(gpu_out),
                d_cold_flags_, d_cold_count_, stream);

            // 下载 cold_flags 和 cold_count 到 CPU
            cold_flags_cpu_.resize(total);
            int32_t cold_count = 0;
            cudaMemcpyAsync(cold_flags_cpu_.data(), d_cold_flags_,
                            total * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(&cold_count, d_cold_count_,
                            sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);  // 等 flags 回来

            // 更新统计
            hot_cache_.add_stats(total, total - cold_count);

            if (cold_count == 0) return;  // 全部 hot，完成

            // 收集 cold 行的 id 和输出偏移
            cold_ids_.clear();
            cold_off_.clear();
            cold_ids_.reserve(cold_count);
            cold_off_.reserve(cold_count);
            for (int64_t i = 0; i < total; ++i) {
                if (cold_flags_cpu_[i]) {
                    cold_ids_.push_back(ids[i]);
                    cold_off_.push_back(static_cast<size_t>(i) * row_bytes_);
                }
            }

            // cold 路径：CPU gather → pinned → DMA + scatter
            do_cold_gather(gpu_out, stream, /*all_cold=*/false);

        } else {
            // ====== 无 hot cache，全部走 cold ======
            cold_ids_.resize(total);
            cold_off_.resize(total);
            for (int64_t i = 0; i < total; ++i) {
                cold_ids_[i] = ids[i];
                cold_off_[i] = static_cast<size_t>(i) * row_bytes_;
            }
            do_cold_gather(gpu_out, stream, /*all_cold=*/true);
        }

        transfer_.sync();
    }

    // cold 路径：CPU 多线程 gather → pinned → async DMA（分批 + 双缓冲）
    void do_cold_gather(void* gpu_out, cudaStream_t stream, bool all_cold) {
        size_t n = cold_ids_.size();
        if (n == 0) return;

        size_t chunk_rows = transfer_.buffer_size() / row_bytes_;
        size_t num_chunks = (n + chunk_rows - 1) / chunk_rows;

        if (!all_cold) {
            ensure_cold_scatter(n);
        }

        for (size_t c = 0; c < num_chunks; ++c) {
            size_t begin = c * chunk_rows;
            size_t end = std::min(begin + chunk_rows, n);
            size_t count = end - begin;

            // 真正的双缓冲流水线：
            // chunk 0: gather→bufA, DMA bufA
            // chunk 1: swap→bufB, gather→bufB, DMA bufB  (DMA bufA 和 gather1 重叠)
            // chunk 2: sync(等bufA完成), swap→bufA, gather→bufA, DMA bufA
            // 只在需要复用 buffer 时才 sync（c >= 2）
            if (c >= 2) {
                transfer_.sync();
            }
            if (c > 0) {
                transfer_.swap();
            }

            auto* buf = static_cast<uint8_t*>(transfer_.buffer());

            // CPU 多线程 gather 当前 chunk → pinned buffer
            pool_->parallel_for(count, 64, [&](size_t b, size_t e) {
                for (size_t i = b; i < e; ++i) {
                    auto* src = table_.row_ptr(
                        static_cast<size_t>(cold_ids_[begin + i]));
                    if (i + 4 < e)
                        __builtin_prefetch(table_.row_ptr(
                            static_cast<size_t>(cold_ids_[begin + i + 4])), 0, 0);
                    std::memcpy(buf + i * row_bytes_, src, row_bytes_);
                }
            });

            if (all_cold) {
                auto* dst = static_cast<uint8_t*>(gpu_out) + begin * row_bytes_;
                transfer_.transfer(dst, count * row_bytes_);
            } else {
                transfer_.transfer(d_cold_staging_, count * row_bytes_);

                cold_local_seq_.resize(count);
                for (size_t i = 0; i < count; ++i)
                    cold_local_seq_[i] = static_cast<int32_t>(i);

                cudaMemcpyAsync(d_cold_local_idx_, cold_local_seq_.data(),
                                count * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

                cold_off_i64_.resize(count);
                for (size_t i = 0; i < count; ++i)
                    cold_off_i64_[i] = static_cast<int64_t>(cold_off_[begin + i]);
                cudaMemcpyAsync(d_cold_dst_off_, cold_off_i64_.data(),
                                count * sizeof(int64_t), cudaMemcpyHostToDevice, stream);

                launch_hot_gather(d_cold_staging_, d_cold_local_idx_, d_cold_dst_off_,
                                 count, row_bytes_, gpu_out, stream);
            }
        }
    }

    // GPU 分类所需缓冲
    void ensure_classify_buf(size_t n) {
        if (n <= classify_cap_) return;
        free_classify_buf();
        cudaSetDevice(device_id_);
        cudaMalloc(&d_ids_, n * sizeof(int64_t));
        cudaMalloc(&d_cold_flags_, n * sizeof(int32_t));
        cudaMalloc(&d_cold_count_, sizeof(int32_t));
        classify_cap_ = n;
    }
    void free_classify_buf() {
        cudaSetDevice(device_id_);
        if (d_ids_)        { cudaFree(d_ids_);        d_ids_ = nullptr; }
        if (d_cold_flags_) { cudaFree(d_cold_flags_); d_cold_flags_ = nullptr; }
        if (d_cold_count_) { cudaFree(d_cold_count_); d_cold_count_ = nullptr; }
        classify_cap_ = 0;
    }

    // 混合模式下 cold scatter 所需的 GPU 缓冲
    void ensure_cold_scatter(size_t n) {
        size_t chunk = transfer_.buffer_size() / row_bytes_;
        size_t need = std::min(n, chunk);  // 每批最多 chunk 条
        if (need <= cold_scatter_cap_) return;
        free_cold_scatter();
        cudaSetDevice(device_id_);
        cudaMalloc(&d_cold_staging_, need * row_bytes_);
        cudaMalloc(&d_cold_local_idx_, need * sizeof(int32_t));
        cudaMalloc(&d_cold_dst_off_, need * sizeof(int64_t));
        cold_scatter_cap_ = need;
    }
    void free_cold_scatter() {
        cudaSetDevice(device_id_);
        if (d_cold_staging_)   { cudaFree(d_cold_staging_);   d_cold_staging_ = nullptr; }
        if (d_cold_local_idx_) { cudaFree(d_cold_local_idx_); d_cold_local_idx_ = nullptr; }
        if (d_cold_dst_off_)   { cudaFree(d_cold_dst_off_);   d_cold_dst_off_ = nullptr; }
        cold_scatter_cap_ = 0;
    }

private:
    int64_t total_rows_, row_dim_, num_heads_;
    size_t row_bytes_;
    torch::ScalarType dtype_;
    int64_t device_id_;

    // 多层映射: layer_id → offset
    std::unordered_map<int, size_t> layer_offsets_;
    int64_t rows_per_layer_;

    EmbeddingTable table_;
    HotCache hot_cache_;
    std::unique_ptr<ThreadPool> pool_;
    AsyncTransfer transfer_;

    // offset 转换缓冲 (reused)
    std::vector<int64_t> offset_ids_;

    // GPU 分类缓冲 (reused)
    int64_t* d_ids_ = nullptr;
    int32_t* d_cold_flags_ = nullptr;
    int32_t* d_cold_count_ = nullptr;
    size_t classify_cap_ = 0;
    std::vector<int32_t> cold_flags_cpu_;

    // cold 路径 (reused)
    std::vector<int64_t> cold_ids_;
    std::vector<size_t> cold_off_;

    // cold scatter scratch (reused, 混合模式)
    void* d_cold_staging_ = nullptr;
    int32_t* d_cold_local_idx_ = nullptr;
    int64_t* d_cold_dst_off_ = nullptr;
    size_t cold_scatter_cap_ = 0;
    std::vector<int32_t> cold_local_seq_;
    std::vector<int64_t> cold_off_i64_;
};

}  // namespace engram
