// ============================================================
// HotCache: GPU 侧静态行缓存
// bitmap + 开放寻址 hash table 均在 GPU 上，支持 GPU 侧分类
// ============================================================
#pragma once

#include <vector>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <cuda_runtime.h>

#include "EmbeddingTable.h"

namespace engram {

void launch_hot_gather(const void* src, const int32_t* local_idx,
                       const int64_t* dst_off, size_t count,
                       size_t row_bytes, void* output, cudaStream_t stream);

void launch_classify_and_gather(
    const int64_t* ids, size_t count,
    int64_t layer_offset,
    const uint64_t* bitmap, size_t bitmap_size,
    const int64_t* ht_keys, const int32_t* ht_vals, size_t ht_mask,
    const uint8_t* hot_data, size_t row_bytes,
    uint8_t* output,
    int32_t* cold_count,
    int64_t* cold_ids_out, int64_t* cold_byte_off_out,
    cudaStream_t stream);

}  // namespace engram

class HotCache {
public:
    HotCache() = default;
    ~HotCache() { release(); }

    HotCache(const HotCache&) = delete;
    HotCache& operator=(const HotCache&) = delete;

    // 初始化并加载热点行
    bool init(size_t num_hot, size_t row_bytes,
              const int64_t* hot_row_ids, const EmbeddingTable& table,
              int device_id) {
        release();
        if (num_hot == 0) return true;

        device_id_ = device_id;
        num_hot_ = num_hot;
        row_bytes_ = row_bytes;
        cudaSetDevice(device_id_);

        // ① 构建 bitmap (CPU 侧)
        int64_t max_id = 0;
        for (size_t i = 0; i < num_hot; ++i)
            max_id = std::max(max_id, hot_row_ids[i]);
        bitmap_size_ = (static_cast<size_t>(max_id) >> 6) + 1;
        std::vector<uint64_t> bitmap_cpu(bitmap_size_, 0);
        for (size_t i = 0; i < num_hot; ++i)
            bitmap_cpu[hot_row_ids[i] >> 6] |= (1ULL << (hot_row_ids[i] & 63));

        // ② 构建开放寻址 hash table (CPU 侧)
        ht_capacity_ = 1;
        while (ht_capacity_ < num_hot * 2) ht_capacity_ <<= 1;
        ht_mask_ = ht_capacity_ - 1;

        std::vector<int64_t> ht_keys_cpu(ht_capacity_, kEmpty);
        std::vector<int32_t> ht_vals_cpu(ht_capacity_, -1);

        for (size_t i = 0; i < num_hot; ++i) {
            size_t slot = fib_hash(hot_row_ids[i]) & ht_mask_;
            while (ht_keys_cpu[slot] != kEmpty)
                slot = (slot + 1) & ht_mask_;
            ht_keys_cpu[slot] = hot_row_ids[i];
            ht_vals_cpu[slot] = static_cast<int32_t>(i);
        }

        // ③ 分配 GPU 显存并上传 bitmap + hash table
        if (cudaMalloc(&d_bitmap_, bitmap_size_ * sizeof(uint64_t)) != cudaSuccess) { release(); return false; }
        if (cudaMalloc(&d_ht_keys_, ht_capacity_ * sizeof(int64_t)) != cudaSuccess) { release(); return false; }
        if (cudaMalloc(&d_ht_vals_, ht_capacity_ * sizeof(int32_t)) != cudaSuccess) { release(); return false; }

        cudaMemcpy(d_bitmap_, bitmap_cpu.data(), bitmap_size_ * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ht_keys_, ht_keys_cpu.data(), ht_capacity_ * sizeof(int64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ht_vals_, ht_vals_cpu.data(), ht_capacity_ * sizeof(int32_t), cudaMemcpyHostToDevice);

        // ④ 分配 GPU 显存存放 hot 行数据
        size_t total = num_hot * row_bytes;
        if (cudaMalloc(&gpu_data_, total) != cudaSuccess) { release(); return false; }

        // ⑤ 从 EmbeddingTable 聚合到 pinned buffer → 一次性上传
        void* pinned = nullptr;
        cudaMallocHost(&pinned, total);
        if (pinned) {
            auto* p = static_cast<uint8_t*>(pinned);
            for (size_t i = 0; i < num_hot; ++i)
                std::memcpy(p + i * row_bytes,
                            table.row_ptr(static_cast<size_t>(hot_row_ids[i])),
                            row_bytes);
            cudaMemcpy(gpu_data_, pinned, total, cudaMemcpyHostToDevice);
            cudaFreeHost(pinned);
        } else {
            for (size_t i = 0; i < num_hot; ++i) {
                const void* src = table.row_ptr(static_cast<size_t>(hot_row_ids[i]));
                cudaMemcpy(static_cast<uint8_t*>(gpu_data_) + i * row_bytes,
                           src, row_bytes, cudaMemcpyHostToDevice);
            }
        }

        // ⑥ 分配 cold_flags + cold_count GPU 缓冲
        // 延迟分配，在 classify_gather 时按需分配

        // ⑦ 重置统计
        total_lookups_.store(0, std::memory_order_relaxed);
        total_hits_.store(0, std::memory_order_relaxed);

        return true;
    }

    // GPU 侧分类 + hot gather，返回 cold 数量
    // ids: GPU 上的全局行号, output: GPU 输出
    // cold_flags: GPU 上的标记数组 (调用方分配)
    // cold_count: GPU 上的 atomic 计数器 (调用方分配并清零)
    void classify_gather(const int64_t* d_ids, size_t count,
                         int64_t layer_offset,
                         uint8_t* output,
                         int32_t* d_cold_count,
                         int64_t* d_cold_ids_out,
                         int64_t* d_cold_byte_off_out,
                         cudaStream_t stream) {
        if (count == 0 || !gpu_data_) return;
        engram::launch_classify_and_gather(
            d_ids, count, layer_offset,
            d_bitmap_, bitmap_size_,
            d_ht_keys_, d_ht_vals_, ht_mask_,
            static_cast<const uint8_t*>(gpu_data_), row_bytes_,
            output, d_cold_count,
            d_cold_ids_out, d_cold_byte_off_out, stream);
    }

    // 旧接口：GPU scatter gather (仍保留给 cold scatter 复用)
    void gather(const int32_t* d_local_idx, const int64_t* d_dst_off,
                size_t count, void* gpu_output, cudaStream_t stream) {
        if (count > 0 && gpu_data_)
            engram::launch_hot_gather(gpu_data_, d_local_idx, d_dst_off,
                              count, row_bytes_, gpu_output, stream);
    }

    // 统计 (由 engine 在 classify_gather 后更新)
    void add_stats(size_t lookups, size_t hits) {
        total_lookups_.fetch_add(lookups, std::memory_order_relaxed);
        total_hits_.fetch_add(hits, std::memory_order_relaxed);
    }

    float miss_rate() const {
        size_t total = total_lookups_.load(std::memory_order_relaxed);
        if (total == 0) return 0.0f;
        size_t hits = total_hits_.load(std::memory_order_relaxed);
        return static_cast<float>(total - hits) / static_cast<float>(total);
    }

    bool should_rebuild(float threshold = 0.15f) const {
        return total_lookups_.load(std::memory_order_relaxed) > 10000
               && miss_rate() > threshold;
    }

    void reset_stats() {
        total_lookups_.store(0, std::memory_order_relaxed);
        total_hits_.store(0, std::memory_order_relaxed);
    }

    bool valid() const { return gpu_data_ != nullptr; }
    size_t num_hot() const { return num_hot_; }

private:
    static constexpr int64_t kEmpty = -1;

    static size_t fib_hash(int64_t key) {
        return static_cast<size_t>(static_cast<uint64_t>(key) * 0x9E3779B97F4A7C15ULL);
    }

    void release() {
        if (gpu_data_)   { cudaSetDevice(device_id_); cudaFree(gpu_data_);   gpu_data_ = nullptr; }
        if (d_bitmap_)   { cudaFree(d_bitmap_);   d_bitmap_ = nullptr; }
        if (d_ht_keys_)  { cudaFree(d_ht_keys_);  d_ht_keys_ = nullptr; }
        if (d_ht_vals_)  { cudaFree(d_ht_vals_);  d_ht_vals_ = nullptr; }
        num_hot_ = 0;
        bitmap_size_ = 0;
        ht_capacity_ = 0;
        ht_mask_ = 0;
        total_lookups_.store(0, std::memory_order_relaxed);
        total_hits_.store(0, std::memory_order_relaxed);
    }

    // GPU 显存
    void* gpu_data_ = nullptr;          // hot 行数据
    uint64_t* d_bitmap_ = nullptr;      // bitmap
    int64_t* d_ht_keys_ = nullptr;      // hash table keys
    int32_t* d_ht_vals_ = nullptr;      // hash table values
    size_t num_hot_ = 0;
    size_t row_bytes_ = 0;
    int device_id_ = 0;

    // hash table 参数
    size_t bitmap_size_ = 0;
    size_t ht_capacity_ = 0;
    size_t ht_mask_ = 0;

    // miss 率统计
    std::atomic<size_t> total_lookups_{0};
    std::atomic<size_t> total_hits_{0};
};
