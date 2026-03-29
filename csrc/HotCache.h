// ============================================================
// HotCache: GPU 侧静态行缓存（bitmap + 开放寻址 hash table）
// 支持 miss 率监控 + 按需重建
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

}  // namespace engram

// 开放寻址 hash table：全局行号 → cache slot
class HotRemap {
public:
    void build(const int64_t* keys, size_t n) {
        if (n == 0) { capacity_ = 0; mask_ = 0; return; }

        capacity_ = 1;
        while (capacity_ < n * 2) capacity_ <<= 1;
        mask_ = capacity_ - 1;

        keys_.assign(capacity_, kEmpty);
        vals_.assign(capacity_, -1);

        for (size_t i = 0; i < n; ++i) {
            size_t slot = hash(keys[i]) & mask_;
            while (keys_[slot] != kEmpty)
                slot = (slot + 1) & mask_;
            keys_[slot] = keys[i];
            vals_[slot] = static_cast<int32_t>(i);
        }
    }

    int32_t lookup(int64_t key) const {
        if (capacity_ == 0) return -1;
        size_t slot = hash(key) & mask_;
        while (true) {
            if (keys_[slot] == key) return vals_[slot];
            if (keys_[slot] == kEmpty) return -1;
            slot = (slot + 1) & mask_;
        }
    }

    void clear() { keys_.clear(); vals_.clear(); capacity_ = 0; mask_ = 0; }
    size_t size() const { return capacity_; }

private:
    static constexpr int64_t kEmpty = -1;

    static size_t hash(int64_t key) {
        return static_cast<size_t>(static_cast<uint64_t>(key) * 0x9E3779B97F4A7C15ULL);
    }

    std::vector<int64_t> keys_;
    std::vector<int32_t> vals_;
    size_t capacity_ = 0;
    size_t mask_ = 0;
};

class HotCache {
public:
    HotCache() = default;
    ~HotCache() { release(); }

    // 初始化并加载热点行
    // hot_row_ids: 全局行号数组（离线统计的 top-K 高频行）
    // table: embedding 表，用于读取数据
    bool init(size_t num_hot, size_t row_bytes,
              const int64_t* hot_row_ids, const EmbeddingTable& table,
              int device_id) {
        release();
        if (num_hot == 0) return true;

        device_id_ = device_id;
        num_hot_ = num_hot;
        row_bytes_ = row_bytes;
        cudaSetDevice(device_id_);

        // ① 构建 bitmap：快速预筛（L3 cache 友好）
        int64_t max_id = 0;
        for (size_t i = 0; i < num_hot; ++i)
            max_id = std::max(max_id, hot_row_ids[i]);
        size_t bitmap_size = (static_cast<size_t>(max_id) >> 6) + 1;
        bitmap_.assign(bitmap_size, 0);
        for (size_t i = 0; i < num_hot; ++i)
            bitmap_[hot_row_ids[i] >> 6] |= (1ULL << (hot_row_ids[i] & 63));

        // ② 构建开放寻址 hash table
        remap_.build(hot_row_ids, num_hot);

        // ③ 分配 GPU 显存
        size_t total = num_hot * row_bytes;
        if (cudaMalloc(&gpu_data_, total) != cudaSuccess) { release(); return false; }

        // ④ 从 PagedTable 聚合到 pinned buffer → 一次性上传到 GPU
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

        // ⑤ 重置统计计数器
        total_lookups_.store(0, std::memory_order_relaxed);
        total_misses_.store(0, std::memory_order_relaxed);

        return true;
    }

    // 两层查找：bitmap 预筛 → hash table 精确查找
    int32_t lookup(int64_t row) {
        total_lookups_.fetch_add(1, std::memory_order_relaxed);

        if (row < 0) return -1;
        size_t idx = static_cast<size_t>(row) >> 6;
        if (idx >= bitmap_.size()) {
            total_misses_.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }

        // 第一层：bitmap（几 MB，大部分在 L3 cache）
        if (!((bitmap_[idx] >> (row & 63)) & 1)) {
            total_misses_.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }

        // 第二层：hash table（只有 hot 请求走到这里）
        int32_t slot = remap_.lookup(row);
        if (slot < 0)
            total_misses_.fetch_add(1, std::memory_order_relaxed);
        return slot;
    }

    // GPU scatter gather
    void gather(const int32_t* d_local_idx, const int64_t* d_dst_off,
                size_t count, void* gpu_output, cudaStream_t stream) {
        if (count > 0 && gpu_data_)
            engram::launch_hot_gather(gpu_data_, d_local_idx, d_dst_off,
                              count, row_bytes_, gpu_output, stream);
    }

    // miss 率监控
    float miss_rate() const {
        size_t total = total_lookups_.load(std::memory_order_relaxed);
        if (total == 0) return 0.0f;
        return static_cast<float>(total_misses_.load(std::memory_order_relaxed))
               / static_cast<float>(total);
    }

    bool should_rebuild(float threshold = 0.15f) const {
        return total_lookups_.load(std::memory_order_relaxed) > 10000
               && miss_rate() > threshold;
    }

    void reset_stats() {
        total_lookups_.store(0, std::memory_order_relaxed);
        total_misses_.store(0, std::memory_order_relaxed);
    }

    bool valid() const { return gpu_data_ != nullptr; }
    size_t num_hot() const { return num_hot_; }

private:
    void release() {
        if (gpu_data_) {
            cudaSetDevice(device_id_);
            cudaFree(gpu_data_);
            gpu_data_ = nullptr;
        }
        bitmap_.clear();
        remap_.clear();
        num_hot_ = 0;
        total_lookups_.store(0, std::memory_order_relaxed);
        total_misses_.store(0, std::memory_order_relaxed);
    }

    // GPU 显存
    void* gpu_data_ = nullptr;
    size_t num_hot_ = 0;
    size_t row_bytes_ = 0;
    int device_id_ = 0;

    // 两层查找
    std::vector<uint64_t> bitmap_;   // 快速预筛
    HotRemap remap_;                 // 精确查找

    // miss 率统计
    std::atomic<size_t> total_lookups_{0};
    std::atomic<size_t> total_misses_{0};
};
