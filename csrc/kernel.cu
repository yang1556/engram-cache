#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace engram {

// ============================================================
// hot_gather_kernel: scatter copy from src to output
// Each thread copies one row (row_bytes=128 = 8 x uint4).
// ============================================================
__global__ void hot_gather_kernel(
    const uint8_t* __restrict__ src,
    const int32_t* __restrict__ local_idx,  // NULL = sequential (tid)
    const int64_t* __restrict__ dst_off,
    size_t count, size_t row_bytes,
    uint8_t* __restrict__ output
) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    size_t src_idx = local_idx ? static_cast<size_t>(local_idx[tid]) : tid;
    const uint8_t* s = src + src_idx * row_bytes;
    uint8_t* d = output + dst_off[tid];

    const uint4* s4 = reinterpret_cast<const uint4*>(s);
    uint4* d4 = reinterpret_cast<uint4*>(d);
    size_t n4 = row_bytes / sizeof(uint4);

    #pragma unroll
    for (size_t i = 0; i < n4; ++i)
        d4[i] = s4[i];
}

void launch_hot_gather(const void* src, const int32_t* local_idx,
                       const int64_t* dst_off, size_t count,
                       size_t row_bytes, void* output, cudaStream_t stream) {
    if (count == 0) return;
    constexpr int kBlockSize = 256;
    int grid = static_cast<int>((count + kBlockSize - 1) / kBlockSize);
    hot_gather_kernel<<<grid, kBlockSize, 0, stream>>>(
        static_cast<const uint8_t*>(src), local_idx, dst_off,
        count, row_bytes, static_cast<uint8_t*>(output));
}

// ============================================================
// classify_and_gather_kernel: GPU-side hot/cold classification + hot gather
// Each thread handles one row:
//   - bitmap pre-filter → hash table lookup
//   - hit: copy from hot_data to output
//   - miss: mark cold_flags[tid] = 1, atomicAdd cold_count
// ============================================================
__device__ __forceinline__ size_t fibonacci_hash(int64_t key) {
    return static_cast<size_t>(static_cast<uint64_t>(key) * 0x9E3779B97F4A7C15ULL);
}

__global__ void classify_and_gather_kernel(
    const int64_t* __restrict__ ids,        // local row ids (before offset)
    size_t count,
    int64_t layer_offset,                   // added to each id to get global row
    const uint64_t* __restrict__ bitmap,    // GPU bitmap
    size_t bitmap_size,                     // number of uint64 words
    const int64_t* __restrict__ ht_keys,    // GPU hash table keys
    const int32_t* __restrict__ ht_vals,    // GPU hash table values
    size_t ht_mask,                         // hash table capacity - 1
    const uint8_t* __restrict__ hot_data,   // GPU hot cache data
    size_t row_bytes,
    uint8_t* __restrict__ output,           // final output
    int32_t* __restrict__ cold_count,       // atomic counter for cold entries
    int64_t* __restrict__ cold_ids_out,     // compact cold row ids (global)
    int64_t* __restrict__ cold_byte_off_out // compact cold byte offsets in output
) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;

    int64_t row = ids[tid] + layer_offset;

    // bitmap pre-filter
    size_t word_idx = static_cast<size_t>(static_cast<uint64_t>(row) >> 6);
    if (row >= 0 && word_idx < bitmap_size) {
        uint64_t word = bitmap[word_idx];
        if (word & (1ULL << (row & 63))) {
            // hash table lookup (open addressing, linear probing)
            size_t slot = fibonacci_hash(row) & ht_mask;
            while (true) {
                int64_t k = ht_keys[slot];
                if (k == row) {
                    // hit: gather from hot_data
                    int32_t local = ht_vals[slot];
                    const uint4* s = reinterpret_cast<const uint4*>(
                        hot_data + static_cast<size_t>(local) * row_bytes);
                    uint4* d = reinterpret_cast<uint4*>(
                        output + tid * row_bytes);
                    size_t n4 = row_bytes / sizeof(uint4);
                    #pragma unroll
                    for (size_t i = 0; i < n4; ++i)
                        d[i] = s[i];
                    return;
                }
                if (k == -1) break;  // empty slot
                slot = (slot + 1) & ht_mask;
            }
        }
    }

    // miss: compact output via atomic index
    int32_t idx = atomicAdd(cold_count, 1);
    cold_ids_out[idx] = row;
    cold_byte_off_out[idx] = static_cast<int64_t>(tid) * static_cast<int64_t>(row_bytes);
}

void launch_classify_and_gather(
    const int64_t* ids, size_t count,
    int64_t layer_offset,
    const uint64_t* bitmap, size_t bitmap_size,
    const int64_t* ht_keys, const int32_t* ht_vals, size_t ht_mask,
    const uint8_t* hot_data, size_t row_bytes,
    uint8_t* output,
    int32_t* cold_count,
    int64_t* cold_ids_out, int64_t* cold_byte_off_out,
    cudaStream_t stream)
{
    if (count == 0) return;
    constexpr int kBlockSize = 256;
    int grid = static_cast<int>((count + kBlockSize - 1) / kBlockSize);
    classify_and_gather_kernel<<<grid, kBlockSize, 0, stream>>>(
        ids, count, layer_offset, bitmap, bitmap_size,
        ht_keys, ht_vals, ht_mask,
        hot_data, row_bytes, output,
        cold_count, cold_ids_out, cold_byte_off_out);
}

}  // namespace engram
