#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace engram {

__global__ void hot_gather_kernel(
    const uint8_t* __restrict__ src,
    const int32_t* __restrict__ local_idx,
    const int64_t* __restrict__ dst_off,
    size_t count, size_t row_bytes,
    uint8_t* __restrict__ output
) {
    size_t idx = blockIdx.x;
    if (idx >= count) return;

    const uint8_t* s = src + static_cast<size_t>(local_idx[idx]) * row_bytes;
    uint8_t* d = output + dst_off[idx];

    // 16-byte vectorized copy
    size_t n4 = row_bytes / sizeof(uint4);
    const uint4* s4 = reinterpret_cast<const uint4*>(s);
    uint4* d4 = reinterpret_cast<uint4*>(d);
    for (size_t i = threadIdx.x; i < n4; i += blockDim.x)
        d4[i] = s4[i];

    // remainder
    size_t done = n4 * sizeof(uint4);
    for (size_t i = done + threadIdx.x; i < row_bytes; i += blockDim.x)
        d[i] = s[i];
}

void launch_hot_gather(const void* src, const int32_t* local_idx,
                       const int64_t* dst_off, size_t count,
                       size_t row_bytes, void* output, cudaStream_t stream) {
    if (count == 0) return;
    // row_bytes=128 → 8 uint4 loads, 32 threads sufficient
    hot_gather_kernel<<<static_cast<int>(count), 32, 0, stream>>>(
        static_cast<const uint8_t*>(src), local_idx, dst_off,
        count, row_bytes, static_cast<uint8_t*>(output));
}

}  // namespace engram
