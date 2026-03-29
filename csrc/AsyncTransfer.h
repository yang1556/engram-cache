// ============================================================
// AsyncTransfer: 双缓冲异步 CPU→GPU 传输
// ============================================================
#pragma once

#include <cstddef>
#include <cuda_runtime.h>

class AsyncTransfer {
public:
    AsyncTransfer() = default;
    ~AsyncTransfer() { release(); }

    bool init(size_t buf_size, int device_id) {
        release();
        device_id_ = device_id;
        buf_size_ = buf_size;
        cudaSetDevice(device_id_);
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess)
            return false;
        for (int i = 0; i < 2; ++i)
            if (cudaMallocHost(&bufs_[i], buf_size_) != cudaSuccess) { release(); return false; }
        return true;
    }

    void transfer(void* gpu_dst, size_t bytes) {
        if (bytes > 0)
            cudaMemcpyAsync(gpu_dst, bufs_[cur_], bytes, cudaMemcpyHostToDevice, stream_);
    }

    void* buffer() const { return bufs_[cur_]; }
    size_t buffer_size() const { return buf_size_; }
    cudaStream_t stream() const { return stream_; }
    void sync() { if (stream_) cudaStreamSynchronize(stream_); }
    void swap() { cur_ ^= 1; }

private:
    void release() {
        if (stream_) {
            cudaSetDevice(device_id_);
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
        for (int i = 0; i < 2; ++i)
            if (bufs_[i]) { cudaFreeHost(bufs_[i]); bufs_[i] = nullptr; }
    }

    void* bufs_[2] = {};
    size_t buf_size_ = 0;
    int cur_ = 0;
    int device_id_ = 0;
    cudaStream_t stream_ = nullptr;
};
