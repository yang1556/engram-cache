#pragma once

#include <vector>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <sys/mman.h>

class EmbeddingTable {
public:
    EmbeddingTable() = default;
    ~EmbeddingTable() { release(); }
    EmbeddingTable(const EmbeddingTable&) = delete;
    EmbeddingTable& operator=(const EmbeddingTable&) = delete;
          
    bool init(size_t total_rows, size_t row_bytes, size_t page_size_bytes, bool use_huge_pages) {
        release();
        total_rows_ = total_rows;
        row_bytes_ = row_bytes;
        page_size_bytes_ = page_size_bytes;
        rows_per_page_ = page_size_bytes_ / row_bytes_;
        if (rows_per_page_ == 0) return false;

        size_t num_pages = (total_rows_ + rows_per_page_ - 1) / rows_per_page_;
        pages_.reserve(num_pages);

        for (size_t i = 0; i < num_pages; ++i) {
            void* ptr = nullptr;
            if (use_huge_pages) {
                ptr = mmap(nullptr, page_size_bytes_, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
                if (ptr == MAP_FAILED) ptr = nullptr;
            }
            if (!ptr) {
                ptr = mmap(nullptr, page_size_bytes_, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (ptr == MAP_FAILED) { release(); return false; }
            }
            pages_.push_back(ptr);
        }
        return true;
    }
    // 从 torch tensor 加载 embedding 表
    void load(const void* data, size_t num_rows) {
        num_rows = std::min(num_rows, total_rows_);
        const uint8_t* src = static_cast<const uint8_t*>(data);
        size_t loaded = 0;
        for (size_t p = 0; p < pages_.size() && loaded < num_rows; ++p) {
            size_t rows_in_page = std::min(rows_per_page_, num_rows - loaded);
            std::memcpy(pages_[p], src + loaded * row_bytes_, rows_in_page * row_bytes_);
            loaded += rows_in_page;
        }
    }

    void load(const void* data, size_t num_rows, size_t start_row) {
        if (start_row >= total_rows_) return;
        num_rows = std::min(num_rows, total_rows_ - start_row);
        const uint8_t* src = static_cast<const uint8_t*>(data);
        for (size_t r = 0; r < num_rows; ++r) {
            size_t row_id = start_row + r;
            size_t page_idx = row_id / rows_per_page_;
            size_t offset = (row_id % rows_per_page_) * row_bytes_;
            std::memcpy(static_cast<uint8_t*>(pages_[page_idx]) + offset,
                        src + r * row_bytes_, row_bytes_);
        }
    }

    inline const void* row_ptr(size_t row_id) const {
        return static_cast<const uint8_t*>(pages_[row_id / rows_per_page_])
               + (row_id % rows_per_page_) * row_bytes_;
    }

    size_t total_rows() const { return total_rows_; }
    size_t row_bytes() const { return row_bytes_; }
    size_t rows_per_page() const { return rows_per_page_; }


private:
    void release() {
        for (auto* p : pages_) {
            if (p && p != MAP_FAILED) munmap(p, page_size_bytes_);
        }
        pages_.clear();
        total_rows_ = 0;
    }
    
    size_t total_rows_ = 0;
    size_t row_bytes_ = 0;
    size_t page_size_bytes_ = 0;
    size_t rows_per_page_ = 0;
    std::vector<void*>  pages_;
};