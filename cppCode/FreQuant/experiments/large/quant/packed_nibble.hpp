#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace cpu_cpp_baselines {

class PackedNibbleMatrix {
   public:
    PackedNibbleMatrix() = default;
    PackedNibbleMatrix(int rows, int cols) { resize(rows, cols); }

    void resize(int rows, int cols) {
        if (rows < 0 || cols < 0) {
            throw std::invalid_argument("PackedNibbleMatrix dimensions must be non-negative");
        }
        rows_ = rows;
        cols_ = cols;
        stride_bytes_ = (cols + 1) / 2;
        data_.assign(static_cast<size_t>(rows_) * stride_bytes_, 0);
    }

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    int stride_bytes() const { return stride_bytes_; }
    size_t storage_bytes() const { return data_.size(); }
    bool empty() const { return data_.empty(); }

    const uint8_t* row_data(int row) const {
        return data_.data() + static_cast<size_t>(row) * stride_bytes_;
    }

    uint8_t* row_data(int row) {
        return data_.data() + static_cast<size_t>(row) * stride_bytes_;
    }

    uint8_t get(int row, int col) const {
        const uint8_t packed = row_data(row)[col >> 1];
        return static_cast<uint8_t>((packed >> ((col & 1) * 4)) & 0x0fU);
    }

    void set(int row, int col, uint8_t value) {
        uint8_t& packed = row_data(row)[col >> 1];
        const int shift = (col & 1) * 4;
        const uint8_t mask = static_cast<uint8_t>(0x0fU << shift);
        packed = static_cast<uint8_t>((packed & ~mask) | ((value & 0x0fU) << shift));
    }

   private:
    int rows_ = 0;
    int cols_ = 0;
    int stride_bytes_ = 0;
    std::vector<uint8_t> data_;
};

inline uint8_t unpack_nibble(const uint8_t* packed, int index) {
    return static_cast<uint8_t>((packed[index >> 1] >> ((index & 1) * 4)) & 0x0fU);
}

}  // namespace cpu_cpp_baselines
