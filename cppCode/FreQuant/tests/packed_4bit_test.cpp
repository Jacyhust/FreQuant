#include "classic_quant_cpu.hpp"
#include "frequant_cpu.hpp"
#include "packed_nibble.hpp"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cpu_cpp_baselines;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

MatrixXfRM random_matrix(int rows, int cols, uint32_t seed) {
    MatrixXfRM matrix(rows, cols);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) matrix(i, j) = normal(rng);
    }
    return matrix;
}

void test_nibble_roundtrip_and_kernel() {
    std::mt19937 rng(17);
    std::uniform_int_distribution<int> symbol(0, 15);
    const std::vector<int> dimensions = {1, 2, 3, 15, 16, 31, 32, 63, 64, 65, 128, 960, 1536};
    for (int dim : dimensions) {
        PackedNibbleMatrix left(3, dim);
        PackedNibbleMatrix right(3, dim);
        std::vector<uint8_t> left_bytes(static_cast<size_t>(3) * dim);
        std::vector<uint8_t> right_bytes(static_cast<size_t>(3) * dim);
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < dim; ++col) {
                const uint8_t a = static_cast<uint8_t>(symbol(rng));
                const uint8_t b = static_cast<uint8_t>(symbol(rng));
                left.set(row, col, a);
                right.set(row, col, b);
                left_bytes[static_cast<size_t>(row) * dim + col] = a;
                right_bytes[static_cast<size_t>(row) * dim + col] = b;
                require(left.get(row, col) == a, "packed left round-trip mismatch");
                require(right.get(row, col) == b, "packed right round-trip mismatch");
            }
            const int packed_distance = freqq_simd_detail::sq_diff_b4_packed(
                left.row_data(row), right.row_data(row), dim);
            const int byte_distance = freqq_simd_detail::sq_diff_b1to4(
                left_bytes.data() + static_cast<size_t>(row) * dim,
                right_bytes.data() + static_cast<size_t>(row) * dim,
                dim);
            require(packed_distance == byte_distance, "packed FreQuant kernel mismatch at dim=" + std::to_string(dim));
        }
        require(left.storage_bytes() == static_cast<size_t>(3) * ((dim + 1) / 2),
                "packed storage size mismatch");
    }
}

void test_frequant_packed_only() {
    constexpr int dim = 64;
    MatrixXfRM database = random_matrix(128, dim, 23);
    MatrixXfRM queries = random_matrix(8, dim, 29);
    FreQuantConfig config;
    config.s = dim;
    config.B = 4;
    config.seed = 31;
    FreQuantCpu quantizer(dim, config, true);
    quantizer.fit(database);
    FreQuantCode full_database = quantizer.encode(database);
    FreQuantCode full_queries = quantizer.encode(queries);
    FreQuantCode packed_database = quantizer.encode(database, true);
    FreQuantCode packed_queries = quantizer.encode(queries, true);

    require(packed_database.codes.size() == 0 && packed_database.bytes.empty(),
            "FreQuant packed-only code retained unpacked payload");
    require(packed_database.payload_bytes() == static_cast<size_t>(database.rows()) * (dim / 2),
            "FreQuant packed-only payload size mismatch");
    for (int query = 0; query < queries.rows(); ++query) {
        for (int base = 0; base < database.rows(); base += 7) {
            const int full_distance = FreQuantCpu::rank_score(full_queries, query, full_database, base);
            const int packed_distance = FreQuantCpu::rank_score(packed_queries, query, packed_database, base);
            require(full_distance == packed_distance, "FreQuant packed-only distance mismatch");
        }
    }
}

void test_sq4_packed_distance() {
    constexpr int dim = 65;
    MatrixXfRM vectors = random_matrix(96, dim, 37);
    SQ4Cpu quantizer(dim);
    SQ4Code code = quantizer.fit_encode(vectors);
    MatrixXfRM decoded = quantizer.decode(code);
    require(code.codes.storage_bytes() == static_cast<size_t>(vectors.rows()) * ((dim + 1) / 2),
            "SQ4 packed payload size mismatch");
    for (int left = 0; left < 24; ++left) {
        for (int right = 31; right < 55; right += 3) {
            const double packed = quantizer.squared_distance(code, left, code, right);
            const double reference = (decoded.row(left) - decoded.row(right)).squaredNorm();
            const double tolerance = 1e-4 * std::max(1.0, std::abs(reference));
            require(std::abs(packed - reference) <= tolerance, "SQ4 packed distance mismatch");
        }
    }
}

void test_pq4_packed_distance() {
    constexpr int dim = 65;
    MatrixXfRM vectors = random_matrix(96, dim, 41);
    PQ4Cpu quantizer(dim, dim, 43, 64, 3);
    PQ4Code code = quantizer.fit_encode(vectors);
    MatrixXfRM decoded = quantizer.decode(code);
    require(code.codes.storage_bytes() == static_cast<size_t>(vectors.rows()) * ((dim + 1) / 2),
            "PQ4 packed payload size mismatch");
    for (int left = 0; left < 24; ++left) {
        for (int right = 31; right < 55; right += 3) {
            const double packed = quantizer.squared_distance(code, left, code, right);
            const double reference = (decoded.row(left) - decoded.row(right)).squaredNorm();
            const double tolerance = 2e-4 * std::max(1.0, std::abs(reference));
            require(std::abs(packed - reference) <= tolerance, "PQ4 packed distance mismatch");
        }
    }
}

}  // namespace

int main() {
    test_nibble_roundtrip_and_kernel();
    test_frequant_packed_only();
    test_sq4_packed_distance();
    test_pq4_packed_distance();
    std::cout << "packed_4bit_test: PASS\n";
    return 0;
}
