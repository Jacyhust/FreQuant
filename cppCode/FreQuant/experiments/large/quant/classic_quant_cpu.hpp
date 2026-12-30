#pragma once

#include "common.hpp"
#include "packed_nibble.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace cpu_cpp_baselines {

struct SQ4Code {
    PackedNibbleMatrix codes;
};

class SQ4Cpu {
   public:
    explicit SQ4Cpu(int dim) : dim_(dim), mins_(VectorXf::Zero(dim)), scales_(VectorXf::Ones(dim)), scale_sq_(dim, 1.0f) {}

    void fit(const MatrixXfRM& vectors) {
        if (vectors.cols() != dim_) {
            throw std::runtime_error("SQ4 dimension mismatch");
        }
        int thread_count = 1;
#ifdef _OPENMP
        thread_count = omp_get_max_threads();
#endif
        const float infinity = std::numeric_limits<float>::infinity();
        std::vector<float> local_mins(static_cast<size_t>(thread_count) * dim_, infinity);
        std::vector<float> local_maxs(static_cast<size_t>(thread_count) * dim_, -infinity);
#ifdef _OPENMP
#pragma omp parallel
#endif
        {
            int thread_id = 0;
#ifdef _OPENMP
            thread_id = omp_get_thread_num();
#endif
            float* thread_mins = local_mins.data() + static_cast<size_t>(thread_id) * dim_;
            float* thread_maxs = local_maxs.data() + static_cast<size_t>(thread_id) * dim_;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int i = 0; i < vectors.rows(); ++i) {
                const float* row = vectors.row(i).data();
                for (int j = 0; j < dim_; ++j) {
                    thread_mins[j] = std::min(thread_mins[j], row[j]);
                    thread_maxs[j] = std::max(thread_maxs[j], row[j]);
                }
            }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int j = 0; j < dim_; ++j) {
            float mn = infinity;
            float mx = -infinity;
            for (int thread_id = 0; thread_id < thread_count; ++thread_id) {
                const size_t offset = static_cast<size_t>(thread_id) * dim_ + j;
                mn = std::min(mn, local_mins[offset]);
                mx = std::max(mx, local_maxs[offset]);
            }
            mins_(j) = mn;
            scales_(j) = (mx > mn) ? (mx - mn) / 15.0f : 1.0f;
            scale_sq_[j] = scales_(j) * scales_(j);
        }
    }

    SQ4Code encode(const MatrixXfRM& vectors) const {
        if (vectors.cols() != dim_) {
            throw std::runtime_error("SQ4 dimension mismatch");
        }
        SQ4Code code;
        code.codes.resize(vectors.rows(), dim_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < vectors.rows(); ++i) {
            for (int j = 0; j < dim_; ++j) {
                float scaled = (vectors(i, j) - mins_(j)) / scales_(j);
                int q = static_cast<int>(std::lround(scaled));
                code.codes.set(i, j, static_cast<uint8_t>(std::clamp(q, 0, 15)));
            }
        }
        return code;
    }

    SQ4Code fit_encode(const MatrixXfRM& vectors) {
        fit(vectors);
        return encode(vectors);
    }

    MatrixXfRM decode(const SQ4Code& code) const {
        MatrixXfRM decoded(code.codes.rows(), dim_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < code.codes.rows(); ++i) {
            for (int j = 0; j < dim_; ++j) {
                decoded(i, j) = mins_(j) + static_cast<float>(code.codes.get(i, j)) * scales_(j);
            }
        }
        return decoded;
    }

    double squared_distance(const SQ4Code& left, int left_row, const SQ4Code& right, int right_row) const {
        return squared_distance_packed(left.codes.row_data(left_row), right.codes.row_data(right_row));
    }

    const VectorXf& mins()const{return mins_;}
    const VectorXf& scales()const{return scales_;}
    double bytes_per_vector() const {
        return static_cast<double>((dim_ + 1) / 2);
    }

   private:
    double squared_distance_packed(const uint8_t* left, const uint8_t* right) const {
#if defined(__AVX2__)
        const __m128i nibble_mask = _mm_set1_epi8(0x0f);
        __m256 acc = _mm256_setzero_ps();
        int j = 0;
        for (; j + 16 <= dim_; j += 16) {
            uint64_t left_bits = 0;
            uint64_t right_bits = 0;
            std::memcpy(&left_bits, left + (j >> 1), sizeof(left_bits));
            std::memcpy(&right_bits, right + (j >> 1), sizeof(right_bits));
            const __m128i left_packed = _mm_cvtsi64_si128(static_cast<long long>(left_bits));
            const __m128i right_packed = _mm_cvtsi64_si128(static_cast<long long>(right_bits));
            const __m128i left_low = _mm_and_si128(left_packed, nibble_mask);
            const __m128i right_low = _mm_and_si128(right_packed, nibble_mask);
            const __m128i left_high = _mm_and_si128(_mm_srli_epi16(left_packed, 4), nibble_mask);
            const __m128i right_high = _mm_and_si128(_mm_srli_epi16(right_packed, 4), nibble_mask);
            const __m128i left8 = _mm_unpacklo_epi8(left_low, left_high);
            const __m128i right8 = _mm_unpacklo_epi8(right_low, right_high);
            const __m256i left16 = _mm256_cvtepu8_epi16(left8);
            const __m256i right16 = _mm256_cvtepu8_epi16(right8);
            const __m256i diff16 = _mm256_sub_epi16(left16, right16);

            const __m128i diff_lo16 = _mm256_castsi256_si128(diff16);
            const __m128i diff_hi16 = _mm256_extracti128_si256(diff16, 1);
            const __m256 diff_lo = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(diff_lo16));
            const __m256 diff_hi = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(diff_hi16));
            const __m256 scale_lo = _mm256_loadu_ps(scale_sq_.data() + j);
            const __m256 scale_hi = _mm256_loadu_ps(scale_sq_.data() + j + 8);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_mul_ps(diff_lo, diff_lo), scale_lo));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_mul_ps(diff_hi, diff_hi), scale_hi));
        }
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, acc);
        double total = 0.0;
        for (float lane : lanes) total += lane;
        for (; j < dim_; ++j) {
            int diff = static_cast<int>(unpack_nibble(left, j)) - static_cast<int>(unpack_nibble(right, j));
            total += static_cast<double>(diff * diff) * static_cast<double>(scale_sq_[j]);
        }
        return total;
#else
        double total = 0.0;
        for (int j = 0; j < dim_; ++j) {
            int diff = static_cast<int>(unpack_nibble(left, j)) - static_cast<int>(unpack_nibble(right, j));
            total += static_cast<double>(diff * diff) * static_cast<double>(scale_sq_[j]);
        }
        return total;
#endif
    }

    int dim_;
    VectorXf mins_;
    VectorXf scales_;
    std::vector<float> scale_sq_;
};

struct PQ4Code {
    PackedNibbleMatrix codes;
};

class PQ4Cpu {
   public:
    PQ4Cpu(int dim, int subspaces, uint32_t seed = 42, int train_samples = 50000, int iters = 8)
        : dim_(dim),
          subspaces_(subspaces),
          subdim_(subspaces > 0 ? dim / subspaces : 0),
          seed_(seed),
          train_samples_(train_samples),
          iters_(iters) {
        if (subspaces_ <= 0 || dim_ % subspaces_ != 0) {
            throw std::runtime_error("PQ4 requires a positive subspace count that divides the dimension");
        }
        codebooks_.assign(static_cast<size_t>(subspaces_) * kLevels * subdim_, 0.0f);
    }

    void fit(const MatrixXfRM& vectors) {
        if (vectors.cols() != dim_) {
            throw std::runtime_error("PQ4 dimension mismatch");
        }
        const int n = static_cast<int>(vectors.rows());
        const int train_count = train_samples_ > 0 ? std::min(n, train_samples_) : n;
        if (train_count <= 0) {
            throw std::runtime_error("PQ4 needs at least one training vector");
        }

        std::vector<int> sample_indices(n);
        std::iota(sample_indices.begin(), sample_indices.end(), 0);
        std::mt19937 rng(seed_);
        std::shuffle(sample_indices.begin(), sample_indices.end(), rng);
        sample_indices.resize(train_count);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
        for (int m = 0; m < subspaces_; ++m) {
            std::vector<float> centroids(static_cast<size_t>(kLevels) * subdim_, 0.0f);
            std::vector<int> assignments(train_count, 0);
            const int offset = m * subdim_;

            for (int c = 0; c < kLevels; ++c) {
                int sample = sample_indices[static_cast<size_t>(c) * train_count / kLevels];
                for (int t = 0; t < subdim_; ++t) {
                    centroids[static_cast<size_t>(c) * subdim_ + t] = vectors(sample, offset + t);
                }
            }

            for (int iter = 0; iter < iters_; ++iter) {
                std::vector<double> sums(static_cast<size_t>(kLevels) * subdim_, 0.0);
                std::vector<int> counts(kLevels, 0);

                for (int si = 0; si < train_count; ++si) {
                    int row = sample_indices[si];
                    int best = nearest_centroid(vectors, row, offset, centroids);
                    assignments[si] = best;
                    ++counts[best];
                    for (int t = 0; t < subdim_; ++t) {
                        sums[static_cast<size_t>(best) * subdim_ + t] += vectors(row, offset + t);
                    }
                }

                for (int c = 0; c < kLevels; ++c) {
                    if (counts[c] == 0) {
                        int sample = sample_indices[(static_cast<size_t>(m + 1) * 997 + static_cast<size_t>(iter + 1) * 131 + c) % train_count];
                        for (int t = 0; t < subdim_; ++t) {
                            centroids[static_cast<size_t>(c) * subdim_ + t] = vectors(sample, offset + t);
                        }
                        continue;
                    }
                    for (int t = 0; t < subdim_; ++t) {
                        centroids[static_cast<size_t>(c) * subdim_ + t] =
                            static_cast<float>(sums[static_cast<size_t>(c) * subdim_ + t] / counts[c]);
                    }
                }
            }

            for (int c = 0; c < kLevels; ++c) {
                for (int t = 0; t < subdim_; ++t) {
                    codebook(m, c, t) = centroids[static_cast<size_t>(c) * subdim_ + t];
                }
            }
        }
        build_distance_tables();
    }

    PQ4Code encode(const MatrixXfRM& vectors) const {
        if (vectors.cols() != dim_) {
            throw std::runtime_error("PQ4 dimension mismatch");
        }
        PQ4Code code;
        code.codes.resize(vectors.rows(), subspaces_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < vectors.rows(); ++i) {
            for (int m = 0; m < subspaces_; ++m) {
                code.codes.set(i, m, static_cast<uint8_t>(nearest_codeword(vectors, i, m)));
            }
        }
        return code;
    }

    PQ4Code fit_encode(const MatrixXfRM& vectors) {
        fit(vectors);
        return encode(vectors);
    }

    MatrixXfRM decode(const PQ4Code& code) const {
        MatrixXfRM decoded(code.codes.rows(), dim_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < code.codes.rows(); ++i) {
            for (int m = 0; m < subspaces_; ++m) {
                int c = static_cast<int>(code.codes.get(i, m));
                int offset = m * subdim_;
                for (int t = 0; t < subdim_; ++t) {
                    decoded(i, offset + t) = codebook(m, c, t);
                }
            }
        }
        return decoded;
    }

    double squared_distance(const PQ4Code& left, int left_row, const PQ4Code& right, int right_row) const {
        return squared_distance_codes(left.codes.row_data(left_row), right.codes.row_data(right_row));
    }

    const std::vector<float>& codebooks()const{return codebooks_;}
    int subspaces() const { return subspaces_; }
    int subdim() const { return subdim_; }

    double bytes_per_vector() const {
        return static_cast<double>((subspaces_ + 1) / 2);
    }

   private:
    static constexpr int kLevels = 16;

    float& codebook(int subspace, int centroid, int coord) {
        return codebooks_[(static_cast<size_t>(subspace) * kLevels + centroid) * subdim_ + coord];
    }

    float codebook(int subspace, int centroid, int coord) const {
        return codebooks_[(static_cast<size_t>(subspace) * kLevels + centroid) * subdim_ + coord];
    }

    float& distance_table(int subspace, int left_centroid, int right_centroid) {
        return distance_tables_[(static_cast<size_t>(subspace) * kLevels + left_centroid) * kLevels + right_centroid];
    }

    float distance_table(int subspace, int left_centroid, int right_centroid) const {
        return distance_tables_[(static_cast<size_t>(subspace) * kLevels + left_centroid) * kLevels + right_centroid];
    }

    double squared_distance_codes(const uint8_t* left, const uint8_t* right) const {
        const float* table = distance_tables_.data();
        float acc = 0.0f;
        int m = 0;
#if defined(__AVX2__)
        const __m128i nibble_mask = _mm_set1_epi8(0x0f);
        __m256 vector_acc = _mm256_setzero_ps();
        for (; m + 8 <= subspaces_; m += 8) {
            uint32_t left_bits = 0;
            uint32_t right_bits = 0;
            std::memcpy(&left_bits, left + (m >> 1), sizeof(left_bits));
            std::memcpy(&right_bits, right + (m >> 1), sizeof(right_bits));
            const __m128i left_packed = _mm_cvtsi32_si128(static_cast<int>(left_bits));
            const __m128i right_packed = _mm_cvtsi32_si128(static_cast<int>(right_bits));
            const __m128i left_low = _mm_and_si128(left_packed, nibble_mask);
            const __m128i right_low = _mm_and_si128(right_packed, nibble_mask);
            const __m128i left_high = _mm_and_si128(_mm_srli_epi16(left_packed, 4), nibble_mask);
            const __m128i right_high = _mm_and_si128(_mm_srli_epi16(right_packed, 4), nibble_mask);
            const __m128i left8 = _mm_unpacklo_epi8(left_low, left_high);
            const __m128i right8 = _mm_unpacklo_epi8(right_low, right_high);
            const __m256i left32 = _mm256_cvtepu8_epi32(left8);
            const __m256i right32 = _mm256_cvtepu8_epi32(right8);
            const __m256i pair_index = _mm256_add_epi32(_mm256_slli_epi32(left32, 4), right32);
            const __m256i table_offset = _mm256_setr_epi32(
                (m + 0) * kLevels * kLevels,
                (m + 1) * kLevels * kLevels,
                (m + 2) * kLevels * kLevels,
                (m + 3) * kLevels * kLevels,
                (m + 4) * kLevels * kLevels,
                (m + 5) * kLevels * kLevels,
                (m + 6) * kLevels * kLevels,
                (m + 7) * kLevels * kLevels);
            const __m256i index = _mm256_add_epi32(pair_index, table_offset);
            vector_acc = _mm256_add_ps(vector_acc, _mm256_i32gather_ps(table, index, 4));
        }
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, vector_acc);
        for (float lane : lanes) acc += lane;
#endif
        for (; m < subspaces_; ++m) {
            const float* tm = table + static_cast<size_t>(m) * kLevels * kLevels;
            acc += tm[(static_cast<int>(unpack_nibble(left, m)) << 4) |
                      static_cast<int>(unpack_nibble(right, m))];
        }
        return static_cast<double>(acc);
    }

    void build_distance_tables() {
        distance_tables_.assign(static_cast<size_t>(subspaces_) * kLevels * kLevels, 0.0f);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int m = 0; m < subspaces_; ++m) {
            for (int a = 0; a < kLevels; ++a) {
                for (int b = 0; b < kLevels; ++b) {
                    float dist = 0.0f;
                    for (int t = 0; t < subdim_; ++t) {
                        float diff = codebook(m, a, t) - codebook(m, b, t);
                        dist += diff * diff;
                    }
                    distance_table(m, a, b) = dist;
                }
            }
        }
    }

    int nearest_centroid(
        const MatrixXfRM& vectors,
        int row,
        int offset,
        const std::vector<float>& centroids
    ) const {
        int best = 0;
        float best_dist = std::numeric_limits<float>::infinity();
        for (int c = 0; c < kLevels; ++c) {
            float dist = 0.0f;
            for (int t = 0; t < subdim_; ++t) {
                float diff = vectors(row, offset + t) - centroids[static_cast<size_t>(c) * subdim_ + t];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best = c;
            }
        }
        return best;
    }

    int nearest_codeword(const MatrixXfRM& vectors, int row, int subspace) const {
        int best = 0;
        float best_dist = std::numeric_limits<float>::infinity();
        const int offset = subspace * subdim_;
        for (int c = 0; c < kLevels; ++c) {
            float dist = 0.0f;
            for (int t = 0; t < subdim_; ++t) {
                float diff = vectors(row, offset + t) - codebook(subspace, c, t);
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best = c;
            }
        }
        return best;
    }

    int dim_;
    int subspaces_;
    int subdim_;
    uint32_t seed_;
    int train_samples_;
    int iters_;
    std::vector<float> codebooks_;
    std::vector<float> distance_tables_;
};

inline int default_pq4_subspaces(int dim) {
    return dim;
}

}  // namespace cpu_cpp_baselines
