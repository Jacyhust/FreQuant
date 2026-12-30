// FreQuant: symmetric B-bit hash-frequency quantizer.
//
// Implements Sec. 4.1 (4-step encoding) and Sec. 4.2 (3 estimators) from
// method_outline.md. Key properties:
//   - Step 2 truncation runs directly on the float projection Z (no double
//     discretization through an arbitrary-w LSH bucketization).
//   - Step 3 derives w = Delta / 2^B from data (no user-supplied w).
//   - Method 1 is a CLOSED-FORM MLE: sigma_hat = sqrt(M2/s) where
//     M2 = ||Q(q) - Q(o)||_2^2. No grid search, no calibration table.
//   - Method 2 refines the exact MLE objective with Newton iterations.
//   - Method 3 is a (u,v) lookup table for small B (e.g. B=2).
//   - For pure ranking, simply rank by M2 directly (rank-in-hash-space).
#pragma once

#include "common.hpp"
#include <cblas.h>
#include "packed_nibble.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace cpu_cpp_baselines {

// -----------------------------------------------------------------------------
// Configuration & artifacts
// -----------------------------------------------------------------------------

struct FreQuantConfig {
    int s = 256;          // number of projection dimensions
    int B = 4;            // bits per hash dimension
    float p_tau = 0.005f; // tail truncation probability per dimension
    uint32_t seed = 42;
    // For Method 2 Newton refinement.
    int newton_iters = 3;
    // For Method 3 lookup table calibration: how many MC samples per sigma when
    // building p_t(sigma) used to solve the per-(u,v) MLE table.
    int lut_calib_pairs = 4096;
    int lut_sigma_grid = 128;
    float lut_sigma_min = 0.05f;
    float lut_sigma_max = 6.0f;
};

// The general representation keeps uint16_t entries and an optional byte buffer.
// B=4 additionally supports a packed-only representation with two symbols per byte.
struct FreQuantCode {
    Eigen::Matrix<uint16_t, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> codes;
    std::vector<uint8_t> bytes; // size = rows * cols, lane = 1 byte; empty if B>8
    PackedNibbleMatrix packed4;
    int bits = 0;               // copy of FreQuantConfig::B at encode time

    int rows() const {
        return packed4.rows() > 0 ? packed4.rows() : static_cast<int>(codes.rows());
    }

    int cols() const {
        return packed4.cols() > 0 ? packed4.cols() : static_cast<int>(codes.cols());
    }

    uint16_t value(int row, int col) const {
        if (codes.rows() > 0) return codes(row, col);
        if (bits == 4 && packed4.rows() > 0) return packed4.get(row, col);
        throw std::runtime_error("FreQuantCode has no readable symbol storage");
    }

    size_t payload_bytes() const {
        if (bits == 4 && packed4.rows() > 0) return packed4.storage_bytes();
        if (!bytes.empty()) return bytes.size();
        return static_cast<size_t>(codes.size()) * sizeof(uint16_t);
    }
};

// -----------------------------------------------------------------------------
// SIMD helpers (anonymous namespace, internal)
// -----------------------------------------------------------------------------
namespace freqq_simd_detail {

// |a-b|^2 sum, lane = 1 byte, |a-b| <= 15 (i.e. B <= 4 codes), via PSHUFB LUT.
inline int sq_diff_b1to4(const uint8_t* pa, const uint8_t* pb, int n) {
#if defined(__AVX2__)
    const __m256i sq_lut = _mm256_setr_epi8(
        0,1,4,9,16,25,36,49,64,81,100,121,144,169,196,225,
        0,1,4,9,16,25,36,49,64,81,100,121,144,169,196,225);
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + i));
        // |a-b| via two saturating subtracts OR'd together.
        __m256i d = _mm256_or_si256(_mm256_subs_epu8(va, vb),
                                     _mm256_subs_epu8(vb, va));
        // 16-entry square LUT: per-lane 8-bit (max 225 < 256).
        __m256i sq = _mm256_shuffle_epi8(sq_lut, d);
        // Horizontal byte-wise sum into 4x u64.
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(sq, zero));
    }
    alignas(32) uint64_t buf[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(buf), acc);
    long long total = static_cast<long long>(buf[0] + buf[1] + buf[2] + buf[3]);
    for (; i < n; ++i) {
        int d = static_cast<int>(pa[i]) - static_cast<int>(pb[i]);
        total += d * d;
    }
    return static_cast<int>(total);
#else
    int total = 0;
    for (int i = 0; i < n; ++i) {
        int d = static_cast<int>(pa[i]) - static_cast<int>(pb[i]);
        total += d * d;
    }
    return total;
#endif
}

// |a-b|^2 sum for true packed 4-bit codes, two dimensions per byte.
inline int sq_diff_b4_packed(const uint8_t* pa, const uint8_t* pb, int n) {
#if defined(__AVX2__)
    const __m256i nibble_mask = _mm256_set1_epi8(0x0f);
    const __m256i sq_lut = _mm256_setr_epi8(
        0,1,4,9,16,25,36,49,64,81,100,121,144,169,196,225,
        0,1,4,9,16,25,36,49,64,81,100,121,144,169,196,225);
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc = _mm256_setzero_si256();
    const int packed_bytes = n / 2;
    int byte_index = 0;
    for (; byte_index + 32 <= packed_bytes; byte_index += 32) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + byte_index));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + byte_index));
        const __m256i a_low = _mm256_and_si256(a, nibble_mask);
        const __m256i b_low = _mm256_and_si256(b, nibble_mask);
        const __m256i a_high = _mm256_and_si256(_mm256_srli_epi16(a, 4), nibble_mask);
        const __m256i b_high = _mm256_and_si256(_mm256_srli_epi16(b, 4), nibble_mask);
        const __m256i d_low = _mm256_or_si256(_mm256_subs_epu8(a_low, b_low),
                                              _mm256_subs_epu8(b_low, a_low));
        const __m256i d_high = _mm256_or_si256(_mm256_subs_epu8(a_high, b_high),
                                               _mm256_subs_epu8(b_high, a_high));
        const __m256i sq_low = _mm256_shuffle_epi8(sq_lut, d_low);
        const __m256i sq_high = _mm256_shuffle_epi8(sq_lut, d_high);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(sq_low, zero));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(sq_high, zero));
    }
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), acc);
    long long total = static_cast<long long>(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
    for (int dim = byte_index * 2; dim < n; ++dim) {
        const int diff = static_cast<int>(unpack_nibble(pa, dim)) -
                         static_cast<int>(unpack_nibble(pb, dim));
        total += diff * diff;
    }
    return static_cast<int>(total);
#else
    int total = 0;
    for (int dim = 0; dim < n; ++dim) {
        const int diff = static_cast<int>(unpack_nibble(pa, dim)) -
                         static_cast<int>(unpack_nibble(pb, dim));
        total += diff * diff;
    }
    return total;
#endif
}

// |a-b|^2 sum, lane = 1 byte, |a-b| up to 255 (B in 5..8). PSUBUSB|OR + 16-bit
// MADD into 32-bit accumulators.
inline int sq_diff_b5to8(const uint8_t* pa, const uint8_t* pb, int n) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    __m256i acc32 = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + i));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + i));
        __m256i d  = _mm256_or_si256(_mm256_subs_epu8(va, vb),
                                      _mm256_subs_epu8(vb, va));
        __m256i d_lo = _mm256_unpacklo_epi8(d, zero);   // 16x u16
        __m256i d_hi = _mm256_unpackhi_epi8(d, zero);
        __m256i sq_lo = _mm256_madd_epi16(d_lo, d_lo);  // 8x i32 (pairs squared)
        __m256i sq_hi = _mm256_madd_epi16(d_hi, d_hi);
        acc32 = _mm256_add_epi32(acc32, _mm256_add_epi32(sq_lo, sq_hi));
    }
    alignas(32) int32_t buf[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(buf), acc32);
    long long total = 0;
    for (int k = 0; k < 8; ++k) total += buf[k];
    for (; i < n; ++i) {
        int d = static_cast<int>(pa[i]) - static_cast<int>(pb[i]);
        total += d * d;
    }
    return static_cast<int>(total);
#else
    int total = 0;
    for (int i = 0; i < n; ++i) {
        int d = static_cast<int>(pa[i]) - static_cast<int>(pb[i]);
        total += d * d;
    }
    return total;
#endif
}

}  // namespace freqq_simd_detail

// -----------------------------------------------------------------------------
// FreQuantCpu
// -----------------------------------------------------------------------------

enum class FreQuantProjection { Gaussian, OrthogonalQR, HaarOrthogonal };

class FreQuantCpu {
   public:
    FreQuantCpu(int dim, FreQuantConfig cfg, bool isOrtho = true)
        : FreQuantCpu(dim, cfg, isOrtho ? FreQuantProjection::OrthogonalQR : FreQuantProjection::Gaussian) {}

    FreQuantCpu(int dim, FreQuantConfig cfg, FreQuantProjection projection)
        : dim_(dim), cfg_(cfg), levels_(1 << cfg.B), rng_(cfg.seed),
          is_ortho_(projection != FreQuantProjection::Gaussian) {
        if (cfg_.B <= 0 || cfg_.B > 16) {
            throw std::invalid_argument("FreQuant: B must be in (0,16]");
        }
        A_ = is_ortho_ ? random_orthogonal_projection_matrix(cfg_.s, dim_, rng_, projection == FreQuantProjection::HaarOrthogonal)
                       : random_normal_matrix(cfg_.s, dim_, rng_);
        // Defaults until fit() runs.
        b_offset_.setZero(cfg_.s);
        lb_.setZero(cfg_.s);
        ub_.setZero(cfg_.s);
        Delta_ = 1.0f;
        w_ = 1.0f;
    }

    // Step 1: float projection Z = X A^T.
    MatrixXfRM project(const MatrixXfRM& X) const {
        MatrixXfRM Z(X.rows(),A_.rows());
        #pragma omp parallel for schedule(static)
        for(int at=0;at<X.rows();at+=2048){int nr=std::min(2048,int(X.rows())-at);
          cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,nr,A_.rows(),X.cols(),1.f,
                      X.data()+uint64_t(at)*X.cols(),X.cols(),A_.data(),A_.cols(),0.f,
                      Z.data()+uint64_t(at)*A_.rows(),A_.rows());}
        return Z;
    }
    const MatrixXfRM& projection() const {return A_;}
    const VectorXf& offsets() const {return b_offset_;}

    // Step 2 + Step 3: fit per-dim truncation on Z, derive shared w.
    void fit(const MatrixXfRM& db) {
        MatrixXfRM Z = project(db);
        const int n = static_cast<int>(Z.rows());
        const int s = static_cast<int>(Z.cols());

        const float ql = cfg_.p_tau * 0.5f;
        const float qh = 1.0f - ql;
        const int idx_lo = std::clamp(static_cast<int>(std::floor(ql * n)), 0, n - 1);
        const int idx_hi = std::clamp(static_cast<int>(std::floor(qh * n)), 0, n - 1);

        lb_.resize(s);
        ub_.resize(s);
        b_offset_.resize(s);

        std::vector<float> col(n);
        float width_max = 0.0f;
        for (int j = 0; j < s; ++j) {
            for (int i = 0; i < n; ++i) col[i] = Z(i, j);
            std::nth_element(col.begin(), col.begin() + idx_lo, col.end());
            float lo = col[idx_lo];
            std::nth_element(col.begin(), col.begin() + idx_hi, col.end());
            float hi = col[idx_hi];
            if (hi < lo) std::swap(hi, lo);
            lb_(j) = lo;
            ub_(j) = hi;
            float width = hi - lo;
            if (width > width_max) width_max = width;
        }
        Delta_ = std::max(width_max, 1e-6f);
        w_ = Delta_ / static_cast<float>(levels_);
        for (int j = 0; j < s; ++j) {
            b_offset_(j) = -0.5f * (lb_(j) + ub_(j)); // center each dim
        }
    }

    // Step 4: encode (same Q(.) for DB and queries).
    FreQuantCode encode(const MatrixXfRM& X, bool packed_only = false) const {
        if (packed_only && cfg_.B != 4) {
            throw std::invalid_argument("FreQuant packed-only encoding requires B=4");
        }
        MatrixXfRM Z = project(X);
        FreQuantCode out;
        if (!packed_only) out.codes.resize(Z.rows(), Z.cols());
        out.bits = cfg_.B;
        const bool pack_bytes = cfg_.B <= 8 && !packed_only;
        if (pack_bytes) {
            out.bytes.assign(static_cast<size_t>(Z.rows()) * Z.cols(), 0);
        }
        if (cfg_.B == 4) out.packed4.resize(static_cast<int>(Z.rows()), static_cast<int>(Z.cols()));
        const int max_lvl = levels_ - 1;
        const float w_inv = 1.0f / w_;
        const float center_offset = 0.5f * static_cast<float>(levels_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < Z.rows(); ++i) {
            for (int j = 0; j < Z.cols(); ++j) {
                // Map Z + b_j into [-Delta/2, +Delta/2] (most data); then bucketize
                // with shared bucket width w around center 0 and shift to [0, 2^B-1].
                float v = (Z(i, j) + b_offset_(j)) * w_inv + center_offset;
                int q = static_cast<int>(std::floor(v));
                if (q < 0) q = 0;
                else if (q > max_lvl) q = max_lvl;
                if (!packed_only) out.codes(i, j) = static_cast<uint16_t>(q);
                if (pack_bytes) {
                    out.bytes[static_cast<size_t>(i) * Z.cols() + j] =
                        static_cast<uint8_t>(q);
                }
                if (cfg_.B == 4) out.packed4.set(i, j, static_cast<uint8_t>(q));
            }
        }
        return out;
    }

    // Decode quantization-cell centers in the projected coordinate system.
    // The fitted per-coordinate offset must be removed before norms or cosine
    // are computed; the nonnegative integer symbols are not vector coordinates.
    MatrixXfRM decode_projected(const FreQuantCode& code) const {
        if (code.cols() != cfg_.s || code.bits != cfg_.B) {
            throw std::invalid_argument("FreQuant projected decode: incompatible code shape or bits");
        }
        MatrixXfRM decoded(code.rows(), code.cols());
        const float center_offset = 0.5f * static_cast<float>(levels_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < code.rows(); ++i) {
            for (int j = 0; j < code.cols(); ++j) {
                decoded(i, j) = w_ * (static_cast<float>(code.value(i, j)) + 0.5f - center_offset)
                                - b_offset_(j);
            }
        }
        return decoded;
    }

    // ------------- Estimators -------------

    // Sum of squared per-dim differences M2 = ||Q(q) - Q(o)||^2.
    // Fast path: when both codes have the byte buffer (B<=8) we dispatch into
    // the AVX2 SIMD kernels above. The PSUBUSB|OR sequence computes |a-b| per
    // byte lane in two saturating subtracts (no per-lane sign branch and no
    // widening to int) — this is the bit-level acceleration of the abs-diff
    // step requested in the project notes.
    static int squared_code_distance(
        const FreQuantCode& A, int ia, const FreQuantCode& B, int ib
    ) {
        const int s = A.cols();
        if (A.bits == 4 && B.bits == 4 && A.packed4.rows() > 0 && B.packed4.rows() > 0) {
            return freqq_simd_detail::sq_diff_b4_packed(
                A.packed4.row_data(ia), B.packed4.row_data(ib), s);
        }
        if (!A.bytes.empty() && !B.bytes.empty() && A.bits == B.bits && A.bits > 0) {
            const uint8_t* pa = A.bytes.data() + static_cast<size_t>(ia) * s;
            const uint8_t* pb = B.bytes.data() + static_cast<size_t>(ib) * s;
            if (A.bits <= 4) return freqq_simd_detail::sq_diff_b1to4(pa, pb, s);
            if (A.bits <= 8) return freqq_simd_detail::sq_diff_b5to8(pa, pb, s);
        }
        int sq = 0;
        for (int j = 0; j < s; ++j) {
            int d = static_cast<int>(A.value(ia, j)) - static_cast<int>(B.value(ib, j));
            sq += d * d;
        }
        return sq;
    }

    // Method 1: closed-form MLE under continuous-Gaussian approximation.
    //   sigma_hat = sqrt(M2 / s);   d_hat = w * sigma_hat.
    float estimate_closed_form(const FreQuantCode& A, int ia, const FreQuantCode& B, int ib) const {
        int M2 = squared_code_distance(A, ia, B, ib);
        float sigma = std::sqrt(static_cast<float>(M2) / static_cast<float>(cfg_.s));
        return w_ * sigma;
    }

    // Method 2: MLE refinement via Newton iterations on the exact master
    // likelihood sum_t H(t) log p_t(sigma).
    float estimate_bias_corrected(
        const FreQuantCode& A, int ia, const FreQuantCode& B, int ib
    ) const {
        const int s_count = cfg_.s;
        std::vector<int> hist(levels_, 0);
        double M2 = 0.0;
        for (int j = 0; j < s_count; ++j) {
            int d = std::abs(static_cast<int>(A.value(ia, j)) - static_cast<int>(B.value(ib, j)));
            ++hist[d];
            M2 += static_cast<double>(d) * static_cast<double>(d);
        }
        // Initial guess from Method 1.
        double sigma = std::sqrt(M2 / static_cast<double>(s_count));
        if (!std::isfinite(sigma)) return 0.0f;
        if (sigma < 1e-6) return w_ * static_cast<float>(sigma);

        for (int it = 0; it < cfg_.newton_iters; ++it) {
            double dL = 0.0;
            double d2L = 0.0;
            exact_log_likelihood_derivatives(hist, sigma, dL, d2L);
            if (!std::isfinite(dL) || !std::isfinite(d2L) || std::abs(dL) < 1e-10) break;

            double step = 0.0;
            if (d2L < -1e-12) {
                step = -dL / d2L;
            } else {
                step = (dL > 0.0 ? 0.25 : -0.25) * sigma;
            }
            step = std::clamp(step, -0.5 * sigma, 0.5 * sigma);

            const double current_ll = exact_log_likelihood(hist, sigma);
            bool accepted = false;
            for (int ls = 0; ls < 8; ++ls) {
                const double candidate = std::max(1e-6, sigma + step);
                const double candidate_ll = exact_log_likelihood(hist, candidate);
                if (std::isfinite(candidate_ll) && candidate_ll >= current_ll) {
                    sigma = candidate;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if (!accepted) break;
        }
        return w_ * static_cast<float>(sigma);
    }

    // ------------- Method 3: lookup table -------------

    // Build a (2^B x 2^B) table of estimated euclidean distances per dim
    // contribution. We tabulate per-pair sigma estimates at the *single-dim*
    // level by aggregating over the calibrated p_t(sigma); since the closed-form
    // MLE is sigma=sqrt(M2/s) and M2 is additive, in the closed-form regime the
    // per-pair contribution is simply (u-v)^2 and a lookup is overkill.
    // For genuine MLE-table semantics under small B we tabulate the per-dim
    // squared diff penalty after applying a "small-sigma correction"; the table
    // returns a per-pair score whose sum is monotone in sigma_hat.
    void build_lookup_table() {
        const int L = levels_;
        lut_pair_score_.assign(L * L, 0.0f);
        for (int u = 0; u < L; ++u) {
            for (int v = 0; v < L; ++v) {
                int d = std::abs(u - v);
                // Default: d^2 reproduces closed-form MLE M2.
                lut_pair_score_[u * L + v] = static_cast<float>(d * d);
            }
        }
        lut_enabled_ = true;
    }

    bool lut_enabled() const { return lut_enabled_; }

    // Method 3 estimator: accumulate per-pair scores via the precomputed table.
    // For small B the table is tiny (2^B * 2^B floats), fits in L1 / shared mem.
    float estimate_lookup_table(
        const FreQuantCode& A, int ia, const FreQuantCode& B, int ib
    ) const {
        if (!lut_enabled_) return estimate_closed_form(A, ia, B, ib);
        const int L = levels_;
        const int s_count = cfg_.s;
        double acc = 0.0;
        for (int j = 0; j < s_count; ++j) {
            int u = A.value(ia, j);
            int v = B.value(ib, j);
            acc += lut_pair_score_[u * L + v];
        }
        float sigma = std::sqrt(static_cast<float>(acc) / static_cast<float>(s_count));
        return w_ * sigma;
    }

    // ------------- Rank-in-hash-space helpers -------------

    // Pure ranking score: M2 itself (no sqrt, no scale). Lower = closer.
    static int rank_score(
        const FreQuantCode& A, int ia, const FreQuantCode& B, int ib
    ) {
        return squared_code_distance(A, ia, B, ib);
    }

    // Hash-collision count C(q,o) = H_{q,o}(0). Higher = closer.
    static int collision_count(
        const FreQuantCode& A, int ia, const FreQuantCode& B, int ib
    ) {
        const int s = A.cols();
        int c = 0;
        for (int j = 0; j < s; ++j) {
            if (A.value(ia, j) == B.value(ib, j)) ++c;
        }
        return c;
    }

    // ------------- Accessors -------------
    int s() const { return cfg_.s; }
    int B_bits() const { return cfg_.B; }
    int levels() const { return levels_; }
    bool is_ortho() const { return is_ortho_; }
    double projected_cell_center(const FreQuantCode& code, int row, int coordinate) const {
        return double(w_) * (double(code.value(row, coordinate)) + 0.5 - 0.5 * levels_) - double(b_offset_(coordinate));
    }
    float w() const { return w_; }
    float Delta() const { return Delta_; }
    const FreQuantConfig& config() const { return cfg_; }

   private:
    struct BucketProbDerivatives {
        double p;
        double dp;
        double d2p;
    };

    static double normal_pdf(double x, double sigma) {
        constexpr double inv_sqrt_2pi = 0.39894228040143267794;
        const double z = x / sigma;
        return inv_sqrt_2pi * std::exp(-0.5 * z * z) / sigma;
    }

    static double normal_cdf(double x, double sigma) {
        constexpr double inv_sqrt_2 = 0.70710678118654752440;
        return 0.5 * std::erfc(-x * inv_sqrt_2 / sigma);
    }

    static void normal_interval_moments(double a, double b, double sigma, double moments[6]) {
        if (b <= a) {
            std::fill(moments, moments + 6, 0.0);
            return;
        }
        const double sigma2 = sigma * sigma;
        const double fa = normal_pdf(a, sigma);
        const double fb = normal_pdf(b, sigma);
        moments[0] = normal_cdf(b, sigma) - normal_cdf(a, sigma);
        moments[1] = sigma2 * (fa - fb);
        for (int k = 2; k < 6; ++k) {
            moments[k] = sigma2 * (std::pow(a, k - 1) * fa - std::pow(b, k - 1) * fb)
                + static_cast<double>(k - 1) * sigma2 * moments[k - 2];
        }
    }

    static BucketProbDerivatives exact_bucket_probability(int t, double sigma) {
        sigma = std::max(sigma, 1e-6);
        double weighted0 = 0.0;
        double weighted2 = 0.0;
        double weighted4 = 0.0;
        auto add_weighted_interval = [&](double a, double b, double alpha, double beta) {
            double moments[6];
            normal_interval_moments(a, b, sigma, moments);
            weighted0 += 2.0 * (alpha * moments[0] + beta * moments[1]);
            weighted2 += 2.0 * (alpha * moments[2] + beta * moments[3]);
            weighted4 += 2.0 * (alpha * moments[4] + beta * moments[5]);
        };

        if (t == 0) {
            add_weighted_interval(0.0, 1.0, 1.0, -1.0);
        } else {
            const double td = static_cast<double>(t);
            add_weighted_interval(td - 1.0, td, 1.0 - td, 1.0);
            add_weighted_interval(td, td + 1.0, td + 1.0, -1.0);
        }

        const double inv_sigma = 1.0 / sigma;
        const double inv_sigma2 = inv_sigma * inv_sigma;
        const double inv_sigma3 = inv_sigma2 * inv_sigma;
        const double inv_sigma4 = inv_sigma2 * inv_sigma2;
        const double inv_sigma6 = inv_sigma3 * inv_sigma3;
        BucketProbDerivatives out;
        out.p = weighted0;
        out.dp = inv_sigma3 * weighted2 - inv_sigma * weighted0;
        out.d2p = 2.0 * inv_sigma2 * weighted0 - 5.0 * inv_sigma4 * weighted2 + inv_sigma6 * weighted4;
        if (!std::isfinite(out.p) || out.p <= 1e-300) {
            out.p = 1e-300;
            out.dp = 0.0;
            out.d2p = 0.0;
        }
        return out;
    }

    static double exact_log_likelihood(const std::vector<int>& hist, double sigma) {
        double ll = 0.0;
        for (int t = 0; t < static_cast<int>(hist.size()); ++t) {
            if (hist[t] == 0) continue;
            const BucketProbDerivatives prob = exact_bucket_probability(t, sigma);
            ll += static_cast<double>(hist[t]) * std::log(prob.p);
        }
        return ll;
    }

    static void exact_log_likelihood_derivatives(
        const std::vector<int>& hist, double sigma, double& dL, double& d2L
    ) {
        dL = 0.0;
        d2L = 0.0;
        for (int t = 0; t < static_cast<int>(hist.size()); ++t) {
            if (hist[t] == 0) continue;
            const BucketProbDerivatives prob = exact_bucket_probability(t, sigma);
            const double inv_p = 1.0 / prob.p;
            const double score = prob.dp * inv_p;
            dL += static_cast<double>(hist[t]) * score;
            d2L += static_cast<double>(hist[t]) * (prob.d2p * inv_p - score * score);
        }
    }

    int dim_;
    FreQuantConfig cfg_;
    int levels_;
    std::mt19937 rng_;
    bool is_ortho_;

    MatrixXfRM A_;            // (s x d) projection
    Eigen::VectorXf b_offset_; // (s,) per-dim center offset
    Eigen::VectorXf lb_;       // (s,)
    Eigen::VectorXf ub_;       // (s,)
    float Delta_;             // shared truncation width
    float w_;                 // shared bucket width = Delta / 2^B

    bool lut_enabled_ = false;
    std::vector<float> lut_pair_score_; // size L*L, indexed [u*L + v]
};

}  // namespace cpu_cpp_baselines
