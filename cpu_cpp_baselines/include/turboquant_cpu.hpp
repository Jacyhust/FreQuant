#pragma once

#include "common.hpp"

#include <optional>

namespace cpu_cpp_baselines {

inline double beta_pdf(double x, int dim) {
    double one_minus_x2 = std::max(1.0 - x * x, 1e-300);
    double log_coeff = std::lgamma(dim / 2.0) - 0.5 * std::log(M_PI) - std::lgamma((dim - 1) / 2.0);
    double log_body = (dim - 3) / 2.0 * std::log(one_minus_x2);
    return std::exp(log_coeff + log_body);
}

inline std::vector<float> lloyd_max_codebook(int dim, int bits, int max_iter = 100, int grid_size = 4096) {
    int levels = 1 << bits;
    float sigma = dim >= 10 ? 1.0f / std::sqrt(static_cast<float>(dim)) : 0.9f;
    float lo = std::max(-1.0f + 1e-6f, -6.0f * sigma);
    float hi = std::min(1.0f - 1e-6f, 6.0f * sigma);

    std::vector<float> xs(grid_size);
    std::vector<double> pdf(grid_size);
    for (int i = 0; i < grid_size; ++i) {
        xs[i] = lo + (hi - lo) * static_cast<float>(i) / static_cast<float>(grid_size - 1);
        pdf[i] = beta_pdf(xs[i], dim);
    }

    double sum_pdf = std::accumulate(pdf.begin(), pdf.end(), 0.0);
    for (double& value : pdf) {
        value /= sum_pdf;
    }

    std::vector<float> centroids(levels);
    for (int i = 0; i < levels; ++i) {
        centroids[i] = lo + (hi - lo) * static_cast<float>(i + 1) / static_cast<float>(levels + 1);
    }

    std::vector<int> assignments(grid_size, 0);
    for (int iter = 0; iter < max_iter; ++iter) {
        for (int i = 0; i < grid_size; ++i) {
            float best_distance = std::abs(xs[i] - centroids[0]);
            int best_index = 0;
            for (int k = 1; k < levels; ++k) {
                float distance = std::abs(xs[i] - centroids[k]);
                if (distance < best_distance) {
                    best_distance = distance;
                    best_index = k;
                }
            }
            assignments[i] = best_index;
        }

        std::vector<float> next(levels, 0.0f);
        std::vector<double> weights(levels, 0.0);
        for (int i = 0; i < grid_size; ++i) {
            int bucket = assignments[i];
            next[bucket] += static_cast<float>(xs[i] * pdf[i]);
            weights[bucket] += pdf[i];
        }

        float max_delta = 0.0f;
        for (int k = 0; k < levels; ++k) {
            if (weights[k] > 0.0) {
                next[k] /= static_cast<float>(weights[k]);
            } else {
                next[k] = centroids[k];
            }
            max_delta = std::max(max_delta, std::abs(next[k] - centroids[k]));
        }
        centroids.swap(next);
        if (max_delta < 1e-7f) {
            break;
        }
    }

    std::sort(centroids.begin(), centroids.end());
    return centroids;
}

struct TurboQuantMSECode {
    MatrixXiRM indices;
    VectorXf norms;
};

class TurboQuantMSECpu {
   public:
    TurboQuantMSECpu(int dim, int bits, uint32_t seed = 42, int lloyd_grid = 4096)
        : dim_(dim), bits_(bits), rng_(seed), rotation_(random_orthogonal_matrix(dim, rng_)) {
        std::vector<float> codebook = lloyd_max_codebook(dim_, bits_, 100, lloyd_grid);
        centroids_ = Eigen::Map<VectorXf>(codebook.data(), static_cast<int>(codebook.size()));
    }

    MatrixXiRM encode_normalized(const MatrixXfRM& unit_vectors) const {
        MatrixXfRM rotated = unit_vectors * rotation_.transpose();
        MatrixXiRM indices(unit_vectors.rows(), dim_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < rotated.rows(); ++i) {
            for (int j = 0; j < rotated.cols(); ++j) {
                float value = rotated(i, j);
                float best_distance = std::abs(value - centroids_(0));
                int best_index = 0;
                for (int k = 1; k < centroids_.size(); ++k) {
                    float distance = std::abs(value - centroids_(k));
                    if (distance < best_distance) {
                        best_distance = distance;
                        best_index = k;
                    }
                }
                indices(i, j) = best_index;
            }
        }
        return indices;
    }

    MatrixXfRM decode_normalized(const MatrixXiRM& indices) const {
        MatrixXfRM reconstructed(indices.rows(), dim_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < indices.rows(); ++i) {
            for (int j = 0; j < indices.cols(); ++j) {
                reconstructed(i, j) = centroids_(indices(i, j));
            }
        }
        return reconstructed * rotation_;
    }

    TurboQuantMSECode encode(const MatrixXfRM& vectors) const {
        TurboQuantMSECode code;
        MatrixXfRM normalized = row_normalize(vectors, &code.norms);
        code.indices = encode_normalized(normalized);
        return code;
    }

    MatrixXfRM decode(const TurboQuantMSECode& code) const {
        MatrixXfRM decoded = decode_normalized(code.indices);
        for (int i = 0; i < decoded.rows(); ++i) {
            decoded.row(i) *= code.norms(i);
        }
        return decoded;
    }

    MatrixXfRM quantize_dequantize(const MatrixXfRM& vectors) const {
        return decode(encode(vectors));
    }

   private:
    int dim_;
    int bits_;
    mutable std::mt19937 rng_;
    MatrixXfRM rotation_;
    VectorXf centroids_;
};

class QJLCpu {
   public:
    explicit QJLCpu(int dim, uint32_t seed = 42)
        : dim_(dim), rng_(seed), projection_(random_normal_matrix(dim, dim, rng_)) {}

    MatrixXiRM quantize(const MatrixXfRM& vectors) const {
        MatrixXfRM projected = vectors * projection_.transpose();
        MatrixXiRM signs(projected.rows(), projected.cols());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < projected.rows(); ++i) {
            for (int j = 0; j < projected.cols(); ++j) {
                signs(i, j) = projected(i, j) >= 0.0f ? 1 : -1;
            }
        }
        return signs;
    }

    MatrixXfRM dequantize(const MatrixXiRM& signs, const VectorXf& gamma) const {
        MatrixXfRM sign_float = signs.cast<float>();
        MatrixXfRM reconstructed = std::sqrt(static_cast<float>(M_PI) / 2.0f) / static_cast<float>(dim_) * sign_float * projection_;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < reconstructed.rows(); ++i) {
            reconstructed.row(i) *= gamma(i);
        }
        return reconstructed;
    }

   private:
    int dim_;
    mutable std::mt19937 rng_;
    MatrixXfRM projection_;
};

struct TurboQuantProdCode {
    MatrixXiRM mse_indices;
    MatrixXiRM qjl_signs;
    VectorXf gamma;
    VectorXf norms;
    bool has_mse = false;
};

class TurboQuantProdCpu {
   public:
    TurboQuantProdCpu(int dim, int bits, uint32_t seed = 42, int lloyd_grid = 4096)
        : dim_(dim), bits_(bits), mse_bits_(std::max(bits - 1, 0)),
          qjl_(dim, seed + 12345),
                    mse_quantizer_(mse_bits_ > 0
                                                         ? std::optional<TurboQuantMSECpu>(TurboQuantMSECpu(dim, mse_bits_, seed, lloyd_grid))
                                                         : std::nullopt) {}

    TurboQuantProdCode encode(const MatrixXfRM& vectors) const {
        TurboQuantProdCode code;
        MatrixXfRM unit = row_normalize(vectors, &code.norms);

        MatrixXfRM mse_reconstruction;
        if (mse_quantizer_.has_value()) {
            code.has_mse = true;
            code.mse_indices = mse_quantizer_->encode_normalized(unit);
            mse_reconstruction = mse_quantizer_->decode_normalized(code.mse_indices);
        } else {
            mse_reconstruction = MatrixXfRM::Zero(vectors.rows(), dim_);
        }

        MatrixXfRM residual = unit - mse_reconstruction;
        code.gamma = row_norms(residual);
        MatrixXfRM residual_unit = residual;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < residual.rows(); ++i) {
            residual_unit.row(i) /= std::max(code.gamma(i), 1e-12f);
        }
        code.qjl_signs = qjl_.quantize(residual_unit);
        return code;
    }

    MatrixXfRM decode(const TurboQuantProdCode& code) const {
        MatrixXfRM mse = code.has_mse ? mse_quantizer_->decode_normalized(code.mse_indices)
                                      : MatrixXfRM::Zero(code.qjl_signs.rows(), dim_);
        MatrixXfRM qjl = qjl_.dequantize(code.qjl_signs, code.gamma);
        MatrixXfRM decoded = mse + qjl;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < decoded.rows(); ++i) {
            decoded.row(i) *= code.norms(i);
        }
        return decoded;
    }

    VectorXf estimate_l2_distances(
        const TurboQuantProdCode& code,
        const MatrixXfRM& approx_db,
        const MatrixXfRM& queries,
        const VectorXf& query_squared_norms,
        int query_index
    ) const {
        VectorXf distances(approx_db.rows());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < approx_db.rows(); ++i) {
            float approx_inner_product = approx_db.row(i).dot(queries.row(query_index));
            float object_squared_norm = code.norms(i) * code.norms(i);
            distances(i) = object_squared_norm + query_squared_norms(query_index) - 2.0f * approx_inner_product;
        }
        return distances;
    }

    MatrixXfRM quantize_dequantize(const MatrixXfRM& vectors) const {
        return decode(encode(vectors));
    }

   private:
    int dim_;
    int bits_;
    int mse_bits_;
    QJLCpu qjl_;
    std::optional<TurboQuantMSECpu> mse_quantizer_;
};

}  // namespace cpu_cpp_baselines