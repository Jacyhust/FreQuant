#pragma once

#include "common.hpp"

#include <queue>

namespace cpu_cpp_baselines {

struct ExRaBitQCode {
    MatrixXiRM magnitudes;
    MatrixXiRM signs;
    VectorXf norms;
};

class ExRaBitQCpuReference {
   public:
    ExRaBitQCpuReference(int dim, int bits, uint32_t seed = 42)
        : dim_(dim), padded_dim_(round_up_to_multiple(dim, 64)), bits_(bits), mask_((1 << bits) - 1), rng_(seed),
          rotation_(random_orthogonal_matrix(padded_dim_, rng_)) {}

    ExRaBitQCode encode(const MatrixXfRM& vectors) const {
        ExRaBitQCode code;
        MatrixXfRM unit = row_normalize(vectors, &code.norms);
        MatrixXfRM padded = pad_columns(unit, padded_dim_);
        MatrixXfRM rotated = padded * rotation_.transpose();

        code.magnitudes = MatrixXiRM::Zero(vectors.rows(), padded_dim_);
        code.signs = MatrixXiRM::Zero(vectors.rows(), padded_dim_);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32)
#endif
        for (int i = 0; i < rotated.rows(); ++i) {
            Eigen::VectorXf abs_row = rotated.row(i).cwiseAbs();
            std::vector<int> levels = fast_quantize(abs_row);
            for (int j = 0; j < padded_dim_; ++j) {
                code.magnitudes(i, j) = levels[j];
                code.signs(i, j) = rotated(i, j) >= 0.0f ? 1 : -1;
            }
        }
        return code;
    }

    MatrixXfRM decode(const ExRaBitQCode& code) const {
        MatrixXfRM rotated(code.magnitudes.rows(), padded_dim_);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32)
#endif
        for (int i = 0; i < code.magnitudes.rows(); ++i) {
            float squared_norm = 0.0f;
            for (int j = 0; j < padded_dim_; ++j) {
                float value = static_cast<float>(code.magnitudes(i, j)) + 0.5f;
                squared_norm += value * value;
            }
            float norm = std::sqrt(std::max(squared_norm, 1e-12f));
            for (int j = 0; j < padded_dim_; ++j) {
                float signed_value = (static_cast<float>(code.magnitudes(i, j)) + 0.5f) / norm;
                rotated(i, j) = code.signs(i, j) > 0 ? signed_value : -signed_value;
            }
        }

        MatrixXfRM reconstructed = rotated * rotation_;
        MatrixXfRM trimmed = reconstructed.leftCols(dim_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < trimmed.rows(); ++i) {
            trimmed.row(i) *= code.norms(i);
        }
        return trimmed;
    }

    MatrixXfRM quantize_dequantize(const MatrixXfRM& vectors) const {
        return decode(encode(vectors));
    }

   private:
    std::vector<int> fast_quantize(const Eigen::VectorXf& positive_vector) const {
        constexpr double eps = 1e-5;
        constexpr int n_enum = 10;

        double max_value = positive_vector.maxCoeff();
        std::vector<int> levels(padded_dim_, 0);
        if (max_value <= eps) {
            return levels;
        }

        double t_start = static_cast<double>(mask_) / 3.0 / max_value;
        double t_end = static_cast<double>(mask_ + n_enum) / max_value;

        std::vector<int> current(padded_dim_, 0);
        double sqr_denominator = padded_dim_ * 0.25;
        double numerator = 0.0;

        using Candidate = std::pair<double, int>;
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> next_t;

        for (int i = 0; i < padded_dim_; ++i) {
            current[i] = static_cast<int>(t_start * positive_vector(i) + eps);
            sqr_denominator += current[i] * current[i] + current[i];
            numerator += (current[i] + 0.5) * positive_vector(i);
            if (positive_vector(i) > eps) {
                next_t.emplace(static_cast<double>(current[i] + 1) / positive_vector(i), i);
            }
        }

        double best_ip = numerator / std::sqrt(std::max(sqr_denominator, 1e-12));
        double best_t = t_start;
        while (!next_t.empty()) {
            auto [current_t, index] = next_t.top();
            next_t.pop();

            ++current[index];
            int updated = current[index];
            sqr_denominator += 2 * updated;
            numerator += positive_vector(index);

            double current_ip = numerator / std::sqrt(std::max(sqr_denominator, 1e-12));
            if (current_ip > best_ip) {
                best_ip = current_ip;
                best_t = current_t;
            }

            if (updated < mask_) {
                double next_threshold = static_cast<double>(updated + 1) / positive_vector(index);
                if (next_threshold < t_end) {
                    next_t.emplace(next_threshold, index);
                }
            }
        }

        for (int i = 0; i < padded_dim_; ++i) {
            int value = static_cast<int>(best_t * positive_vector(i) + eps);
            levels[i] = std::clamp(value, 0, mask_);
        }
        return levels;
    }

    int dim_;
    int padded_dim_;
    int bits_;
    int mask_;
    mutable std::mt19937 rng_;
    MatrixXfRM rotation_;
};

}  // namespace cpu_cpp_baselines