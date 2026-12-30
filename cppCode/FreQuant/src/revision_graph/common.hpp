#pragma once

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace cpu_cpp_baselines {

using MatrixXfRM = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using MatrixXiRM = Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using VectorXf = Eigen::VectorXf;

struct RecallMetrics {
    float top1_hit_rate = 0.0f;
    float overlap_recall = 0.0f;
};

struct DatasetBundle {
    MatrixXfRM db;
    MatrixXfRM queries;
    std::string dataset_name;
    std::string source_path;
};

inline int round_up_to_multiple(int value, int multiple) {
    return ((value + multiple - 1) / multiple) * multiple;
}

inline MatrixXfRM random_normal_matrix(int rows, int cols, std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 1.0f);
    MatrixXfRM mat(rows, cols);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            mat(i, j) = dist(rng);
        }
    }
    return mat;
}

inline MatrixXfRM random_orthogonal_matrix(int dim, std::mt19937& rng, bool haar = false) {
    // Draw a Gaussian matrix first, then orthogonalize it with a stable QR
    // procedure. This is the experiment-facing random orthogonal transform.
    MatrixXfRM gaussian = random_normal_matrix(dim, dim, rng);
    Eigen::HouseholderQR<MatrixXfRM> qr(gaussian);
    MatrixXfRM q = qr.householderQ();
    // Mezzadri (2006): Q diag(sign(diag(R))) is Haar distributed on O(dim).
    // Keep the historical uncorrected Q as the default for reproducibility.
    if (haar) {
        for (int j = 0; j < dim; ++j) {
            const float diagonal = qr.matrixQR()(j, j);
            if (!std::isfinite(diagonal) || diagonal == 0.0f)
                throw std::runtime_error("Degenerate Gaussian QR in Haar construction");
            if (diagonal < 0.0f) q.col(j) *= -1.0f;
        }
    }
    return q;
}

inline MatrixXfRM random_orthogonal_projection_matrix(int rows, int cols, std::mt19937& rng, bool haar = false) {
    MatrixXfRM projection(rows, cols);
    for (int row = 0; row < rows;) {
        MatrixXfRM block = random_orthogonal_matrix(cols, rng, haar);
        const int take = std::min(cols, rows - row);
        projection.middleRows(row, take) = block.topRows(take);
        row += take;
    }
    return projection;
}

inline VectorXf row_norms(const MatrixXfRM& matrix) {
    VectorXf norms(matrix.rows());
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < matrix.rows(); ++i) {
        norms(i) = std::sqrt(matrix.row(i).squaredNorm());
    }
    return norms;
}

inline MatrixXfRM row_normalize(const MatrixXfRM& matrix, VectorXf* norms_out = nullptr) {
    VectorXf norms = row_norms(matrix);
    MatrixXfRM normalized = matrix;
    for (int i = 0; i < matrix.rows(); ++i) {
        float denom = std::max(norms(i), 1e-12f);
        normalized.row(i) /= denom;
    }
    if (norms_out != nullptr) {
        *norms_out = norms;
    }
    return normalized;
}

inline MatrixXfRM pad_columns(const MatrixXfRM& matrix, int padded_dim) {
    if (matrix.cols() == padded_dim) {
        return matrix;
    }
    MatrixXfRM padded = MatrixXfRM::Zero(matrix.rows(), padded_dim);
    padded.leftCols(matrix.cols()) = matrix;
    return padded;
}

inline MatrixXfRM generate_unit_vectors(int rows, int cols, std::mt19937& rng) {
    MatrixXfRM vectors = random_normal_matrix(rows, cols, rng);
    return row_normalize(vectors);
}

inline float mean_squared_error(const MatrixXfRM& lhs, const MatrixXfRM& rhs) {
    MatrixXfRM diff = lhs - rhs;
    float total = 0.0f;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : total) schedule(static)
#endif
    for (int i = 0; i < diff.rows(); ++i) {
        total += diff.row(i).squaredNorm();
    }
    return total / static_cast<float>(diff.rows());
}

inline VectorXf row_squared_norms(const MatrixXfRM& matrix) {
    VectorXf norms(matrix.rows());
    for (int i = 0; i < matrix.rows(); ++i) {
        norms(i) = matrix.row(i).squaredNorm();
    }
    return norms;
}

inline RecallMetrics evaluate_topk_lists(
    const std::vector<std::pair<float, int>>& true_scored,
    const std::vector<std::pair<float, int>>& approx_scored,
    int effective_k
) {
    if (effective_k <= 0) {
        return {};
    }

    int true_top1 = true_scored[0].second;
    bool top1_hit = false;
    int overlap = 0;
    std::unordered_set<int> true_topk;
    true_topk.reserve(static_cast<size_t>(effective_k) * 2);
    for (int i = 0; i < effective_k; ++i) {
        true_topk.insert(true_scored[i].second);
    }
    for (int i = 0; i < effective_k; ++i) {
        int idx = approx_scored[i].second;
        if (idx == true_top1) {
            top1_hit = true;
        }
        overlap += true_topk.count(idx) ? 1 : 0;
    }

    RecallMetrics metrics;
    metrics.top1_hit_rate = top1_hit ? 1.0f : 0.0f;
    metrics.overlap_recall = static_cast<float>(overlap) / static_cast<float>(effective_k);
    return metrics;
}

inline RecallMetrics recall_at_k_ip(const MatrixXfRM& queries, const MatrixXfRM& db, const MatrixXfRM& approx_db, int k) {
    float hit_sum = 0.0f;
    float recall_sum = 0.0f;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : hit_sum, recall_sum) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < queries.rows(); ++qi) {
        std::vector<std::pair<float, int>> true_scored(db.rows());
        std::vector<std::pair<float, int>> scored(approx_db.rows());
        Eigen::VectorXf true_scores = db * queries.row(qi).transpose();
        Eigen::VectorXf approx_scores = approx_db * queries.row(qi).transpose();

        for (int i = 0; i < true_scores.size(); ++i) {
            true_scored[i] = {true_scores(i), i};
        }

        for (int i = 0; i < approx_scores.size(); ++i) {
            scored[i] = {approx_scores(i), i};
        }
        int effective_k = std::min(k, static_cast<int>(scored.size()));
        std::partial_sort(
            true_scored.begin(),
            true_scored.begin() + effective_k,
            true_scored.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.first > rhs.first; }
        );
        std::partial_sort(
            scored.begin(),
            scored.begin() + effective_k,
            scored.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.first > rhs.first; }
        );

        RecallMetrics per_query = evaluate_topk_lists(true_scored, scored, effective_k);
        hit_sum += per_query.top1_hit_rate;
        recall_sum += per_query.overlap_recall;
    }

    RecallMetrics metrics;
    metrics.top1_hit_rate = hit_sum / static_cast<float>(queries.rows());
    metrics.overlap_recall = recall_sum / static_cast<float>(queries.rows());
    return metrics;
}

inline RecallMetrics recall_at_k_l2(const MatrixXfRM& queries, const MatrixXfRM& db, const MatrixXfRM& approx_db, int k) {
    float hit_sum = 0.0f;
    float recall_sum = 0.0f;
    VectorXf true_norms = row_squared_norms(db);
    VectorXf approx_norms = row_squared_norms(approx_db);

#ifdef _OPENMP
#pragma omp parallel for reduction(+ : hit_sum, recall_sum) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < queries.rows(); ++qi) {
        std::vector<std::pair<float, int>> true_scored(db.rows());
        std::vector<std::pair<float, int>> scored(db.rows());
        Eigen::VectorXf true_ip = db * queries.row(qi).transpose();
        Eigen::VectorXf approx_ip = approx_db * queries.row(qi).transpose();
        float query_norm = queries.row(qi).squaredNorm();

        for (int i = 0; i < true_ip.size(); ++i) {
            float distance = true_norms(i) - 2.0f * true_ip(i) + query_norm;
            true_scored[i] = {distance, i};
        }

        for (int i = 0; i < approx_ip.size(); ++i) {
            float distance = approx_norms(i) - 2.0f * approx_ip(i) + query_norm;
            scored[i] = {distance, i};
        }

        int effective_k = std::min(k, static_cast<int>(scored.size()));
        std::partial_sort(
            true_scored.begin(),
            true_scored.begin() + effective_k,
            true_scored.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; }
        );
        std::partial_sort(
            scored.begin(),
            scored.begin() + effective_k,
            scored.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; }
        );

        RecallMetrics per_query = evaluate_topk_lists(true_scored, scored, effective_k);
        hit_sum += per_query.top1_hit_rate;
        recall_sum += per_query.overlap_recall;
    }

    RecallMetrics metrics;
    metrics.top1_hit_rate = hit_sum / static_cast<float>(queries.rows());
    metrics.overlap_recall = recall_sum / static_cast<float>(queries.rows());
    return metrics;
}

inline bool file_exists(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    return input.good();
}

inline std::string normalize_dataset_name(const std::string& dataset) {
    if (dataset == "gist1m") {
        return "gist";
    }
    if (dataset == "sift10m" || dataset == "sift") {
        return "sift10M";
    }
    return dataset;
}

inline DatasetBundle load_data_new_dataset(
    const std::string& dataset_name,
    const std::string& dataset_prefix,
    int max_base,
    int max_query,
    int varied_n
) {
    std::ifstream input(dataset_prefix + ".data_new", std::ios::binary);
    if (!input) {
        throw std::runtime_error("Failed to open dataset file: " + dataset_prefix + ".data_new");
    }

    uint32_t header[3] = {};
    input.read(reinterpret_cast<char*>(header), sizeof(header));
    if (header[1] == 0 || header[2] == 0) {
        throw std::runtime_error("Invalid .data_new header for dataset: " + dataset_name);
    }

    int total_queries = 200;
    int total_base = static_cast<int>(header[1]) - total_queries;
    int dim = static_cast<int>(header[2]);

    while (varied_n > 0) {
        total_base /= 10;
        --varied_n;
    }

    int query_count = max_query > 0 ? std::min(total_queries, max_query) : total_queries;
    int base_count = max_base > 0 ? std::min(total_base, max_base) : total_base;

    DatasetBundle bundle;
    bundle.dataset_name = dataset_name;
    bundle.source_path = dataset_prefix + ".data_new";
    bundle.queries.resize(query_count, dim);
    bundle.db.resize(base_count, dim);

    for (int i = 0; i < total_queries; ++i) {
        std::vector<float> buffer(dim);
        input.read(reinterpret_cast<char*>(buffer.data()), sizeof(float) * dim);
        if (i < query_count) {
            for (int j = 0; j < dim; ++j) {
                bundle.queries(i, j) = buffer[j];
            }
        }
    }

    for (int i = 0; i < base_count; ++i) {
        input.read(reinterpret_cast<char*>(bundle.db.row(i).data()), sizeof(float) * dim);
    }

    return bundle;
}

inline MatrixXfRM load_fbin_matrix(const std::string& path, int max_rows, int varied_n) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Failed to open fbin file: " + path);
    }

    uint32_t header[2] = {};
    input.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!input || header[0] == 0 || header[1] == 0 || header[0] > uint32_t(INT32_MAX) || header[1] > uint32_t(INT32_MAX)) throw std::runtime_error("Invalid fbin header: " + path);
    int rows = static_cast<int>(header[0]);
    int dim = static_cast<int>(header[1]);

    while (varied_n > 0) {
        rows /= 10;
        --varied_n;
    }

    if (max_rows > 0) {
        rows = std::min(rows, max_rows);
    }

    MatrixXfRM matrix(rows, dim);
    input.read(reinterpret_cast<char*>(matrix.data()), sizeof(float) * static_cast<size_t>(rows) * dim);
    if (!input || !matrix.allFinite()) throw std::runtime_error("Truncated/nonfinite fbin: " + path);
    return matrix;
}

inline MatrixXiRM load_ibin_matrix(const std::string& path, int max_rows, int max_cols) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Failed to open ibin file: " + path);
    }

    uint32_t header[2] = {};
    input.read(reinterpret_cast<char*>(header), sizeof(header));
    int rows = static_cast<int>(header[0]);
    int cols = static_cast<int>(header[1]);
    int out_rows = max_rows > 0 ? std::min(rows, max_rows) : rows;
    int out_cols = max_cols > 0 ? std::min(cols, max_cols) : cols;

    MatrixXiRM matrix(out_rows, out_cols);
    std::vector<int32_t> row_buffer(cols);
    for (int i = 0; i < rows; ++i) {
        input.read(reinterpret_cast<char*>(row_buffer.data()), sizeof(int32_t) * static_cast<size_t>(cols));
        if (i < out_rows) {
            for (int j = 0; j < out_cols; ++j) {
                matrix(i, j) = static_cast<int>(row_buffer[j]);
            }
        }
    }
    return matrix;
}

inline DatasetBundle load_fbin_dataset(
    const std::string& dataset_name,
    const std::string& dataset_prefix,
    int max_base,
    int max_query,
    int varied_n
) {
    DatasetBundle bundle;
    bundle.dataset_name = dataset_name;
    bundle.source_path = file_exists(dataset_prefix + "_base.fbin")
        ? dataset_prefix + "_base.fbin" : dataset_prefix + ".fbin";
    bundle.db = load_fbin_matrix(bundle.source_path, max_base, varied_n);
    bundle.queries = load_fbin_matrix(dataset_prefix + "_query.fbin", max_query, 0);
    if (bundle.db.cols() != bundle.queries.cols()) {
        throw std::runtime_error("Base and query dimensions do not match");
    }
    return bundle;
}

inline DatasetBundle load_dataset(
    const std::string& dataset_root,
    const std::string& dataset_name,
    int max_base,
    int max_query,
    int varied_n
) {
    std::string normalized = normalize_dataset_name(dataset_name);
    std::string prefix = dataset_root;
    if (!prefix.empty() && prefix.back() != '/') {
        prefix.push_back('/');
    }
    prefix += normalized;

    if (file_exists(prefix + ".data_new")) {
        return load_data_new_dataset(dataset_name, prefix, max_base, max_query, varied_n);
    }
    if (file_exists(prefix + ".fbin")) {
        return load_fbin_dataset(dataset_name, prefix, max_base, max_query, varied_n);
    }

    throw std::runtime_error(
        "Unsupported dataset format or dataset not found under prefix: " + prefix
    );
}

class Timer {
   public:
    Timer() : start_(std::chrono::steady_clock::now()) {}

    double elapsed_seconds() const {
        auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(end - start_).count();
    }

   private:
    std::chrono::steady_clock::time_point start_;
};

}  // namespace cpu_cpp_baselines
