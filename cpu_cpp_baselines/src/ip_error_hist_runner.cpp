#include "common.hpp"
#include "turboquant_cpu.hpp"

#include "rabitqlib/defines.hpp"
#include "rabitqlib/quantization/rabitq.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

namespace {

struct Args {
    std::string datasets = "dbpedia1536";
    std::string methods = "all";
    std::string bits = "1,2,3,4";
    std::string dataset_root = "/home/xizhao/dataset";
    bool normalize = false;
    int threads = 80;
    int seed = 42;
    int lloyd_grid = 1024;
    int max_base = -1;
    int max_query = -1;
    int varied_n = 0;
    size_t sample_pairs = 200000;
    std::string output_csv;
    std::string output_summary_csv;
};

struct SummaryRow {
    std::string dataset;
    std::string method;
    int bits = 0;
    int seed = 0;
    bool normalized = false;
    int dim = 0;
    int base_rows = 0;
    int query_rows = 0;
    size_t samples = 0;
    double mean = 0.0;
    double stddev = 0.0;
    float min = 0.0f;
    float max = 0.0f;
    float max_abs = 0.0f;
};

bool parse_bool(const std::string& value) {
    if (value == "1" || value == "true" || value == "TRUE" || value == "yes" || value == "on") {
        return true;
    }
    if (value == "0" || value == "false" || value == "FALSE" || value == "no" || value == "off") {
        return false;
    }
    throw std::runtime_error("Expected boolean value, got: " + value);
}

std::vector<std::string> split_csv(const std::string& raw) {
    std::vector<std::string> parts;
    std::stringstream ss(raw);
    std::string part;
    while (std::getline(ss, part, ',')) {
        auto begin = part.find_first_not_of(" \t\n\r");
        auto end = part.find_last_not_of(" \t\n\r");
        if (begin == std::string::npos) {
            continue;
        }
        parts.push_back(part.substr(begin, end - begin + 1));
    }
    return parts;
}

std::vector<int> split_csv_ints(const std::string& raw) {
    std::vector<int> values;
    for (const std::string& part : split_csv(raw)) {
        values.push_back(std::stoi(part));
    }
    return values;
}

std::vector<std::string> expand_methods(const std::string& raw) {
    std::vector<std::string> expanded;
    std::set<std::string> seen;
    for (const std::string& item : split_csv(raw)) {
        if (item == "all") {
            for (const std::string& method : {"rabitq_prod", "rabitq_mse", "turboquant_prod", "turboquant_mse"}) {
                if (seen.insert(method).second) {
                    expanded.push_back(method);
                }
            }
            continue;
        }
        if (seen.insert(item).second) {
            expanded.push_back(item);
        }
    }
    return expanded;
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (i + 1 >= argc) {
            break;
        }
        std::string value = argv[i + 1];
        if (key == "--datasets") {
            args.datasets = value;
        } else if (key == "--methods") {
            args.methods = value;
        } else if (key == "--bits") {
            args.bits = value;
        } else if (key == "--dataset-root") {
            args.dataset_root = value;
        } else if (key == "--normalize") {
            args.normalize = parse_bool(value);
        } else if (key == "--threads") {
            args.threads = std::stoi(value);
        } else if (key == "--seed") {
            args.seed = std::stoi(value);
        } else if (key == "--lloyd-grid") {
            args.lloyd_grid = std::stoi(value);
        } else if (key == "--max-base") {
            args.max_base = std::stoi(value);
        } else if (key == "--max-query") {
            args.max_query = std::stoi(value);
        } else if (key == "--varied-n") {
            args.varied_n = std::stoi(value);
        } else if (key == "--sample-pairs") {
            args.sample_pairs = static_cast<size_t>(std::stoull(value));
        } else if (key == "--output-csv") {
            args.output_csv = value;
        } else if (key == "--output-summary-csv") {
            args.output_summary_csv = value;
        }
        ++i;
    }
    return args;
}

void ensure_parent_directory(const std::string& path) {
    if (path.empty()) {
        return;
    }
    std::filesystem::path fs_path(path);
    if (fs_path.has_parent_path()) {
        std::filesystem::create_directories(fs_path.parent_path());
    }
}

std::vector<std::pair<int, int>> make_sample_pairs(int query_rows, int base_rows, size_t sample_pairs, int seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::uniform_int_distribution<int> query_dist(0, query_rows - 1);
    std::uniform_int_distribution<int> base_dist(0, base_rows - 1);
    std::vector<std::pair<int, int>> pairs(sample_pairs);
    for (size_t i = 0; i < sample_pairs; ++i) {
        pairs[i] = {query_dist(rng), base_dist(rng)};
    }
    return pairs;
}

MatrixXfRM reconstruct_rabitq(
    const MatrixXfRM& db,
    int bits,
    int seed,
    rabitqlib::ScalarQuantizerType quantizer_type,
    MatrixXfRM* rotated_db_out,
    MatrixXfRM* rotated_queries_out,
    const MatrixXfRM& queries
) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    MatrixXfRM rotation = random_orthogonal_matrix(db.cols(), rng);
    MatrixXfRM rotated_db = db * rotation.transpose();
    MatrixXfRM rotated_queries = queries * rotation.transpose();
    MatrixXfRM reconstructed(db.rows(), db.cols());
    rabitqlib::quant::RabitqConfig config;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 32)
#endif
    for (int i = 0; i < rotated_db.rows(); ++i) {
        std::vector<uint16_t> code(static_cast<size_t>(rotated_db.cols()));
        float delta = 0.0f;
        float vl = 0.0f;
        rabitqlib::quant::quantize_scalar<float, uint16_t>(
            rotated_db.row(i).data(),
            static_cast<size_t>(rotated_db.cols()),
            static_cast<size_t>(bits),
            code.data(),
            delta,
            vl,
            config,
            quantizer_type
        );
        rabitqlib::quant::reconstruct_vec<float, uint16_t>(
            code.data(),
            delta,
            vl,
            static_cast<size_t>(rotated_db.cols()),
            reconstructed.row(i).data()
        );
    }

    *rotated_db_out = std::move(rotated_db);
    *rotated_queries_out = std::move(rotated_queries);
    return reconstructed;
}

template <typename ApproxComputer>
SummaryRow emit_error_samples(
    std::ofstream* raw_out,
    const std::string& dataset,
    const std::string& method,
    int bits,
    int seed,
    bool normalized,
    const MatrixXfRM& base_space,
    const MatrixXfRM& query_space,
    const MatrixXfRM& approx_base,
    const std::vector<std::pair<int, int>>& pairs,
    ApproxComputer&& approx_computer
) {
    SummaryRow summary;
    summary.dataset = dataset;
    summary.method = method;
    summary.bits = bits;
    summary.seed = seed;
    summary.normalized = normalized;
    summary.dim = base_space.cols();
    summary.base_rows = base_space.rows();
    summary.query_rows = query_space.rows();
    summary.samples = pairs.size();
    summary.min = std::numeric_limits<float>::infinity();
    summary.max = -std::numeric_limits<float>::infinity();

    double sum = 0.0;
    double sum_sq = 0.0;

    for (const auto& [query_index, base_index] : pairs) {
        float true_ip = base_space.row(base_index).dot(query_space.row(query_index));
        float approx_ip = approx_computer(base_index, query_index, approx_base, query_space);
        float error = true_ip - approx_ip;
        sum += error;
        sum_sq += static_cast<double>(error) * error;
        summary.min = std::min(summary.min, error);
        summary.max = std::max(summary.max, error);
        summary.max_abs = std::max(summary.max_abs, std::abs(error));
        if (raw_out != nullptr) {
            *raw_out << dataset << ',' << method << ',' << bits << ',' << error << '\n';
        }
    }

    summary.mean = sum / static_cast<double>(pairs.size());
    double variance = (sum_sq / static_cast<double>(pairs.size())) - (summary.mean * summary.mean);
    summary.stddev = std::sqrt(std::max(variance, 0.0));
    return summary;
}

void write_summary_csv(const std::string& path, const std::vector<SummaryRow>& rows) {
    ensure_parent_directory(path);
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open summary csv: " + path);
    }
    out << "dataset,method,bits,seed,normalized,dim,base_rows,query_rows,samples,mean,stddev,min,max,max_abs\n";
    for (const SummaryRow& row : rows) {
        out << row.dataset << ','
            << row.method << ','
            << row.bits << ','
            << row.seed << ','
            << (row.normalized ? "true" : "false") << ','
            << row.dim << ','
            << row.base_rows << ','
            << row.query_rows << ','
            << row.samples << ','
            << row.mean << ','
            << row.stddev << ','
            << row.min << ','
            << row.max << ','
            << row.max_abs << '\n';
    }
}

void print_summary(const SummaryRow& row) {
    std::cout << row.dataset << ' ' << row.method << ' ' << row.bits << "bit"
              << " seed=" << row.seed
              << " normalized=" << (row.normalized ? "true" : "false") << '\n';
    std::cout << "  dim=" << row.dim << " base=" << row.base_rows << " query=" << row.query_rows
              << " sampled_pairs=" << row.samples << '\n';
    std::cout << "  mean: " << row.mean << '\n';
    std::cout << "  stddev: " << row.stddev << '\n';
    std::cout << "  min: " << row.min << '\n';
    std::cout << "  max: " << row.max << '\n';
    std::cout << "  max_abs: " << row.max_abs << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    Eigen::setNbThreads(args.threads);
#ifdef _OPENMP
    omp_set_num_threads(args.threads);
#endif

    std::vector<std::string> datasets = split_csv(args.datasets);
    std::vector<std::string> methods = expand_methods(args.methods);
    std::vector<int> bits_list = split_csv_ints(args.bits);
    std::vector<SummaryRow> summary_rows;

    std::ofstream raw_out;
    if (!args.output_csv.empty()) {
        ensure_parent_directory(args.output_csv);
        raw_out.open(args.output_csv);
        if (!raw_out) {
            throw std::runtime_error("Failed to open output csv: " + args.output_csv);
        }
        raw_out << "dataset,method,bits,ip_error\n";
    }

    std::cout << "IP error histogram runner\n";
    std::cout << "  datasets=" << args.datasets << " methods=" << args.methods << " bits=" << args.bits
              << " normalize=" << (args.normalize ? "true" : "false")
              << " threads=" << args.threads << " sample_pairs=" << args.sample_pairs << '\n';

    for (const std::string& dataset : datasets) {
        DatasetBundle bundle = load_dataset(
            args.dataset_root,
            dataset,
            args.max_base,
            args.max_query,
            args.varied_n
        );
        MatrixXfRM db = std::move(bundle.db);
        MatrixXfRM queries = std::move(bundle.queries);
        if (args.normalize) {
            db = row_normalize(db);
            queries = row_normalize(queries);
        }

        std::vector<std::pair<int, int>> pairs = make_sample_pairs(
            queries.rows(),
            db.rows(),
            args.sample_pairs,
            args.seed
        );

        for (int bits : bits_list) {
            for (const std::string& method : methods) {
                if (method == "turboquant_mse") {
                    TurboQuantMSECpu quantizer(db.cols(), bits, args.seed, args.lloyd_grid);
                    MatrixXfRM approx_db = quantizer.quantize_dequantize(db);
                    SummaryRow summary = emit_error_samples(
                        raw_out.is_open() ? &raw_out : nullptr,
                        dataset,
                        method,
                        bits,
                        args.seed,
                        args.normalize,
                        db,
                        queries,
                        approx_db,
                        pairs,
                        [](int base_index, int query_index, const MatrixXfRM& approx_base, const MatrixXfRM& query_space) {
                            return approx_base.row(base_index).dot(query_space.row(query_index));
                        }
                    );
                    summary_rows.push_back(summary);
                } else if (method == "turboquant_prod") {
                    TurboQuantProdCpu quantizer(db.cols(), bits, args.seed, args.lloyd_grid);
                    MatrixXfRM approx_db = quantizer.quantize_dequantize(db);
                    SummaryRow summary = emit_error_samples(
                        raw_out.is_open() ? &raw_out : nullptr,
                        dataset,
                        method,
                        bits,
                        args.seed,
                        args.normalize,
                        db,
                        queries,
                        approx_db,
                        pairs,
                        [](int base_index, int query_index, const MatrixXfRM& approx_base, const MatrixXfRM& query_space) {
                            return approx_base.row(base_index).dot(query_space.row(query_index));
                        }
                    );
                    summary_rows.push_back(summary);
                } else if (method == "rabitq_prod" || method == "rabitq_mse") {
                    MatrixXfRM rotated_db;
                    MatrixXfRM rotated_queries;
                    rabitqlib::ScalarQuantizerType quantizer_type = method == "rabitq_prod"
                        ? rabitqlib::ScalarQuantizerType::UNBIASED_ESTIMATION
                        : rabitqlib::ScalarQuantizerType::RECONSTRUCTION;
                    MatrixXfRM approx_base = reconstruct_rabitq(
                        db,
                        bits,
                        args.seed,
                        quantizer_type,
                        &rotated_db,
                        &rotated_queries,
                        queries
                    );
                    SummaryRow summary = emit_error_samples(
                        raw_out.is_open() ? &raw_out : nullptr,
                        dataset,
                        method,
                        bits,
                        args.seed,
                        args.normalize,
                        rotated_db,
                        rotated_queries,
                        approx_base,
                        pairs,
                        [](int base_index, int query_index, const MatrixXfRM& approx_base, const MatrixXfRM& query_space) {
                            return approx_base.row(base_index).dot(query_space.row(query_index));
                        }
                    );
                    summary_rows.push_back(summary);
                } else {
                    throw std::runtime_error("Unsupported method: " + method);
                }

                print_summary(summary_rows.back());
            }
        }
    }

    if (!args.output_summary_csv.empty()) {
        write_summary_csv(args.output_summary_csv, summary_rows);
        std::cout << "Saved summary CSV to " << args.output_summary_csv << '\n';
    }
    if (!args.output_csv.empty()) {
        std::cout << "Saved raw IP error CSV to " << args.output_csv << '\n';
    }
    return 0;
}