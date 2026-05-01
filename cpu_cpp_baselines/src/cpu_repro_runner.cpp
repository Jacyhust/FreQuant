#include "common.hpp"
#include "exrabitq_cpu.hpp"
#include "turboquant_cpu.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

namespace {

struct Args {
    std::string datasets = "audio,gist1m";
    std::string methods = "all";
    std::string bits = "2,4";
    std::string dataset_root = "/home/xizhao/dataset";
    std::string metric = "ip";
    bool normalize = true;
    int threads = 80;
    int repeats = 1;
    int seed_base = 42;
    int k = 10;
    int lloyd_grid = 1024;
    int max_base = -1;
    int max_query = -1;
    int varied_n = 0;
    std::string output_csv;
};

struct BenchmarkRow {
    std::string dataset;
    std::string method;
    int bits = 0;
    int seed = 0;
    int k = 0;
    int threads = 0;
    std::string metric;
    bool normalized = false;
    int dim = 0;
    int base_rows = 0;
    int query_rows = 0;
    double quantize_time_sec = 0.0;
    double decode_time_sec = 0.0;
    double total_time_sec = 0.0;
    float mse = 0.0f;
    float top1_hit = 0.0f;
    float recall = 0.0f;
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
            for (const std::string& method : {"turboquant_mse", "turboquant_prod", "exrabitq"}) {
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
        } else if (key == "--metric") {
            args.metric = value;
        } else if (key == "--normalize") {
            args.normalize = parse_bool(value);
        } else if (key == "--threads") {
            args.threads = std::stoi(value);
        } else if (key == "--repeats") {
            args.repeats = std::stoi(value);
        } else if (key == "--seed-base") {
            args.seed_base = std::stoi(value);
        } else if (key == "--k") {
            args.k = std::stoi(value);
        } else if (key == "--lloyd-grid") {
            args.lloyd_grid = std::stoi(value);
        } else if (key == "--max-base") {
            args.max_base = std::stoi(value);
        } else if (key == "--max-query") {
            args.max_query = std::stoi(value);
        } else if (key == "--varied-n") {
            args.varied_n = std::stoi(value);
        } else if (key == "--output-csv") {
            args.output_csv = value;
        }
        ++i;
    }
    return args;
}

RecallMetrics recall_at_k_l2_turboquant_prod(
    const TurboQuantProdCpu& quantizer,
    const TurboQuantProdCode& code,
    const MatrixXfRM& approx_db,
    const MatrixXfRM& queries,
    const MatrixXfRM& db,
    int k
) {
    float hit_sum = 0.0f;
    float recall_sum = 0.0f;
    VectorXf true_norms = row_squared_norms(db);
    VectorXf query_norms = row_squared_norms(queries);

#ifdef _OPENMP
#pragma omp parallel for reduction(+ : hit_sum, recall_sum) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < queries.rows(); ++qi) {
        std::vector<std::pair<float, int>> true_scored(db.rows());
        std::vector<std::pair<float, int>> scored(db.rows());
        Eigen::VectorXf true_ip = db * queries.row(qi).transpose();
        VectorXf approx_distances = quantizer.estimate_l2_distances(code, approx_db, queries, query_norms, qi);

        for (int i = 0; i < true_ip.size(); ++i) {
            float distance = true_norms(i) - 2.0f * true_ip(i) + query_norms(qi);
            true_scored[i] = {distance, i};
        }

        for (int i = 0; i < approx_distances.size(); ++i) {
            scored[i] = {approx_distances(i), i};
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

template <typename Quantizer>
BenchmarkRow benchmark_standard(
    const std::string& dataset,
    const std::string& method,
    int bits,
    int seed,
    int threads,
    const std::string& metric,
    bool normalized,
    const MatrixXfRM& db,
    const MatrixXfRM& queries,
    int k,
    const Quantizer& quantizer
) {
    BenchmarkRow row;
    row.dataset = dataset;
    row.method = method;
    row.bits = bits;
    row.seed = seed;
    row.k = k;
    row.threads = threads;
    row.metric = metric;
    row.normalized = normalized;
    row.dim = db.cols();
    row.base_rows = db.rows();
    row.query_rows = queries.rows();

    Timer encode_timer;
    auto code = quantizer.encode(db);
    row.quantize_time_sec = encode_timer.elapsed_seconds();

    Timer decode_timer;
    MatrixXfRM approx_db = quantizer.decode(code);
    row.decode_time_sec = decode_timer.elapsed_seconds();
    row.total_time_sec = row.quantize_time_sec + row.decode_time_sec;

    row.mse = mean_squared_error(db, approx_db);
    RecallMetrics recall_metrics = metric == "l2" ? recall_at_k_l2(queries, db, approx_db, k)
                                                    : recall_at_k_ip(queries, db, approx_db, k);
    row.top1_hit = recall_metrics.top1_hit_rate;
    row.recall = recall_metrics.overlap_recall;
    return row;
}

BenchmarkRow benchmark_turboquant_prod(
    const std::string& dataset,
    int bits,
    int seed,
    int threads,
    const std::string& metric,
    bool normalized,
    const MatrixXfRM& db,
    const MatrixXfRM& queries,
    int k,
    const TurboQuantProdCpu& quantizer
) {
    BenchmarkRow row;
    row.dataset = dataset;
    row.method = "turboquant_prod";
    row.bits = bits;
    row.seed = seed;
    row.k = k;
    row.threads = threads;
    row.metric = metric;
    row.normalized = normalized;
    row.dim = db.cols();
    row.base_rows = db.rows();
    row.query_rows = queries.rows();

    Timer encode_timer;
    TurboQuantProdCode code = quantizer.encode(db);
    row.quantize_time_sec = encode_timer.elapsed_seconds();

    Timer decode_timer;
    MatrixXfRM approx_db = quantizer.decode(code);
    row.decode_time_sec = decode_timer.elapsed_seconds();
    row.total_time_sec = row.quantize_time_sec + row.decode_time_sec;

    row.mse = mean_squared_error(db, approx_db);
    RecallMetrics recall_metrics = metric == "l2"
        ? recall_at_k_l2_turboquant_prod(quantizer, code, approx_db, queries, db, k)
        : recall_at_k_ip(queries, db, approx_db, k);
    row.top1_hit = recall_metrics.top1_hit_rate;
    row.recall = recall_metrics.overlap_recall;
    return row;
}

void print_row(const BenchmarkRow& row) {
    std::cout << row.dataset << ' ' << row.method << ' ' << row.bits << "bit"
              << " seed=" << row.seed << " threads=" << row.threads
              << " metric=" << row.metric << " normalized=" << (row.normalized ? "true" : "false") << '\n';
    std::cout << "  dim=" << row.dim << " base=" << row.base_rows << " query=" << row.query_rows << '\n';
    std::cout << "  quantize_time_sec: " << row.quantize_time_sec << '\n';
    std::cout << "  decode_time_sec: " << row.decode_time_sec << '\n';
    std::cout << "  total_time_sec: " << row.total_time_sec << '\n';
    std::cout << "  mse: " << row.mse << '\n';
    std::cout << "  top1_hit@" << row.k << ": " << row.top1_hit << '\n';
    std::cout << "  recall@" << row.k << ": " << row.recall << '\n';
}

void write_csv(const std::string& path, const std::vector<BenchmarkRow>& rows) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open output csv: " + path);
    }
    out << "dataset,method,bits,seed,threads,metric,normalized,dim,base_rows,query_rows,quantize_time_sec,decode_time_sec,total_time_sec,mse,top1_hit,recall\n";
    for (const BenchmarkRow& row : rows) {
        out << row.dataset << ','
            << row.method << ','
            << row.bits << ','
            << row.seed << ','
            << row.threads << ','
            << row.metric << ','
            << (row.normalized ? "true" : "false") << ','
            << row.dim << ','
            << row.base_rows << ','
            << row.query_rows << ','
            << row.quantize_time_sec << ','
            << row.decode_time_sec << ','
            << row.total_time_sec << ','
            << row.mse << ','
            << row.top1_hit << ','
            << row.recall << '\n';
    }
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
    std::vector<BenchmarkRow> rows;

    std::cout << "CPU repro runner\n";
    std::cout << "  datasets=" << args.datasets << " methods=" << args.methods << " bits=" << args.bits
              << " metric=" << args.metric << " normalize=" << (args.normalize ? "true" : "false")
              << " threads=" << args.threads << " repeats=" << args.repeats << '\n';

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

        for (int repeat = 0; repeat < args.repeats; ++repeat) {
            int seed = args.seed_base + repeat;
            for (int bits : bits_list) {
                for (const std::string& method : methods) {
                    if (method == "turboquant_mse") {
                        TurboQuantMSECpu quantizer(db.cols(), bits, seed, args.lloyd_grid);
                        rows.push_back(benchmark_standard(
                            dataset,
                            method,
                            bits,
                            seed,
                            args.threads,
                            args.metric,
                            args.normalize,
                            db,
                            queries,
                            args.k,
                            quantizer
                        ));
                    } else if (method == "turboquant_prod") {
                        TurboQuantProdCpu quantizer(db.cols(), bits, seed, args.lloyd_grid);
                        rows.push_back(benchmark_turboquant_prod(
                            dataset,
                            bits,
                            seed,
                            args.threads,
                            args.metric,
                            args.normalize,
                            db,
                            queries,
                            args.k,
                            quantizer
                        ));
                    } else if (method == "exrabitq") {
                        ExRaBitQCpuReference quantizer(db.cols(), bits, seed);
                        rows.push_back(benchmark_standard(
                            dataset,
                            method,
                            bits,
                            seed,
                            args.threads,
                            args.metric,
                            args.normalize,
                            db,
                            queries,
                            args.k,
                            quantizer
                        ));
                    } else {
                        throw std::runtime_error("Unsupported method: " + method);
                    }

                    print_row(rows.back());
                }
            }
        }
    }

    if (!args.output_csv.empty()) {
        write_csv(args.output_csv, rows);
        std::cout << "Saved CSV to " << args.output_csv << '\n';
    }

    return 0;
}