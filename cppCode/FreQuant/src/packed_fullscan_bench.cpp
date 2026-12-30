// Common-harness full-scan benchmark for physically packed 4-bit codes.
#include "classic_quant_cpu.hpp"
#include "common.hpp"
#include "frequant_cpu.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

namespace {

struct Args {
    std::string dataset;
    std::string dataset_prefix;
    std::string dataset_root = "datasets";
    int max_base = -1;
    int max_query = 200;
    int k = 10;
    int refine_n = 100;
    int threads = 1;
    int warmup = 1;
    int repeats = 3;
    int seed = 42;
    float p_tau = 0.005f;
    bool ortho = true;
    int pq_m = 0;
    int pq_train_samples = 50000;
    int pq_iters = 8;
    std::string csv_out;
};

bool parse_bool(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return !(value == "0" || value == "false" || value == "no" || value == "off");
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto need = [&]() {
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + key);
            return std::string(argv[++i]);
        };
        if (key == "--dataset") args.dataset = need();
        else if (key == "--dataset-prefix") args.dataset_prefix = need();
        else if (key == "--dataset-root") args.dataset_root = need();
        else if (key == "--max-base") args.max_base = std::stoi(need());
        else if (key == "--max-query") args.max_query = std::stoi(need());
        else if (key == "--k") args.k = std::stoi(need());
        else if (key == "--refine-N") args.refine_n = std::stoi(need());
        else if (key == "--threads") args.threads = std::stoi(need());
        else if (key == "--warmup") args.warmup = std::stoi(need());
        else if (key == "--repeats") args.repeats = std::stoi(need());
        else if (key == "--seed") args.seed = std::stoi(need());
        else if (key == "--p-tau") args.p_tau = std::stof(need());
        else if (key == "--ortho") args.ortho = parse_bool(need());
        else if (key == "--pq-m") args.pq_m = std::stoi(need());
        else if (key == "--pq-train-samples") args.pq_train_samples = std::stoi(need());
        else if (key == "--pq-iters") args.pq_iters = std::stoi(need());
        else if (key == "--csv-out") args.csv_out = need();
        else throw std::invalid_argument("Unknown argument: " + key);
    }
    if (args.dataset.empty() == args.dataset_prefix.empty()) {
        throw std::invalid_argument("Specify exactly one of --dataset and --dataset-prefix");
    }
    if (args.k < 1 || args.refine_n < args.k || args.warmup < 0 || args.repeats < 1 || args.threads < 1) {
        throw std::invalid_argument("Require k>=1, refine-N>=k, warmup>=0, repeats>=1, and threads>=1");
    }
    return args;
}

std::string dataset_label(const Args& args, const std::string& source) {
    std::string label = args.dataset.empty() ? source : args.dataset;
    std::string lower = label;
    std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (lower.find("gist") != std::string::npos) return "GIST1M";
    if (lower.find("sift") != std::string::npos) return "SIFT10M";
    if (lower.find("tiny5") != std::string::npos) return "Tiny5M";
    if (lower.find("dbpedia") != std::string::npos) return "DBpedia1M";
    return label;
}

using Neighbor = std::pair<float, int>;

template <class DistanceFn>
std::vector<Neighbor> select_top_n(int count, int top_n, DistanceFn&& distance) {
    std::priority_queue<Neighbor> heap;
    for (int id = 0; id < count; ++id) {
        const Neighbor candidate{distance(id), id};
        if (static_cast<int>(heap.size()) < top_n) {
            heap.push(candidate);
        } else if (candidate < heap.top()) {
            heap.pop();
            heap.push(candidate);
        }
    }
    std::vector<Neighbor> result(heap.size());
    for (size_t i = result.size(); i > 0; --i) {
        result[i - 1] = heap.top();
        heap.pop();
    }
    return result;
}

std::vector<std::vector<int>> compute_truth(
    const MatrixXfRM& database,
    const MatrixXfRM& queries,
    const VectorXf& database_norms,
    const VectorXf& query_norms,
    int k
) {
    std::vector<std::vector<int>> truth(static_cast<size_t>(queries.rows()));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int query_id = 0; query_id < queries.rows(); ++query_id) {
        auto top = select_top_n(static_cast<int>(database.rows()), k, [&](int base_id) {
            const float dot = queries.row(query_id).dot(database.row(base_id));
            return std::max(0.0f, query_norms(query_id) + database_norms(base_id) - 2.0f * dot);
        });
        truth[static_cast<size_t>(query_id)].reserve(top.size());
        for (const auto& item : top) truth[static_cast<size_t>(query_id)].push_back(item.second);
    }
    return truth;
}

struct EvalResult {
    RecallMetrics recall;
    double elapsed_sec = 0.0;
};

template <class ApproxDistanceFn>
EvalResult evaluate_once(
    const MatrixXfRM& database,
    const MatrixXfRM& queries,
    const VectorXf& database_norms,
    const VectorXf& query_norms,
    const std::vector<std::vector<int>>& truth,
    int k,
    int refine_n,
    ApproxDistanceFn&& approx_distance
) {
    const int base_count = static_cast<int>(database.rows());
    const int candidate_count = std::min(refine_n, base_count);
    double top1_hits = 0.0;
    double recall_sum = 0.0;
    Timer timer;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : top1_hits, recall_sum) schedule(dynamic, 1)
#endif
    for (int query_id = 0; query_id < queries.rows(); ++query_id) {
        auto candidates = select_top_n(base_count, candidate_count, [&](int base_id) {
            return static_cast<float>(approx_distance(query_id, base_id));
        });
        for (auto& candidate : candidates) {
            const int base_id = candidate.second;
            const float dot = queries.row(query_id).dot(database.row(base_id));
            candidate.first = std::max(
                0.0f, query_norms(query_id) + database_norms(base_id) - 2.0f * dot);
        }
        std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end());

        int overlap = 0;
        bool top1_hit = false;
        for (int rank = 0; rank < k; ++rank) {
            const int id = candidates[static_cast<size_t>(rank)].second;
            top1_hit = top1_hit || id == truth[static_cast<size_t>(query_id)][0];
            overlap += std::find(
                truth[static_cast<size_t>(query_id)].begin(),
                truth[static_cast<size_t>(query_id)].end(), id
            ) != truth[static_cast<size_t>(query_id)].end();
        }
        top1_hits += top1_hit ? 1.0 : 0.0;
        recall_sum += static_cast<double>(overlap) / k;
    }
    EvalResult result;
    result.elapsed_sec = timer.elapsed_seconds();
    result.recall.top1_hit_rate = static_cast<float>(top1_hits / queries.rows());
    result.recall.overlap_recall = static_cast<float>(recall_sum / queries.rows());
    return result;
}

template <class ApproxDistanceFn>
EvalResult benchmark(
    const MatrixXfRM& database,
    const MatrixXfRM& queries,
    const VectorXf& database_norms,
    const VectorXf& query_norms,
    const std::vector<std::vector<int>>& truth,
    int k,
    int refine_n,
    int warmup,
    int repeats,
    ApproxDistanceFn&& approx_distance
) {
    for (int i = 0; i < warmup; ++i) {
        (void)evaluate_once(
            database, queries, database_norms, query_norms, truth, k, refine_n, approx_distance);
    }
    std::vector<EvalResult> results;
    results.reserve(static_cast<size_t>(repeats));
    for (int i = 0; i < repeats; ++i) {
        results.push_back(evaluate_once(
            database, queries, database_norms, query_norms, truth, k, refine_n, approx_distance));
    }
    std::sort(results.begin(), results.end(), [](const EvalResult& left, const EvalResult& right) {
        return left.elapsed_sec < right.elapsed_sec;
    });
    return results[results.size() / 2];
}

template <class EncodeFn>
auto benchmark_encoding(int warmup, int repeats, EncodeFn&& encode) {
    using Code = decltype(encode());
    for (int i = 0; i < warmup; ++i) (void)encode();
    std::vector<double> elapsed;
    elapsed.reserve(static_cast<size_t>(repeats));
    Code code;
    for (int i = 0; i < repeats; ++i) {
        Timer timer;
        code = encode();
        elapsed.push_back(timer.elapsed_seconds());
    }
    std::sort(elapsed.begin(), elapsed.end());
    return std::pair<Code, double>{std::move(code), elapsed[elapsed.size() / 2]};
}

struct Row {
    std::string method;
    RecallMetrics recall;
    double fit_sec = 0.0;
    double database_encode_sec = 0.0;
    double query_encode_sec = 0.0;
    double query_sec = 0.0;
    double bytes_per_vector = 0.0;
    size_t code_storage_bytes = 0;
    int pq_m = 0;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
#ifdef _OPENMP
        omp_set_num_threads(args.threads);
#endif
        Eigen::setNbThreads(1);

        DatasetBundle dataset;
        if (!args.dataset.empty()) {
            dataset = load_dataset(args.dataset_root, args.dataset, args.max_base, args.max_query, 0);
        } else if (file_exists(args.dataset_prefix + ".fbin")) {
            dataset = load_fbin_dataset(
                args.dataset_prefix, args.dataset_prefix, args.max_base, args.max_query, 0);
        } else {
            dataset = load_data_new_dataset(
                args.dataset_prefix, args.dataset_prefix, args.max_base, args.max_query, 0);
        }
        MatrixXfRM database = std::move(dataset.db);
        MatrixXfRM queries = std::move(dataset.queries);
        const int base_count = static_cast<int>(database.rows());
        const int dim = static_cast<int>(database.cols());
        const VectorXf database_norms = row_squared_norms(database);
        const VectorXf query_norms = row_squared_norms(queries);
        const std::string label = dataset_label(args, dataset.source_path);

        std::cout << "Packed full-scan benchmark\n"
                  << "  dataset=" << label << " source=" << dataset.source_path << '\n'
                  << "  base=" << base_count << " queries=" << queries.rows() << " dim=" << dim
                  << " k=" << args.k << " refine_N=" << args.refine_n
                  << " threads=" << args.threads << " warmup=" << args.warmup
                  << " repeats=" << args.repeats << '\n';

        Timer truth_timer;
        const auto truth = compute_truth(database, queries, database_norms, query_norms, args.k);
        const double truth_sec = truth_timer.elapsed_seconds();
        std::cout << "  truth_sec=" << truth_sec << '\n';

        std::vector<Row> rows;
        auto print_row = [&](const Row& row) {
            std::cout << std::fixed << std::setprecision(6)
                      << "  method=" << row.method
                      << " recall@" << args.k << '=' << row.recall.overlap_recall
                      << " scan_qps=" << (queries.rows() / std::max(row.query_sec, 1e-12))
                      << " end_to_end_qps="
                      << (queries.rows() / std::max(row.query_sec + row.query_encode_sec, 1e-12))
                      << " offline_prep_sec=" << (row.fit_sec + row.database_encode_sec)
                      << " query_encode_us=" << (1e6 * row.query_encode_sec / queries.rows())
                      << " bytes/vector=" << row.bytes_per_vector << '\n';
        };

        EvalResult fp32_eval = benchmark(
            database, queries, database_norms, query_norms, truth, args.k, args.refine_n,
            args.warmup, args.repeats, [&](int query_id, int base_id) {
                const float dot = queries.row(query_id).dot(database.row(base_id));
                return std::max(
                    0.0f, query_norms(query_id) + database_norms(base_id) - 2.0f * dot);
            });
        rows.push_back({
            "fp32", fp32_eval.recall, 0.0, 0.0, 0.0, fp32_eval.elapsed_sec,
            static_cast<double>(dim) * sizeof(float),
            static_cast<size_t>(base_count) * dim * sizeof(float), 0});
        print_row(rows.back());

        FreQuantConfig fq_config;
        fq_config.s = dim;
        fq_config.B = 4;
        fq_config.p_tau = args.p_tau;
        fq_config.seed = static_cast<uint32_t>(args.seed);
        Eigen::setNbThreads(args.threads);
        Timer fq_fit_timer;
        FreQuantCpu fq(dim, fq_config, args.ortho);
        fq.fit(database);
        const double fq_fit_sec = fq_fit_timer.elapsed_seconds();
        Timer fq_database_encode_timer;
        FreQuantCode fq_database = fq.encode(database, true);
        const double fq_database_encode_sec = fq_database_encode_timer.elapsed_seconds();
        auto [fq_queries, fq_query_encode_sec] = benchmark_encoding(
            args.warmup, args.repeats, [&]() { return fq.encode(queries, true); });
        Eigen::setNbThreads(1);
        EvalResult fq_eval = benchmark(
            database, queries, database_norms, query_norms, truth, args.k, args.refine_n,
            args.warmup, args.repeats, [&](int query_id, int base_id) {
                return FreQuantCpu::rank_score(fq_queries, query_id, fq_database, base_id);
            });
        rows.push_back({
            "FreQuant", fq_eval.recall, fq_fit_sec, fq_database_encode_sec,
            fq_query_encode_sec, fq_eval.elapsed_sec,
            static_cast<double>(fq_database.payload_bytes()) / base_count,
            fq_database.payload_bytes(), 0});
        print_row(rows.back());

        Timer sq_fit_timer;
        SQ4Cpu sq(dim);
        sq.fit(database);
        const double sq_fit_sec = sq_fit_timer.elapsed_seconds();
        Timer sq_database_encode_timer;
        SQ4Code sq_database = sq.encode(database);
        const double sq_database_encode_sec = sq_database_encode_timer.elapsed_seconds();
        auto [sq_queries, sq_query_encode_sec] = benchmark_encoding(
            args.warmup, args.repeats, [&]() { return sq.encode(queries); });
        EvalResult sq_eval = benchmark(
            database, queries, database_norms, query_norms, truth, args.k, args.refine_n,
            args.warmup, args.repeats, [&](int query_id, int base_id) {
                return sq.squared_distance(sq_queries, query_id, sq_database, base_id);
            });
        rows.push_back({
            "SQ4-SDC", sq_eval.recall, sq_fit_sec, sq_database_encode_sec,
            sq_query_encode_sec, sq_eval.elapsed_sec,
            sq.bytes_per_vector(), sq_database.codes.storage_bytes(), 0});
        print_row(rows.back());

        int pq_m = args.pq_m > 0 ? args.pq_m : default_pq4_subspaces(dim);
        while (pq_m > 1 && dim % pq_m != 0) --pq_m;
        Timer pq_fit_timer;
        PQ4Cpu pq(dim, pq_m, static_cast<uint32_t>(args.seed), args.pq_train_samples, args.pq_iters);
        pq.fit(database);
        const double pq_fit_sec = pq_fit_timer.elapsed_seconds();
        Timer pq_database_encode_timer;
        PQ4Code pq_database = pq.encode(database);
        const double pq_database_encode_sec = pq_database_encode_timer.elapsed_seconds();
        auto [pq_queries, pq_query_encode_sec] = benchmark_encoding(
            args.warmup, args.repeats, [&]() { return pq.encode(queries); });
        EvalResult pq_eval = benchmark(
            database, queries, database_norms, query_norms, truth, args.k, args.refine_n,
            args.warmup, args.repeats, [&](int query_id, int base_id) {
                return pq.squared_distance(pq_queries, query_id, pq_database, base_id);
            });
        rows.push_back({
            "PQ4-SDC", pq_eval.recall, pq_fit_sec, pq_database_encode_sec,
            pq_query_encode_sec, pq_eval.elapsed_sec,
            pq.bytes_per_vector(), pq_database.codes.storage_bytes(), pq_m});
        print_row(rows.back());

        if (!args.csv_out.empty()) {
            std::ofstream csv(args.csv_out);
            csv << "dataset,source,method,base,queries,dim,bits,projection,k,refine_N,threads,warmup,repeats,pq_m,pq_train_samples,pq_iters,code_bytes_per_vector,code_storage_bytes,fit_sec,database_encode_sec,offline_prep_sec,query_encode_sec,query_encode_us_per_vector,truth_sec,scan_sec,scan_qps,end_to_end_query_sec,end_to_end_qps,top1,recall\n";
            for (const Row& row : rows) {
                csv << label << ',' << dataset.source_path << ',' << row.method << ',' << base_count << ','
                    << queries.rows() << ',' << dim << ",4," << (args.ortho ? "ortho" : "random") << ','
                    << args.k << ',' << args.refine_n << ',' << args.threads << ',' << args.warmup << ','
                    << args.repeats << ',' << row.pq_m << ',' << args.pq_train_samples << ',' << args.pq_iters << ','
                    << row.bytes_per_vector << ',' << row.code_storage_bytes << ',' << row.fit_sec << ','
                    << row.database_encode_sec << ',' << (row.fit_sec + row.database_encode_sec) << ','
                    << row.query_encode_sec << ',' << (1e6 * row.query_encode_sec / queries.rows()) << ','
                    << truth_sec << ',' << row.query_sec << ','
                    << (queries.rows() / std::max(row.query_sec, 1e-12)) << ','
                    << (row.query_sec + row.query_encode_sec) << ','
                    << (queries.rows() / std::max(row.query_sec + row.query_encode_sec, 1e-12)) << ','
                    << row.recall.top1_hit_rate << ',' << row.recall.overlap_recall << '\n';
            }
            std::cout << "Wrote " << args.csv_out << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
