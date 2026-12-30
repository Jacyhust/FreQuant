// Multi-table FreQuant hash-index experiment.
//
// Builds classical LSH-style hash tables directly from FreQuant codes. Each
// table samples K code coordinates and stores the low bits of those coordinates
// as a composite key. Queries gather collided candidates, deduplicate them, and
// rerank with the full FreQuant M2 score.
#include "common.hpp"
#include "frequant_cpu.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

struct Args {
    std::string dataset_prefix;
    std::string dataset;
    std::string dataset_root = "datasets";
    std::string k_values = "5,6,7,8";
    std::string l_values = "5,10,20,40";
    std::string b_values = "4";
    std::string s_values;
    std::string low_bits_values = "2";
    int top_k = 10;
    int max_base = -1;
    int max_query = -1;
    int threads = 1;
    int seed = 42;
    bool is_ortho = true;
    std::string p_tau_values = "0.005";
    std::string csv_out;
};

static bool parse_bool_arg(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return !(value == "0" || value == "false" || value == "no" || value == "off");
}

static std::vector<int> parse_int_list(const std::string& text) {
    std::vector<int> values;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        if (!token.empty()) values.push_back(std::stoi(token));
    }
    return values;
}

static std::vector<float> parse_float_list(const std::string& text) {
    std::vector<float> values;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        if (!token.empty()) values.push_back(std::stof(token));
    }
    return values;
}

static Args parse_args(int argc, char** argv) {
    Args args;
    for (int arg_index = 1; arg_index < argc; ++arg_index) {
        std::string key = argv[arg_index];
        auto need = [&]() { return std::string(argv[++arg_index]); };
        if (key == "--dataset-prefix") args.dataset_prefix = need();
        else if (key == "--dataset") args.dataset = need();
        else if (key == "--dataset-root") args.dataset_root = need();
        else if (key == "--K") args.k_values = need();
        else if (key == "--L") args.l_values = need();
        else if (key == "--B") args.b_values = need();
        else if (key == "--s") args.s_values = need();
        else if (key == "--low-bits") args.low_bits_values = need();
        else if (key == "--top-k") args.top_k = std::stoi(need());
        else if (key == "--max-base") args.max_base = std::stoi(need());
        else if (key == "--max-query") args.max_query = std::stoi(need());
        else if (key == "--threads") args.threads = std::stoi(need());
        else if (key == "--seed") args.seed = std::stoi(need());
        else if (key == "--ortho") args.is_ortho = parse_bool_arg(need());
        else if (key == "--p-tau") args.p_tau_values = need();
        else if (key == "--csv-out") args.csv_out = need();
        else throw std::invalid_argument("Unknown argument: " + key);
    }
    if (args.dataset.empty() == args.dataset_prefix.empty()) {
        throw std::invalid_argument("Specify exactly one of --dataset and --dataset-prefix");
    }
    return args;
}

static std::vector<std::vector<int>> make_table_dims(int table_count, int composite_dim, int code_dim, int seed) {
    std::vector<std::vector<int>> dims(table_count);
    std::vector<int> all_dims(code_dim);
    std::iota(all_dims.begin(), all_dims.end(), 0);
    for (int table_id = 0; table_id < table_count; ++table_id) {
        std::mt19937 rng(static_cast<uint32_t>(seed + 1000003 * table_id + 9176 * composite_dim));
        std::shuffle(all_dims.begin(), all_dims.end(), rng);
        dims[table_id].assign(all_dims.begin(), all_dims.begin() + composite_dim);
    }
    return dims;
}

static uint64_t make_key(
    const FreQuantCode& code,
    int row_index,
    const std::vector<int>& dims,
    int low_bits
) {
    const uint64_t low_mask = (uint64_t{1} << low_bits) - 1;
    uint64_t key = 0;
    for (int dim_index : dims) {
        key <<= low_bits;
        key |= static_cast<uint64_t>(code.codes(row_index, dim_index)) & low_mask;
    }
    return key;
}

static std::vector<std::vector<int>> compute_truth_topk(
    const MatrixXfRM& database,
    const MatrixXfRM& queries,
    int top_k
) {
    const int base_count = static_cast<int>(database.rows());
    const int query_count = static_cast<int>(queries.rows());
    const int effective_k = std::min(top_k, base_count);
    VectorXf database_norms = row_squared_norms(database);
    std::vector<std::vector<int>> truth(query_count, std::vector<int>(effective_k));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int query_id = 0; query_id < query_count; ++query_id) {
        Eigen::VectorXf inner_products = database * queries.row(query_id).transpose();
        const float query_norm = queries.row(query_id).squaredNorm();
        std::vector<std::pair<float, int>> scored(base_count);
        for (int base_id = 0; base_id < base_count; ++base_id) {
            scored[base_id] = {database_norms(base_id) - 2.0f * inner_products(base_id) + query_norm, base_id};
        }
        std::partial_sort(scored.begin(), scored.begin() + effective_k, scored.end(),
                          [](const auto& left, const auto& right) { return left.first < right.first; });
        for (int rank = 0; rank < effective_k; ++rank) truth[query_id][rank] = scored[rank].second;
    }
    return truth;
}

struct HashRunResult {
    int composite_dim = 0;
    int table_count = 0;
    double build_sec = 0.0;
    double query_sec = 0.0;
    double qps = 0.0;
    double recall1 = 0.0;
    double recallk = 0.0;
    double avg_bucket_size = 0.0;
    double avg_unique_candidates = 0.0;
    double candidate_rate = 0.0;
    long long nonempty_buckets = 0;
};

static HashRunResult evaluate_hash_index(
    const FreQuantCode& database_code,
    const FreQuantCode& query_code,
    const std::vector<std::vector<int>>& truth_topk,
    int composite_dim,
    int table_count,
    int low_bits,
    int top_k,
    int seed
) {
    const int base_count = static_cast<int>(database_code.codes.rows());
    const int query_count = static_cast<int>(query_code.codes.rows());
    const int code_dim = static_cast<int>(database_code.codes.cols());
    const int effective_k = std::min(top_k, base_count);
    const auto table_dims = make_table_dims(table_count, composite_dim, code_dim, seed);

    std::vector<std::unordered_map<uint64_t, std::vector<int>>> tables(table_count);
    Timer build_timer;
    for (int table_id = 0; table_id < table_count; ++table_id) {
        tables[table_id].reserve(static_cast<size_t>(base_count) * 2);
        for (int base_id = 0; base_id < base_count; ++base_id) {
            uint64_t key = make_key(database_code, base_id, table_dims[table_id], low_bits);
            tables[table_id][key].push_back(base_id);
        }
    }
    const double build_sec = build_timer.elapsed_seconds();

    long long nonempty_buckets = 0;
    for (const auto& table : tables) nonempty_buckets += static_cast<long long>(table.size());
    const double avg_bucket_size = static_cast<double>(base_count) * table_count /
                                   std::max(1LL, nonempty_buckets);

    std::vector<int> seen(base_count, 0);
    int seen_stamp = 1;
    double top1_hits = 0.0;
    double recall_sum = 0.0;
    double candidate_sum = 0.0;

    Timer query_timer;
    for (int query_id = 0; query_id < query_count; ++query_id) {
        std::vector<int> candidates;
        for (int table_id = 0; table_id < table_count; ++table_id) {
            uint64_t key = make_key(query_code, query_id, table_dims[table_id], low_bits);
            auto found = tables[table_id].find(key);
            if (found == tables[table_id].end()) continue;
            for (int base_id : found->second) {
                if (seen[base_id] == seen_stamp) continue;
                seen[base_id] = seen_stamp;
                candidates.push_back(base_id);
            }
        }
        ++seen_stamp;
        if (seen_stamp == std::numeric_limits<int>::max()) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_stamp = 1;
        }

        candidate_sum += static_cast<double>(candidates.size());
        const int rerank_count = std::min(effective_k, static_cast<int>(candidates.size()));
        std::vector<std::pair<int, int>> scored;
        scored.reserve(candidates.size());
        for (int base_id : candidates) {
            scored.push_back({FreQuantCpu::rank_score(query_code, query_id, database_code, base_id), base_id});
        }
        if (rerank_count > 0) {
            std::partial_sort(scored.begin(), scored.begin() + rerank_count, scored.end(),
                              [](const auto& left, const auto& right) { return left.first < right.first; });
        }

        std::unordered_set<int> truth_set(truth_topk[query_id].begin(), truth_topk[query_id].end());
        bool top1_hit = false;
        int overlap = 0;
        for (int rank = 0; rank < rerank_count; ++rank) {
            int base_id = scored[rank].second;
            if (base_id == truth_topk[query_id][0]) top1_hit = true;
            if (truth_set.count(base_id)) ++overlap;
        }
        top1_hits += top1_hit ? 1.0 : 0.0;
        recall_sum += static_cast<double>(overlap) / effective_k;
    }
    const double query_sec = query_timer.elapsed_seconds();

    HashRunResult result;
    result.composite_dim = composite_dim;
    result.table_count = table_count;
    result.build_sec = build_sec;
    result.query_sec = query_sec;
    result.qps = static_cast<double>(query_count) / std::max(query_sec, 1e-12);
    result.recall1 = top1_hits / query_count;
    result.recallk = recall_sum / query_count;
    result.avg_bucket_size = avg_bucket_size;
    result.avg_unique_candidates = candidate_sum / query_count;
    result.candidate_rate = result.avg_unique_candidates / base_count;
    result.nonempty_buckets = nonempty_buckets;
    return result;
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
#ifdef _OPENMP
    omp_set_num_threads(args.threads);
#endif
    Eigen::setNbThreads(args.threads);

    MatrixXfRM database;
    MatrixXfRM queries;
    std::string source_name = args.dataset_prefix;
    if (!args.dataset.empty()) {
        DatasetBundle bundle = load_dataset(args.dataset_root, args.dataset, args.max_base, args.max_query, 0);
        database = std::move(bundle.db);
        queries = std::move(bundle.queries);
        source_name = bundle.source_path;
    } else if (file_exists(args.dataset_prefix + ".fbin")) {
        DatasetBundle bundle = load_fbin_dataset(
            args.dataset_prefix, args.dataset_prefix, args.max_base, args.max_query, 0);
        database = std::move(bundle.db);
        queries = std::move(bundle.queries);
    } else if (file_exists(args.dataset_prefix + ".data_new")) {
        DatasetBundle bundle = load_data_new_dataset(
            args.dataset_prefix, args.dataset_prefix, args.max_base, args.max_query, 0);
        database = std::move(bundle.db);
        queries = std::move(bundle.queries);
    } else {
        throw std::runtime_error("Failed to open dataset prefix: " + args.dataset_prefix);
    }
    const int dim = static_cast<int>(database.cols());
    std::vector<int> projection_dims = args.s_values.empty() ? std::vector<int>{dim} : parse_int_list(args.s_values);
    for (int& projection_dim : projection_dims) {
        if (projection_dim <= 0) projection_dim = dim;
    }
    std::vector<int> b_values = parse_int_list(args.b_values);
    std::vector<int> low_bits_values = parse_int_list(args.low_bits_values);
    std::vector<float> p_tau_values = parse_float_list(args.p_tau_values);
    std::vector<int> composite_dims = parse_int_list(args.k_values);
    std::vector<int> table_counts = parse_int_list(args.l_values);

    std::cout << "FreQuant multi-table hash-index runner\n"
              << "  dataset_source=" << source_name << '\n'
              << "  db=" << database.rows() << " queries=" << queries.rows()
              << " dim=" << dim
              << " projection=" << (args.is_ortho ? "ortho" : "random") << '\n';

    Timer truth_timer;
    std::vector<std::vector<int>> truth_topk = compute_truth_topk(database, queries, args.top_k);
    double truth_sec = truth_timer.elapsed_seconds();
    std::cout << "  truth_topk_sec=" << truth_sec << '\n';

    std::ofstream csv;
    if (!args.csv_out.empty()) {
        csv.open(args.csv_out);
        csv << "dataset_prefix,base_rows,query_rows,dim,s,projection,B,p_tau,low_bits,K,L,fit_sec,encode_sec,truth_sec,build_sec,query_sec,qps,recall1,recall_at_k,avg_bucket_size,nonempty_buckets,avg_unique_candidates,candidate_rate,code_bytes,index_entry_bytes,total_memory_bytes\n";
    }

    std::cout << std::fixed << std::setprecision(6);
    std::cout << std::left << std::setw(5) << "K"
              << std::setw(5) << "L"
              << std::setw(12) << "recall1"
              << std::setw(12) << "recall@k"
              << std::setw(12) << "qps"
              << std::setw(14) << "avg_cand"
              << std::setw(12) << "cand_rate"
              << std::setw(12) << "bucket"
              << '\n';
    for (int projection_dim : projection_dims) {
        for (int bits : b_values) {
            for (float p_tau : p_tau_values) {
                FreQuantConfig config;
                config.s = projection_dim;
                config.B = bits;
                config.p_tau = p_tau;
                config.seed = static_cast<uint32_t>(args.seed);
                FreQuantCpu quantizer(dim, config, args.is_ortho);
                Timer fit_timer;
                quantizer.fit(database);
                double fit_sec = fit_timer.elapsed_seconds();
                Timer encode_timer;
                FreQuantCode database_code = quantizer.encode(database);
                FreQuantCode query_code = quantizer.encode(queries);
                double encode_sec = encode_timer.elapsed_seconds();
                std::cout << "config s=" << projection_dim << " B=" << bits
                          << " p_tau=" << p_tau << " fit_sec=" << fit_sec
                          << " encode_sec=" << encode_sec << '\n';

                for (int low_bits : low_bits_values) {
                    if (low_bits <= 0 || low_bits > bits) {
                        throw std::runtime_error("--low-bits must be in [1, B]");
                    }
                    for (int composite_dim : composite_dims) {
                        if (composite_dim * low_bits > 64) {
                            throw std::runtime_error("Composite hash key exceeds 64 bits");
                        }
                        for (int table_count : table_counts) {
                            HashRunResult result = evaluate_hash_index(
                                database_code, query_code, truth_topk, composite_dim, table_count,
                                low_bits, args.top_k, args.seed);
                            std::cout << std::left << std::setw(5) << result.composite_dim
                                      << std::setw(5) << result.table_count
                                      << std::setw(12) << result.recall1
                                      << std::setw(12) << result.recallk
                                      << std::setw(12) << result.qps
                                      << std::setw(14) << result.avg_unique_candidates
                                      << std::setw(12) << result.candidate_rate
                                      << std::setw(12) << result.avg_bucket_size
                                      << '\n';
                            if (csv) {
                                double code_bytes = static_cast<double>(database.rows()) * projection_dim * bits / 8.0;
                                double index_entry_bytes = static_cast<double>(database.rows()) * result.table_count *
                                                           (sizeof(uint64_t) + sizeof(int));
                                double total_memory_bytes = code_bytes + index_entry_bytes;
                                csv << source_name << ',' << database.rows() << ',' << queries.rows() << ','
                                    << dim << ',' << projection_dim << ','
                                    << (args.is_ortho ? "ortho" : "random") << ','
                                    << bits << ',' << p_tau << ',' << low_bits << ','
                                    << result.composite_dim << ',' << result.table_count << ','
                                    << fit_sec << ',' << encode_sec << ',' << truth_sec << ','
                                    << result.build_sec << ',' << result.query_sec << ',' << result.qps << ','
                                    << result.recall1 << ',' << result.recallk << ','
                                    << result.avg_bucket_size << ',' << result.nonempty_buckets << ','
                                    << result.avg_unique_candidates << ',' << result.candidate_rate << ','
                                    << code_bytes << ',' << index_entry_bytes << ',' << total_memory_bytes << '\n';
                            }
                        }
                    }
                }
            }
        }
    }
    if (csv) std::cout << "\nWrote " << args.csv_out << '\n';
    return 0;
}
