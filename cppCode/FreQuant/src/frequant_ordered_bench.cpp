#include "frequant_ordered_index.hpp"

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

namespace {

struct Options {
    std::string dataset_prefix;
    std::string dataset;
    std::string dataset_root = "datasets";
    std::string csv_out;
    std::vector<int> key_lengths{2, 4, 8, 16};
    std::vector<int> list_counts{1, 2, 4, 8, 16, 32};
    int bits = 4;
    int projection_dim = 0;
    int entries_per_list = 32000;
    int k = 10;
    int refine = 1000;
    int max_base = -1;
    int max_query = -1;
    int threads = 1;
    uint32_t seed = 42;
    float tail = 0.005f;
};

int integer(std::string_view value, std::string_view flag, int minimum) {
    int n;
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < minimum) {
        throw std::invalid_argument("Invalid integer for " + std::string(flag));
    }
    return n;
}

std::vector<int> integers(std::string_view value, std::string_view flag) {
    std::vector<int> result;
    for (;;) {
        const auto comma = value.find(',');
        result.push_back(integer(value.substr(0, comma), flag, 1));
        if (comma == std::string_view::npos) break;
        value.remove_prefix(comma + 1);
    }
    return result;
}

void print_help() {
    std::cout << "Usage: frequant_ordered_bench (--dataset-prefix PREFIX | --dataset NAME)\n"
                 "       [--dataset-root DIR] [--max-base N] [--max-query N] [--csv-out FILE]\n"
                 "       [--B 4] [--s INPUT_DIM] [--K 2,4,8,16] [--L 1,2,4,8,16,32]\n"
                 "       [--entries-per-list 32000] [--refine-N 1000] [--k 10]\n"
                 "       [--p-tau 0.005] [--seed 42] [--threads 1]\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (++i == argc) throw std::invalid_argument("Missing value for " + std::string(flag));
        const std::string_view value = argv[i];
        if (flag == "--dataset-prefix") options.dataset_prefix = value;
        else if (flag == "--dataset") options.dataset = value;
        else if (flag == "--dataset-root") options.dataset_root = value;
        else if (flag == "--max-base") options.max_base = integer(value, flag, 1);
        else if (flag == "--max-query") options.max_query = integer(value, flag, 1);
        else if (flag == "--csv-out") options.csv_out = value;
        else if (flag == "--K") options.key_lengths = integers(value, flag);
        else if (flag == "--L") options.list_counts = integers(value, flag);
        else if (flag == "--B") options.bits = integer(value, flag, 1);
        else if (flag == "--s") options.projection_dim = integer(value, flag, 1);
        else if (flag == "--entries-per-list") options.entries_per_list = integer(value, flag, 1);
        else if (flag == "--refine-N") options.refine = integer(value, flag, 0);
        else if (flag == "--k" || flag == "--top-k") options.k = integer(value, flag, 1);
        else if (flag == "--threads") options.threads = integer(value, flag, 1);
        else if (flag == "--seed") options.seed = integer(value, flag, 0);
        else if (flag == "--p-tau") {
            size_t parsed = 0;
            options.tail = std::stof(std::string(value), &parsed);
            if (parsed != value.size() || !(options.tail >= 0.0f && options.tail < 1.0f)) {
                throw std::invalid_argument("Value for --p-tau must be in [0, 1)");
            }
        } else {
            throw std::invalid_argument("Unknown option " + std::string(flag));
        }
    }
    if (options.dataset.empty() == options.dataset_prefix.empty()) {
        throw std::invalid_argument("Specify exactly one of --dataset and --dataset-prefix");
    }
    if (options.bits > 16 || (options.refine > 0 && options.refine < options.k)) {
        throw std::invalid_argument("Use 1 <= B <= 16 and either --refine-N 0 or --refine-N >= k");
    }
    return options;
}

DatasetBundle load_input(const Options& options) {
    if (!options.dataset.empty()) {
        return load_dataset(options.dataset_root, options.dataset, options.max_base, options.max_query, 0);
    }
    const auto& prefix = options.dataset_prefix;
    if (file_exists(prefix + ".fbin")) {
        return load_fbin_dataset(prefix, prefix, options.max_base, options.max_query, 0);
    }
    return load_data_new_dataset(prefix, prefix, options.max_base, options.max_query, 0);
}

double exact_distance(const DatasetBundle& data, int query, int id) {
    double sum = 0;
    for (Eigen::Index j = 0; j < data.db.cols(); ++j) {
        const double diff = double(data.queries(query, j)) - data.db(id, j);
        sum += diff * diff;
    }
    return sum;
}

std::vector<std::vector<int>> exact_top_k(const DatasetBundle& data, int k) {
    using Item = std::pair<double, int>;
    std::vector<std::vector<int>> truth(data.queries.rows());
#pragma omp parallel for schedule(dynamic, 1)
    for (int q = 0; q < data.queries.rows(); ++q) {
        std::priority_queue<Item> best;
        for (int id = 0; id < data.db.rows(); ++id) {
            const Item item{exact_distance(data, q, id), id};
            if (static_cast<int>(best.size()) < k) best.push(item);
            else if (item < best.top()) {
                best.pop();
                best.push(item);
            }
        }
        auto& nearest = truth[q];
        nearest.reserve(k);
        while (!best.empty()) {
            nearest.push_back(best.top().second);
            best.pop();
        }
        std::reverse(nearest.begin(), nearest.end());
    }
    return truth;
}

std::vector<int> finalize_candidates(const DatasetBundle& data, int query,
                                     const OrderedLookupResult& candidates, int k, bool refine) {
    std::vector<int> nearest;
    const size_t count = std::min(candidates.ranked.size(), static_cast<size_t>(k));
    nearest.reserve(count);
    if (refine) {
        std::vector<std::pair<double, int>> exact;
        exact.reserve(candidates.ranked.size());
        for (const auto& candidate : candidates.ranked) {
            exact.emplace_back(exact_distance(data, query, candidate.second), candidate.second);
        }
        std::partial_sort(exact.begin(), exact.begin() + count, exact.end());
        for (size_t i = 0; i < count; ++i) nearest.push_back(exact[i].second);
    } else {
        for (size_t i = 0; i < count; ++i) nearest.push_back(candidates.ranked[i].second);
    }
    return nearest;
}

void benchmark(std::ostream& csv, const Options& options, const DatasetBundle& data,
               const std::vector<std::vector<int>>& truth) {
    const int dim = data.db.cols();
    const int projection_dim = options.projection_dim ? options.projection_dim : dim;
    const int query_count = data.queries.rows();
    const int k = std::min(options.k, static_cast<int>(data.db.rows()));
    for (int key_length : options.key_lengths) {
        if (key_length > std::min(projection_dim, 64 / options.bits)) {
            throw std::invalid_argument("Use K <= s and B * K <= 64");
        }
    }

    const int max_lists = *std::max_element(options.list_counts.begin(), options.list_counts.end());
    FreQuantConfig config;
    config.s = projection_dim;
    config.B = options.bits;
    config.p_tau = options.tail;
    config.seed = options.seed;
    Timer fit_timer;
    const bool packed_only = options.bits == 4;
    FreQuantCpu quantizer(dim, config, true);
    quantizer.fit(data.db);
    const double fit_seconds = fit_timer.elapsed_seconds();
    Timer base_timer;
    const auto base_codes = quantizer.encode(data.db, packed_only);
    const double base_seconds = base_timer.elapsed_seconds();
    Timer query_timer;
    const auto query_codes = quantizer.encode(data.queries, packed_only);
    const double query_prepare_seconds = query_timer.elapsed_seconds();

    csv << "base_rows,query_rows,dim,s,B,K,L,entry_budget,refine_N,top_k,threads,seed,p_tau,"
           "fit_sec,base_encode_sec,index_build_sec,index_lists_built,query_prepare_sec,"
           "search_sec,end_to_end_qps,recall_at_k,avg_entries_visited,avg_distinct_candidates,"
           "candidate_fraction\n";
    csv << std::setprecision(12);
    for (int key_length : options.key_lengths) {
        Timer index_timer;
        const FreQuantOrderedIndex index(base_codes, key_length, max_lists, options.seed);
        const double index_seconds = index_timer.elapsed_seconds();
        for (int list_count : options.list_counts) {
            const auto budget = static_cast<size_t>(options.entries_per_list) * list_count;
            const size_t shortlist = options.refine > 0 ? options.refine : k;
            uint64_t visited = 0;
            uint64_t unique = 0;
            std::vector<std::vector<int>> found(query_count);
            Timer search_timer;
#pragma omp parallel for schedule(dynamic, 1) reduction(+:visited,unique)
            for (int q = 0; q < query_count; ++q) {
                const auto result = index.search(query_codes, q, list_count, budget, shortlist);
                visited += result.entries_visited;
                unique += result.distinct_candidates;
                found[q] = finalize_candidates(data, q, result, k, options.refine > 0);
            }
            const double search_seconds = search_timer.elapsed_seconds();
            uint64_t hits = 0;
            for (int q = 0; q < query_count; ++q) {
                for (int id : found[q]) {
                    hits += std::find(truth[q].begin(), truth[q].end(), id) != truth[q].end();
                }
            }
            const double qps = query_count / (query_prepare_seconds + search_seconds);
            csv << data.db.rows() << ',' << query_count << ',' << dim << ',' << projection_dim
                << ',' << options.bits << ',' << key_length << ',' << list_count << ',' << budget << ','
                << options.refine << ',' << k << ',' << options.threads << ',' << options.seed << ','
                << options.tail << ',' << fit_seconds << ',' << base_seconds << ',' << index_seconds
                << ',' << max_lists << ',' << query_prepare_seconds << ',' << search_seconds << ','
                << qps << ',' << static_cast<double>(hits) / (double(query_count) * k) << ','
                << static_cast<double>(visited) / query_count << ','
                << static_cast<double>(unique) / query_count << ','
                << static_cast<double>(unique) / (double(query_count) * data.db.rows()) << '\n';
        }
    }
    if (!csv) throw std::runtime_error("Failed to write ordered lookup results");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        print_help();
        return 0;
    }
    try {
        const auto options = parse_options(argc, argv);
#ifdef _OPENMP
        omp_set_num_threads(options.threads);
#endif
        Eigen::setNbThreads(options.threads);
        const auto data = load_input(options);
        if (data.db.rows() <= 0 || data.queries.rows() <= 0 || data.db.cols() <= 0 ||
            data.db.cols() != data.queries.cols()) {
            throw std::invalid_argument("Database and query matrices must be nonempty and agree on dimension");
        }
        std::ofstream output;
        if (!options.csv_out.empty()) {
            output.open(options.csv_out);
            if (!output) throw std::runtime_error("Cannot open results: " + options.csv_out);
        }
        const auto truth = exact_top_k(data, std::min(options.k, static_cast<int>(data.db.rows())));
        benchmark(options.csv_out.empty() ? std::cout : output, options, data, truth);
        if (output.is_open()) {
            output.close();
            if (!output) throw std::runtime_error("Cannot close results: " + options.csv_out);
        }
    } catch (const std::exception& error) {
        std::cerr << "frequant_ordered_bench: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
