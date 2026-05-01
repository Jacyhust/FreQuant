// Insertion-style graph experiment for FreQuant.
//
// This runner implements the HNSW layer-0 insertion pattern: each new point
// searches the current graph with efConstruction, selects M neighbors, connects
// bidirectionally, and prunes overfull adjacency lists. It compares an fp32
// graph with a FreQuant compressed-compressed graph and then searches both.
#include "common.hpp"
#include "frequant_cpu.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

struct Args {
    std::string dataset_prefix =
        "/home/xizhao/ANNS/vldb2027_may/tmp/dbpedia_smoke/dbpedia1536";
    int max_base = 1900;
    int max_query = 100;
    int M = 16;
    int efC = 100;
    int efS = 64;
    std::string efS_values;
    int top_k = 10;
    int s = 256;
    int B = 4;
    int threads = 1;
    int seed = 42;
    float p_tau = 0.005f;
    std::string search_distance = "frequant";
    std::string csv_out;
};

static std::vector<int> parse_int_list(const std::string& text) {
    std::vector<int> values;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        if (!token.empty()) values.push_back(std::stoi(token));
    }
    return values;
}

struct SearchScratch {
    std::vector<int> visited_epoch;
    int epoch = 0;

    void begin(int node_limit) {
        if (static_cast<int>(visited_epoch.size()) < node_limit) {
            visited_epoch.resize(node_limit, 0);
        }
        if (epoch == std::numeric_limits<int>::max()) {
            std::fill(visited_epoch.begin(), visited_epoch.end(), 0);
            epoch = 0;
        }
        ++epoch;
    }

    bool seen(int node_id) const {
        return visited_epoch[node_id] == epoch;
    }

    void mark(int node_id) {
        visited_epoch[node_id] = epoch;
    }
};

static Args parse_args(int argc, char** argv) {
    Args args;
    for (int arg_index = 1; arg_index < argc; ++arg_index) {
        std::string key = argv[arg_index];
        auto need = [&]() { return std::string(argv[++arg_index]); };
        if (key == "--dataset-prefix") args.dataset_prefix = need();
        else if (key == "--max-base") args.max_base = std::stoi(need());
        else if (key == "--max-query") args.max_query = std::stoi(need());
        else if (key == "--M") args.M = std::stoi(need());
        else if (key == "--efC") args.efC = std::stoi(need());
        else if (key == "--efS") args.efS = std::stoi(need());
        else if (key == "--efS-list") args.efS_values = need();
        else if (key == "--top-k") args.top_k = std::stoi(need());
        else if (key == "--s") args.s = std::stoi(need());
        else if (key == "--B") args.B = std::stoi(need());
        else if (key == "--threads") args.threads = std::stoi(need());
        else if (key == "--seed") args.seed = std::stoi(need());
        else if (key == "--p-tau") args.p_tau = std::stof(need());
        else if (key == "--search-distance") args.search_distance = need();
        else if (key == "--csv-out") args.csv_out = need();
    }
    return args;
}

template <class DistanceFn>
static std::vector<std::pair<double, int>> search_graph_with_scratch(
    const std::vector<std::vector<int>>& graph,
    int entry_point,
    int ef,
    int node_limit,
    DistanceFn&& distance_to_node,
    SearchScratch& scratch
) {
    if (node_limit <= 0) return {};
    using Candidate = std::pair<double, int>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> candidates;
    std::priority_queue<Candidate> best;
    scratch.begin(node_limit);

    const int start = std::min(entry_point, node_limit - 1);
    double start_distance = distance_to_node(start);
    candidates.push({ start_distance, start });
    best.push({ start_distance, start });
    scratch.mark(start);

    while (!candidates.empty()) {
        Candidate current = candidates.top();
        candidates.pop();
        if (static_cast<int>(best.size()) >= ef && current.first > best.top().first) break;
        for (int neighbor : graph[current.second]) {
            if (neighbor < 0 || neighbor >= node_limit || scratch.seen(neighbor)) continue;
            scratch.mark(neighbor);
            double distance = distance_to_node(neighbor);
            if (static_cast<int>(best.size()) < ef || distance < best.top().first) {
                candidates.push({ distance, neighbor });
                best.push({ distance, neighbor });
                if (static_cast<int>(best.size()) > ef) best.pop();
            }
        }
    }

    std::vector<Candidate> result;
    result.reserve(best.size());
    while (!best.empty()) {
        result.push_back(best.top());
        best.pop();
    }
    std::sort(result.begin(), result.end(),
        [](const auto& left, const auto& right) { return left.first < right.first; });
    return result;
}

template <class DistanceFn>
static std::vector<std::pair<double, int>> search_graph(
    const std::vector<std::vector<int>>& graph,
    int entry_point,
    int ef,
    int node_limit,
    DistanceFn&& distance_to_node
) {
    SearchScratch scratch;
    return search_graph_with_scratch(graph, entry_point, ef, node_limit, std::forward<DistanceFn>(distance_to_node), scratch);
}

template <class NodeDistanceFn>
static void prune_neighbors(
    std::vector<std::vector<int>>& graph,
    int node_id,
    int max_degree,
    NodeDistanceFn&& node_distance
) {
    auto& neighbors = graph[node_id];
    std::sort(neighbors.begin(), neighbors.end());
    neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
    if (static_cast<int>(neighbors.size()) <= max_degree) return;
    std::vector<std::pair<double, int>> scored;
    scored.reserve(neighbors.size());
    for (int neighbor : neighbors) {
        if (neighbor == node_id) continue;
        scored.push_back({ node_distance(node_id, neighbor), neighbor });
    }
    std::partial_sort(scored.begin(), scored.begin() + max_degree, scored.end(),
        [](const auto& left, const auto& right) { return left.first < right.first; });
    neighbors.clear();
    for (int rank = 0; rank < std::min(max_degree, static_cast<int>(scored.size())); ++rank) {
        neighbors.push_back(scored[rank].second);
    }
}

template <class NodeDistanceFn>
static std::vector<std::vector<int>> build_insertion_graph(
    int node_count,
    int max_degree,
    int ef_construction,
    NodeDistanceFn&& node_distance,
    const std::string& label
) {
    std::vector<std::vector<int>> graph(node_count);
    SearchScratch scratch;
    const int progress_interval = std::max(1, node_count / 100);
    for (int node_id = 1; node_id < node_count; ++node_id) {
        if (static_cast<int>(graph[node_id].capacity()) < max_degree) graph[node_id].reserve(max_degree);
        auto candidates = search_graph_with_scratch(graph, 0, std::max(ef_construction, max_degree), node_id,
            [&](int other_id) { return node_distance(node_id, other_id); },
            scratch);
        if (candidates.empty()) candidates.push_back({ node_distance(node_id, 0), 0 });
        const int selected_count = std::min(max_degree, static_cast<int>(candidates.size()));
        for (int rank = 0; rank < selected_count; ++rank) {
            int neighbor = candidates[rank].second;
            if (neighbor == node_id) continue;
            graph[node_id].push_back(neighbor);
            if (static_cast<int>(graph[neighbor].capacity()) < max_degree) graph[neighbor].reserve(max_degree);
            graph[neighbor].push_back(node_id);
            prune_neighbors(graph, neighbor, max_degree, node_distance);
        }
        prune_neighbors(graph, node_id, max_degree, node_distance);
        if (node_id % progress_interval == 0 || node_id + 1 == node_count) {
            std::cerr << "  " << label << " build " << node_id << '/' << node_count << '\n';
        }
    }
    return graph;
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
        float query_norm = queries.row(query_id).squaredNorm();
        std::vector<std::pair<float, int>> scored(base_count);
        for (int base_id = 0; base_id < base_count; ++base_id) {
            scored[base_id] = { database_norms(base_id) - 2.0f * inner_products(base_id) + query_norm, base_id };
        }
        std::partial_sort(scored.begin(), scored.begin() + effective_k, scored.end(),
            [](const auto& left, const auto& right) { return left.first < right.first; });
        for (int rank = 0; rank < effective_k; ++rank) truth[query_id][rank] = scored[rank].second;
    }
    return truth;
}

template <class QueryDistanceFn>
static RecallMetrics evaluate_graph_search(
    const std::vector<std::vector<int>>& graph,
    const std::vector<std::vector<int>>& truth_topk,
    int ef_search,
    int top_k,
    QueryDistanceFn&& query_distance
) {
    const int query_count = static_cast<int>(truth_topk.size());
    const int effective_k = std::min(top_k, static_cast<int>(truth_topk[0].size()));
    double top1_hits = 0.0;
    double recall_sum = 0.0;
    SearchScratch scratch;
    for (int query_id = 0; query_id < query_count; ++query_id) {
        auto candidates = search_graph_with_scratch(graph, 0, std::max(ef_search, effective_k), static_cast<int>(graph.size()),
            [&](int node_id) { return query_distance(query_id, node_id); },
            scratch);
        const int result_count = std::min(effective_k, static_cast<int>(candidates.size()));
        std::unordered_set<int> truth_set(truth_topk[query_id].begin(), truth_topk[query_id].end());
        bool top1_hit = false;
        int overlap = 0;
        for (int rank = 0; rank < result_count; ++rank) {
            int node_id = candidates[rank].second;
            if (node_id == truth_topk[query_id][0]) top1_hit = true;
            if (truth_set.count(node_id)) ++overlap;
        }
        top1_hits += top1_hit ? 1.0 : 0.0;
        recall_sum += static_cast<double>(overlap) / effective_k;
    }
    RecallMetrics metrics;
    metrics.top1_hit_rate = static_cast<float>(top1_hits / query_count);
    metrics.overlap_recall = static_cast<float>(recall_sum / query_count);
    return metrics;
}

static double graph_overlap(
    const std::vector<std::vector<int>>& reference_graph,
    const std::vector<std::vector<int>>& test_graph,
    int max_degree
) {
    double overlap_sum = 0.0;
    for (size_t node_id = 0; node_id < reference_graph.size(); ++node_id) {
        std::unordered_set<int> reference(reference_graph[node_id].begin(), reference_graph[node_id].end());
        int hit_count = 0;
        for (int neighbor : test_graph[node_id]) {
            if (reference.count(neighbor)) ++hit_count;
        }
        overlap_sum += static_cast<double>(hit_count) / std::max(1, max_degree);
    }
    return overlap_sum / static_cast<double>(reference_graph.size());
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
#ifdef _OPENMP
    omp_set_num_threads(args.threads);
#endif
    Eigen::setNbThreads(args.threads);

    DatasetBundle dataset;
    if (file_exists(args.dataset_prefix + ".fbin")) {
        dataset = load_fbin_dataset(args.dataset_prefix, args.dataset_prefix, args.max_base, args.max_query, 0);
    }
    else if (file_exists(args.dataset_prefix + ".data_new")) {
        dataset = load_data_new_dataset(args.dataset_prefix, args.dataset_prefix, args.max_base, args.max_query, 0);
    }
    else {
        throw std::runtime_error("Failed to open dataset prefix: " + args.dataset_prefix);
    }
    MatrixXfRM database = std::move(dataset.db);
    MatrixXfRM queries = std::move(dataset.queries);
    const int node_count = static_cast<int>(database.rows());
    const int dim = static_cast<int>(database.cols());
    VectorXf database_norms = row_squared_norms(database);
    VectorXf query_norms = row_squared_norms(queries);

    FreQuantConfig config;
    config.s = args.s;
    config.B = args.B;
    config.p_tau = args.p_tau;
    config.seed = static_cast<uint32_t>(args.seed);
    FreQuantCpu quantizer(dim, config);
    quantizer.fit(database);
    FreQuantCode database_code = quantizer.encode(database);
    FreQuantCode query_code = quantizer.encode(queries);

    auto fp32_node_distance = [&](int left_id, int right_id) {
        float inner_product = database.row(left_id).dot(database.row(right_id));
        return static_cast<double>(std::max(0.0f, database_norms(left_id) + database_norms(right_id) - 2.0f * inner_product));
        };
    auto frequant_node_distance = [&](int left_id, int right_id) {
        return static_cast<double>(FreQuantCpu::rank_score(database_code, left_id, database_code, right_id));
        };

    std::cout << "FreQuant insertion-graph runner\n"
        << "  dataset_prefix=" << args.dataset_prefix << '\n'
        << "  db=" << node_count << " queries=" << queries.rows()
        << " dim=" << dim << " M=" << args.M
        << " efC=" << args.efC
        << " s=" << args.s << " B=" << args.B
        << " search_distance=" << args.search_distance << '\n'
        << std::flush;

    Timer fp32_build_timer;
    auto fp32_graph = build_insertion_graph(node_count, args.M, args.efC, fp32_node_distance, "fp32");
    double fp32_build_sec = fp32_build_timer.elapsed_seconds();

    Timer fq_build_timer;
    auto frequant_graph = build_insertion_graph(node_count, args.M, args.efC, frequant_node_distance, "frequant");
    double frequant_build_sec = fq_build_timer.elapsed_seconds();

    Timer truth_timer;
    auto truth_topk = compute_truth_topk(database, queries, args.top_k);
    double truth_sec = truth_timer.elapsed_seconds();

    auto fp32_query_distance = [&](int query_id, int node_id) {
        float inner_product = queries.row(query_id).dot(database.row(node_id));
        return static_cast<double>(std::max(0.0f, query_norms(query_id) + database_norms(node_id) - 2.0f * inner_product));
        };
    auto frequant_query_distance = [&](int query_id, int node_id) {
        return static_cast<double>(FreQuantCpu::rank_score(query_code, query_id, database_code, node_id));
        };

    double overlap = graph_overlap(fp32_graph, frequant_graph, args.M);

    std::vector<int> efS_list = args.efS_values.empty() ? std::vector<int>{args.efS} : parse_int_list(args.efS_values);

    std::cout << std::fixed << std::setprecision(6)
        << "  truth_sec=" << truth_sec << '\n'
        << "  build_speedup=" << (fp32_build_sec / std::max(frequant_build_sec, 1e-12))
        << " graph_overlap=" << overlap << '\n';

    struct QueryRow {
        int efS = 0;
        double fp32_query_sec = 0.0;
        double frequant_query_sec = 0.0;
        RecallMetrics fp32_metrics;
        RecallMetrics fq_metrics;
    };
    std::vector<QueryRow> query_rows;
    for (int efS : efS_list) {
        Timer fp32_query_timer;
        RecallMetrics fp32_metrics = evaluate_graph_search(fp32_graph, truth_topk, efS, args.top_k, fp32_query_distance);
        double fp32_query_sec = fp32_query_timer.elapsed_seconds();

        Timer fq_query_timer;
        RecallMetrics fq_metrics;
        if (args.search_distance == "fp32") {
            fq_metrics = evaluate_graph_search(frequant_graph, truth_topk, efS, args.top_k, fp32_query_distance);
        }
        else {
            fq_metrics = evaluate_graph_search(frequant_graph, truth_topk, efS, args.top_k, frequant_query_distance);
        }
        double frequant_query_sec = fq_query_timer.elapsed_seconds();
        query_rows.push_back({ efS, fp32_query_sec, frequant_query_sec, fp32_metrics, fq_metrics });

        std::cout << "  efS=" << efS
            << " fp32_qps=" << (queries.rows() / std::max(fp32_query_sec, 1e-12))
            << " fp32_recall@" << args.top_k << '=' << fp32_metrics.overlap_recall
            << " frequant_qps=" << (queries.rows() / std::max(frequant_query_sec, 1e-12))
            << " frequant_recall@" << args.top_k << '=' << fq_metrics.overlap_recall << '\n';
    }

    if (!args.csv_out.empty()) {
        std::ofstream csv(args.csv_out);
        csv << "dataset_prefix,base_rows,query_rows,dim,M,efC,efS,s,B,search_distance,truth_sec,fp32_build_sec,frequant_build_sec,build_speedup,graph_overlap,fp32_query_sec,frequant_query_sec,fp32_qps,frequant_qps,fp32_top1,fp32_recall,frequant_top1,frequant_recall\n";
        for (const QueryRow& row : query_rows) {
            csv << args.dataset_prefix << ',' << node_count << ',' << queries.rows() << ',' << dim << ','
                << args.M << ',' << args.efC << ',' << row.efS << ',' << args.s << ',' << args.B << ','
                << args.search_distance << ',' << truth_sec << ',' << fp32_build_sec << ',' << frequant_build_sec << ','
                << (fp32_build_sec / std::max(frequant_build_sec, 1e-12)) << ',' << overlap << ','
                << row.fp32_query_sec << ',' << row.frequant_query_sec << ','
                << (queries.rows() / std::max(row.fp32_query_sec, 1e-12)) << ','
                << (queries.rows() / std::max(row.frequant_query_sec, 1e-12)) << ','
                << row.fp32_metrics.top1_hit_rate << ',' << row.fp32_metrics.overlap_recall << ','
                << row.fq_metrics.top1_hit_rate << ',' << row.fq_metrics.overlap_recall << '\n';
        }
        std::cout << "\nWrote " << args.csv_out << '\n';
    }
    return 0;
}