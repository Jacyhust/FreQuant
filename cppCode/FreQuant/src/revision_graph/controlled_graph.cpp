// Controlled insertion, NN-Descent, and Relative NN-Descent graph experiments.
//
// The insertion path implements the HNSW layer-0 pattern. The join path starts
// from a shared random graph and applies synchronous NN-Descent new-new/new-old
// joins in separate compute and vertex-owned update phases. The RNN-Descent path
// applies RNG pruning to frozen fixed-capacity pools, routes redirected edges
// through CSR, and merges them with vertex-owned lock-free updates. All paths
// compare fp32, FreQuant, SQ4-SDC, and PQ4-SDC under the same graph logic.
#include "prep_common.hpp"
#include "frequant_cpu.hpp"
#include "classic_quant_cpu.hpp"

#include "blas_backend.hpp"



#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

struct Args {
    std::string dataset_prefix;
    int max_base = 0;
    int max_query = 0;
    int M = 16;
    int efC = 200;
    std::string build_style = "insertion";
    int join_rounds = 4;
    int join_sample = 8;
    double join_stop_ratio = 0.0;
    std::string join_distance_engine = "auto";
    int join_update_workers = 16;
    int rnn_s = 20;
    int rnn_r = 96;
    int rnn_t1 = 2;
    int rnn_t2 = 8;
    int rnn_block_size = 128;
    double rnn_reverse_sample = 1.0;
    int graph_quality_samples = 32;
    int efS = 64;
    std::string efS_values;
    int top_k = 10;
    int s = 0;
    int B = 4;
    int threads = 1;
    int seed = 42;
    float p_tau = 0.005f;
    bool is_ortho = true;
    bool parallel_build = true;
    bool build_only = false;
    std::string search_distance = "both";
    int search_warmup = 1;
    int search_repeats = 3;
    bool include_sq4 = false;
    bool include_pq4 = false;
    int pq_m = 0;
    int pq_train_samples = 50000;
    int pq_iters = 8;
    std::string csv_out;
    std::string graph_out_prefix;
    bool count_build_distances = false;
};

struct GraphSearchMetrics {
    RecallMetrics recall;
    uint64_t distance_calls = 0;
    double avg_distance_calls = 0.0;
};

struct alignas(64) PaddedCounter {
    uint64_t value = 0;
};

class DistanceCallCounter {
public:
    explicit DistanceCallCounter(int threads)
        : slots_(static_cast<size_t>(std::max(1, threads))) {}

    void increment() {
        int thread_id = 0;
#ifdef _OPENMP
        thread_id = omp_get_thread_num();
#endif
        if (thread_id < 0 || thread_id >= static_cast<int>(slots_.size())) {
            thread_id = 0;
        }
        ++slots_[static_cast<size_t>(thread_id)].value;
    }

    void add(uint64_t value) {
        slots_[0].value += value;
    }

    uint64_t total() const {
        uint64_t sum = 0;
        for (const auto& slot : slots_) sum += slot.value;
        return sum;
    }

private:
    std::vector<PaddedCounter> slots_;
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
        auto need = [&]() { if (++arg_index >= argc) throw std::invalid_argument("Missing value for " + key); return std::string(argv[arg_index]); };
        if (key == "--dataset-prefix") args.dataset_prefix = need();
        else if (key == "--max-base") args.max_base = std::stoi(need());
        else if (key == "--max-query") args.max_query = std::stoi(need());
        else if (key == "--M") args.M = std::stoi(need());
        else if (key == "--efC") args.efC = std::stoi(need());
        else if (key == "--build-style") args.build_style = need();
        else if (key == "--join-rounds") args.join_rounds = std::stoi(need());
        else if (key == "--join-sample") args.join_sample = std::stoi(need());
        else if (key == "--join-stop-ratio") args.join_stop_ratio = std::stod(need());
        else if (key == "--join-distance-engine") args.join_distance_engine = need();
        else if (key == "--join-update-workers") args.join_update_workers = std::stoi(need());
        else if (key == "--rnn-S") args.rnn_s = std::stoi(need());
        else if (key == "--rnn-R") args.rnn_r = std::stoi(need());
        else if (key == "--rnn-T1") args.rnn_t1 = std::stoi(need());
        else if (key == "--rnn-T2") args.rnn_t2 = std::stoi(need());
        else if (key == "--rnn-block-size") args.rnn_block_size = std::stoi(need());
        else if (key == "--rnn-reverse-sample") args.rnn_reverse_sample = std::stod(need());
        else if (key == "--graph-quality-samples") args.graph_quality_samples = std::stoi(need());
        else if (key == "--efS") args.efS = std::stoi(need());
        else if (key == "--efS-list") args.efS_values = need();
        else if (key == "--top-k") args.top_k = std::stoi(need());
        else if (key == "--s") args.s = std::stoi(need());
        else if (key == "--B") args.B = std::stoi(need());
        else if (key == "--threads") args.threads = std::stoi(need());
        else if (key == "--seed") args.seed = std::stoi(need());
        else if (key == "--p-tau") args.p_tau = std::stof(need());
        else if (key == "--ortho") args.is_ortho = parse_bool_arg(need());
        else if (key == "--parallel-build") args.parallel_build = parse_bool_arg(need());
        else if (key == "--build-only") args.build_only = parse_bool_arg(need());
        else if (key == "--search-distance") args.search_distance = need();
        else if (key == "--search-warmup") args.search_warmup = std::stoi(need());
        else if (key == "--search-repeats") args.search_repeats = std::stoi(need());
        else if (key == "--include-sq4") args.include_sq4 = parse_bool_arg(need());
        else if (key == "--include-pq4") args.include_pq4 = parse_bool_arg(need());
        else if (key == "--pq-m") args.pq_m = std::stoi(need());
        else if (key == "--pq-train-samples") args.pq_train_samples = std::stoi(need());
        else if (key == "--pq-iters") args.pq_iters = std::stoi(need());
        else if (key == "--csv-out") args.csv_out = need();
        else if (key == "--graph-out-prefix") args.graph_out_prefix = need();
        else if (key == "--count-build-distances") args.count_build_distances = parse_bool_arg(need());
        else throw std::invalid_argument("Unknown argument: " + key);
    }
    return args;
}

static uint64_t directed_edge_count(const std::vector<std::vector<int>>& graph) {
    uint64_t edge_count = 0;
    for (const auto& neighbors : graph) {
        edge_count += static_cast<uint64_t>(neighbors.size());
    }
    return edge_count;
}

static void save_graph_binary(
    const std::vector<std::vector<int>>& graph,
    const std::string& path
) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open graph output: " + path);
    }

    const char magic[8] = {'F', 'Q', 'G', 'R', 'A', 'P', 'H', '1'};
    const uint64_t node_count = static_cast<uint64_t>(graph.size());
    const uint64_t edge_count = directed_edge_count(graph);
    const uint32_t index_base = 0;
    const uint32_t reserved = 0;
    out.write(magic, sizeof(magic));
    out.write(reinterpret_cast<const char*>(&node_count), sizeof(node_count));
    out.write(reinterpret_cast<const char*>(&edge_count), sizeof(edge_count));
    out.write(reinterpret_cast<const char*>(&index_base), sizeof(index_base));
    out.write(reinterpret_cast<const char*>(&reserved), sizeof(reserved));

    for (const auto& neighbors : graph) {
        const uint32_t degree = static_cast<uint32_t>(neighbors.size());
        out.write(reinterpret_cast<const char*>(&degree), sizeof(degree));
        for (int neighbor : neighbors) {
            const int32_t neighbor_id = static_cast<int32_t>(neighbor);
            out.write(reinterpret_cast<const char*>(&neighbor_id), sizeof(neighbor_id));
        }
    }
}

static void save_graph_bundle(
    const std::vector<std::vector<int>>& graph,
    const std::string& prefix,
    const std::string& method
) {
    const std::string path = prefix + "_" + method + ".graph.bin";
    save_graph_binary(graph, path);
    std::cout << "  wrote_graph=" << path
              << " nodes=" << graph.size()
              << " directed_edges=" << directed_edge_count(graph) << '\n';
}

template <class DistanceFn>
static std::vector<std::pair<double, int>> search_graph_with_scratch(
    const std::vector<std::vector<int>>& graph,
    int entry_point,
    int ef,
    int node_limit,
    int neighbor_limit,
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
        const auto& adjacency = graph[static_cast<size_t>(current.second)];
        const size_t visible_neighbors = neighbor_limit > 0
            ? std::min(adjacency.size(), static_cast<size_t>(neighbor_limit))
            : adjacency.size();
        for (size_t neighbor_index = 0; neighbor_index < visible_neighbors; ++neighbor_index) {
            const int neighbor = adjacency[neighbor_index];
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
    return search_graph_with_scratch(
        graph, entry_point, ef, node_limit, -1,
        std::forward<DistanceFn>(distance_to_node), scratch);
}

template <class DistanceFn>
static std::vector<std::pair<double, int>> search_graph_with_locks(
    const std::vector<std::vector<int>>& graph,
    std::vector<std::mutex>& locks,
    const std::vector<std::atomic_bool>& active,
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

    int start = std::min(entry_point, node_limit - 1);
    if (!active[start].load(std::memory_order_acquire)) start = 0;
    if (!active[start].load(std::memory_order_acquire)) return {};

    double start_distance = distance_to_node(start);
    candidates.push({ start_distance, start });
    best.push({ start_distance, start });
    scratch.mark(start);

    while (!candidates.empty()) {
        Candidate current = candidates.top();
        candidates.pop();
        if (static_cast<int>(best.size()) >= ef && current.first > best.top().first) break;

        std::vector<int> neighbors;
        {
            std::lock_guard<std::mutex> guard(locks[current.second]);
            neighbors = graph[current.second];
        }

        for (int neighbor : neighbors) {
            if (neighbor < 0 || neighbor >= node_limit || scratch.seen(neighbor)) continue;
            if (!active[neighbor].load(std::memory_order_acquire)) continue;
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

// Experimental, method-independent diversified neighbor selection.
// Reject a candidate when a selected neighbor is closer to it than the center.
// Fill remaining capacity from rejected candidates after the diversity pass.
template <class NodeDistanceFn>
static std::vector<std::pair<double,int>> select_diverse_candidates(
    const std::vector<std::pair<double,int>>& candidates, int center,
    int max_degree, NodeDistanceFn&& node_distance) {
    std::vector<std::pair<double,int>> selected, rejected;
    for (const auto& candidate : candidates) {
        if (candidate.second == center) continue;
        bool useful = true;
        for (const auto& other : selected) {
            if (node_distance(candidate.second, other.second) < candidate.first) {
                useful = false; break;
            }
        }
        if (useful) selected.push_back(candidate); else rejected.push_back(candidate);
        if (static_cast<int>(selected.size()) == max_degree) break;
    }
    for (const auto& candidate : rejected) {
        if (static_cast<int>(selected.size()) == max_degree) break;
        selected.push_back(candidate);
    }
    std::sort(selected.begin(), selected.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    return selected;
}

template <class NodeDistanceFn>
static void prune_neighbors(
    std::vector<std::vector<int>>& graph, int node_id, int max_degree,
    NodeDistanceFn&& node_distance) {
    auto& neighbors=graph[node_id];
    std::sort(neighbors.begin(),neighbors.end());
    neighbors.erase(std::unique(neighbors.begin(),neighbors.end()),neighbors.end());
    if(static_cast<int>(neighbors.size())<=max_degree)return;
    std::vector<std::pair<double,int>> scored;
    for(int id:neighbors)if(id!=node_id)scored.push_back({node_distance(node_id,id),id});
    std::sort(scored.begin(),scored.end(),[](const auto&a,const auto&b){return a.first<b.first;});
    auto selected=select_diverse_candidates(scored,node_id,max_degree,node_distance);
    neighbors.clear();for(const auto& item:selected)neighbors.push_back(item.second);
}

template <class NodeDistanceFn>
static void insert_node_with_locks(
    std::vector<std::vector<int>>& graph,
    std::vector<std::mutex>& locks,
    std::vector<std::atomic_bool>& active,
    int node_id,
    int max_degree,
    int ef_construction,
    NodeDistanceFn&& node_distance,
    SearchScratch& scratch
) {
    auto candidates = search_graph_with_locks(graph, locks, active, 0, std::max(ef_construction, max_degree),
        static_cast<int>(graph.size()),
        [&](int other_id) { return node_distance(node_id, other_id); },
        scratch);
    if (candidates.empty() && active[0].load(std::memory_order_acquire)) {
        candidates.push_back({ node_distance(node_id, 0), 0 });
    }

    candidates = select_diverse_candidates(candidates, node_id, max_degree, node_distance);
    const int selected_count = std::min(max_degree, static_cast<int>(candidates.size()));
    std::vector<int> selected;
    selected.reserve(selected_count);
    for (int rank = 0; rank < selected_count; ++rank) {
        int neighbor = candidates[rank].second;
        if (neighbor != node_id) selected.push_back(neighbor);
    }

    {
        std::lock_guard<std::mutex> node_guard(locks[node_id]);
        if (static_cast<int>(graph[node_id].capacity()) < max_degree) graph[node_id].reserve(max_degree);
        for (int neighbor : selected) graph[node_id].push_back(neighbor);
        prune_neighbors(graph, node_id, max_degree, node_distance);
    }
    active[node_id].store(true, std::memory_order_release);

    for (int neighbor : selected) {
        std::lock_guard<std::mutex> neighbor_guard(locks[neighbor]);
        graph[neighbor].push_back(node_id);
        prune_neighbors(graph, neighbor, max_degree, node_distance);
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
        auto candidates = search_graph_with_scratch(graph, 0, std::max(ef_construction, max_degree), node_id, -1,
            [&](int other_id) { return node_distance(node_id, other_id); },
            scratch);
        if (candidates.empty()) candidates.push_back({ node_distance(node_id, 0), 0 });
        candidates = select_diverse_candidates(candidates, node_id, max_degree, node_distance);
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

template <class NodeDistanceFn>
static std::vector<std::vector<int>> build_insertion_graph_parallel(
    int node_count,
    int max_degree,
    int ef_construction,
    NodeDistanceFn&& node_distance,
    const std::string& label,
    int threads
) {
    std::vector<std::vector<int>> graph(node_count);
    std::vector<std::mutex> locks(node_count);
    std::vector<std::atomic_bool> active(node_count);
    for (auto& flag : active) flag.store(false, std::memory_order_relaxed);
    if (node_count <= 0) return graph;

    graph[0].reserve(max_degree);
    active[0].store(true, std::memory_order_release);

    const int progress_interval = std::max(1, node_count / 100);
    const int warmup_nodes = std::min(node_count, std::max(2, std::min(node_count, threads * ef_construction)));
    SearchScratch warmup_scratch;
    for (int node_id = 1; node_id < warmup_nodes; ++node_id) {
        insert_node_with_locks(graph, locks, active, node_id, max_degree, ef_construction,
            node_distance, warmup_scratch);
        if (node_id % progress_interval == 0 || node_id + 1 == node_count) {
            std::cerr << "  " << label << " build " << node_id << '/' << node_count << '\n';
        }
    }

    std::atomic<int> next_node(warmup_nodes);
    std::atomic<int> completed(std::max(1, warmup_nodes) - 1);
    std::atomic<int> next_progress(((completed.load(std::memory_order_relaxed) / progress_interval) + 1) * progress_interval);
    std::mutex progress_mutex;

#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
#endif
    {
        SearchScratch scratch;
        while (true) {
            int node_id = next_node.fetch_add(1, std::memory_order_relaxed);
            if (node_id >= node_count) break;
            insert_node_with_locks(graph, locks, active, node_id, max_degree, ef_construction,
                node_distance, scratch);

            int done = completed.fetch_add(1, std::memory_order_relaxed) + 1;
            int target = next_progress.load(std::memory_order_relaxed);
            while (done >= target) {
                if (next_progress.compare_exchange_weak(target, target + progress_interval,
                        std::memory_order_relaxed)) {
                    std::lock_guard<std::mutex> guard(progress_mutex);
                    std::cerr << "  " << label << " build " << std::min(done, node_count - 1)
                              << '/' << node_count << '\n';
                    break;
                }
            }
        }
    }

    if (node_count > 1) {
        std::lock_guard<std::mutex> guard(progress_mutex);
        std::cerr << "  " << label << " build " << (node_count - 1) << '/' << node_count << '\n';
    }
    return graph;
}

struct JoinNeighbor {
    double distance = std::numeric_limits<double>::infinity();
    int id = -1;
    bool is_new = false;
};

struct JoinCandidate {
    int id = -1;
    bool is_new = false;
};

static bool better_join_neighbor(const JoinNeighbor& left, const JoinNeighbor& right) {
    return left.distance < right.distance ||
        (left.distance == right.distance && left.id < right.id);
}

static uint64_t mix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27U)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31U);
}

static void deterministic_sample(
    std::vector<int>& values,
    int sample_limit,
    uint64_t sample_key
) {
    if (sample_limit <= 0 || static_cast<int>(values.size()) <= sample_limit) return;
    std::sort(values.begin(), values.end(), [&](int left, int right) {
        const uint64_t left_hash = mix64(sample_key ^ static_cast<uint64_t>(left));
        const uint64_t right_hash = mix64(sample_key ^ static_cast<uint64_t>(right));
        return left_hash < right_hash || (left_hash == right_hash && left < right);
    });
    values.resize(static_cast<size_t>(sample_limit));
}

struct JoinScoredPair {
    int left = -1;
    int right = -1;
    float distance = std::numeric_limits<float>::infinity();
};

struct JoinProposal {
    int id = -1;
    float distance = std::numeric_limits<float>::infinity();
};

struct JoinPhaseStats {
    std::string distance_engine = "scalar";
    double reverse_sec = 0.0;
    double candidate_sec = 0.0;
    double distance_sec = 0.0;
    double update_sec = 0.0;
    uint64_t logical_pairs = 0;
    uint64_t gemm_calls = 0;
    uint64_t gemm_cells = 0;
    double rnn_init_sec = 0.0;
    double rnn_prune_sec = 0.0;
    double rnn_bucket_sec = 0.0;
    double rnn_merge_sec = 0.0;
    double rnn_reverse_sec = 0.0;
    uint64_t rnn_initial_edges = 0;
    uint64_t rnn_candidates = 0;
    uint64_t rnn_redirects = 0;
    uint64_t rnn_reverse_proposals = 0;
    int rnn_update_steps = 0;
    uint64_t rnn_gemm_calls = 0;
    uint64_t rnn_gemm_cells = 0;
    int rnn_block_size = 0;
};

struct RnnNeighbor {
    float distance = std::numeric_limits<float>::infinity();
    int id = -1;
    uint8_t is_new = 0;
};

struct RnnRedirect {
    float distance = std::numeric_limits<float>::infinity();
    int target = -1;
    uint32_t tagged_id = 0;
};

constexpr uint32_t kRnnNewEdgeMask = uint32_t{1} << 31U;

static RnnRedirect make_rnn_redirect(
    int target,
    int id,
    float distance,
    uint8_t is_new = 1
) {
    const uint32_t tagged_id = static_cast<uint32_t>(id) |
        (is_new != 0 ? kRnnNewEdgeMask : uint32_t{0});
    return {distance, target, tagged_id};
}

static int rnn_redirect_id(const RnnRedirect& redirect) {
    return static_cast<int>(redirect.tagged_id & ~kRnnNewEdgeMask);
}

static uint8_t rnn_redirect_is_new(const RnnRedirect& redirect) {
    return static_cast<uint8_t>((redirect.tagged_id & kRnnNewEdgeMask) != 0);
}

static_assert(sizeof(RnnNeighbor) <= 12, "RNN pool entries must remain compact");
static_assert(sizeof(RnnRedirect) <= 12, "RNN redirect entries must remain compact");

static bool better_rnn_neighbor(const RnnNeighbor& left, const RnnNeighbor& right) {
    return left.distance < right.distance ||
        (left.distance == right.distance && left.id < right.id);
}

struct RnnPoolBuffer {
    int node_count = 0;
    std::vector<uint64_t> offsets;
    std::vector<RnnNeighbor> entries;
    std::vector<int> counts;

    explicit RnnPoolBuffer(int nodes)
        : node_count(nodes),
          offsets(static_cast<size_t>(nodes) + 1, 0),
          counts(static_cast<size_t>(nodes), 0) {}

    RnnPoolBuffer(int nodes, int uniform_capacity)
        : RnnPoolBuffer(nodes) {
        for (int node_id = 0; node_id < nodes; ++node_id) {
            offsets[static_cast<size_t>(node_id) + 1] =
                offsets[static_cast<size_t>(node_id)] +
                static_cast<uint64_t>(uniform_capacity);
        }
        entries.resize(static_cast<size_t>(offsets.back()));
    }

    void reset_layout(const std::vector<uint64_t>& row_capacities) {
        offsets[0] = 0;
        for (int node_id = 0; node_id < node_count; ++node_id) {
            offsets[static_cast<size_t>(node_id) + 1] =
                offsets[static_cast<size_t>(node_id)] +
                row_capacities[static_cast<size_t>(node_id)];
        }
        entries.resize(static_cast<size_t>(offsets.back()));
        std::fill(counts.begin(), counts.end(), 0);
    }

    RnnNeighbor* row(int node_id) {
        return entries.empty()
            ? nullptr
            : entries.data() + offsets[static_cast<size_t>(node_id)];
    }

    const RnnNeighbor* row(int node_id) const {
        return entries.empty()
            ? nullptr
            : entries.data() + offsets[static_cast<size_t>(node_id)];
    }

    void swap(RnnPoolBuffer& other) {
        offsets.swap(other.offsets);
        entries.swap(other.entries);
        counts.swap(other.counts);
    }
};

struct RnnCsrWorkspace {
    int workers = 1;
    int node_count = 0;
    std::vector<uint64_t> offsets;
    std::vector<uint64_t> worker_cursors;
    std::vector<uint64_t> row_capacities;
    std::vector<RnnNeighbor> entries;

    RnnCsrWorkspace(int nodes, int requested_workers)
        : workers(std::max(1, std::min(requested_workers, std::max(1, nodes)))),
          node_count(nodes),
          offsets(static_cast<size_t>(nodes) + 1, 0),
          worker_cursors(static_cast<size_t>(workers) * static_cast<size_t>(nodes), 0),
          row_capacities(static_cast<size_t>(nodes), 0) {}
};

struct RnnMergeStats {
    double bucket_sec = 0.0;
    double merge_sec = 0.0;
    uint64_t proposal_count = 0;
    uint64_t new_edges = 0;
    uint64_t output_edges = 0;
};

static RnnMergeStats merge_rnn_proposals(
    const RnnPoolBuffer& base,
    RnnPoolBuffer& output,
    const std::vector<RnnRedirect>& proposal_slots,
    const std::vector<uint64_t>& proposal_offsets,
    const std::vector<int>& proposal_counts,
    RnnCsrWorkspace& workspace,
    int row_limit,
    int threads
) {
    const int node_count = base.node_count;
    const int workers = workspace.workers;
    const size_t cursor_stride = static_cast<size_t>(node_count);
    std::fill(workspace.worker_cursors.begin(), workspace.worker_cursors.end(), 0);

    Timer bucket_timer;
#ifdef _OPENMP
#pragma omp parallel num_threads(workers)
#endif
    {
        int worker_id = 0;
#ifdef _OPENMP
        worker_id = omp_get_thread_num();
#endif
        const int source_begin = node_count * worker_id / workers;
        const int source_end = node_count * (worker_id + 1) / workers;
        uint64_t* local_counts = workspace.worker_cursors.data() +
            static_cast<size_t>(worker_id) * cursor_stride;
        for (int source_id = source_begin; source_id < source_end; ++source_id) {
            const int source_count = proposal_counts[static_cast<size_t>(source_id)];
            if (source_count == 0) continue;
            const RnnRedirect* source_slots = proposal_slots.data() +
                proposal_offsets[static_cast<size_t>(source_id)];
            for (int index = 0; index < source_count; ++index) {
                const int target = source_slots[index].target;
                if (target >= 0 && target < node_count) ++local_counts[target];
            }
        }
    }

    uint64_t proposal_count = 0;
    for (int node_id = 0; node_id < node_count; ++node_id) {
        workspace.offsets[static_cast<size_t>(node_id)] = proposal_count;
        for (int worker_id = 0; worker_id < workers; ++worker_id) {
            uint64_t& count_or_cursor = workspace.worker_cursors[
                static_cast<size_t>(worker_id) * cursor_stride + static_cast<size_t>(node_id)];
            const uint64_t count = count_or_cursor;
            count_or_cursor = proposal_count;
            proposal_count += count;
        }
    }
    workspace.offsets[static_cast<size_t>(node_count)] = proposal_count;
    workspace.entries.resize(static_cast<size_t>(proposal_count));
    for (int node_id = 0; node_id < node_count; ++node_id) {
        workspace.row_capacities[static_cast<size_t>(node_id)] =
            static_cast<uint64_t>(base.counts[static_cast<size_t>(node_id)]) +
            workspace.offsets[static_cast<size_t>(node_id) + 1] -
            workspace.offsets[static_cast<size_t>(node_id)];
    }
    output.reset_layout(workspace.row_capacities);

#ifdef _OPENMP
#pragma omp parallel num_threads(workers)
#endif
    {
        int worker_id = 0;
#ifdef _OPENMP
        worker_id = omp_get_thread_num();
#endif
        const int source_begin = node_count * worker_id / workers;
        const int source_end = node_count * (worker_id + 1) / workers;
        uint64_t* local_cursors = workspace.worker_cursors.data() +
            static_cast<size_t>(worker_id) * cursor_stride;
        for (int source_id = source_begin; source_id < source_end; ++source_id) {
            const int source_count = proposal_counts[static_cast<size_t>(source_id)];
            if (source_count == 0) continue;
            const RnnRedirect* source_slots = proposal_slots.data() +
                proposal_offsets[static_cast<size_t>(source_id)];
            for (int index = 0; index < source_count; ++index) {
                const RnnRedirect& proposal = source_slots[index];
                if (proposal.target < 0 || proposal.target >= node_count) continue;
                const uint64_t position = local_cursors[proposal.target]++;
                workspace.entries[static_cast<size_t>(position)] = {
                    proposal.distance, rnn_redirect_id(proposal),
                    rnn_redirect_is_new(proposal)};
            }
        }
    }
    const double bucket_sec = bucket_timer.elapsed_seconds();

    Timer merge_timer;
    uint64_t new_edges = 0;
    uint64_t output_edges = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) reduction(+ : new_edges, output_edges)
#endif
    {
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
        for (int node_id = 0; node_id < node_count; ++node_id) {
            const uint64_t incoming_begin = workspace.offsets[static_cast<size_t>(node_id)];
            const uint64_t incoming_end = workspace.offsets[static_cast<size_t>(node_id) + 1];
            const int base_count = base.counts[static_cast<size_t>(node_id)];
            RnnNeighbor* output_row = output.row(node_id);
            int raw_count = 0;
            if (base_count > 0) {
                const RnnNeighbor* base_row = base.row(node_id);
                for (int index = 0; index < base_count; ++index) {
                    if (base_row[index].id != node_id) output_row[raw_count++] = base_row[index];
                }
            }
            for (uint64_t position = incoming_begin; position < incoming_end; ++position) {
                const RnnNeighbor& proposal = workspace.entries[static_cast<size_t>(position)];
                if (proposal.id != node_id) output_row[raw_count++] = proposal;
            }

            if (raw_count > 1) {
                std::sort(output_row, output_row + raw_count,
                    [](const RnnNeighbor& left, const RnnNeighbor& right) {
                        if (left.id != right.id) return left.id < right.id;
                        if (left.is_new != right.is_new) return left.is_new < right.is_new;
                        return left.distance < right.distance;
                    });
            }
            int unique_count = 0;
            for (int read_index = 0; read_index < raw_count; ++read_index) {
                const RnnNeighbor neighbor = output_row[read_index];
                if (unique_count == 0 || output_row[unique_count - 1].id != neighbor.id) {
                    output_row[unique_count++] = neighbor;
                }
            }
            if (unique_count > 1) {
                std::sort(output_row, output_row + unique_count, better_rnn_neighbor);
            }
            const int retained = row_limit > 0
                ? std::min(row_limit, unique_count) : unique_count;
            for (int index = 0; index < retained; ++index) {
                if (output_row[index].is_new != 0) ++new_edges;
            }
            output.counts[static_cast<size_t>(node_id)] = retained;
            output_edges += static_cast<uint64_t>(retained);
        }
    }

    RnnMergeStats stats;
    stats.bucket_sec = bucket_sec;
    stats.merge_sec = merge_timer.elapsed_seconds();
    stats.proposal_count = proposal_count;
    stats.new_edges = new_edges;
    stats.output_edges = output_edges;
    return stats;
}

static bool keep_rnn_reverse_edge(uint64_t sample_key, double sample_ratio) {
    if (sample_ratio >= 1.0) return true;
    if (sample_ratio <= 0.0) return false;
    const long double normalized = static_cast<long double>(mix64(sample_key)) /
        static_cast<long double>(std::numeric_limits<uint64_t>::max());
    return normalized < static_cast<long double>(sample_ratio);
}

struct RnnBatchDistanceResult {
    std::vector<float> distances;
    uint64_t gemm_calls = 0;
    uint64_t gemm_cells = 0;
};

static RnnBatchDistanceResult rnn_pair_distances_blocked(
    const MatrixXfRM& vectors,
    const VectorXf& norms,
    const RnnNeighbor* neighbors,
    int count,
    int block_size
) {
    RnnBatchDistanceResult result;
    if (count <= 0) return result;
    const int tile = std::max(1, block_size);
    result.distances.resize(static_cast<size_t>(count) * static_cast<size_t>(count));
    MatrixXfRM left(tile, vectors.cols());
    MatrixXfRM right(tile, vectors.cols());
    MatrixXfRM product(tile, tile);
    for (int row_begin = 0; row_begin < count; row_begin += tile) {
        const int row_count = std::min(tile, count - row_begin);
        left.setZero();
        for (int row = 0; row < row_count; ++row) {
            left.row(row) = vectors.row(neighbors[row_begin + row].id);
        }
        for (int col_begin = 0; col_begin < count; col_begin += tile) {
            const int col_count = std::min(tile, count - col_begin);
            right.setZero();
            for (int col = 0; col < col_count; ++col) {
                right.row(col) = vectors.row(neighbors[col_begin + col].id);
            }
            product.noalias() = left * right.transpose();
            ++result.gemm_calls;
            result.gemm_cells += static_cast<uint64_t>(tile) * static_cast<uint64_t>(tile);
            for (int row = 0; row < row_count; ++row) {
                const float left_norm = norms(neighbors[row_begin + row].id);
                for (int col = 0; col < col_count; ++col) {
                    const float right_norm = norms(neighbors[col_begin + col].id);
                    result.distances[
                        static_cast<size_t>(row_begin + row) * static_cast<size_t>(count) +
                        static_cast<size_t>(col_begin + col)] = std::max(
                            0.0f, left_norm + right_norm - 2.0f * product(row, col));
                }
            }
        }
    }
    return result;
}

template <class NodeDistanceFn>
static std::vector<std::vector<int>> build_lock_free_rnndescent_graph(
    int node_count,
    int search_degree,
    int initial_degree,
    int pool_capacity,
    int outer_iterations,
    int inner_iterations,
    double reverse_sample,
    uint64_t seed,
    NodeDistanceFn&& node_distance,
    int update_workers,
    JoinPhaseStats* phase_stats,
    const std::string& label,
    int threads,
    const MatrixXfRM* batch_vectors,
    const VectorXf* batch_norms,
    int batch_size
) {
    std::vector<std::vector<int>> result(static_cast<size_t>(node_count));
    if (node_count <= 1 || search_degree <= 0) return result;

    const int capacity = std::min(pool_capacity, node_count - 1);
    const int initial_count = std::min(initial_degree, capacity);
    RnnPoolBuffer current(node_count, initial_count);
    RnnPoolBuffer pruned(node_count);
    RnnPoolBuffer merged(node_count);
    RnnPoolBuffer empty(node_count);
    std::vector<uint64_t> row_capacities(static_cast<size_t>(node_count), 0);
    std::vector<RnnRedirect> proposal_slots(current.entries.size());
    std::vector<int> proposal_counts(static_cast<size_t>(node_count), 0);
    RnnCsrWorkspace workspace(node_count, std::min(update_workers, threads));
    const int previous_eigen_threads = Eigen::nbThreads();
    if (batch_vectors != nullptr && batch_norms != nullptr) Eigen::setNbThreads(1);

    Timer init_timer;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int node_id = 0; node_id < node_count; ++node_id) {
        RnnNeighbor* row = current.row(node_id);
        uint64_t state = mix64(seed ^ (static_cast<uint64_t>(node_id) + 1ULL));
        uint64_t attempt = 0;
        int count = 0;
        while (count < initial_count) {
            state = mix64(state + attempt++);
            const int candidate_id = static_cast<int>(state % static_cast<uint64_t>(node_count));
            if (candidate_id == node_id) continue;
            bool duplicate = false;
            for (int index = 0; index < count; ++index) {
                if (row[index].id == candidate_id) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) continue;
            row[count++] = {
                static_cast<float>(node_distance(node_id, candidate_id)), candidate_id, 1};
        }
        std::sort(row, row + count, better_rnn_neighbor);
        current.counts[static_cast<size_t>(node_id)] = count;
    }
    if (phase_stats != nullptr) {
        phase_stats->distance_engine = batch_vectors != nullptr && batch_norms != nullptr
            ? "gemm" : "scalar";
        phase_stats->rnn_block_size = batch_vectors != nullptr && batch_norms != nullptr
            ? batch_size : 0;
        phase_stats->rnn_init_sec = init_timer.elapsed_seconds();
        phase_stats->rnn_initial_edges =
            static_cast<uint64_t>(node_count) * static_cast<uint64_t>(initial_count);
    }

    for (int outer = 0; outer < outer_iterations; ++outer) {
        for (int inner = 0; inner < inner_iterations; ++inner) {
            for (int node_id = 0; node_id < node_count; ++node_id) {
                row_capacities[static_cast<size_t>(node_id)] =
                    static_cast<uint64_t>(current.counts[static_cast<size_t>(node_id)]);
            }
            pruned.reset_layout(row_capacities);
            proposal_slots.resize(current.entries.size());

            Timer prune_timer;
            uint64_t candidate_count = 0;
            uint64_t distance_evaluations = 0;
            uint64_t redirect_count = 0;
            uint64_t gemm_calls = 0;
            uint64_t gemm_cells = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) reduction(+ : candidate_count, distance_evaluations, redirect_count, gemm_calls, gemm_cells)
#endif
            {
                std::vector<RnnNeighbor> selected;
                std::vector<int> selected_positions;
                selected.reserve(static_cast<size_t>(capacity));
                selected_positions.reserve(static_cast<size_t>(capacity));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
                for (int node_id = 0; node_id < node_count; ++node_id) {
                    selected.clear();
                    selected_positions.clear();
                    const RnnNeighbor* input_row = current.row(node_id);
                    const int input_count = current.counts[static_cast<size_t>(node_id)];
                    RnnBatchDistanceResult batch_distances;
                    if (batch_vectors != nullptr && batch_norms != nullptr &&
                        input_count >= std::max(1, batch_size / 2)) {
                        batch_distances = rnn_pair_distances_blocked(
                            *batch_vectors, *batch_norms, input_row, input_count, batch_size);
                        gemm_calls += batch_distances.gemm_calls;
                        gemm_cells += batch_distances.gemm_cells;
                    }
                    RnnRedirect* redirects = proposal_slots.data() +
                        current.offsets[static_cast<size_t>(node_id)];
                    int local_redirects = 0;
                    candidate_count += static_cast<uint64_t>(input_count);
                    for (int index = 0; index < input_count; ++index) {
                        const RnnNeighbor candidate = input_row[index];
                        bool retained = true;
                        for (size_t selected_index = 0; selected_index < selected.size(); ++selected_index) {
                            const RnnNeighbor& selected_neighbor = selected[selected_index];
                            if (candidate.is_new == 0 && selected_neighbor.is_new == 0) continue;
                            const float pair_distance = batch_distances.distances.empty()
                                ? static_cast<float>(node_distance(candidate.id, selected_neighbor.id))
                                : batch_distances.distances[
                                    static_cast<size_t>(index) * static_cast<size_t>(input_count) +
                                    static_cast<size_t>(selected_positions[selected_index])];
                            ++distance_evaluations;
                            if (pair_distance < candidate.distance) {
                                redirects[local_redirects++] = make_rnn_redirect(
                                    selected_neighbor.id, candidate.id, pair_distance, 1);
                                retained = false;
                                break;
                            }
                        }
                        if (retained) {
                            selected.push_back(candidate);
                            selected_positions.push_back(index);
                        }
                    }

                    RnnNeighbor* output_row = pruned.row(node_id);
                    for (int index = 0; index < static_cast<int>(selected.size()); ++index) {
                        output_row[index] = selected[static_cast<size_t>(index)];
                        output_row[index].is_new = 0;
                    }
                    pruned.counts[static_cast<size_t>(node_id)] = static_cast<int>(selected.size());
                    proposal_counts[static_cast<size_t>(node_id)] = local_redirects;
                    redirect_count += static_cast<uint64_t>(local_redirects);
                }
            }
            const double prune_sec = prune_timer.elapsed_seconds();
            RnnMergeStats merge_stats = merge_rnn_proposals(
                pruned, merged, proposal_slots, current.offsets, proposal_counts,
                workspace, 0, threads);
            current.swap(merged);
            const double update_ratio = static_cast<double>(merge_stats.new_edges) /
                std::max<uint64_t>(1, merge_stats.output_edges);

            std::cerr << "  " << label << " rnn outer " << (outer + 1) << '/'
                      << outer_iterations << " inner " << (inner + 1) << '/'
                      << inner_iterations << " candidates=" << candidate_count
                      << " rng_distances=" << distance_evaluations
                      << " redirects=" << redirect_count
                      << " retained_new=" << merge_stats.new_edges
                      << " update_ratio=" << update_ratio
                      << " prune_sec=" << prune_sec
                      << " bucket_sec=" << merge_stats.bucket_sec
                      << " merge_sec=" << merge_stats.merge_sec << '\n';

            if (phase_stats != nullptr) {
                phase_stats->candidate_sec += prune_sec;
                phase_stats->update_sec += merge_stats.bucket_sec + merge_stats.merge_sec;
                phase_stats->logical_pairs += distance_evaluations;
                phase_stats->rnn_prune_sec += prune_sec;
                phase_stats->rnn_bucket_sec += merge_stats.bucket_sec;
                phase_stats->rnn_merge_sec += merge_stats.merge_sec;
                phase_stats->rnn_candidates += candidate_count;
                phase_stats->rnn_redirects += redirect_count;
                phase_stats->rnn_gemm_calls += gemm_calls;
                phase_stats->rnn_gemm_cells += gemm_cells;
                ++phase_stats->rnn_update_steps;
            }
        }

        if (outer + 1 < outer_iterations && reverse_sample > 0.0) {
            for (int node_id = 0; node_id < node_count; ++node_id) {
                row_capacities[static_cast<size_t>(node_id)] =
                    static_cast<uint64_t>(current.counts[static_cast<size_t>(node_id)]);
            }
            pruned.reset_layout(row_capacities);
            proposal_slots.resize(current.entries.size());

            Timer reverse_timer;
            uint64_t sampled_reverse_edges = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : sampled_reverse_edges)
#endif
            for (int node_id = 0; node_id < node_count; ++node_id) {
                const RnnNeighbor* input_row = current.row(node_id);
                RnnNeighbor* sampled_row = pruned.row(node_id);
                RnnRedirect* reverse_slots = proposal_slots.data() +
                    current.offsets[static_cast<size_t>(node_id)];
                const int count = current.counts[static_cast<size_t>(node_id)];
                int sampled_count = 0;
                for (int index = 0; index < count; ++index) {
                    const RnnNeighbor& neighbor = input_row[index];
                    sampled_row[index] = neighbor;
                    sampled_row[index].is_new = 1;
                    const uint64_t sample_key = seed ^
                        (static_cast<uint64_t>(outer + 1) << 48U) ^
                        (static_cast<uint64_t>(node_id + 1) << 16U) ^
                        static_cast<uint64_t>(neighbor.id + 1);
                    if (keep_rnn_reverse_edge(sample_key, reverse_sample)) {
                        reverse_slots[sampled_count] = make_rnn_redirect(
                            neighbor.id, node_id, neighbor.distance, neighbor.is_new);
                        ++sampled_count;
                    }
                }
                pruned.counts[static_cast<size_t>(node_id)] = count;
                proposal_counts[static_cast<size_t>(node_id)] = sampled_count;
                sampled_reverse_edges += static_cast<uint64_t>(sampled_count);
            }
            const double reverse_sec = reverse_timer.elapsed_seconds();
            RnnMergeStats indegree_merge = merge_rnn_proposals(
                pruned, merged, proposal_slots, current.offsets, proposal_counts,
                workspace, capacity, threads);

            proposal_slots.resize(merged.entries.size());
            Timer transpose_timer;
            uint64_t transpose_edges = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+ : transpose_edges)
#endif
            for (int node_id = 0; node_id < node_count; ++node_id) {
                const RnnNeighbor* input_row = merged.row(node_id);
                RnnRedirect* transpose_slots = proposal_slots.data() +
                    merged.offsets[static_cast<size_t>(node_id)];
                const int count = merged.counts[static_cast<size_t>(node_id)];
                for (int index = 0; index < count; ++index) {
                    const RnnNeighbor& neighbor = input_row[index];
                    transpose_slots[index] = make_rnn_redirect(
                        neighbor.id, node_id, neighbor.distance, neighbor.is_new);
                }
                proposal_counts[static_cast<size_t>(node_id)] = count;
                transpose_edges += static_cast<uint64_t>(count);
            }
            const double transpose_sec = transpose_timer.elapsed_seconds();
            RnnMergeStats outdegree_merge = merge_rnn_proposals(
                empty, current, proposal_slots, merged.offsets, proposal_counts,
                workspace, capacity, threads);

            std::cerr << "  " << label << " rnn reverse " << (outer + 1) << '/'
                      << (outer_iterations - 1)
                      << " sampled=" << sampled_reverse_edges
                      << " indegree_edges=" << indegree_merge.output_edges
                      << " transpose_edges=" << transpose_edges
                      << " output_edges=" << outdegree_merge.output_edges
                      << " generate_sec=" << (reverse_sec + transpose_sec)
                      << " bucket_sec="
                      << (indegree_merge.bucket_sec + outdegree_merge.bucket_sec)
                      << " merge_sec="
                      << (indegree_merge.merge_sec + outdegree_merge.merge_sec) << '\n';
            if (phase_stats != nullptr) {
                phase_stats->reverse_sec += reverse_sec + transpose_sec;
                phase_stats->update_sec += indegree_merge.bucket_sec + indegree_merge.merge_sec +
                    outdegree_merge.bucket_sec + outdegree_merge.merge_sec;
                phase_stats->rnn_reverse_sec += reverse_sec + transpose_sec;
                phase_stats->rnn_bucket_sec +=
                    indegree_merge.bucket_sec + outdegree_merge.bucket_sec;
                phase_stats->rnn_merge_sec +=
                    indegree_merge.merge_sec + outdegree_merge.merge_sec;
                phase_stats->rnn_reverse_proposals += sampled_reverse_edges;
            }
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int node_id = 0; node_id < node_count; ++node_id) {
        const int count = current.counts[static_cast<size_t>(node_id)];
        const RnnNeighbor* row = current.row(node_id);
        auto& output = result[static_cast<size_t>(node_id)];
        output.reserve(static_cast<size_t>(count));
        for (int index = 0; index < count; ++index) output.push_back(row[index].id);
    }
    if (batch_vectors != nullptr && batch_norms != nullptr) {
        Eigen::setNbThreads(previous_eigen_threads);
    }
    return result;
}

template <class NodeDistanceFn>
static std::vector<std::vector<int>> build_nndescent_graph(
    int node_count,
    int max_degree,
    int rounds,
    int join_sample,
    double stop_ratio,
    uint64_t seed,
    NodeDistanceFn&& node_distance,
    const MatrixXfRM* gemm_vectors,
    const VectorXf* gemm_norms,
    DistanceCallCounter* distance_counter,
    bool count_distances,
    int update_workers,
    JoinPhaseStats* phase_stats,
    const std::string& label,
    int threads
) {
    std::vector<std::vector<int>> result(static_cast<size_t>(node_count));
    const int degree = std::min(max_degree, std::max(0, node_count - 1));
    if (node_count <= 1 || degree == 0) return result;

    std::vector<std::vector<JoinNeighbor>> graph(static_cast<size_t>(node_count));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int node_id = 0; node_id < node_count; ++node_id) {
        auto& neighbors = graph[static_cast<size_t>(node_id)];
        neighbors.reserve(static_cast<size_t>(degree));
        uint64_t state = mix64(seed ^ (static_cast<uint64_t>(node_id) + 1ULL));
        uint64_t attempt = 0;
        while (static_cast<int>(neighbors.size()) < degree) {
            state = mix64(state + attempt++);
            const int candidate_id = static_cast<int>(state % static_cast<uint64_t>(node_count));
            if (candidate_id == node_id) continue;
            bool duplicate = false;
            for (const JoinNeighbor& neighbor : neighbors) {
                if (neighbor.id == candidate_id) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) continue;
            neighbors.push_back({node_distance(node_id, candidate_id), candidate_id, true});
        }
        std::sort(neighbors.begin(), neighbors.end(), better_join_neighbor);
    }

    const int csr_workers = std::max(1, std::min({update_workers, threads, node_count}));
    for (int round = 0; round < rounds; ++round) {
        auto snapshot = std::move(graph);
        Timer reverse_timer;
        std::vector<uint64_t> reverse_offsets(static_cast<size_t>(node_count) + 1, 0);
        const size_t reverse_cursor_stride = static_cast<size_t>(node_count);
        std::vector<uint64_t> reverse_worker_cursors(
            static_cast<size_t>(csr_workers) * reverse_cursor_stride, 0);
#ifdef _OPENMP
#pragma omp parallel num_threads(csr_workers)
#endif
        {
            int worker_id = 0;
#ifdef _OPENMP
            worker_id = omp_get_thread_num();
#endif
            const int source_begin = node_count * worker_id / csr_workers;
            const int source_end = node_count * (worker_id + 1) / csr_workers;
            uint64_t* counts = reverse_worker_cursors.data() +
                static_cast<size_t>(worker_id) * reverse_cursor_stride;
            for (int source_id = source_begin; source_id < source_end; ++source_id) {
                for (const JoinNeighbor& neighbor : snapshot[static_cast<size_t>(source_id)]) {
                    ++counts[neighbor.id];
                }
            }
        }
        uint64_t reverse_entry_count = 0;
        for (int node_id = 0; node_id < node_count; ++node_id) {
            reverse_offsets[static_cast<size_t>(node_id)] = reverse_entry_count;
            for (int worker_id = 0; worker_id < csr_workers; ++worker_id) {
                uint64_t& count_or_cursor = reverse_worker_cursors[
                    static_cast<size_t>(worker_id) * reverse_cursor_stride +
                    static_cast<size_t>(node_id)];
                const uint64_t count = count_or_cursor;
                count_or_cursor = reverse_entry_count;
                reverse_entry_count += count;
            }
        }
        reverse_offsets[static_cast<size_t>(node_count)] = reverse_entry_count;
        std::vector<JoinCandidate> reverse_entries(static_cast<size_t>(reverse_entry_count));
#ifdef _OPENMP
#pragma omp parallel num_threads(csr_workers)
#endif
        {
            int worker_id = 0;
#ifdef _OPENMP
            worker_id = omp_get_thread_num();
#endif
            const int source_begin = node_count * worker_id / csr_workers;
            const int source_end = node_count * (worker_id + 1) / csr_workers;
            uint64_t* cursors = reverse_worker_cursors.data() +
                static_cast<size_t>(worker_id) * reverse_cursor_stride;
            for (int source_id = source_begin; source_id < source_end; ++source_id) {
                for (const JoinNeighbor& neighbor : snapshot[static_cast<size_t>(source_id)]) {
                    const uint64_t position = cursors[neighbor.id]++;
                    reverse_entries[static_cast<size_t>(position)] = {source_id, neighbor.is_new};
                }
            }
        }
        std::vector<uint64_t>().swap(reverse_worker_cursors);
        const double round_reverse_sec = reverse_timer.elapsed_seconds();

        Timer candidate_timer;
        std::vector<int> new_counts(static_cast<size_t>(node_count), 0);
        std::vector<int> old_counts(static_cast<size_t>(node_count), 0);
        const size_t selected_capacity = static_cast<size_t>(node_count) * static_cast<size_t>(join_sample);
        std::vector<int> selected_new(selected_capacity, -1);
        std::vector<int> selected_old(selected_capacity, -1);
        std::vector<uint64_t> pair_offsets(static_cast<size_t>(node_count) + 1, 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads)
#endif
        for (int pivot_id = 0; pivot_id < node_count; ++pivot_id) {
            std::vector<JoinCandidate> pool;
            const auto& outgoing = snapshot[static_cast<size_t>(pivot_id)];
            const uint64_t incoming_begin = reverse_offsets[static_cast<size_t>(pivot_id)];
            const uint64_t incoming_end = reverse_offsets[static_cast<size_t>(pivot_id) + 1];
            pool.reserve(outgoing.size() + static_cast<size_t>(incoming_end - incoming_begin));
            for (const JoinNeighbor& neighbor : outgoing) {
                pool.push_back({neighbor.id, neighbor.is_new});
            }
            for (uint64_t position = incoming_begin; position < incoming_end; ++position) {
                pool.push_back(reverse_entries[static_cast<size_t>(position)]);
            }
            std::sort(pool.begin(), pool.end(), [](const JoinCandidate& left, const JoinCandidate& right) {
                return left.id < right.id;
            });

            std::vector<int> new_ids;
            std::vector<int> old_ids;
            for (size_t index = 0; index < pool.size();) {
                const int candidate_id = pool[index].id;
                bool is_new = false;
                while (index < pool.size() && pool[index].id == candidate_id) {
                    is_new = is_new || pool[index].is_new;
                    ++index;
                }
                if (candidate_id == pivot_id) continue;
                (is_new ? new_ids : old_ids).push_back(candidate_id);
            }

            const uint64_t sample_key = mix64(seed ^
                (static_cast<uint64_t>(round + 1) << 48U) ^ static_cast<uint64_t>(pivot_id));
            deterministic_sample(new_ids, join_sample, sample_key ^ 0x51ed2705ULL);
            deterministic_sample(old_ids, join_sample, sample_key ^ 0xa24baed4ULL);
            new_counts[static_cast<size_t>(pivot_id)] = static_cast<int>(new_ids.size());
            old_counts[static_cast<size_t>(pivot_id)] = static_cast<int>(old_ids.size());
            const size_t selected_base = static_cast<size_t>(pivot_id) * static_cast<size_t>(join_sample);
            std::copy(new_ids.begin(), new_ids.end(), selected_new.begin() + selected_base);
            std::copy(old_ids.begin(), old_ids.end(), selected_old.begin() + selected_base);
            const uint64_t new_count = static_cast<uint64_t>(new_ids.size());
            const uint64_t old_count = static_cast<uint64_t>(old_ids.size());
            pair_offsets[static_cast<size_t>(pivot_id) + 1] =
                new_count * (new_count - 1) / 2 + new_count * old_count;
        }
        for (int pivot_id = 0; pivot_id < node_count; ++pivot_id) {
            pair_offsets[static_cast<size_t>(pivot_id) + 1] +=
                pair_offsets[static_cast<size_t>(pivot_id)];
        }
        const uint64_t round_pair_count = pair_offsets.back();
        std::vector<JoinScoredPair> scored_pairs(static_cast<size_t>(round_pair_count));
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int pivot_id = 0; pivot_id < node_count; ++pivot_id) {
            const int new_count = new_counts[static_cast<size_t>(pivot_id)];
            const int old_count = old_counts[static_cast<size_t>(pivot_id)];
            const size_t selected_base = static_cast<size_t>(pivot_id) * static_cast<size_t>(join_sample);
            uint64_t position = pair_offsets[static_cast<size_t>(pivot_id)];
            for (int left = 0; left < new_count; ++left) {
                const int left_id = selected_new[selected_base + static_cast<size_t>(left)];
                for (int right = left + 1; right < new_count; ++right) {
                    scored_pairs[static_cast<size_t>(position++)] = {
                        left_id, selected_new[selected_base + static_cast<size_t>(right)], 0.0f};
                }
                for (int right = 0; right < old_count; ++right) {
                    scored_pairs[static_cast<size_t>(position++)] = {
                        left_id, selected_old[selected_base + static_cast<size_t>(right)], 0.0f};
                }
            }
        }
        const double round_candidate_sec = candidate_timer.elapsed_seconds();

        Timer distance_timer;
        uint64_t round_gemm_calls = 0;
        uint64_t round_gemm_cells = 0;
        const bool use_gemm = gemm_vectors != nullptr && gemm_norms != nullptr;
        if (use_gemm) {
            const int distance_dim = static_cast<int>(gemm_vectors->cols());
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) reduction(+ : round_gemm_calls, round_gemm_cells)
#endif
            {
                std::vector<float> left_buffer(
                    static_cast<size_t>(join_sample) * static_cast<size_t>(distance_dim));
                std::vector<float> right_buffer(
                    static_cast<size_t>(2 * join_sample) * static_cast<size_t>(distance_dim));
                std::vector<float> product_buffer(
                    static_cast<size_t>(join_sample) * static_cast<size_t>(2 * join_sample));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
                for (int pivot_id = 0; pivot_id < node_count; ++pivot_id) {
                    const int new_count = new_counts[static_cast<size_t>(pivot_id)];
                    const int old_count = old_counts[static_cast<size_t>(pivot_id)];
                    const int all_count = new_count + old_count;
                    if (new_count == 0 || all_count == 0) continue;
                    const size_t selected_base =
                        static_cast<size_t>(pivot_id) * static_cast<size_t>(join_sample);
                    for (int row = 0; row < new_count; ++row) {
                        const int node_id = selected_new[selected_base + static_cast<size_t>(row)];
                        std::memcpy(
                            left_buffer.data() + static_cast<size_t>(row) * distance_dim,
                            gemm_vectors->row(node_id).data(),
                            static_cast<size_t>(distance_dim) * sizeof(float));
                        std::memcpy(
                            right_buffer.data() + static_cast<size_t>(row) * distance_dim,
                            gemm_vectors->row(node_id).data(),
                            static_cast<size_t>(distance_dim) * sizeof(float));
                    }
                    for (int row = 0; row < old_count; ++row) {
                        const int node_id = selected_old[selected_base + static_cast<size_t>(row)];
                        std::memcpy(
                            right_buffer.data() + static_cast<size_t>(new_count + row) * distance_dim,
                            gemm_vectors->row(node_id).data(),
                            static_cast<size_t>(distance_dim) * sizeof(float));
                    }
                    fq_rowmajor_abt(new_count, all_count, distance_dim,
                        left_buffer.data(), right_buffer.data(), product_buffer.data());
                    ++round_gemm_calls;
                    round_gemm_cells += static_cast<uint64_t>(new_count) * static_cast<uint64_t>(all_count);

                    uint64_t position = pair_offsets[static_cast<size_t>(pivot_id)];
                    for (int left = 0; left < new_count; ++left) {
                        const int left_id = selected_new[selected_base + static_cast<size_t>(left)];
                        for (int right = left + 1; right < new_count; ++right) {
                            const int right_id = selected_new[selected_base + static_cast<size_t>(right)];
                            const float inner_product =
                                product_buffer[static_cast<size_t>(left) * all_count + right];
                            scored_pairs[static_cast<size_t>(position++)].distance = std::max(
                                0.0f, (*gemm_norms)(left_id) + (*gemm_norms)(right_id) - 2.0f * inner_product);
                        }
                        for (int right = 0; right < old_count; ++right) {
                            const int right_id = selected_old[selected_base + static_cast<size_t>(right)];
                            const float inner_product = product_buffer[
                                static_cast<size_t>(left) * all_count + new_count + right];
                            scored_pairs[static_cast<size_t>(position++)].distance = std::max(
                                0.0f, (*gemm_norms)(left_id) + (*gemm_norms)(right_id) - 2.0f * inner_product);
                        }
                    }
                }
            }
            if (count_distances && distance_counter != nullptr) {
                distance_counter->add(round_pair_count);
            }
        } else {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
            for (int64_t pair_index = 0; pair_index < static_cast<int64_t>(round_pair_count); ++pair_index) {
                JoinScoredPair& pair = scored_pairs[static_cast<size_t>(pair_index)];
                pair.distance = static_cast<float>(node_distance(pair.left, pair.right));
            }
        }
        const double round_distance_sec = distance_timer.elapsed_seconds();

        Timer update_timer;
        const int bucket_workers = csr_workers;
        const size_t cursor_stride = static_cast<size_t>(node_count);
        std::vector<uint64_t> local_cursors(
            static_cast<size_t>(bucket_workers) * cursor_stride, 0);
#ifdef _OPENMP
#pragma omp parallel num_threads(bucket_workers)
#endif
        {
            int worker_id = 0;
#ifdef _OPENMP
            worker_id = omp_get_thread_num();
#endif
            const uint64_t begin = round_pair_count * static_cast<uint64_t>(worker_id) /
                static_cast<uint64_t>(bucket_workers);
            const uint64_t end = round_pair_count * static_cast<uint64_t>(worker_id + 1) /
                static_cast<uint64_t>(bucket_workers);
            uint64_t* counts = local_cursors.data() + static_cast<size_t>(worker_id) * cursor_stride;
            for (uint64_t pair_index = begin; pair_index < end; ++pair_index) {
                const JoinScoredPair& pair = scored_pairs[static_cast<size_t>(pair_index)];
                ++counts[pair.left];
                ++counts[pair.right];
            }
        }
        std::vector<uint64_t> proposal_offsets(static_cast<size_t>(node_count) + 1, 0);
        uint64_t directed_proposal_count = 0;
        for (int node_id = 0; node_id < node_count; ++node_id) {
            proposal_offsets[static_cast<size_t>(node_id)] = directed_proposal_count;
            for (int worker_id = 0; worker_id < bucket_workers; ++worker_id) {
                uint64_t& count_or_cursor = local_cursors[
                    static_cast<size_t>(worker_id) * cursor_stride + static_cast<size_t>(node_id)];
                const uint64_t count = count_or_cursor;
                count_or_cursor = directed_proposal_count;
                directed_proposal_count += count;
            }
        }
        proposal_offsets[static_cast<size_t>(node_count)] = directed_proposal_count;
        std::vector<JoinProposal> proposals(static_cast<size_t>(directed_proposal_count));
#ifdef _OPENMP
#pragma omp parallel num_threads(bucket_workers)
#endif
        {
            int worker_id = 0;
#ifdef _OPENMP
            worker_id = omp_get_thread_num();
#endif
            const uint64_t begin = round_pair_count * static_cast<uint64_t>(worker_id) /
                static_cast<uint64_t>(bucket_workers);
            const uint64_t end = round_pair_count * static_cast<uint64_t>(worker_id + 1) /
                static_cast<uint64_t>(bucket_workers);
            uint64_t* cursors = local_cursors.data() + static_cast<size_t>(worker_id) * cursor_stride;
            for (uint64_t pair_index = begin; pair_index < end; ++pair_index) {
                const JoinScoredPair& pair = scored_pairs[static_cast<size_t>(pair_index)];
                proposals[static_cast<size_t>(cursors[pair.left]++)] = {pair.right, pair.distance};
                proposals[static_cast<size_t>(cursors[pair.right]++)] = {pair.left, pair.distance};
            }
        }
        std::vector<uint64_t>().swap(local_cursors);

        std::vector<std::vector<JoinNeighbor>> next(static_cast<size_t>(node_count));
        uint64_t directed_updates = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads) reduction(+ : directed_updates)
#endif
        for (int node_id = 0; node_id < node_count; ++node_id) {
            const uint64_t proposal_begin = proposal_offsets[static_cast<size_t>(node_id)];
            const uint64_t proposal_end = proposal_offsets[static_cast<size_t>(node_id) + 1];
            std::vector<JoinNeighbor> merged;
            merged.reserve(snapshot[static_cast<size_t>(node_id)].size() +
                static_cast<size_t>(proposal_end - proposal_begin));
            for (const JoinNeighbor& neighbor : snapshot[static_cast<size_t>(node_id)]) {
                merged.push_back({neighbor.distance, neighbor.id, false});
            }
            for (uint64_t position = proposal_begin; position < proposal_end; ++position) {
                const JoinProposal& proposal = proposals[static_cast<size_t>(position)];
                merged.push_back({proposal.distance, proposal.id, true});
            }
            std::sort(merged.begin(), merged.end(), [](const JoinNeighbor& left, const JoinNeighbor& right) {
                if (left.id != right.id) return left.id < right.id;
                if (left.is_new != right.is_new) return !left.is_new;
                return better_join_neighbor(left, right);
            });
            std::vector<JoinNeighbor> deduplicated;
            deduplicated.reserve(merged.size());
            for (size_t index = 0; index < merged.size();) {
                deduplicated.push_back(merged[index]);
                const int neighbor_id = merged[index].id;
                do {
                    ++index;
                } while (index < merged.size() && merged[index].id == neighbor_id);
            }
            std::sort(deduplicated.begin(), deduplicated.end(), better_join_neighbor);
            if (static_cast<int>(deduplicated.size()) > degree) {
                deduplicated.resize(static_cast<size_t>(degree));
            }
            for (const JoinNeighbor& neighbor : deduplicated) {
                if (neighbor.is_new) ++directed_updates;
            }
            next[static_cast<size_t>(node_id)] = std::move(deduplicated);
        }
        const double round_update_sec = update_timer.elapsed_seconds();
        graph = std::move(next);
        const double update_ratio = static_cast<double>(directed_updates) /
            static_cast<double>(static_cast<uint64_t>(node_count) * static_cast<uint64_t>(degree));
        std::cerr << "  " << label << " join round " << (round + 1) << '/' << rounds
                  << " pairs=" << round_pair_count
                  << " gemm_calls=" << round_gemm_calls
                  << " gemm_cells=" << round_gemm_cells
                  << " directed_updates=" << directed_updates
                  << " update_ratio=" << update_ratio
                  << " reverse_sec=" << round_reverse_sec
                  << " candidate_sec=" << round_candidate_sec
                  << " distance_sec=" << round_distance_sec
                  << " update_sec=" << round_update_sec << '\n';
        if (phase_stats != nullptr) {
            phase_stats->reverse_sec += round_reverse_sec;
            phase_stats->candidate_sec += round_candidate_sec;
            phase_stats->distance_sec += round_distance_sec;
            phase_stats->update_sec += round_update_sec;
            phase_stats->logical_pairs += round_pair_count;
            phase_stats->gemm_calls += round_gemm_calls;
            phase_stats->gemm_cells += round_gemm_cells;
        }
        if (stop_ratio > 0.0 && update_ratio < stop_ratio) break;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int node_id = 0; node_id < node_count; ++node_id) {
        auto& output = result[static_cast<size_t>(node_id)];
        output.reserve(static_cast<size_t>(degree));
        for (const JoinNeighbor& neighbor : graph[static_cast<size_t>(node_id)]) {
            output.push_back(neighbor.id);
        }
    }
    return result;
}

struct SampledKnnTruth {
    std::vector<int> node_ids;
    std::vector<std::vector<int>> neighbors;
};

static SampledKnnTruth compute_sampled_knn_truth(
    const MatrixXfRM& database,
    const VectorXf& database_norms,
    int top_k,
    int requested_samples,
    int threads
) {
    (void)database_norms; // GT uses double coordinate differences, with ID ties.
    const int node_count = static_cast<int>(database.rows());
    const int sample_count = std::min(std::max(0, requested_samples), node_count);
    const int effective_k = std::min(top_k, std::max(0, node_count - 1));
    SampledKnnTruth truth;
    truth.node_ids.resize(static_cast<size_t>(sample_count));
    truth.neighbors.resize(static_cast<size_t>(sample_count));
    if (sample_count == 0 || effective_k == 0) return truth;

    for (int sample_id = 0; sample_id < sample_count; ++sample_id) {
        truth.node_ids[static_cast<size_t>(sample_id)] = static_cast<int>(
            (static_cast<int64_t>(2 * sample_id + 1) * node_count) /
            static_cast<int64_t>(2 * sample_count));
    }
    const int quality_threads = std::max(1, std::min(threads, sample_count));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(quality_threads)
#endif
    for (int sample_id = 0; sample_id < sample_count; ++sample_id) {
        const int node_id = truth.node_ids[static_cast<size_t>(sample_id)];
        std::priority_queue<std::pair<double,int>> best;
        for (int candidate_id = 0; candidate_id < node_count; ++candidate_id) {
            if(candidate_id == node_id) continue;
            auto candidate=std::make_pair(prep::exact_l2(database,node_id,database,candidate_id),candidate_id);
            if(best.size()<size_t(effective_k))best.push(candidate);
            else if(candidate<best.top()){best.pop();best.push(candidate);}
        }
        std::vector<std::pair<double,int>> scored;
        while(!best.empty()){scored.push_back(best.top());best.pop();}
        std::reverse(scored.begin(),scored.end());
        auto& output = truth.neighbors[static_cast<size_t>(sample_id)];
        output.reserve(static_cast<size_t>(effective_k));
        for (int rank = 0; rank < effective_k; ++rank) {
            output.push_back(scored[static_cast<size_t>(rank)].second);
        }
    }
    return truth;
}

static double sampled_knn_recall(
    const std::vector<std::vector<int>>& graph,
    const SampledKnnTruth& truth,
    int neighbor_limit
) {
    if (truth.node_ids.empty()) return 0.0;
    double recall_sum = 0.0;
    for (size_t sample_id = 0; sample_id < truth.node_ids.size(); ++sample_id) {
        const auto& expected = truth.neighbors[sample_id];
        std::unordered_set<int> expected_set(expected.begin(), expected.end());
        int hits = 0;
        const auto& adjacency = graph[static_cast<size_t>(truth.node_ids[sample_id])];
        const size_t visible_neighbors = neighbor_limit > 0
            ? std::min(adjacency.size(), static_cast<size_t>(neighbor_limit))
            : adjacency.size();
        for (size_t index = 0; index < visible_neighbors; ++index) {
            const int neighbor = adjacency[index];
            if (expected_set.count(neighbor)) ++hits;
        }
        recall_sum += static_cast<double>(hits) / std::max<size_t>(1, expected.size());
    }
    return recall_sum / static_cast<double>(truth.node_ids.size());
}

static std::vector<std::vector<int>> compute_truth_topk(
    const MatrixXfRM& database,
    const MatrixXfRM& queries,
    int top_k
) {
    return prep::exact_truth(database, queries, std::min(top_k, int(database.rows())));
}

template <class QueryDistanceFn>
static GraphSearchMetrics evaluate_graph_search(
    const std::vector<std::vector<int>>& graph,
    const std::vector<std::vector<int>>& truth_topk,
    int ef_search,
    int top_k,
    int neighbor_limit,
    QueryDistanceFn&& query_distance
) {
    const int query_count = static_cast<int>(truth_topk.size());
    const int effective_k = std::min(top_k, static_cast<int>(truth_topk[0].size()));
    double top1_hits = 0.0;
    double recall_sum = 0.0;
    uint64_t distance_calls = 0;
    SearchScratch scratch;
    for (int query_id = 0; query_id < query_count; ++query_id) {
        auto candidates = search_graph_with_scratch(
            graph, 0, std::max(ef_search, effective_k), static_cast<int>(graph.size()),
            neighbor_limit,
            [&](int node_id) {
                ++distance_calls;
                return query_distance(query_id, node_id);
            },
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
    GraphSearchMetrics metrics;
    metrics.recall.top1_hit_rate = static_cast<float>(top1_hits / query_count);
    metrics.recall.overlap_recall = static_cast<float>(recall_sum / query_count);
    metrics.distance_calls = distance_calls;
    metrics.avg_distance_calls = static_cast<double>(distance_calls) / std::max(1, query_count);
    return metrics;
}

struct TimedGraphSearch {
    GraphSearchMetrics metrics;
    double median_sec = 0.0;
};

template <class QueryDistanceFn>
static TimedGraphSearch benchmark_graph_search(
    const std::vector<std::vector<int>>& graph,
    const std::vector<std::vector<int>>& truth_topk,
    int ef_search,
    int top_k,
    int warmup,
    int repeats,
    int neighbor_limit,
    QueryDistanceFn&& query_distance
) {
    for (int repeat = 0; repeat < warmup; ++repeat) {
        (void)evaluate_graph_search(
            graph, truth_topk, ef_search, top_k, neighbor_limit, query_distance);
    }
    std::vector<double> elapsed;
    elapsed.reserve(static_cast<size_t>(repeats));
    TimedGraphSearch result;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        Timer timer;
        result.metrics = evaluate_graph_search(
            graph, truth_topk, ef_search, top_k, neighbor_limit, query_distance);
        elapsed.push_back(timer.elapsed_seconds());
    }
    std::sort(elapsed.begin(), elapsed.end());
    result.median_sec = elapsed[elapsed.size() / 2];
    return result;
}

template <class EncodeFn>
static auto benchmark_encoding(int warmup, int repeats, EncodeFn&& encode) {
    using Code = decltype(encode());
    for (int repeat = 0; repeat < warmup; ++repeat) (void)encode();
    std::vector<double> elapsed;
    elapsed.reserve(static_cast<size_t>(repeats));
    Code code;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        Timer timer;
        code = encode();
        elapsed.push_back(timer.elapsed_seconds());
    }
    std::sort(elapsed.begin(), elapsed.end());
    return std::pair<Code, double>{std::move(code), elapsed[elapsed.size() / 2]};
}

static double graph_overlap(
    const std::vector<std::vector<int>>& reference_graph,
    const std::vector<std::vector<int>>& test_graph,
    int max_degree
) {
    double overlap_sum = 0.0;
    for (size_t node_id = 0; node_id < reference_graph.size(); ++node_id) {
        const size_t reference_count = std::min(
            reference_graph[node_id].size(), static_cast<size_t>(std::max(0, max_degree)));
        std::unordered_set<int> reference(
            reference_graph[node_id].begin(), reference_graph[node_id].begin() + reference_count);
        int hit_count = 0;
        const size_t test_count = std::min(
            test_graph[node_id].size(), static_cast<size_t>(std::max(0, max_degree)));
        for (size_t index = 0; index < test_count; ++index) {
            const int neighbor = test_graph[node_id][index];
            if (reference.count(neighbor)) ++hit_count;
        }
        overlap_sum += static_cast<double>(hit_count) / std::max(1, max_degree);
    }
    return overlap_sum / static_cast<double>(reference_graph.size());
}

static VectorXf row_squared_norms_parallel(const MatrixXfRM& matrix, int threads) {
    VectorXf norms(matrix.rows());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int row = 0; row < matrix.rows(); ++row) {
        norms(row) = matrix.row(row).squaredNorm();
    }
    return norms;
}

static MatrixXfRM frequant_symbols_as_float(const FreQuantCode& code, int threads) {
    MatrixXfRM symbols(code.rows(), code.cols());
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (int row = 0; row < code.rows(); ++row) {
        if (code.bits == 4 && code.packed4.rows() > 0) {
            const uint8_t* packed = code.packed4.row_data(row);
            for (int col = 0; col < code.cols(); ++col) {
                symbols(row, col) = static_cast<float>(unpack_nibble(packed, col));
            }
        } else {
            for (int col = 0; col < code.cols(); ++col) {
                symbols(row, col) = static_cast<float>(code.value(row, col));
            }
        }
    }
    return symbols;
}

#include "rnn_from_codes.hpp"

static int run_graph_builder(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    if (args.dataset_prefix.empty()) {
        std::cerr << "Usage: " << argv[0]
                  << " --dataset-prefix PREFIX --csv-out FILE [--graph-out-prefix PREFIX]"
                  << " [--build-style insertion|rnndescent] [--threads N]\n";
        return 1;
    }
    if (args.threads < 1 || args.max_base < 0 || args.max_query < 0 || args.s < 0) {
        throw std::runtime_error("Invalid thread, row, or projection count");
    }
    if (args.build_style != "insertion" &&
        args.build_style != "nndescent" &&
        args.build_style != "rnndescent") {
        throw std::runtime_error("--build-style must be insertion, nndescent, or rnndescent");
    }
    if (args.join_rounds < 1 || args.join_sample < 1 || args.join_stop_ratio < 0.0) {
        throw std::runtime_error("join rounds/sample must be positive and stop ratio must be non-negative");
    }
    if (args.join_distance_engine != "auto" &&
        args.join_distance_engine != "scalar" &&
        args.join_distance_engine != "gemm") {
        throw std::runtime_error("--join-distance-engine must be auto, scalar, or gemm");
    }
    if (args.join_update_workers < 1) {
        throw std::runtime_error("--join-update-workers must be positive");
    }
    if (args.rnn_s < 1 || args.rnn_r < 1 || args.rnn_s > args.rnn_r ||
        args.rnn_t1 < 1 || args.rnn_t2 < 1 || args.rnn_block_size < 1) {
        throw std::runtime_error("RNN-Descent requires 0 < S <= R and positive T1/T2");
    }
    if (args.rnn_reverse_sample < 0.0 || args.rnn_reverse_sample > 1.0) {
        throw std::runtime_error("--rnn-reverse-sample must be in [0, 1]");
    }
    if (args.graph_quality_samples < 0) {
        throw std::runtime_error("--graph-quality-samples must be non-negative");
    }
    if (args.search_distance != "fp32" && args.search_distance != "native" && args.search_distance != "both") {
        throw std::runtime_error("--search-distance must be fp32, native, or both");
    }
    if (args.search_warmup < 0 || args.search_repeats < 1) {
        throw std::runtime_error("--search-warmup must be non-negative and --search-repeats must be positive");
    }
#ifdef _OPENMP
    omp_set_num_threads(args.threads);
#endif
    fq_set_blas_threads(1);
    Eigen::setNbThreads(args.threads);

    DatasetBundle dataset = load_fbin_dataset(
        args.dataset_prefix, args.dataset_prefix, args.max_base, args.max_query, 0);
    prep::require_new_file(args.csv_out);
    if (!args.graph_out_prefix.empty()) {
        for (const auto& method : {"fp32", "frequant", "sq4", "pq4"})
            prep::require_new_file(args.graph_out_prefix + "_" + method + ".graph.bin");
    }
    MatrixXfRM fit_data = prep::fit_from_active_base(dataset.db,args.csv_out+".fit_base_ids.txt");
    MatrixXfRM database = std::move(dataset.db);
    MatrixXfRM queries = std::move(dataset.queries);
    const int node_count = static_cast<int>(database.rows());
    const int dim = static_cast<int>(database.cols());
    VectorXf database_norms = row_squared_norms(database);
    VectorXf query_norms = row_squared_norms(queries);

    FreQuantConfig config;
    if (args.s == 0) args.s = dim;
    config.s = args.s;
    config.B = args.B;
    config.p_tau = args.p_tau;
    config.seed = static_cast<uint32_t>(args.seed);
    Timer frequant_fit_timer;
    FreQuantCpu quantizer(dim, config, args.is_ortho);
    quantizer.fit(fit_data);
    double frequant_fit_sec = frequant_fit_timer.elapsed_seconds();
    Timer frequant_database_encode_timer;
    FreQuantCode database_code = quantizer.encode(database, args.B == 4);
    double frequant_database_encode_sec = frequant_database_encode_timer.elapsed_seconds();
    auto [query_code, frequant_query_encode_sec] = benchmark_encoding(
        args.search_warmup, args.search_repeats,
        [&]() { return quantizer.encode(queries, args.B == 4); });

    std::optional<SQ4Cpu> sq4_quantizer;
    SQ4Code sq4_database_code;
    SQ4Code sq4_query_code;
    double sq4_fit_sec = 0.0;
    double sq4_database_encode_sec = 0.0;
    double sq4_query_encode_sec = 0.0;
    if (args.include_sq4) {
        sq4_quantizer.emplace(dim);
        Timer sq_fit_timer;
        sq4_quantizer->fit(fit_data);
        sq4_fit_sec = sq_fit_timer.elapsed_seconds();
        Timer sq_database_encode_timer;
        sq4_database_code = sq4_quantizer->encode(database);
        sq4_database_encode_sec = sq_database_encode_timer.elapsed_seconds();
        auto measured = benchmark_encoding(
            args.search_warmup, args.search_repeats,
            [&]() { return sq4_quantizer->encode(queries); });
        sq4_query_code = std::move(measured.first);
        sq4_query_encode_sec = measured.second;
    }

    int pq_m = args.pq_m > 0 ? args.pq_m : default_pq4_subspaces(dim);
    while (pq_m > 1 && dim % pq_m != 0) --pq_m;
    std::optional<PQ4Cpu> pq4_quantizer;
    PQ4Code pq4_database_code;
    PQ4Code pq4_query_code;
    double pq4_fit_sec = 0.0;
    double pq4_database_encode_sec = 0.0;
    double pq4_query_encode_sec = 0.0;
    if (args.include_pq4) {
        pq4_quantizer.emplace(dim, pq_m, static_cast<uint32_t>(args.seed), args.pq_train_samples, args.pq_iters);
        Timer pq_fit_timer;
        pq4_quantizer->fit(fit_data);
        pq4_fit_sec = pq_fit_timer.elapsed_seconds();
        Timer pq_database_encode_timer;
        pq4_database_code = pq4_quantizer->encode(database);
        pq4_database_encode_sec = pq_database_encode_timer.elapsed_seconds();
        auto measured = benchmark_encoding(
            args.search_warmup, args.search_repeats,
            [&]() { return pq4_quantizer->encode(queries); });
        pq4_query_code = std::move(measured.first);
        pq4_query_encode_sec = measured.second;
    }

    DistanceCallCounter fp32_build_dist_calls(args.threads);
    DistanceCallCounter frequant_build_dist_calls(args.threads);
    DistanceCallCounter sq4_build_dist_calls(args.threads);
    DistanceCallCounter pq4_build_dist_calls(args.threads);

    auto fp32_node_distance = [&](int left_id, int right_id) {
        if (args.count_build_distances) fp32_build_dist_calls.increment();
        return double((database.row(left_id)-database.row(right_id)).squaredNorm());
        };
    auto frequant_node_distance = [&](int left_id, int right_id) {
        if (args.count_build_distances) frequant_build_dist_calls.increment();
        return static_cast<double>(FreQuantCpu::rank_score(database_code, left_id, database_code, right_id));
        };

    std::cout << "FreQuant controlled graph runner\n"
        << "  dataset_prefix=" << args.dataset_prefix << '\n'
        << "  db=" << node_count << " queries=" << queries.rows()
        << " dim=" << dim << " M=" << args.M
        << " build_style=" << args.build_style
        << " efC=" << args.efC
        << " join_rounds=" << args.join_rounds
        << " join_sample=" << args.join_sample
        << " join_stop_ratio=" << args.join_stop_ratio
        << " join_distance_engine=" << args.join_distance_engine
        << " join_update_workers=" << args.join_update_workers
        << " rnn_S=" << args.rnn_s
        << " rnn_R=" << args.rnn_r
        << " rnn_T1=" << args.rnn_t1
        << " rnn_T2=" << args.rnn_t2
        << " rnn_block_size=" << args.rnn_block_size
        << " rnn_reverse_sample=" << args.rnn_reverse_sample
        << " graph_quality_samples=" << args.graph_quality_samples
        << " s=" << args.s << " B=" << args.B
        << " projection=" << (args.is_ortho ? "ortho" : "random")
        << " parallel_build=" << (args.parallel_build && args.threads > 1 ? "true" : "false")
        << " build_only=" << (args.build_only ? "true" : "false")
        << " threads=" << args.threads
        << " search_distance=" << args.search_distance
        << " search_warmup=" << args.search_warmup
        << " search_repeats=" << args.search_repeats
        << " include_sq4=" << (args.include_sq4 ? "true" : "false")
        << " include_pq4=" << (args.include_pq4 ? "true" : "false")
        << " pq_m=" << pq_m << '\n'
        << std::flush;

    auto join_uses_gemm = [&](const std::string& label) {
        if (args.join_distance_engine == "gemm") return true;
        if (args.join_distance_engine == "scalar") return false;
        return label != "frequant";
    };

    auto build_graph = [&](auto&& distance, const std::string& label,
                           const MatrixXfRM* join_vectors, const VectorXf* join_norms,
                           DistanceCallCounter* distance_counter, JoinPhaseStats* phase_stats) {
        if (args.build_style == "rnndescent") {
            const bool use_rnn_gemm = args.join_distance_engine == "gemm";
            phase_stats->distance_engine = use_rnn_gemm && join_vectors != nullptr && join_norms != nullptr
                ? "gemm" : "scalar";
            return build_lock_free_rnndescent_graph(
                node_count, args.M, args.rnn_s, args.rnn_r,
                args.rnn_t1, args.rnn_t2, args.rnn_reverse_sample,
                static_cast<uint64_t>(args.seed),
                std::forward<decltype(distance)>(distance),
                args.join_update_workers, phase_stats, label, args.threads,
                use_rnn_gemm ? join_vectors : nullptr,
                use_rnn_gemm ? join_norms : nullptr,
                args.rnn_block_size);
        }
        if (args.build_style == "nndescent") {
            const bool use_gemm = join_uses_gemm(label);
            if (use_gemm && (join_vectors == nullptr || join_norms == nullptr)) {
                throw std::runtime_error("GEMM join requested without a matrix distance representation");
            }
            phase_stats->distance_engine = use_gemm ? "gemm" : "scalar";
            return build_nndescent_graph(
                node_count, args.M, args.join_rounds, args.join_sample,
                args.join_stop_ratio, static_cast<uint64_t>(args.seed),
                std::forward<decltype(distance)>(distance),
                use_gemm ? join_vectors : nullptr,
                use_gemm ? join_norms : nullptr,
                distance_counter, args.count_build_distances,
                args.join_update_workers, phase_stats, label, args.threads);
        }
        return (args.parallel_build && args.threads > 1)
            ? build_insertion_graph_parallel(
                node_count, args.M, args.efC,
                std::forward<decltype(distance)>(distance), label, args.threads)
            : build_insertion_graph(
                node_count, args.M, args.efC,
                std::forward<decltype(distance)>(distance), label);
    };

    JoinPhaseStats fp32_join_stats;
    JoinPhaseStats frequant_join_stats;
    JoinPhaseStats sq4_join_stats;
    JoinPhaseStats pq4_join_stats;
    double fp32_join_matrix_prep_sec = 0.0;
    double frequant_join_matrix_prep_sec = 0.0;
    double sq4_join_matrix_prep_sec = 0.0;
    double pq4_join_matrix_prep_sec = 0.0;

    Timer fp32_build_timer;
    auto fp32_graph = build_graph(
        fp32_node_distance, "fp32", &database, &database_norms,
        &fp32_build_dist_calls, &fp32_join_stats);
    double fp32_build_sec = fp32_build_timer.elapsed_seconds();

    std::vector<std::vector<int>> frequant_graph;
    Timer fq_build_timer;
    if ((args.build_style == "nndescent" ||
         (args.build_style == "rnndescent" && args.join_distance_engine == "gemm")) &&
        join_uses_gemm("frequant")) {
        Timer prep_timer;
        MatrixXfRM join_vectors = frequant_symbols_as_float(database_code, args.threads);
        VectorXf join_norms = row_squared_norms_parallel(join_vectors, args.threads);
        frequant_join_matrix_prep_sec = prep_timer.elapsed_seconds();
        frequant_graph = build_graph(
            frequant_node_distance, "frequant", &join_vectors, &join_norms,
            &frequant_build_dist_calls, &frequant_join_stats);
    } else {
        frequant_graph = build_graph(
            frequant_node_distance, "frequant", nullptr, nullptr,
            &frequant_build_dist_calls, &frequant_join_stats);
    }
    double frequant_build_sec = fq_build_timer.elapsed_seconds();

    std::vector<std::vector<int>> sq4_graph;
    double sq4_build_sec = 0.0;
    double sq4_overlap = 0.0;
    if (args.include_sq4) {
        auto sq4_node_distance = [&](int left_id, int right_id) {
            if (args.count_build_distances) sq4_build_dist_calls.increment();
            return sq4_quantizer->squared_distance(sq4_database_code, left_id, sq4_database_code, right_id);
        };
        Timer sq4_build_timer;
        if ((args.build_style == "nndescent" ||
             (args.build_style == "rnndescent" && args.join_distance_engine == "gemm")) &&
            join_uses_gemm("sq4")) {
            Timer prep_timer;
            MatrixXfRM join_vectors = sq4_quantizer->decode(sq4_database_code);
            VectorXf join_norms = row_squared_norms_parallel(join_vectors, args.threads);
            sq4_join_matrix_prep_sec = prep_timer.elapsed_seconds();
            sq4_graph = build_graph(
                sq4_node_distance, "sq4", &join_vectors, &join_norms,
                &sq4_build_dist_calls, &sq4_join_stats);
        } else {
            sq4_graph = build_graph(
                sq4_node_distance, "sq4", nullptr, nullptr,
                &sq4_build_dist_calls, &sq4_join_stats);
        }
        sq4_build_sec = sq4_build_timer.elapsed_seconds();
    }

    std::vector<std::vector<int>> pq4_graph;
    double pq4_build_sec = 0.0;
    double pq4_overlap = 0.0;
    if (args.include_pq4) {
        auto pq4_node_distance = [&](int left_id, int right_id) {
            if (args.count_build_distances) pq4_build_dist_calls.increment();
            return pq4_quantizer->squared_distance(pq4_database_code, left_id, pq4_database_code, right_id);
        };
        Timer pq4_build_timer;
        if ((args.build_style == "nndescent" ||
             (args.build_style == "rnndescent" && args.join_distance_engine == "gemm")) &&
            join_uses_gemm("pq4")) {
            Timer prep_timer;
            MatrixXfRM join_vectors = pq4_quantizer->decode(pq4_database_code);
            VectorXf join_norms = row_squared_norms_parallel(join_vectors, args.threads);
            pq4_join_matrix_prep_sec = prep_timer.elapsed_seconds();
            pq4_graph = build_graph(
                pq4_node_distance, "pq4", &join_vectors, &join_norms,
                &pq4_build_dist_calls, &pq4_join_stats);
        } else {
            pq4_graph = build_graph(
                pq4_node_distance, "pq4", nullptr, nullptr,
                &pq4_build_dist_calls, &pq4_join_stats);
        }
        pq4_build_sec = pq4_build_timer.elapsed_seconds();
    }

    Timer graph_quality_timer;
    SampledKnnTruth sampled_truth = compute_sampled_knn_truth(
        database, database_norms, args.M, args.graph_quality_samples, args.threads);
    const double fp32_sampled_knn_recall = sampled_knn_recall(fp32_graph, sampled_truth, args.M);
    const double frequant_sampled_knn_recall = sampled_knn_recall(
        frequant_graph, sampled_truth, args.M);
    const double sq4_sampled_knn_recall = args.include_sq4
        ? sampled_knn_recall(sq4_graph, sampled_truth, args.M) : 0.0;
    const double pq4_sampled_knn_recall = args.include_pq4
        ? sampled_knn_recall(pq4_graph, sampled_truth, args.M) : 0.0;
    const double graph_quality_sec = graph_quality_timer.elapsed_seconds();

    std::vector<std::vector<int>> truth_topk;
    double truth_sec = 0.0;
    if (!args.build_only) {
        Timer truth_timer;
        truth_topk = compute_truth_topk(database, queries, args.top_k);
        truth_sec = truth_timer.elapsed_seconds();
    }

    auto fp32_query_distance = [&](int query_id, int node_id) {
        float inner_product = queries.row(query_id).dot(database.row(node_id));
        return static_cast<double>(std::max(0.0f, query_norms(query_id) + database_norms(node_id) - 2.0f * inner_product));
        };
    auto frequant_query_distance = [&](int query_id, int node_id) {
        return static_cast<double>(FreQuantCpu::rank_score(query_code, query_id, database_code, node_id));
        };
    auto sq4_query_distance = [&](int query_id, int node_id) {
        return sq4_quantizer->squared_distance(sq4_query_code, query_id, sq4_database_code, node_id);
        };
    auto pq4_query_distance = [&](int query_id, int node_id) {
        return pq4_quantizer->squared_distance(pq4_query_code, query_id, pq4_database_code, node_id);
        };

    double overlap = graph_overlap(fp32_graph, frequant_graph, args.M);
    if (args.include_sq4) sq4_overlap = graph_overlap(fp32_graph, sq4_graph, args.M);
    if (args.include_pq4) pq4_overlap = graph_overlap(fp32_graph, pq4_graph, args.M);

    if (!args.graph_out_prefix.empty()) {
        save_graph_bundle(fp32_graph, args.graph_out_prefix, "fp32");
        save_graph_bundle(frequant_graph, args.graph_out_prefix, "frequant");
        if (args.include_sq4) save_graph_bundle(sq4_graph, args.graph_out_prefix, "sq4");
        if (args.include_pq4) save_graph_bundle(pq4_graph, args.graph_out_prefix, "pq4");
    }

    std::vector<int> efS_list = args.efS_values.empty() ? std::vector<int>{args.efS} : parse_int_list(args.efS_values);

    std::cout << std::fixed << std::setprecision(6)
        << "  truth_sec=" << truth_sec << '\n'
        << "  sampled_knn_recall_fp32=" << fp32_sampled_knn_recall
        << " sampled_knn_recall_frequant=" << frequant_sampled_knn_recall;
    if (args.include_sq4) std::cout << " sampled_knn_recall_sq4=" << sq4_sampled_knn_recall;
    if (args.include_pq4) std::cout << " sampled_knn_recall_pq4=" << pq4_sampled_knn_recall;
    std::cout << " graph_quality_sec=" << graph_quality_sec << '\n'
        << "  build_speedup=" << (fp32_build_sec / std::max(frequant_build_sec, 1e-12))
        << " graph_overlap=" << overlap << '\n';
    if (args.include_sq4) {
        std::cout << "  sq4_build_speedup=" << (fp32_build_sec / std::max(sq4_build_sec, 1e-12))
                  << " sq4_graph_overlap=" << sq4_overlap << '\n';
    }
    if (args.include_pq4) {
        std::cout << "  pq4_build_speedup=" << (fp32_build_sec / std::max(pq4_build_sec, 1e-12))
                  << " pq4_graph_overlap=" << pq4_overlap << '\n';
    }
    if (args.build_style == "nndescent" || args.build_style == "rnndescent") {
        auto print_join_stats = [&](const std::string& method, double matrix_prep_sec,
                                    const JoinPhaseStats& stats) {
            std::cout << "  join_phases method=" << method
                      << " engine=" << stats.distance_engine
                      << " matrix_prep_sec=" << matrix_prep_sec
                      << " reverse_sec=" << stats.reverse_sec
                      << " candidate_sec=" << stats.candidate_sec
                      << " distance_sec=" << stats.distance_sec
                      << " update_sec=" << stats.update_sec
                      << " logical_pairs=" << stats.logical_pairs
                      << " gemm_calls=" << stats.gemm_calls
                      << " gemm_cells=" << stats.gemm_cells
                      << " rnn_init_sec=" << stats.rnn_init_sec
                      << " rnn_prune_sec=" << stats.rnn_prune_sec
                      << " rnn_bucket_sec=" << stats.rnn_bucket_sec
                      << " rnn_merge_sec=" << stats.rnn_merge_sec
                      << " rnn_reverse_sec=" << stats.rnn_reverse_sec
                      << " rnn_initial_edges=" << stats.rnn_initial_edges
                      << " rnn_candidates=" << stats.rnn_candidates
                      << " rnn_redirects=" << stats.rnn_redirects
                      << " rnn_reverse_proposals=" << stats.rnn_reverse_proposals
                      << " rnn_update_steps=" << stats.rnn_update_steps
                      << " rnn_gemm_calls=" << stats.rnn_gemm_calls
                      << " rnn_gemm_cells=" << stats.rnn_gemm_cells
                      << " rnn_block_size=" << stats.rnn_block_size << '\n';
        };
        print_join_stats("fp32", fp32_join_matrix_prep_sec, fp32_join_stats);
        print_join_stats("FreQuant", frequant_join_matrix_prep_sec, frequant_join_stats);
        if (args.include_sq4) print_join_stats("SQ4-SDC", sq4_join_matrix_prep_sec, sq4_join_stats);
        if (args.include_pq4) print_join_stats("PQ4-SDC", pq4_join_matrix_prep_sec, pq4_join_stats);
    }

    struct SearchRow {
        int efS = 0;
        std::string method;
        std::string search_distance;
        double query_sec = 0.0;
        GraphSearchMetrics metrics;
    };
    std::vector<SearchRow> search_rows;
    auto run_search = [&](int efS, const std::string& method, const std::string& search_distance,
                          const std::vector<std::vector<int>>& graph, auto&& distance) {
        TimedGraphSearch timed = benchmark_graph_search(
            graph, truth_topk, efS, args.top_k, args.search_warmup, args.search_repeats,
            args.build_style == "rnndescent" ? args.M : -1, distance);
        search_rows.push_back({efS, method, search_distance, timed.median_sec, timed.metrics});
        std::cout << "  efS=" << efS
                  << " method=" << method
                  << " search_distance=" << search_distance
                  << " qps=" << (queries.rows() / std::max(timed.median_sec, 1e-12))
                  << " dist/q=" << timed.metrics.avg_distance_calls
                  << " recall@" << args.top_k << '=' << timed.metrics.recall.overlap_recall << '\n';
    };

    if (args.build_only) {
        search_rows.push_back({0, "fp32", "none", 0.0, {}});
        search_rows.push_back({0, "FreQuant", "none", 0.0, {}});
        if (args.include_sq4) search_rows.push_back({0, "SQ4-SDC", "none", 0.0, {}});
        if (args.include_pq4) search_rows.push_back({0, "PQ4-SDC", "none", 0.0, {}});
    } else {
        for (int efS : efS_list) {
            run_search(efS, "fp32", "fp32", fp32_graph, fp32_query_distance);
            if (args.search_distance == "fp32" || args.search_distance == "both") {
                run_search(efS, "FreQuant", "fp32", frequant_graph, fp32_query_distance);
                if (args.include_sq4) run_search(efS, "SQ4-SDC", "fp32", sq4_graph, fp32_query_distance);
                if (args.include_pq4) run_search(efS, "PQ4-SDC", "fp32", pq4_graph, fp32_query_distance);
            }
            if (args.search_distance == "native" || args.search_distance == "both") {
                run_search(efS, "FreQuant", "native", frequant_graph, frequant_query_distance);
                if (args.include_sq4) run_search(efS, "SQ4-SDC", "native", sq4_graph, sq4_query_distance);
                if (args.include_pq4) run_search(efS, "PQ4-SDC", "native", pq4_graph, pq4_query_distance);
            }
        }
    }

    if (!args.csv_out.empty()) {
        std::ofstream csv(args.csv_out);
        csv << "dataset_prefix,base_rows,query_rows,dim,M,build_style,efC,join_rounds,join_sample,join_stop_ratio,join_distance_policy,join_distance_engine,join_update_workers,rnn_S,rnn_R,rnn_T1,rnn_T2,rnn_block_size,rnn_reverse_sample,join_matrix_prep_sec,join_reverse_sec,join_candidate_sec,join_distance_sec,join_update_sec,join_logical_pairs,join_gemm_calls,join_gemm_cells,rnn_init_sec,rnn_prune_sec,rnn_bucket_sec,rnn_merge_sec,rnn_reverse_sec,rnn_initial_edges,rnn_candidates,rnn_redirects,rnn_reverse_proposals,rnn_update_steps,rnn_gemm_calls,rnn_gemm_cells,graph_quality_samples,graph_quality_sec,efS,s,B,projection,parallel_build,threads,method,search_distance,pq_m,code_bytes_per_vector,code_storage_bytes,fit_sec,database_encode_sec,offline_prep_sec,query_encode_sec,query_encode_us_per_vector,charged_query_encode_sec,truth_sec,build_sec,build_dist_calls,build_speedup_vs_fp32,graph_overlap_vs_fp32,sampled_knn_recall,search_warmup,search_repeats,query_sec,qps,end_to_end_query_sec,end_to_end_qps,query_dist_calls,avg_query_dist_calls,top1,recall\n";
        for (const SearchRow& row : search_rows) {
            int method_pq_m = 0;
            double code_bytes_per_vector = static_cast<double>(dim) * sizeof(float);
            size_t code_storage_bytes = static_cast<size_t>(node_count) * dim * sizeof(float);
            double fit_sec = 0.0;
            double database_encode_sec = 0.0;
            double query_encode_sec = 0.0;
            double build_sec = fp32_build_sec;
            uint64_t build_dist_calls = fp32_build_dist_calls.total();
            double method_overlap = 1.0;
            double method_sampled_knn_recall = fp32_sampled_knn_recall;
            double join_matrix_prep_sec = fp32_join_matrix_prep_sec;
            JoinPhaseStats join_stats = fp32_join_stats;
            if (row.method == "FreQuant") {
                code_bytes_per_vector = static_cast<double>(database_code.payload_bytes()) / std::max(1, node_count);
                code_storage_bytes = database_code.payload_bytes();
                fit_sec = frequant_fit_sec;
                database_encode_sec = frequant_database_encode_sec;
                query_encode_sec = frequant_query_encode_sec;
                build_sec = frequant_build_sec;
                build_dist_calls = frequant_build_dist_calls.total();
                method_overlap = overlap;
                method_sampled_knn_recall = frequant_sampled_knn_recall;
                join_matrix_prep_sec = frequant_join_matrix_prep_sec;
                join_stats = frequant_join_stats;
            } else if (row.method == "SQ4-SDC") {
                code_bytes_per_vector = sq4_quantizer->bytes_per_vector();
                code_storage_bytes = sq4_database_code.codes.storage_bytes();
                fit_sec = sq4_fit_sec;
                database_encode_sec = sq4_database_encode_sec;
                query_encode_sec = sq4_query_encode_sec;
                build_sec = sq4_build_sec;
                build_dist_calls = sq4_build_dist_calls.total();
                method_overlap = sq4_overlap;
                method_sampled_knn_recall = sq4_sampled_knn_recall;
                join_matrix_prep_sec = sq4_join_matrix_prep_sec;
                join_stats = sq4_join_stats;
            } else if (row.method == "PQ4-SDC") {
                method_pq_m = pq_m;
                code_bytes_per_vector = pq4_quantizer->bytes_per_vector();
                code_storage_bytes = pq4_database_code.codes.storage_bytes();
                fit_sec = pq4_fit_sec;
                database_encode_sec = pq4_database_encode_sec;
                query_encode_sec = pq4_query_encode_sec;
                build_sec = pq4_build_sec;
                build_dist_calls = pq4_build_dist_calls.total();
                method_overlap = pq4_overlap;
                method_sampled_knn_recall = pq4_sampled_knn_recall;
                join_matrix_prep_sec = pq4_join_matrix_prep_sec;
                join_stats = pq4_join_stats;
            }
            csv << args.dataset_prefix << ',' << node_count << ',' << queries.rows() << ',' << dim << ','
                << args.M << ',' << args.build_style << ',' << args.efC << ','
                << args.join_rounds << ',' << args.join_sample << ',' << args.join_stop_ratio << ','
                << args.join_distance_engine << ',' << join_stats.distance_engine << ','
                << args.join_update_workers << ',' << args.rnn_s << ',' << args.rnn_r << ','
                << args.rnn_t1 << ',' << args.rnn_t2 << ',' << args.rnn_block_size << ','
                << args.rnn_reverse_sample << ','
                << join_matrix_prep_sec << ',' << join_stats.reverse_sec << ','
                << join_stats.candidate_sec << ',' << join_stats.distance_sec << ','
                << join_stats.update_sec << ',' << join_stats.logical_pairs << ','
                << join_stats.gemm_calls << ',' << join_stats.gemm_cells << ','
                << join_stats.rnn_init_sec << ',' << join_stats.rnn_prune_sec << ','
                << join_stats.rnn_bucket_sec << ',' << join_stats.rnn_merge_sec << ','
                << join_stats.rnn_reverse_sec << ',' << join_stats.rnn_initial_edges << ','
                << join_stats.rnn_candidates << ',' << join_stats.rnn_redirects << ','
                << join_stats.rnn_reverse_proposals << ',' << join_stats.rnn_update_steps << ','
                << join_stats.rnn_gemm_calls << ',' << join_stats.rnn_gemm_cells << ','
                << sampled_truth.node_ids.size() << ',' << graph_quality_sec << ','
                << row.efS << ',' << args.s << ',' << args.B << ','
                << (args.is_ortho ? "ortho" : "random") << ','
                << (args.parallel_build && args.threads > 1 ? "true" : "false") << ','
                << args.threads << ',' << row.method << ',' << row.search_distance << ',' << method_pq_m << ','
                << code_bytes_per_vector << ',' << code_storage_bytes << ',' << fit_sec << ','
                << database_encode_sec << ',' << (fit_sec + database_encode_sec) << ','
                << query_encode_sec << ',' << (1e6 * query_encode_sec / queries.rows()) << ',';
            const double charged_query_encode_sec = row.search_distance == "native" ? query_encode_sec : 0.0;
            const bool has_search = row.search_distance != "none";
            csv << charged_query_encode_sec << ',' << truth_sec << ','
                << build_sec << ',' << build_dist_calls << ','
                << (fp32_build_sec / std::max(build_sec, 1e-12)) << ',' << method_overlap << ','
                << method_sampled_knn_recall << ','
                << args.search_warmup << ',' << args.search_repeats << ',' << row.query_sec << ','
                << (has_search ? queries.rows() / std::max(row.query_sec, 1e-12) : 0.0) << ','
                << (has_search ? row.query_sec + charged_query_encode_sec : 0.0) << ','
                << (has_search ? queries.rows() / std::max(row.query_sec + charged_query_encode_sec, 1e-12) : 0.0) << ','
                << row.metrics.distance_calls << ',' << row.metrics.avg_distance_calls << ','
                << row.metrics.recall.top1_hit_rate << ',' << row.metrics.recall.overlap_recall << '\n';
        }
        std::cout << "\nWrote " << args.csv_out << '\n';
    }
    return 0;
}

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && std::string(argv[1]) == "rnn-from-codes") {
            return cached_rnn::run(argc - 2, argv + 2);
        }
        return run_graph_builder(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
