// FreQuant for graph-index construction.
//
// Brute-force k-NN graph build: for each base point, find its k nearest
// neighbors among the rest of the base set. Compares two scoring kernels:
//   (a) full FP32 L2 distance (gold reference)
//   (b) FreQuant rank-in-hash-space M2 = ||Q(x)-Q(y)||^2 (compressed-compressed)
// Reports per-node top-k overlap (graph-construction recall) plus per-node
// scoring time. This is the motivating "compressed-compressed" use case from
// Sec. 4 (positioning vs RaBitQ / TurboQuant).
#include "common.hpp"
#include "frequant_cpu.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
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
    int k = 16;
    int s = 256;
    int B = 4;
    int max_base = 800;
    int threads = 1;
    int seed = 42;
};

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&]() { return std::string(argv[++i]); };
        if (k == "--dataset-prefix") a.dataset_prefix = need();
        else if (k == "--k") a.k = std::stoi(need());
        else if (k == "--s") a.s = std::stoi(need());
        else if (k == "--B") a.B = std::stoi(need());
        else if (k == "--max-base") a.max_base = std::stoi(need());
        else if (k == "--threads") a.threads = std::stoi(need());
        else if (k == "--seed") a.seed = std::stoi(need());
    }
    return a;
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
#ifdef _OPENMP
    omp_set_num_threads(args.threads);
#endif
    Eigen::setNbThreads(args.threads);

    MatrixXfRM db = load_fbin_matrix(args.dataset_prefix + ".fbin", args.max_base, 0);
    const int n = static_cast<int>(db.rows());
    const int d = static_cast<int>(db.cols());

    std::cout << "FreQuant k-NN graph build demo\n"
              << "  n=" << n << " d=" << d << " k=" << args.k
              << " s=" << args.s << " B=" << args.B << '\n';

    FreQuantConfig cfg;
    cfg.s = args.s; cfg.B = args.B;
    cfg.seed = static_cast<uint32_t>(args.seed);
    FreQuantCpu Q(d, cfg);
    Q.fit(db);
    FreQuantCode code = Q.encode(db);

    // Ground-truth k-NN graph using FP32 L2 distances.
    std::vector<std::vector<int>> truth_knn(n);
    Timer t_truth;
    VectorXf db_norms = row_squared_norms(db);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int i = 0; i < n; ++i) {
        std::vector<std::pair<float, int>> scored(n);
        Eigen::VectorXf ip = db * db.row(i).transpose();
        for (int j = 0; j < n; ++j) {
            scored[j] = {db_norms(i) + db_norms(j) - 2.0f * ip(j), j};
        }
        std::partial_sort(scored.begin(), scored.begin() + args.k + 1, scored.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        truth_knn[i].reserve(args.k);
        for (auto& p : scored) {
            if (p.second == i) continue;
            truth_knn[i].push_back(p.second);
            if (static_cast<int>(truth_knn[i].size()) == args.k) break;
        }
    }
    double truth_sec = t_truth.elapsed_seconds();

    // FreQuant-scored k-NN graph using rank-in-hash-space M2.
    std::vector<std::vector<int>> hashq_knn(n);
    Timer t_hash;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int i = 0; i < n; ++i) {
        std::vector<std::pair<int, int>> scored(n);
        for (int j = 0; j < n; ++j) {
            scored[j] = {FreQuantCpu::rank_score(code, i, code, j), j};
        }
        std::partial_sort(scored.begin(), scored.begin() + args.k + 1, scored.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        hashq_knn[i].reserve(args.k);
        for (auto& p : scored) {
            if (p.second == i) continue;
            hashq_knn[i].push_back(p.second);
            if (static_cast<int>(hashq_knn[i].size()) == args.k) break;
        }
    }
    double hash_sec = t_hash.elapsed_seconds();

    double overlap = 0.0;
    for (int i = 0; i < n; ++i) {
        std::unordered_set<int> truth_set(truth_knn[i].begin(), truth_knn[i].end());
        int hit = 0;
        for (int j : hashq_knn[i]) if (truth_set.count(j)) ++hit;
        overlap += static_cast<double>(hit) / args.k;
    }
    overlap /= n;

    std::cout << "  fp32_build_sec=" << truth_sec << '\n';
    std::cout << "  frequant_build_sec=" << hash_sec << '\n';
    std::cout << "  speedup=" << (truth_sec / std::max(hash_sec, 1e-9)) << "x\n";
    std::cout << "  graph_recall@k=" << overlap << '\n';
    return 0;
}
