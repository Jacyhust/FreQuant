// Variant of frequant_recall_compare that reports candidate-pool metrics:
//   top1@N  = fraction of queries whose true #1 is inside approx top-N
//   top10@N = average |truth_top10 ∩ approx_topN| / 10
// Default N = 100.
//
// Uses the SAME quantizer setup as frequant_recall_compare:
//   baselines: B = args.B (default 4), s implicit (per-vector budget).
//   FreQuant : symmetric, s = freq_s_mult * d, B = freq_B (default = args.B),
//              ranking by closed-form M2 (= rank-in-hash-space).
#include "common.hpp"
#include "exrabitq_cpu.hpp"
#include "turboquant_cpu.hpp"
#include "frequant_cpu.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

struct Args {
    std::string dataset_prefix =
        "/home/xizhao/ANNS/vldb2027_may/tmp/dbpedia_smoke/dbpedia1536";
    int B = 4;
    int N = 100;        // candidate-pool size from approx ranking
    int seed = 42;
    int threads = 1;
    int max_base = -1;
    int max_query = -1;
    float p_tau = 0.005f;
    int lloyd_grid = 1024;
    std::string csv_out;
    int freq_B = -1;
    int freq_s_mult = 1;
};

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&]() { return std::string(argv[++i]); };
        if (k == "--dataset-prefix") a.dataset_prefix = need();
        else if (k == "--B") a.B = std::stoi(need());
        else if (k == "--N") a.N = std::stoi(need());
        else if (k == "--seed") a.seed = std::stoi(need());
        else if (k == "--threads") a.threads = std::stoi(need());
        else if (k == "--max-base") a.max_base = std::stoi(need());
        else if (k == "--max-query") a.max_query = std::stoi(need());
        else if (k == "--p-tau") a.p_tau = std::stof(need());
        else if (k == "--lloyd-grid") a.lloyd_grid = std::stoi(need());
        else if (k == "--csv-out") a.csv_out = need();
        else if (k == "--freq-B") a.freq_B = std::stoi(need());
        else if (k == "--freq-s-mult") a.freq_s_mult = std::stoi(need());
    }
    if (a.freq_B < 0) a.freq_B = a.B;
    return a;
}

struct PoolMetrics {
    float top1_at_N = 0.0f;   // truth #1 inside approx top-N
    float top10_at_N = 0.0f;  // |truth_top10 ∩ approx_topN| / 10
};

template <class ScoreFn>
static PoolMetrics evaluate_pool(
    const MatrixXfRM& db, const MatrixXfRM& queries, int N, ScoreFn&& score
) {
    const int nq = static_cast<int>(queries.rows());
    const int nb = static_cast<int>(db.rows());
    const int N_eff = std::min(N, nb);
    const int K_truth = std::min(10, nb);
    VectorXf db_n2 = row_squared_norms(db);
    double t1_sum = 0.0, t10_sum = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : t1_sum, t10_sum) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < nq; ++qi) {
        Eigen::VectorXf ip = db * queries.row(qi).transpose();
        float qn = queries.row(qi).squaredNorm();
        std::vector<std::pair<float, int>> truth(nb), approx(nb);
        for (int i = 0; i < nb; ++i) {
            truth[i] = {db_n2(i) - 2.0f * ip(i) + qn, i};
            approx[i] = {score(qi, i), i};
        }
        std::partial_sort(truth.begin(), truth.begin() + K_truth, truth.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        std::partial_sort(approx.begin(), approx.begin() + N_eff, approx.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        // Build hash set of approx top-N ids.
        std::vector<int> approx_ids(N_eff);
        for (int i = 0; i < N_eff; ++i) approx_ids[i] = approx[i].second;
        std::sort(approx_ids.begin(), approx_ids.end());
        // top1@N
        int truth1 = truth[0].second;
        if (std::binary_search(approx_ids.begin(), approx_ids.end(), truth1)) {
            t1_sum += 1.0;
        }
        // top10@N
        int hit = 0;
        for (int i = 0; i < K_truth; ++i) {
            if (std::binary_search(approx_ids.begin(), approx_ids.end(), truth[i].second)) {
                ++hit;
            }
        }
        t10_sum += static_cast<double>(hit) / static_cast<double>(K_truth);
    }
    PoolMetrics m;
    m.top1_at_N = static_cast<float>(t1_sum / nq);
    m.top10_at_N = static_cast<float>(t10_sum / nq);
    return m;
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
#ifdef _OPENMP
    omp_set_num_threads(args.threads);
#endif
    Eigen::setNbThreads(args.threads);

    MatrixXfRM db = load_fbin_matrix(args.dataset_prefix + ".fbin", args.max_base, 0);
    MatrixXfRM queries = load_fbin_matrix(args.dataset_prefix + "_query.fbin", args.max_query, 0);
    const int d = static_cast<int>(db.cols());
    const int s_freq = args.freq_s_mult * d;

    std::cout << "Recall@N comparison (top-{1,10} inside approx top-N)\n"
              << "  dataset_prefix=" << args.dataset_prefix << '\n'
              << "  db=" << db.rows() << " queries=" << queries.rows() << " dim=" << d
              << "  N=" << args.N
              << "  s_FreQuant=" << s_freq << "  B(baselines)=" << args.B
              << "  B(FreQuant)=" << args.freq_B
              << "  threads=" << args.threads << '\n';

    struct Row { std::string name; PoolMetrics m; double encode_sec; };
    std::vector<Row> rows;

    // ExRaBitQ
    {
        ExRaBitQCpuReference Q(d, args.B, static_cast<uint32_t>(args.seed));
        Timer t; MatrixXfRM approx = Q.quantize_dequantize(db); double enc = t.elapsed_seconds();
        VectorXf an2 = row_squared_norms(approx);
        PoolMetrics m = evaluate_pool(db, queries, args.N, [&](int qi, int i) {
            float ip = approx.row(i).dot(queries.row(qi));
            return std::max(0.0f, an2(i) + queries.row(qi).squaredNorm() - 2.0f * ip);
        });
        rows.push_back({"ExRaBitQ", m, enc});
    }
    // TurboQuantMSE
    {
        TurboQuantMSECpu Q(d, args.B, static_cast<uint32_t>(args.seed), args.lloyd_grid);
        Timer t; MatrixXfRM approx = Q.quantize_dequantize(db); double enc = t.elapsed_seconds();
        VectorXf an2 = row_squared_norms(approx);
        PoolMetrics m = evaluate_pool(db, queries, args.N, [&](int qi, int i) {
            float ip = approx.row(i).dot(queries.row(qi));
            return std::max(0.0f, an2(i) + queries.row(qi).squaredNorm() - 2.0f * ip);
        });
        rows.push_back({"TurboQuantMSE", m, enc});
    }
    // TurboQuantProd
    {
        TurboQuantProdCpu Q(d, args.B, static_cast<uint32_t>(args.seed), args.lloyd_grid);
        Timer t; MatrixXfRM approx = Q.quantize_dequantize(db); double enc = t.elapsed_seconds();
        VectorXf an2 = row_squared_norms(approx);
        PoolMetrics m = evaluate_pool(db, queries, args.N, [&](int qi, int i) {
            float ip = approx.row(i).dot(queries.row(qi));
            return std::max(0.0f, an2(i) + queries.row(qi).squaredNorm() - 2.0f * ip);
        });
        rows.push_back({"TurboQuantProd", m, enc});
    }
    // FreQuant (symmetric, M1 closed-form ranking)
    {
        FreQuantConfig cfg; cfg.s = s_freq; cfg.B = args.freq_B; cfg.p_tau = args.p_tau;
        cfg.seed = static_cast<uint32_t>(args.seed);
        FreQuantCpu Q(d, cfg);
        Q.fit(db);
        Timer t;
        FreQuantCode cdb = Q.encode(db);
        FreQuantCode cq  = Q.encode(queries);
        double enc = t.elapsed_seconds();
        PoolMetrics m = evaluate_pool(db, queries, args.N, [&](int qi, int i) {
            return static_cast<float>(FreQuantCpu::rank_score(cq, qi, cdb, i));
        });
        rows.push_back({"FreQuant(M1 sym.)", m, enc});
    }

    std::cout << '\n' << std::left << std::setw(28) << "method"
              << std::setw(14) << ("top1@" + std::to_string(args.N))
              << std::setw(14) << ("top10@" + std::to_string(args.N))
              << std::setw(12) << "encode_s" << '\n'
              << std::string(68, '-') << '\n'
              << std::fixed << std::setprecision(4);
    for (auto& r : rows) {
        std::cout << std::left << std::setw(28) << r.name
                  << std::setw(14) << r.m.top1_at_N
                  << std::setw(14) << r.m.top10_at_N
                  << std::setw(12) << r.encode_sec << '\n';
    }

    if (!args.csv_out.empty()) {
        std::ofstream out(args.csv_out);
        out << "method,top1_at_N,top10_at_N,encode_sec,N\n";
        for (auto& r : rows) {
            out << r.name << ',' << r.m.top1_at_N << ',' << r.m.top10_at_N
                << ',' << r.encode_sec << ',' << args.N << '\n';
        }
        std::cout << "\nWrote " << args.csv_out << '\n';
    }
    return 0;
}
