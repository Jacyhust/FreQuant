// Full-scale estimator/refinement ablation.
//
// Method 1 and direct M2 are evaluated as full scans. Method 2 reranks the
// direct-M2 top-N pool, and its reported QPS includes both the direct-M2 pool
// construction and the exact MLE Newton rerank so the timing is comparable.
#include "common.hpp"
#include "frequant_cpu.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

namespace {

struct Args {
    std::string dataset;
    std::string dataset_root = "/home/xizhao/dataset";
    std::string dataset_prefix = "/home/xizhao/ANNS/vldb2027_may/tmp/dbpedia_smoke/dbpedia1536";
    int max_base = -1;
    int max_query = -1;
    int s = -1;
    int B = 4;
    float p_tau = 0.005f;
    int k = 10;
    int candidate_N = 1000;
    int seed = 42;
    int threads = 1;
    std::string csv_out;
};

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        auto need = [&]() { return std::string(argv[++i]); };
        if (key == "--dataset") args.dataset = need();
        else if (key == "--dataset-root") args.dataset_root = need();
        else if (key == "--dataset-prefix") args.dataset_prefix = need();
        else if (key == "--max-base") args.max_base = std::stoi(need());
        else if (key == "--max-query") args.max_query = std::stoi(need());
        else if (key == "--s") args.s = std::stoi(need());
        else if (key == "--B") args.B = std::stoi(need());
        else if (key == "--p-tau") args.p_tau = std::stof(need());
        else if (key == "--k") args.k = std::stoi(need());
        else if (key == "--candidate-N") args.candidate_N = std::stoi(need());
        else if (key == "--seed") args.seed = std::stoi(need());
        else if (key == "--threads") args.threads = std::stoi(need());
        else if (key == "--csv-out") args.csv_out = need();
    }
    return args;
}

std::vector<std::vector<int>> truth_topk_l2(const MatrixXfRM& db, const MatrixXfRM& queries, int k) {
    const int nb = static_cast<int>(db.rows());
    const int nq = static_cast<int>(queries.rows());
    const int eff = std::min(k, nb);
    VectorXf db_norms = row_squared_norms(db);
    std::vector<std::vector<int>> truth(nq, std::vector<int>(eff));
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < nq; ++qi) {
        Eigen::VectorXf ip = db * queries.row(qi).transpose();
        float qn = queries.row(qi).squaredNorm();
        std::vector<std::pair<float, int>> scored(nb);
        for (int bi = 0; bi < nb; ++bi) scored[bi] = {db_norms(bi) - 2.0f * ip(bi) + qn, bi};
        std::partial_sort(scored.begin(), scored.begin() + eff, scored.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int r = 0; r < eff; ++r) truth[qi][r] = scored[r].second;
    }
    return truth;
}

struct EvalResult {
    std::string mode;
    double rank_sec = 0.0;
    double qps = 0.0;
    float top1 = 0.0f;
    float recall = 0.0f;
    int candidate_N = 0;
};

template <class ScoreFn>
EvalResult evaluate_full_scan(
    const std::string& mode,
    int base_count,
    int query_count,
    int k,
    const std::vector<std::vector<int>>& truth,
    ScoreFn&& score,
    std::vector<std::vector<int>>* candidate_pool,
    int candidate_N
) {
    const int eff = std::min(k, base_count);
    const int pool_N = std::min(candidate_N, base_count);
    double top1 = 0.0, recall = 0.0;
    if (candidate_pool != nullptr) candidate_pool->assign(query_count, std::vector<int>(pool_N));
    Timer timer;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : top1, recall) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < query_count; ++qi) {
        std::vector<std::pair<double, int>> scored(base_count);
        for (int bi = 0; bi < base_count; ++bi) scored[bi] = {score(qi, bi), bi};
        int sort_N = candidate_pool != nullptr ? std::max(eff, pool_N) : eff;
        std::partial_sort(scored.begin(), scored.begin() + sort_N, scored.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        if (candidate_pool != nullptr) {
            for (int r = 0; r < pool_N; ++r) (*candidate_pool)[qi][r] = scored[r].second;
        }
        std::unordered_set<int> truth_set(truth[qi].begin(), truth[qi].end());
        bool hit = false;
        int overlap = 0;
        for (int r = 0; r < eff; ++r) {
            int id = scored[r].second;
            if (id == truth[qi][0]) hit = true;
            if (truth_set.count(id)) ++overlap;
        }
        top1 += hit ? 1.0 : 0.0;
        recall += static_cast<double>(overlap) / eff;
    }
    double sec = timer.elapsed_seconds();
    return {mode, sec, static_cast<double>(query_count) / std::max(sec, 1e-12),
            static_cast<float>(top1 / query_count), static_cast<float>(recall / query_count),
            candidate_pool != nullptr ? pool_N : base_count};
}

EvalResult evaluate_method2_pool(
    const FreQuantCpu& quantizer,
    const FreQuantCode& query_code,
    const FreQuantCode& db_code,
    const std::vector<std::vector<int>>& candidate_pool,
    const std::vector<std::vector<int>>& truth,
    int k
) {
    const int query_count = static_cast<int>(candidate_pool.size());
    const int eff = std::min(k, static_cast<int>(truth[0].size()));
    double top1 = 0.0, recall = 0.0;
    Timer timer;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : top1, recall) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < query_count; ++qi) {
        std::vector<std::pair<double, int>> scored;
        scored.reserve(candidate_pool[qi].size());
        for (int bi : candidate_pool[qi]) {
            scored.push_back({quantizer.estimate_bias_corrected(query_code, qi, db_code, bi), bi});
        }
        std::partial_sort(scored.begin(), scored.begin() + eff, scored.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        std::unordered_set<int> truth_set(truth[qi].begin(), truth[qi].end());
        bool hit = false;
        int overlap = 0;
        for (int r = 0; r < eff; ++r) {
            int id = scored[r].second;
            if (id == truth[qi][0]) hit = true;
            if (truth_set.count(id)) ++overlap;
        }
        top1 += hit ? 1.0 : 0.0;
        recall += static_cast<double>(overlap) / eff;
    }
    double sec = timer.elapsed_seconds();
    return {"Method2 Newton rerank@N", sec, static_cast<double>(query_count) / std::max(sec, 1e-12),
            static_cast<float>(top1 / query_count), static_cast<float>(recall / query_count),
            static_cast<int>(candidate_pool[0].size())};
}

}  // namespace

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
#ifdef _OPENMP
    omp_set_num_threads(args.threads);
#endif
    Eigen::setNbThreads(args.threads);

    MatrixXfRM db;
    MatrixXfRM queries;
    std::string source_name = args.dataset_prefix;
    if (!args.dataset.empty()) {
        DatasetBundle bundle = load_dataset(args.dataset_root, args.dataset, args.max_base, args.max_query, 0);
        db = std::move(bundle.db);
        queries = std::move(bundle.queries);
        source_name = bundle.source_path;
    } else {
        db = load_fbin_matrix(args.dataset_prefix + ".fbin", args.max_base, 0);
        queries = load_fbin_matrix(args.dataset_prefix + "_query.fbin", args.max_query, 0);
    }
    const int dim = static_cast<int>(db.cols());
    const int s = args.s > 0 ? args.s : dim;

    FreQuantConfig cfg;
    cfg.s = s;
    cfg.B = args.B;
    cfg.p_tau = args.p_tau;
    cfg.seed = static_cast<uint32_t>(args.seed);
    FreQuantCpu quantizer(dim, cfg);

    Timer fit_timer;
    quantizer.fit(db);
    double fit_sec = fit_timer.elapsed_seconds();
    Timer encode_timer;
    FreQuantCode db_code = quantizer.encode(db);
    FreQuantCode query_code = quantizer.encode(queries);
    double encode_sec = encode_timer.elapsed_seconds();

    Timer truth_timer;
    auto truth = truth_topk_l2(db, queries, args.k);
    double truth_sec = truth_timer.elapsed_seconds();

    std::vector<EvalResult> rows;
    rows.push_back(evaluate_full_scan("Method1 closed form", db.rows(), queries.rows(), args.k, truth,
        [&](int qi, int bi) { return static_cast<double>(quantizer.estimate_closed_form(query_code, qi, db_code, bi)); },
        nullptr, args.candidate_N));

    std::vector<std::vector<int>> candidate_pool;
    EvalResult direct_m2 = evaluate_full_scan("Direct M2 full scan", db.rows(), queries.rows(), args.k, truth,
        [&](int qi, int bi) { return static_cast<double>(FreQuantCpu::rank_score(query_code, qi, db_code, bi)); },
        &candidate_pool, args.candidate_N);
    rows.push_back(direct_m2);
    EvalResult method2 = evaluate_method2_pool(quantizer, query_code, db_code, candidate_pool, truth, args.k);
    method2.rank_sec += direct_m2.rank_sec;
    method2.qps = static_cast<double>(queries.rows()) / std::max(method2.rank_sec, 1e-12);
    rows.push_back(method2);

    std::cout << "Estimator pool ablation\n"
              << "  source=" << source_name << " base=" << db.rows() << " queries=" << queries.rows()
              << " dim=" << dim << " s=" << s << " B=" << args.B
              << " fit_sec=" << fit_sec << " encode_sec=" << encode_sec
              << " truth_sec=" << truth_sec << '\n';
    std::cout << std::fixed << std::setprecision(6)
              << std::left << std::setw(28) << "mode" << std::setw(12) << "sec"
              << std::setw(12) << "qps" << std::setw(12) << "top1"
              << std::setw(12) << "recall" << std::setw(12) << "candN" << '\n';
    for (const auto& row : rows) {
        std::cout << std::left << std::setw(28) << row.mode << std::setw(12) << row.rank_sec
                  << std::setw(12) << row.qps << std::setw(12) << row.top1
                  << std::setw(12) << row.recall << std::setw(12) << row.candidate_N << '\n';
    }

    if (!args.csv_out.empty()) {
        std::ofstream out(args.csv_out);
        out << "dataset_source,base_rows,query_rows,dim,s,B,p_tau,k,candidate_N,fit_sec,encode_sec,truth_sec,mode,rank_sec,qps,top1_at_k,recall_at_k,code_bytes,raw_fp32_bytes\n";
        double code_bytes = static_cast<double>(db.rows()) * s * args.B / 8.0;
        double raw_bytes = static_cast<double>(db.rows()) * dim * sizeof(float);
        for (const auto& row : rows) {
            out << source_name << ',' << db.rows() << ',' << queries.rows() << ','
                << dim << ',' << s << ',' << args.B << ',' << args.p_tau << ',' << args.k << ','
                << args.candidate_N << ',' << fit_sec << ',' << encode_sec << ',' << truth_sec << ','
                << '"' << row.mode << '"' << ',' << row.rank_sec << ',' << row.qps << ','
                << row.top1 << ',' << row.recall << ',' << code_bytes << ',' << raw_bytes << '\n';
        }
    }
    return 0;
}