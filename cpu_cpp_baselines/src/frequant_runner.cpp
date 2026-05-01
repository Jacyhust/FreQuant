// FreQuant ANN top-k recall runner.
//
// Encodes db + queries with the same symmetric Q(.) and ranks candidates with
// each estimator from method_outline.md Sec. 4.2:
//   Method 1: closed-form MLE  sigma_hat = sqrt(M2 / s)
//   Method 2: exact MLE Newton refinement from Method 1's start
//   Method 3: small-B (u,v) lookup table
//   Rank-in-hash-space: rank by M2 directly (no sqrt)
//
// Usage:
//   ./frequant_runner --dataset-prefix /path/to/dbpedia1536 --s 256 --B 4 --k 10
#include "common.hpp"
#include "frequant_cpu.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

struct Args {
    std::string dataset_prefix =
        "/home/xizhao/ANNS/vldb2027_may/tmp/dbpedia_smoke/dbpedia1536";
    std::string dataset;
    std::string dataset_root = "/home/xizhao/dataset";
    int s = 256;
    int B = 4;
    float p_tau = 0.005f;
    int k = 10;
    int seed = 42;
    int threads = 1;
    int max_base = -1;
    int max_query = -1;
    int newton_iters = 3;
    bool enable_lut = false;
    bool rank_only = true; // also report rank-in-hash-space (M2 ordering)
    std::string csv_out;
};

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&](const char* what) {
            if (i + 1 >= argc) { std::cerr << "missing value for " << what << '\n'; std::exit(1); }
            return std::string(argv[++i]);
        };
        if (k == "--dataset-prefix") a.dataset_prefix = need("--dataset-prefix");
        else if (k == "--dataset") a.dataset = need("--dataset");
        else if (k == "--dataset-root") a.dataset_root = need("--dataset-root");
        else if (k == "--s") a.s = std::stoi(need("--s"));
        else if (k == "--B") a.B = std::stoi(need("--B"));
        else if (k == "--p-tau") a.p_tau = std::stof(need("--p-tau"));
        else if (k == "--k") a.k = std::stoi(need("--k"));
        else if (k == "--seed") a.seed = std::stoi(need("--seed"));
        else if (k == "--threads") a.threads = std::stoi(need("--threads"));
        else if (k == "--max-base") a.max_base = std::stoi(need("--max-base"));
        else if (k == "--max-query") a.max_query = std::stoi(need("--max-query"));
        else if (k == "--newton-iters") a.newton_iters = std::stoi(need("--newton-iters"));
        else if (k == "--lut") a.enable_lut = (need("--lut") != "0");
        else if (k == "--rank-only") a.rank_only = (need("--rank-only") != "0");
        else if (k == "--csv-out") a.csv_out = need("--csv-out");
        else if (k == "--help" || k == "-h") { std::cout << "see source\n"; std::exit(0); }
    }
    return a;
}

struct EstimatorRow {
    std::string name;
    double rank_sec = 0.0;
    double qps = 0.0;
    RecallMetrics metrics;
};

template <class ScoreFn>
static RecallMetrics evaluate(
    const MatrixXfRM& db, const MatrixXfRM& queries, int k, ScoreFn&& score, bool higher_is_better
) {
    const int nq = static_cast<int>(queries.rows());
    const int nb = static_cast<int>(db.rows());
    VectorXf db_norms = row_squared_norms(db);
    float hit = 0.0f;
    float ovl = 0.0f;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : hit, ovl) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < nq; ++qi) {
        Eigen::VectorXf ip = db * queries.row(qi).transpose();
        float qn = queries.row(qi).squaredNorm();
        std::vector<std::pair<float, int>> truth(nb), approx(nb);
        for (int i = 0; i < nb; ++i) {
            truth[i] = {db_norms(i) - 2.0f * ip(i) + qn, i};
            approx[i] = {score(qi, i), i};
        }
        int eff = std::min(k, nb);
        std::partial_sort(truth.begin(), truth.begin() + eff, truth.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        if (higher_is_better) {
            std::partial_sort(approx.begin(), approx.begin() + eff, approx.end(),
                              [](auto& a, auto& b) { return a.first > b.first; });
        } else {
            std::partial_sort(approx.begin(), approx.begin() + eff, approx.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
        }
        RecallMetrics m = evaluate_topk_lists(truth, approx, eff);
        hit += m.top1_hit_rate;
        ovl += m.overlap_recall;
    }
    return {hit / nq, ovl / nq};
}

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

    std::cout << "FreQuant ANN runner\n";
    std::cout << "  dataset_source=" << source_name << '\n';
    std::cout << "  db=" << db.rows() << " queries=" << queries.rows()
              << " dim=" << db.cols() << '\n';
    std::cout << "  config: s=" << args.s << " B=" << args.B << " p_tau=" << args.p_tau
              << " threads=" << args.threads << '\n';

    FreQuantConfig cfg;
    cfg.s = args.s; cfg.B = args.B; cfg.p_tau = args.p_tau;
    cfg.seed = static_cast<uint32_t>(args.seed);
    cfg.newton_iters = args.newton_iters;
    FreQuantCpu Q(static_cast<int>(db.cols()), cfg);

    Timer t_fit;
    Q.fit(db);
    double fit_sec = t_fit.elapsed_seconds();
    std::cout << "  fit_sec=" << fit_sec
              << " Delta=" << Q.Delta()
              << " w=" << Q.w()
              << " levels=" << Q.levels() << '\n';

    Timer t_enc;
    FreQuantCode code_db = Q.encode(db);
    FreQuantCode code_q  = Q.encode(queries);
    double enc_sec = t_enc.elapsed_seconds();
    double code_bytes = static_cast<double>(db.rows()) * args.s * args.B / 8.0;
    double raw_bytes  = static_cast<double>(db.rows()) * db.cols() * 4.0;
    std::cout << "  encode_sec=" << enc_sec
              << "  code_bytes=" << code_bytes
              << "  raw_fp32_bytes=" << raw_bytes
              << "  ratio=" << (raw_bytes / std::max(code_bytes, 1.0)) << "x\n";

    if (args.enable_lut) {
        Q.build_lookup_table();
        std::cout << "  lut_enabled=" << (Q.lut_enabled() ? "true" : "false")
                  << " (size=2^B*2^B=" << (Q.levels() * Q.levels()) << " floats)\n";
    }

    std::vector<EstimatorRow> rows;
    auto run = [&](const char* name, auto&& scorer, bool higher_is_better) {
        Timer t;
        RecallMetrics m = evaluate(db, queries, args.k, scorer, higher_is_better);
        double sec = t.elapsed_seconds();
        rows.push_back({name, sec, static_cast<double>(queries.rows()) / std::max(sec, 1e-12), m});
        std::cout << name << "\n"
                  << "  rank_sec=" << sec
                  << "  qps=" << (static_cast<double>(queries.rows()) / std::max(sec, 1e-12))
                  << "  top1@" << args.k << "=" << m.top1_hit_rate
                  << "  recall@" << args.k << "=" << m.overlap_recall << '\n';
    };

    run("[Method 1] closed-form MLE  sigma=sqrt(M2/s)", [&](int qi, int i) {
        return Q.estimate_closed_form(code_q, qi, code_db, i);
    }, /*higher*/ false);

    run("[Method 2] exact MLE Newton", [&](int qi, int i) {
        return Q.estimate_bias_corrected(code_q, qi, code_db, i);
    }, /*higher*/ false);

    if (args.enable_lut && Q.lut_enabled()) {
        run("[Method 3] (u,v) lookup-table", [&](int qi, int i) {
            return Q.estimate_lookup_table(code_q, qi, code_db, i);
        }, /*higher*/ false);
    }

    if (args.rank_only) {
        run("[Rank-in-hash-space] M2 (integer)", [&](int qi, int i) {
            return static_cast<float>(FreQuantCpu::rank_score(code_q, qi, code_db, i));
        }, /*higher*/ false);
        run("[Collision count] C(q,o) (popcount-friendly)", [&](int qi, int i) {
            return static_cast<float>(FreQuantCpu::collision_count(code_q, qi, code_db, i));
        }, /*higher*/ true);
    }

    if (!args.csv_out.empty()) {
        std::ofstream out(args.csv_out);
        out << "dataset_prefix,base_rows,query_rows,dim,s,B,p_tau,k,scoring_mode,rank_sec,qps,top1_at_k,recall_at_k,code_bytes,raw_fp32_bytes\n";
        for (const auto& row : rows) {
            out << source_name << ',' << db.rows() << ',' << queries.rows() << ','
                << db.cols() << ',' << args.s << ',' << args.B << ',' << args.p_tau << ','
                << args.k << ',' << '"' << row.name << '"' << ',' << row.rank_sec << ','
                << row.qps << ',' << row.metrics.top1_hit_rate << ',' << row.metrics.overlap_recall << ','
                << code_bytes << ',' << raw_bytes << '\n';
        }
        std::cout << "Wrote " << args.csv_out << '\n';
    }

    return 0;
}
