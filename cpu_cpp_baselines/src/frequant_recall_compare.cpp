// Top-k recall comparison: ExRaBitQ / TurboQuantMSE / TurboQuantProd / FreQuant
// Same setting as frequant_distortion: s = d, B = 4 (per-vector budget = d*B/8).
//   - For asymmetric baselines we use recall_at_k_l2(q, db, approx_db, k).
//   - For FreQuant we encode db AND queries (symmetric) and rank with the
//     closed-form M2 estimator (= rank-in-hash-space; monotone with M1 distance).
//
// Reports per-query averaged top1@k (truth's #1 inside approx top-k) and
// recall@k (overlap |truth_topk ∩ approx_topk| / k).
#include "common.hpp"
#include "exrabitq_cpu.hpp"
#include "turboquant_cpu.hpp"
#include "frequant_cpu.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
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
    std::string dataset;
    std::string dataset_root = "/home/xizhao/dataset";
    int B = 4;
    int k = 10;
    int seed = 42;
    int threads = 1;
    int max_base = -1;
    int max_query = -1;
    float p_tau = 0.005f;
    int lloyd_grid = 1024;
    std::string csv_out;
    int freq_B = -1;
    int freq_s_mult = 1;
    int refine_N = 0;
};

static std::string infer_dataset_label(const Args& args, const std::string& source_name) {
    std::string name = args.dataset.empty() ? source_name : args.dataset;
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (name.find("gist") != std::string::npos) return "GIST1M";
    if (name.find("sift") != std::string::npos) return "SIFT10M";
    if (name.find("dbpedia3072") != std::string::npos || name.find("dbpedia-3072") != std::string::npos) return "DBpedia-3072";
    if (name.find("dbpedia1536") != std::string::npos || name.find("dbpedia-1536") != std::string::npos) return "DBpedia-1536";
    return args.dataset.empty() ? source_name : args.dataset;
}

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&]() { return std::string(argv[++i]); };
        if (k == "--dataset-prefix") a.dataset_prefix = need();
        else if (k == "--dataset") a.dataset = need();
        else if (k == "--dataset-root") a.dataset_root = need();
        else if (k == "--B") a.B = std::stoi(need());
        else if (k == "--k") a.k = std::stoi(need());
        else if (k == "--seed") a.seed = std::stoi(need());
        else if (k == "--threads") a.threads = std::stoi(need());
        else if (k == "--max-base") a.max_base = std::stoi(need());
        else if (k == "--max-query") a.max_query = std::stoi(need());
        else if (k == "--p-tau") a.p_tau = std::stof(need());
        else if (k == "--lloyd-grid") a.lloyd_grid = std::stoi(need());
        else if (k == "--csv-out") a.csv_out = need();
        else if (k == "--freq-B") a.freq_B = std::stoi(need());
        else if (k == "--freq-s-mult") a.freq_s_mult = std::stoi(need());
        else if (k == "--refine-N") a.refine_N = std::stoi(need());
    }
    if (a.freq_B < 0) a.freq_B = a.B;
    return a;
}

using ScoredList = std::vector<std::pair<float, int>>;

static std::vector<ScoredList> compute_truth_topk(
    const MatrixXfRM& db,
    const MatrixXfRM& queries,
    const VectorXf& db_n2,
    int k
) {
    const int nq = static_cast<int>(queries.rows());
    const int nb = static_cast<int>(db.rows());
    const int eff = std::min(k, nb);
    std::vector<ScoredList> truth_topk(nq);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < nq; ++qi) {
        Eigen::VectorXf ip = db * queries.row(qi).transpose();
        float qn = queries.row(qi).squaredNorm();
        ScoredList truth(nb);
        for (int i = 0; i < nb; ++i) {
            truth[i] = { db_n2(i) - 2.0f * ip(i) + qn, i };
        }
        std::partial_sort(truth.begin(), truth.begin() + eff, truth.end(),
            [](auto& a, auto& b) { return a.first < b.first; });
        truth.resize(eff);
        truth_topk[qi] = std::move(truth);
    }
    return truth_topk;
}

template <class FillApproxFn>
static RecallMetrics evaluate_with_candidates(
    const MatrixXfRM& db,
    const MatrixXfRM& queries,
    const VectorXf& db_n2,
    const std::vector<ScoredList>& truth_topk,
    int k,
    int refine_N,
    FillApproxFn&& fill_approx
) {
    const int nq = static_cast<int>(queries.rows());
    const int nb = static_cast<int>(db.rows());
    float hit = 0.0f, ovl = 0.0f;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : hit, ovl) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < nq; ++qi) {
        int eff = std::min(k, nb);
        int candidate_count = refine_N > 0 ? std::min(std::max(refine_N, eff), nb) : eff;
        ScoredList approx(nb);
        fill_approx(qi, approx);
        std::partial_sort(approx.begin(), approx.begin() + candidate_count, approx.end(),
            [](auto& a, auto& b) { return a.first < b.first; });
        RecallMetrics m;
        if (refine_N > 0) {
            ScoredList refined(candidate_count);
            const auto query = queries.row(qi);
            const float qn = query.squaredNorm();
            for (int rank = 0; rank < candidate_count; ++rank) {
                int base_id = approx[rank].second;
                float ip = db.row(base_id).dot(query);
                refined[rank] = { db_n2(base_id) - 2.0f * ip + qn, base_id };
            }
            std::partial_sort(refined.begin(), refined.begin() + eff, refined.end(),
                [](auto& a, auto& b) { return a.first < b.first; });
            m = evaluate_topk_lists(truth_topk[qi], refined, eff);
        }
        else {
            m = evaluate_topk_lists(truth_topk[qi], approx, eff);
        }
        hit += m.top1_hit_rate;
        ovl += m.overlap_recall;
    }
    return { hit / nq, ovl / nq };
}

static RecallMetrics evaluate_dequantized(
    const MatrixXfRM& db,
    const MatrixXfRM& queries,
    const VectorXf& db_n2,
    const std::vector<ScoredList>& truth_topk,
    const MatrixXfRM& approx,
    const VectorXf& approx_n2,
    int k,
    int refine_N
) {
    const int nq = static_cast<int>(queries.rows());
    const int nb = static_cast<int>(approx.rows());
    const int eff = std::min(k, nb);
    const int candidate_count = refine_N > 0 ? std::min(std::max(refine_N, eff), nb) : eff;
    float hit = 0.0f, ovl = 0.0f;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : hit, ovl) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < nq; ++qi) {
        Eigen::VectorXf ip = approx * queries.row(qi).transpose();
        const auto query = queries.row(qi);
        float qn = query.squaredNorm();
        ScoredList scored(nb);
        for (int i = 0; i < nb; ++i) {
            scored[i] = { std::max(0.0f, approx_n2(i) + qn - 2.0f * ip(i)), i };
        }
        std::partial_sort(scored.begin(), scored.begin() + candidate_count, scored.end(),
            [](auto& a, auto& b) { return a.first < b.first; });
        RecallMetrics m;
        if (refine_N > 0) {
            ScoredList refined(candidate_count);
            for (int rank = 0; rank < candidate_count; ++rank) {
                int base_id = scored[rank].second;
                float exact_ip = db.row(base_id).dot(query);
                refined[rank] = { db_n2(base_id) - 2.0f * exact_ip + qn, base_id };
            }
            std::partial_sort(refined.begin(), refined.begin() + eff, refined.end(),
                [](auto& a, auto& b) { return a.first < b.first; });
            m = evaluate_topk_lists(truth_topk[qi], refined, eff);
        }
        else {
            m = evaluate_topk_lists(truth_topk[qi], scored, eff);
        }
        hit += m.top1_hit_rate;
        ovl += m.overlap_recall;
    }
    return { hit / nq, ovl / nq };
}

static RecallMetrics evaluate_frequant(
    const MatrixXfRM& db,
    const MatrixXfRM& queries,
    const VectorXf& db_n2,
    const std::vector<ScoredList>& truth_topk,
    const FreQuantCode& database_code,
    const FreQuantCode& query_code,
    int k,
    int refine_N
) {
    return evaluate_with_candidates(db, queries, db_n2, truth_topk, k, refine_N,
        [&](int qi, ScoredList& scored) {
            const int nb = static_cast<int>(database_code.codes.rows());
            for (int i = 0; i < nb; ++i) {
                scored[i] = { static_cast<float>(FreQuantCpu::rank_score(query_code, qi, database_code, i)), i };
            }
        });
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
    }
    else {
        db = load_fbin_matrix(args.dataset_prefix + ".fbin", args.max_base, 0);
        queries = load_fbin_matrix(args.dataset_prefix + "_query.fbin", args.max_query, 0);
    }
    const int d = static_cast<int>(db.cols());
    const int s_freq = args.freq_s_mult * d;
    const std::string dataset_label = infer_dataset_label(args, source_name);

    std::cout << "Recall comparison\n"
        << "  dataset_source=" << source_name << '\n'
        << "  db=" << db.rows() << " queries=" << queries.rows() << " dim=" << d
        << "  s_FreQuant=" << s_freq << "  B(baselines)=" << args.B
        << "  B(FreQuant)=" << args.freq_B << "  k=" << args.k
        << "  refine_N=" << args.refine_N
        << "  threads=" << args.threads << '\n';

    const VectorXf db_n2 = row_squared_norms(db);
    Timer truth_timer;
    std::vector<ScoredList> truth_topk = compute_truth_topk(db, queries, db_n2, args.k);
    std::cout << "  truth_topk_sec=" << truth_timer.elapsed_seconds() << '\n';
    Eigen::setNbThreads(1);

    struct Row { std::string name; RecallMetrics m; double encode_sec; double eval_sec; double qps; double bytes_per_vec; };
    std::vector<Row> rows;

    auto bytes_per_vec = [&](int s, int bits) {
        return static_cast<double>(s) * bits / 8.0;
        };

        // ExRaBitQ
    {
        ExRaBitQCpuReference Q(d, args.B, static_cast<uint32_t>(args.seed));
        Timer t; MatrixXfRM approx = Q.quantize_dequantize(db); double enc = t.elapsed_seconds();
        VectorXf an2 = row_squared_norms(approx);
        Timer eval_timer;
        RecallMetrics m = evaluate_dequantized(db, queries, db_n2, truth_topk, approx, an2, args.k, args.refine_N);
        double eval_sec = eval_timer.elapsed_seconds();
        rows.push_back({ "ExRaBitQ", m, enc, eval_sec, static_cast<double>(queries.rows()) / std::max(eval_sec, 1e-12), bytes_per_vec(d, args.B) });
    }
    // TurboQuantMSE
    {
        TurboQuantMSECpu Q(d, args.B, static_cast<uint32_t>(args.seed), args.lloyd_grid);
        Timer t; MatrixXfRM approx = Q.quantize_dequantize(db); double enc = t.elapsed_seconds();
        VectorXf an2 = row_squared_norms(approx);
        Timer eval_timer;
        RecallMetrics m = evaluate_dequantized(db, queries, db_n2, truth_topk, approx, an2, args.k, args.refine_N);
        double eval_sec = eval_timer.elapsed_seconds();
        rows.push_back({ "TurboQuantMSE", m, enc, eval_sec, static_cast<double>(queries.rows()) / std::max(eval_sec, 1e-12), bytes_per_vec(d, args.B) });
    }
    // TurboQuantProd
    {
        TurboQuantProdCpu Q(d, args.B, static_cast<uint32_t>(args.seed), args.lloyd_grid);
        Timer t; MatrixXfRM approx = Q.quantize_dequantize(db); double enc = t.elapsed_seconds();
        VectorXf an2 = row_squared_norms(approx);
        Timer eval_timer;
        RecallMetrics m = evaluate_dequantized(db, queries, db_n2, truth_topk, approx, an2, args.k, args.refine_N);
        double eval_sec = eval_timer.elapsed_seconds();
        rows.push_back({ "TurboQuantProd", m, enc, eval_sec, static_cast<double>(queries.rows()) / std::max(eval_sec, 1e-12), bytes_per_vec(d, args.B) });
    }
    // FreQuant (symmetric, M1 closed-form)
    {
        FreQuantConfig cfg; cfg.s = s_freq; cfg.B = args.freq_B; cfg.p_tau = args.p_tau;
        cfg.seed = static_cast<uint32_t>(args.seed);
        FreQuantCpu Q(d, cfg);
        Q.fit(db);
        Timer t;
        FreQuantCode cdb = Q.encode(db);
        FreQuantCode cq = Q.encode(queries);
        double enc = t.elapsed_seconds();
        Eigen::setNbThreads(1);
        Timer eval_timer;
        RecallMetrics m = evaluate_frequant(db, queries, db_n2, truth_topk, cdb, cq, args.k, args.refine_N);
        double eval_sec = eval_timer.elapsed_seconds();
        rows.push_back({ "FreQuant(M1 sym.)", m, enc, eval_sec, static_cast<double>(queries.rows()) / std::max(eval_sec, 1e-12), bytes_per_vec(s_freq, args.freq_B) });
    }

    std::cout << '\n' << std::left << std::setw(28) << "method"
        << std::setw(14) << ("top1@" + std::to_string(args.k))
        << std::setw(14) << ("recall@" + std::to_string(args.k))
        << std::setw(12) << "encode_s"
        << std::setw(12) << "qps"
        << std::setw(14) << "bytes/vec" << '\n'
        << std::string(94, '-') << '\n'
        << std::fixed << std::setprecision(4);
    for (auto& r : rows) {
        std::cout << std::left << std::setw(28) << r.name
            << std::setw(14) << r.m.top1_hit_rate
            << std::setw(14) << r.m.overlap_recall
            << std::setw(12) << r.encode_sec
            << std::setw(12) << r.qps
            << std::setw(14) << r.bytes_per_vec << '\n';
    }

    if (!args.csv_out.empty()) {
        std::ofstream out(args.csv_out);
        out << "dataset,method,top1_at_k,recall_at_k,encode_sec,eval_sec,qps,bytes_per_vec,refine_N,k,base,queries,dim,threads,B_baseline,B_frequant,s_frequant\n";
        for (auto& r : rows) {
            out << dataset_label << ',' << r.name << ',' << r.m.top1_hit_rate << ',' << r.m.overlap_recall
                << ',' << r.encode_sec << ',' << r.eval_sec << ',' << r.qps << ','
                << r.bytes_per_vec << ',' << args.refine_N << ',' << args.k << ','
                << db.rows() << ',' << queries.rows() << ',' << d << ',' << args.threads << ','
                << args.B << ',' << args.freq_B << ',' << s_freq << '\n';
        }
        std::cout << "\nWrote " << args.csv_out << '\n';
    }
    return 0;
}
