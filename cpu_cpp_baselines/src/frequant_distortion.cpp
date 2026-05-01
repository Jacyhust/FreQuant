// L2-distance estimation distortion comparison: RaBitQ-Extended vs
// TurboQuant (MSE / Prod) vs FreQuant. Setting (per user request):
//   s = d (number of FreQuant projections equals the original dim)
//   B = 4
//
// For each query q and database point o we compute:
//   d_true(q,o)  = ||q - o||_2
//   d_hat (q,o)  via each quantizer:
//     RaBitQ / TurboQuant: ||q - decode(encode(o))||_2  (asymmetric)
//     FreQuant: estimate_closed_form(Q(q), Q(o))         (symmetric)
//
// Reports:
//   - per-pair L2 RMSE          : sqrt( mean (d_hat - d_true)^2 )
//   - per-pair relative L2 RMSE : sqrt( mean ((d_hat - d_true)/d_true)^2 )
//   - mean signed bias          : mean (d_hat - d_true)
//   - normalised distortion     : mean (d_hat - d_true)^2 / mean d_true^2
#include "common.hpp"
#include "exrabitq_cpu.hpp"
#include "turboquant_cpu.hpp"
#include "frequant_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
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
    int B = 4;
    int seed = 42;
    int threads = 1;
    int max_base = -1;
    int max_query = -1;
    float p_tau = 0.005f;
    int lloyd_grid = 1024;
    std::string csv_out; // optional
    int freq_B = -1;     // FreQuant B override (default = B)
    int freq_s_mult = 1; // FreQuant s = freq_s_mult * d
};

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&]() { return std::string(argv[++i]); };
        if (k == "--dataset-prefix") a.dataset_prefix = need();
        else if (k == "--B") a.B = std::stoi(need());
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

struct DistortionStats {
    double rmse = 0.0;
    double rel_rmse = 0.0;
    double bias = 0.0;
    double normalised = 0.0;
    double mean_true = 0.0;
    double encode_sec = 0.0;
};

template <class ScoreFn>
static DistortionStats sweep(
    const MatrixXfRM& db, const MatrixXfRM& queries, ScoreFn&& score
) {
    const int nb = static_cast<int>(db.rows());
    const int nq = static_cast<int>(queries.rows());
    VectorXf db_n2 = row_squared_norms(db);
    VectorXf q_n2  = row_squared_norms(queries);

    double sq_err = 0.0, rel_sq = 0.0, bias = 0.0;
    double sum_true2 = 0.0, sum_true = 0.0;
    long long count = 0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : sq_err, rel_sq, bias, sum_true2, sum_true, count) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < nq; ++qi) {
        Eigen::VectorXf ip = db * queries.row(qi).transpose();
        for (int i = 0; i < nb; ++i) {
            float d2_true = std::max(0.0f, db_n2(i) + q_n2(qi) - 2.0f * ip(i));
            float dt = std::sqrt(d2_true);
            float dh = score(qi, i);
            float diff = dh - dt;
            sq_err += static_cast<double>(diff) * diff;
            if (dt > 1e-6f) {
                double r = static_cast<double>(diff) / dt;
                rel_sq += r * r;
            }
            bias += diff;
            sum_true2 += static_cast<double>(dt) * dt;
            sum_true += dt;
            ++count;
        }
    }
    DistortionStats s;
    s.rmse = std::sqrt(sq_err / count);
    s.rel_rmse = std::sqrt(rel_sq / count);
    s.bias = bias / count;
    s.normalised = sq_err / std::max(sum_true2, 1e-30);
    s.mean_true = sum_true / count;
    return s;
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

    std::cout << "L2-distance distortion comparison\n";
    std::cout << "  dataset_prefix=" << args.dataset_prefix << '\n';
    std::cout << "  db=" << db.rows() << " queries=" << queries.rows()
              << " dim=" << d << "  s_FreQuant=" << s_freq
              << "  B(baselines)=" << args.B << "  B(FreQuant)=" << args.freq_B << '\n';
    std::cout << "  threads=" << args.threads << '\n';

    std::vector<std::tuple<std::string, DistortionStats, double, double>> rows;
    // (name, stats, encode_sec, code_bytes_per_vec)

    auto bytes_per_vec_fp = [&](int bits) {
        return static_cast<double>(d) * bits / 8.0; // per-dim quantization assumption
    };

    // ----- ExRaBitQ -----
    {
        ExRaBitQCpuReference quant(d, args.B, static_cast<uint32_t>(args.seed));
        Timer t;
        MatrixXfRM approx = quant.quantize_dequantize(db);
        double enc = t.elapsed_seconds();
        VectorXf approx_n2 = row_squared_norms(approx);
        VectorXf q_n2 = row_squared_norms(queries);
        DistortionStats st = sweep(db, queries, [&](int qi, int i) {
            float ip = approx.row(i).dot(queries.row(qi));
            float d2 = std::max(0.0f, approx_n2(i) + q_n2(qi) - 2.0f * ip);
            return std::sqrt(d2);
        });
        st.encode_sec = enc;
        rows.emplace_back("ExRaBitQ", st, enc, bytes_per_vec_fp(args.B));
    }

    // ----- TurboQuantMSE -----
    {
        TurboQuantMSECpu quant(d, args.B, static_cast<uint32_t>(args.seed), args.lloyd_grid);
        Timer t;
        MatrixXfRM approx = quant.quantize_dequantize(db);
        double enc = t.elapsed_seconds();
        VectorXf approx_n2 = row_squared_norms(approx);
        VectorXf q_n2 = row_squared_norms(queries);
        DistortionStats st = sweep(db, queries, [&](int qi, int i) {
            float ip = approx.row(i).dot(queries.row(qi));
            float d2 = std::max(0.0f, approx_n2(i) + q_n2(qi) - 2.0f * ip);
            return std::sqrt(d2);
        });
        st.encode_sec = enc;
        rows.emplace_back("TurboQuantMSE", st, enc, bytes_per_vec_fp(args.B));
    }

    // ----- TurboQuantProd -----
    {
        TurboQuantProdCpu quant(d, args.B, static_cast<uint32_t>(args.seed), args.lloyd_grid);
        Timer t;
        MatrixXfRM approx = quant.quantize_dequantize(db);
        double enc = t.elapsed_seconds();
        VectorXf approx_n2 = row_squared_norms(approx);
        VectorXf q_n2 = row_squared_norms(queries);
        DistortionStats st = sweep(db, queries, [&](int qi, int i) {
            float ip = approx.row(i).dot(queries.row(qi));
            float d2 = std::max(0.0f, approx_n2(i) + q_n2(qi) - 2.0f * ip);
            return std::sqrt(d2);
        });
        st.encode_sec = enc;
        rows.emplace_back("TurboQuantProd", st, enc, bytes_per_vec_fp(args.B));
    }

    // ----- FreQuant (s = freq_s_mult * d, B = freq_B) -----
    {
        FreQuantConfig cfg;
        cfg.s = s_freq;
        cfg.B = args.freq_B;
        cfg.p_tau = args.p_tau;
        cfg.seed = static_cast<uint32_t>(args.seed);
        FreQuantCpu Q(d, cfg);
        Q.fit(db);
        Timer t;
        FreQuantCode cdb = Q.encode(db);
        FreQuantCode cq  = Q.encode(queries);
        double enc = t.elapsed_seconds();
        DistortionStats st = sweep(db, queries, [&](int qi, int i) {
            return Q.estimate_closed_form(cq, qi, cdb, i);
        });
        st.encode_sec = enc;
        double freq_bpv = static_cast<double>(s_freq) * args.freq_B / 8.0;
        rows.emplace_back("FreQuant(M1 closed-form)", st, enc, freq_bpv);
    }

    // Print table.
    std::cout << '\n';
    std::cout << std::left << std::setw(28) << "method"
              << std::setw(12) << "rmse"
              << std::setw(12) << "rel_rmse"
              << std::setw(12) << "bias"
              << std::setw(14) << "normalised"
              << std::setw(12) << "mean_true"
              << std::setw(12) << "encode_s"
              << std::setw(14) << "bytes_per_vec"
              << '\n';
    std::cout << std::string(118, '-') << '\n';
    std::cout << std::fixed << std::setprecision(6);
    for (auto& r : rows) {
        const auto& name = std::get<0>(r);
        const auto& st = std::get<1>(r);
        double enc = std::get<2>(r);
        double bpv = std::get<3>(r);
        std::cout << std::left << std::setw(28) << name
                  << std::setw(12) << st.rmse
                  << std::setw(12) << st.rel_rmse
                  << std::setw(12) << st.bias
                  << std::setw(14) << st.normalised
                  << std::setw(12) << st.mean_true
                  << std::setw(12) << enc
                  << std::setw(14) << bpv
                  << '\n';
    }

    if (!args.csv_out.empty()) {
        std::ofstream out(args.csv_out);
        out << "method,rmse,rel_rmse,bias,normalised,mean_true,encode_sec,bytes_per_vec\n";
        out << std::scientific << std::setprecision(8);
        for (auto& r : rows) {
            const auto& name = std::get<0>(r);
            const auto& st = std::get<1>(r);
            double enc = std::get<2>(r);
            double bpv = std::get<3>(r);
            out << name << ',' << st.rmse << ',' << st.rel_rmse << ','
                << st.bias << ',' << st.normalised << ',' << st.mean_true << ','
                << enc << ',' << bpv << '\n';
        }
        std::cout << "\nWrote " << args.csv_out << '\n';
    }

    return 0;
}
