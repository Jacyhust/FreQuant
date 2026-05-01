// Frequency-model self-evaluation for FreQuant.
//
// The runner fixes buckets of query/base pairs by their true normalized L2
// distance sigma*=||q-o||/w, sweeps s, and reports:
//   - empirical hash-difference distribution vs calibrated p_t(sigma*)
//   - total-variation distance
//   - Method-1 sigma-hat bias/variance/RMSE
#include "common.hpp"
#include "frequant_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

namespace {

struct Args {
    std::string dataset = "dbpedia1536";
    std::string dataset_root = "/home/xizhao/dataset";
    int max_base = -1;
    int max_query = -1;
    int sample_pairs = 4096;
    int pair_buckets = 3;
    std::string s_values = "16,32,64,128,256,512,1024";
    int B = 4;
    float p_tau = 0.005f;
    int seed = 42;
    int threads = 1;
    int calib_samples = 200000;
    std::string summary_csv;
    std::string overlay_csv;
};

std::vector<int> parse_ints(const std::string& text) {
    std::vector<int> values;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) {
        if (!token.empty()) values.push_back(std::stoi(token));
    }
    return values;
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        auto need = [&]() { return std::string(argv[++i]); };
        if (key == "--dataset") args.dataset = need();
        else if (key == "--dataset-root") args.dataset_root = need();
        else if (key == "--max-base") args.max_base = std::stoi(need());
        else if (key == "--max-query") args.max_query = std::stoi(need());
        else if (key == "--sample-pairs") args.sample_pairs = std::stoi(need());
        else if (key == "--pair-buckets") args.pair_buckets = std::stoi(need());
        else if (key == "--s-values") args.s_values = need();
        else if (key == "--B") args.B = std::stoi(need());
        else if (key == "--p-tau") args.p_tau = std::stof(need());
        else if (key == "--seed") args.seed = std::stoi(need());
        else if (key == "--threads") args.threads = std::stoi(need());
        else if (key == "--calib-samples") args.calib_samples = std::stoi(need());
        else if (key == "--summary-csv") args.summary_csv = need();
        else if (key == "--overlay-csv") args.overlay_csv = need();
    }
    return args;
}

struct PairSample {
    int query_id = 0;
    int base_id = 0;
    float distance = 0.0f;
    float sigma = 0.0f;
};

std::vector<PairSample> sample_pairs(
    const MatrixXfRM& db,
    const MatrixXfRM& queries,
    int count,
    float w,
    int seed
) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::uniform_int_distribution<int> query_dist(0, static_cast<int>(queries.rows()) - 1);
    std::uniform_int_distribution<int> base_dist(0, static_cast<int>(db.rows()) - 1);
    std::vector<PairSample> pairs;
    pairs.reserve(count);
    for (int i = 0; i < count; ++i) {
        int qi = query_dist(rng);
        int bi = base_dist(rng);
        float d = (queries.row(qi) - db.row(bi)).norm();
        pairs.push_back({qi, bi, d, d / std::max(w, 1e-12f)});
    }
    std::sort(pairs.begin(), pairs.end(), [](const auto& left, const auto& right) {
        return left.sigma < right.sigma;
    });
    return pairs;
}

std::vector<double> calibrated_probabilities(double sigma, int max_t, int samples, int seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::normal_distribution<double> normal(0.0, std::max(sigma, 1e-9));
    std::uniform_real_distribution<double> offset(0.0, 1.0);
    std::vector<double> counts(max_t + 1, 0.0);
    for (int i = 0; i < samples; ++i) {
        double u = offset(rng);
        double z = normal(rng);
        int diff = static_cast<int>(std::abs(std::floor(u + z) - std::floor(u)));
        if (diff > max_t) diff = max_t;
        counts[diff] += 1.0;
    }
    for (double& value : counts) value /= std::max(1, samples);
    return counts;
}

}  // namespace

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
#ifdef _OPENMP
    omp_set_num_threads(args.threads);
#endif
    Eigen::setNbThreads(args.threads);

    std::vector<int> s_list = parse_ints(args.s_values);
    int max_s = *std::max_element(s_list.begin(), s_list.end());
    DatasetBundle data = load_dataset(args.dataset_root, args.dataset, args.max_base, args.max_query, 0);

    FreQuantConfig cfg;
    cfg.s = max_s;
    cfg.B = args.B;
    cfg.p_tau = args.p_tau;
    cfg.seed = static_cast<uint32_t>(args.seed);
    FreQuantCpu quantizer(static_cast<int>(data.db.cols()), cfg);

    Timer fit_timer;
    quantizer.fit(data.db);
    double fit_sec = fit_timer.elapsed_seconds();

    std::vector<PairSample> pairs = sample_pairs(data.db, data.queries, args.sample_pairs, quantizer.w(), args.seed + 17);
    MatrixXfRM left(pairs.size(), data.db.cols());
    MatrixXfRM right(pairs.size(), data.db.cols());
    for (int i = 0; i < static_cast<int>(pairs.size()); ++i) {
        left.row(i) = data.queries.row(pairs[i].query_id);
        right.row(i) = data.db.row(pairs[i].base_id);
    }
    FreQuantCode left_code = quantizer.encode(left);
    FreQuantCode right_code = quantizer.encode(right);

    std::ofstream summary(args.summary_csv);
    std::ofstream overlay(args.overlay_csv);
    if (summary) {
        summary << "dataset,base_rows,query_rows,dim,B,p_tau,max_s,fit_sec,bucket_id,pair_count,sigma_star,s,tv,bias,variance,rmse,mean_sigma_hat,std_sigma_hat\n";
    }
    if (overlay) {
        overlay << "dataset,bucket_id,sigma_star,s,t,empirical_p,calibrated_p\n";
    }

    const int levels = 1 << args.B;
    const int max_t = levels - 1;
    std::cout << "Frequency self-evaluation\n"
              << "  dataset=" << args.dataset << " base=" << data.db.rows()
              << " queries=" << data.queries.rows() << " dim=" << data.db.cols()
              << " B=" << args.B << " max_s=" << max_s
              << " fit_sec=" << fit_sec << " w=" << quantizer.w() << '\n';

    for (int bucket = 0; bucket < args.pair_buckets; ++bucket) {
        int begin = static_cast<int>(pairs.size()) * bucket / args.pair_buckets;
        int end = static_cast<int>(pairs.size()) * (bucket + 1) / args.pair_buckets;
        if (begin >= end) continue;
        double sigma_star = 0.0;
        for (int i = begin; i < end; ++i) sigma_star += pairs[i].sigma;
        sigma_star /= static_cast<double>(end - begin);
        std::vector<double> calibrated = calibrated_probabilities(
            sigma_star, max_t, args.calib_samples, args.seed + 1009 * bucket);

        for (int s : s_list) {
            std::vector<double> hist(max_t + 1, 0.0);
            std::vector<double> sigma_hat;
            sigma_hat.reserve(end - begin);
            for (int i = begin; i < end; ++i) {
                int m2 = 0;
                for (int j = 0; j < s; ++j) {
                    int diff = std::abs(static_cast<int>(left_code.codes(i, j)) - static_cast<int>(right_code.codes(i, j)));
                    if (diff > max_t) diff = max_t;
                    hist[diff] += 1.0;
                    m2 += diff * diff;
                }
                sigma_hat.push_back(std::sqrt(static_cast<double>(m2) / static_cast<double>(s)));
            }
            const double denom = static_cast<double>(end - begin) * s;
            double tv = 0.0;
            for (int t = 0; t <= max_t; ++t) {
                double empirical = hist[t] / std::max(denom, 1.0);
                tv += std::abs(empirical - calibrated[t]);
                if (overlay) {
                    overlay << args.dataset << ',' << bucket << ',' << sigma_star << ',' << s << ','
                            << t << ',' << empirical << ',' << calibrated[t] << '\n';
                }
            }
            tv *= 0.5;

            double mean_hat = std::accumulate(sigma_hat.begin(), sigma_hat.end(), 0.0) /
                              std::max<size_t>(1, sigma_hat.size());
            double bias = 0.0, var = 0.0, rmse = 0.0;
            for (int idx = 0; idx < static_cast<int>(sigma_hat.size()); ++idx) {
                double err = sigma_hat[idx] - pairs[begin + idx].sigma;
                bias += err;
                rmse += err * err;
                double centered = sigma_hat[idx] - mean_hat;
                var += centered * centered;
            }
            bias /= std::max<size_t>(1, sigma_hat.size());
            rmse = std::sqrt(rmse / std::max<size_t>(1, sigma_hat.size()));
            var /= std::max<size_t>(1, sigma_hat.size());
            double std_hat = std::sqrt(var);

            std::cout << "  bucket=" << bucket << " s=" << s
                      << " sigma*=" << sigma_star << " tv=" << tv
                      << " bias=" << bias << " var=" << var << " rmse=" << rmse << '\n';
            if (summary) {
                summary << args.dataset << ',' << data.db.rows() << ',' << data.queries.rows() << ','
                        << data.db.cols() << ',' << args.B << ',' << args.p_tau << ',' << max_s << ','
                        << fit_sec << ',' << bucket << ',' << (end - begin) << ',' << sigma_star << ','
                        << s << ',' << tv << ',' << bias << ',' << var << ',' << rmse << ','
                        << mean_hat << ',' << std_hat << '\n';
            }
        }
    }
    return 0;
}