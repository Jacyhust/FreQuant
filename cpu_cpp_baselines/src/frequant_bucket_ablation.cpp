// Distribution-aware bucketization ablation for FreQuant.
//
// Variants:
//   full              : quantile tails + unified Delta (FreQuant encoder)
//   lsh_mod           : textbook LSH-style random offset, low-B residue only
//   minmax            : min/max bounds + unified Delta
//   per_coordinate    : quantile tails + per-coordinate bucket widths
//
// All metrics are L2/Euclidean; DBpedia is intentionally not treated as IP.
#include "common.hpp"
#include "frequant_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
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
    int s = -1;
    std::string B_values = "1,2,4,8";
    std::string p_tau_values = "0,0.0001,0.001,0.01";
    int k = 10;
    int seed = 42;
    int threads = 1;
    int sample_pairs = 200000;
    std::string csv_out;
};

std::vector<int> parse_ints(const std::string& text) {
    std::vector<int> values;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) if (!token.empty()) values.push_back(std::stoi(token));
    return values;
}

std::vector<float> parse_floats(const std::string& text) {
    std::vector<float> values;
    std::stringstream stream(text);
    std::string token;
    while (std::getline(stream, token, ',')) if (!token.empty()) values.push_back(std::stof(token));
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
        else if (key == "--s") args.s = std::stoi(need());
        else if (key == "--B-values") args.B_values = need();
        else if (key == "--p-tau-values") args.p_tau_values = need();
        else if (key == "--k") args.k = std::stoi(need());
        else if (key == "--seed") args.seed = std::stoi(need());
        else if (key == "--threads") args.threads = std::stoi(need());
        else if (key == "--sample-pairs") args.sample_pairs = std::stoi(need());
        else if (key == "--csv-out") args.csv_out = need();
    }
    return args;
}

enum class Variant { Full, LshMod, MinMax, PerCoordinate };

std::string variant_name(Variant variant) {
    switch (variant) {
        case Variant::Full: return "full";
        case Variant::LshMod: return "lsh_mod";
        case Variant::MinMax: return "minmax";
        case Variant::PerCoordinate: return "per_coordinate";
    }
    return "unknown";
}

struct Encoded {
    FreQuantCode code;
    Eigen::VectorXf w_per_dim;
    float global_w = 1.0f;
    bool per_coordinate = false;
    double entropy = 0.0;
    double utilization = 0.0;
    double clipping_rate = 0.0;
    double encode_sec = 0.0;
};

struct Params {
    Eigen::VectorXf lb;
    Eigen::VectorXf ub;
    Eigen::VectorXf offset;
    Eigen::VectorXf w_per_dim;
    float global_w = 1.0f;
    bool per_coordinate = false;
    bool modulo = false;
    Eigen::VectorXf random_offset;
};

Params fit_params(const MatrixXfRM& Z, Variant variant, int B, float p_tau, int seed) {
    const int n = static_cast<int>(Z.rows());
    const int s = static_cast<int>(Z.cols());
    const int levels = 1 << B;
    Params params;
    params.lb.resize(s);
    params.ub.resize(s);
    params.offset.resize(s);
    params.w_per_dim.resize(s);
    params.random_offset.setZero(s);

    if (variant == Variant::LshMod) {
        double std_sum = 0.0;
        for (int j = 0; j < s; ++j) {
            double mean = 0.0;
            for (int i = 0; i < n; ++i) mean += Z(i, j);
            mean /= std::max(1, n);
            double var = 0.0;
            for (int i = 0; i < n; ++i) {
                double centered = Z(i, j) - mean;
                var += centered * centered;
            }
            std_sum += std::sqrt(var / std::max(1, n - 1));
        }
        params.global_w = static_cast<float>(2.0 * std_sum / std::max(1, s) / std::max(1, levels));
        params.global_w = std::max(params.global_w, 1e-6f);
        params.w_per_dim.setConstant(s, params.global_w);
        params.modulo = true;
        std::mt19937 rng(static_cast<uint32_t>(seed));
        std::uniform_real_distribution<float> dist(0.0f, params.global_w);
        for (int j = 0; j < s; ++j) params.random_offset(j) = dist(rng);
        return params;
    }

    const float ql = p_tau * 0.5f;
    const float qh = 1.0f - ql;
    const int idx_lo = std::clamp(static_cast<int>(std::floor(ql * n)), 0, n - 1);
    const int idx_hi = std::clamp(static_cast<int>(std::floor(qh * n)), 0, n - 1);
    std::vector<float> col(n);
    float width_max = 0.0f;
    for (int j = 0; j < s; ++j) {
        for (int i = 0; i < n; ++i) col[i] = Z(i, j);
        float lo = 0.0f, hi = 0.0f;
        if (variant == Variant::MinMax) {
            auto mm = std::minmax_element(col.begin(), col.end());
            lo = *mm.first;
            hi = *mm.second;
        } else {
            std::nth_element(col.begin(), col.begin() + idx_lo, col.end());
            lo = col[idx_lo];
            std::nth_element(col.begin(), col.begin() + idx_hi, col.end());
            hi = col[idx_hi];
        }
        if (hi < lo) std::swap(hi, lo);
        params.lb(j) = lo;
        params.ub(j) = hi;
        width_max = std::max(width_max, hi - lo);
    }
    params.global_w = std::max(width_max, 1e-6f) / static_cast<float>(levels);
    params.per_coordinate = variant == Variant::PerCoordinate;
    for (int j = 0; j < s; ++j) {
        float width = std::max(params.ub(j) - params.lb(j), 1e-6f);
        params.w_per_dim(j) = params.per_coordinate ? width / static_cast<float>(levels) : params.global_w;
        params.offset(j) = -0.5f * (params.lb(j) + params.ub(j));
    }
    return params;
}

Encoded encode_projected(const MatrixXfRM& Z, const Params& params, int B) {
    Timer timer;
    const int rows = static_cast<int>(Z.rows());
    const int s = static_cast<int>(Z.cols());
    const int levels = 1 << B;
    const int max_level = levels - 1;
    Encoded out;
    out.code.codes.resize(rows, s);
    out.code.bits = B;
    if (B <= 8) out.code.bytes.assign(static_cast<size_t>(rows) * s, 0);
    out.global_w = params.global_w;
    out.w_per_dim = params.w_per_dim;
    out.per_coordinate = params.per_coordinate;

    long long clipped = 0;
    std::vector<long long> counts(static_cast<size_t>(s) * levels, 0);
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : clipped) schedule(static)
#endif
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < s; ++j) {
            int q = 0;
            bool was_clipped = false;
            if (params.modulo) {
                float v = (Z(i, j) + params.random_offset(j)) / params.global_w;
                int raw = static_cast<int>(std::floor(v));
                q = raw % levels;
                if (q < 0) q += levels;
            } else {
                float v = (Z(i, j) + params.offset(j)) / params.w_per_dim(j) + 0.5f * static_cast<float>(levels);
                q = static_cast<int>(std::floor(v));
                if (q < 0) { q = 0; was_clipped = true; }
                else if (q > max_level) { q = max_level; was_clipped = true; }
            }
            out.code.codes(i, j) = static_cast<uint16_t>(q);
            if (!out.code.bytes.empty()) out.code.bytes[static_cast<size_t>(i) * s + j] = static_cast<uint8_t>(q);
            if (was_clipped) ++clipped;
        }
    }

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < s; ++j) {
            ++counts[static_cast<size_t>(j) * levels + out.code.codes(i, j)];
        }
    }
    double entropy_sum = 0.0;
    double util_sum = 0.0;
    for (int j = 0; j < s; ++j) {
        int nonempty = 0;
        double entropy = 0.0;
        for (int level = 0; level < levels; ++level) {
            long long c = counts[static_cast<size_t>(j) * levels + level];
            if (c == 0) continue;
            ++nonempty;
            double p = static_cast<double>(c) / std::max(1, rows);
            entropy -= p * std::log(p);
        }
        entropy_sum += entropy / std::log(static_cast<double>(levels));
        util_sum += static_cast<double>(nonempty) / static_cast<double>(levels);
    }
    out.entropy = entropy_sum / std::max(1, s);
    out.utilization = util_sum / std::max(1, s);
    out.clipping_rate = static_cast<double>(clipped) / std::max(1.0, static_cast<double>(rows) * s);
    out.encode_sec = timer.elapsed_seconds();
    return out;
}

double score_distance(const Encoded& left, int li, const Encoded& right, int ri) {
    const int s = static_cast<int>(left.code.codes.cols());
    if (!left.per_coordinate) {
        int m2 = FreQuantCpu::rank_score(left.code, li, right.code, ri);
        return static_cast<double>(left.global_w) * std::sqrt(static_cast<double>(m2) / std::max(1, s));
    }
    double acc = 0.0;
    for (int j = 0; j < s; ++j) {
        int diff = static_cast<int>(left.code.codes(li, j)) - static_cast<int>(right.code.codes(ri, j));
        double scaled = static_cast<double>(diff) * left.w_per_dim(j);
        acc += scaled * scaled;
    }
    return std::sqrt(acc / std::max(1, s));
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
        for (int i = 0; i < nb; ++i) scored[i] = {db_norms(i) - 2.0f * ip(i) + qn, i};
        std::partial_sort(scored.begin(), scored.begin() + eff, scored.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (int r = 0; r < eff; ++r) truth[qi][r] = scored[r].second;
    }
    return truth;
}

RecallMetrics recall_l2_codes(const Encoded& db_code, const Encoded& query_code,
                              const std::vector<std::vector<int>>& truth, int k) {
    const int nb = static_cast<int>(db_code.code.codes.rows());
    const int nq = static_cast<int>(query_code.code.codes.rows());
    const int s = static_cast<int>(db_code.code.codes.cols());
    const int eff = std::min(k, nb);

    if (db_code.per_coordinate) {
        MatrixXfRM db_scaled(nb, s);
        MatrixXfRM query_scaled(nq, s);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < nb; ++i) {
            for (int j = 0; j < s; ++j) {
                db_scaled(i, j) = static_cast<float>(db_code.code.codes(i, j)) * db_code.w_per_dim(j);
            }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < nq; ++i) {
            for (int j = 0; j < s; ++j) {
                query_scaled(i, j) = static_cast<float>(query_code.code.codes(i, j)) * query_code.w_per_dim(j);
            }
        }
        VectorXf db_norms = row_squared_norms(db_scaled);
        VectorXf query_norms = row_squared_norms(query_scaled);
        double top1 = 0.0, recall = 0.0;
        for (int qi = 0; qi < nq; ++qi) {
            Eigen::VectorXf ip = db_scaled * query_scaled.row(qi).transpose();
            std::vector<std::pair<float, int>> scored(nb);
            for (int bi = 0; bi < nb; ++bi) {
                scored[bi] = {db_norms(bi) - 2.0f * ip(bi) + query_norms(qi), bi};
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
        return {static_cast<float>(top1 / nq), static_cast<float>(recall / nq)};
    }

    double top1 = 0.0, recall = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : top1, recall) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < nq; ++qi) {
        std::vector<std::pair<double, int>> scored(nb);
        for (int bi = 0; bi < nb; ++bi) scored[bi] = {score_distance(query_code, qi, db_code, bi), bi};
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
    return {static_cast<float>(top1 / nq), static_cast<float>(recall / nq)};
}

double rmse_sample(const MatrixXfRM& db, const MatrixXfRM& queries,
                   const Encoded& db_code, const Encoded& query_code,
                   int sample_pairs, int seed) {
    std::mt19937 rng(static_cast<uint32_t>(seed));
    std::uniform_int_distribution<int> qdist(0, static_cast<int>(queries.rows()) - 1);
    std::uniform_int_distribution<int> bdist(0, static_cast<int>(db.rows()) - 1);
    double sq = 0.0;
    for (int i = 0; i < sample_pairs; ++i) {
        int qi = qdist(rng);
        int bi = bdist(rng);
        double truth = (queries.row(qi) - db.row(bi)).norm();
        double approx = score_distance(query_code, qi, db_code, bi);
        double err = approx - truth;
        sq += err * err;
    }
    return std::sqrt(sq / std::max(1, sample_pairs));
}

}  // namespace

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
#ifdef _OPENMP
    omp_set_num_threads(args.threads);
#endif
    Eigen::setNbThreads(args.threads);

    DatasetBundle data = load_dataset(args.dataset_root, args.dataset, args.max_base, args.max_query, 0);
    const int dim = static_cast<int>(data.db.cols());
    const int s = args.s > 0 ? args.s : dim;
    std::vector<int> B_list = parse_ints(args.B_values);
    std::vector<float> p_tau_list = parse_floats(args.p_tau_values);

    std::mt19937 rng(static_cast<uint32_t>(args.seed));
    MatrixXfRM A = random_normal_matrix(s, dim, rng);
    Timer projection_timer;
    MatrixXfRM Zdb = data.db * A.transpose();
    MatrixXfRM Zq = data.queries * A.transpose();
    double projection_sec = projection_timer.elapsed_seconds();

    Timer truth_timer;
    std::vector<std::vector<int>> truth = truth_topk_l2(data.db, data.queries, args.k);
    double truth_sec = truth_timer.elapsed_seconds();

    std::ofstream csv(args.csv_out);
    if (csv) {
        csv << "dataset,base_rows,query_rows,dim,s,variant,B,p_tau,projection_sec,truth_sec,encode_sec,encode_throughput_vec_s,entropy,utilization,clipping_rate,rmse_sample,top1_at_k,recall_at_k,k,sample_pairs\n";
        csv.flush();
    }

    std::cout << "Bucketization ablation\n"
              << "  dataset=" << args.dataset << " base=" << data.db.rows()
              << " queries=" << data.queries.rows() << " dim=" << dim
              << " s=" << s << " projection_sec=" << projection_sec
              << " truth_sec=" << truth_sec << '\n';

    const std::vector<Variant> variants = {Variant::Full, Variant::LshMod, Variant::MinMax, Variant::PerCoordinate};
    for (int B : B_list) {
        for (float p_tau : p_tau_list) {
            for (Variant variant : variants) {
                Params params = fit_params(Zdb, variant, B, p_tau, args.seed + 13 * B);
                Encoded db_code = encode_projected(Zdb, params, B);
                Encoded query_code = encode_projected(Zq, params, B);
                query_code.global_w = db_code.global_w;
                query_code.w_per_dim = db_code.w_per_dim;
                query_code.per_coordinate = db_code.per_coordinate;
                Timer recall_timer;
                RecallMetrics recall = recall_l2_codes(db_code, query_code, truth, args.k);
                double recall_sec = recall_timer.elapsed_seconds();
                double rmse = rmse_sample(data.db, data.queries, db_code, query_code,
                                          args.sample_pairs, args.seed + 777);
                double encode_sec = db_code.encode_sec + query_code.encode_sec;
                double throughput = static_cast<double>(data.db.rows() + data.queries.rows()) /
                                    std::max(encode_sec + projection_sec, 1e-12);
                std::cout << "  B=" << B << " p_tau=" << p_tau
                          << " variant=" << variant_name(variant)
                          << " R@" << args.k << '=' << recall.overlap_recall
                          << " RMSE=" << rmse
                          << " entropy=" << db_code.entropy
                          << " clip=" << db_code.clipping_rate
                          << " recall_sec=" << recall_sec << '\n';
                if (csv) {
                    csv << args.dataset << ',' << data.db.rows() << ',' << data.queries.rows() << ','
                        << dim << ',' << s << ',' << variant_name(variant) << ',' << B << ','
                        << p_tau << ',' << projection_sec << ',' << truth_sec << ',' << encode_sec << ','
                        << throughput << ',' << db_code.entropy << ',' << db_code.utilization << ','
                        << db_code.clipping_rate << ',' << rmse << ',' << recall.top1_hit_rate << ','
                        << recall.overlap_recall << ',' << args.k << ',' << args.sample_pairs << '\n';
                    csv.flush();
                }
            }
        }
    }
    return 0;
}