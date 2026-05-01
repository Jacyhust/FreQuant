// Kernel-level attention / KV-cache experiment.
//
// The runner can consume exported K/Q/V tensors as .fbin matrices or fall back
// to the DBpedia embedding smoke split. It compares dense fp32 attention,
// TurboQuant dequantize-then-matmul baselines, and FreQuant decompression-free
// score recovery from symmetric codes.
#include "common.hpp"
#include "frequant_cpu.hpp"
#include "turboquant_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

struct Args {
    std::string dataset_prefix =
        "/home/xizhao/ANNS/vldb2027_may/tmp/dbpedia_smoke/dbpedia1536";
    std::string keys_fbin;
    std::string queries_fbin;
    std::string values_fbin;
    int s = 256;
    int B = 4;
    int dv = 64;
    int max_keys = 1024;
    int max_query = 32;
    int top_attn = 64;
    int threads = 1;
    int seed = 42;
    int lloyd_grid = 1024;
    std::string csv_out;
};

static Args parse_args(int argc, char** argv) {
    Args args;
    for (int arg_index = 1; arg_index < argc; ++arg_index) {
        std::string key = argv[arg_index];
        auto need = [&]() { return std::string(argv[++arg_index]); };
        if (key == "--dataset-prefix") args.dataset_prefix = need();
        else if (key == "--keys-fbin") args.keys_fbin = need();
        else if (key == "--queries-fbin") args.queries_fbin = need();
        else if (key == "--values-fbin") args.values_fbin = need();
        else if (key == "--s") args.s = std::stoi(need());
        else if (key == "--B") args.B = std::stoi(need());
        else if (key == "--dv") args.dv = std::stoi(need());
        else if (key == "--max-keys") args.max_keys = std::stoi(need());
        else if (key == "--max-query") args.max_query = std::stoi(need());
        else if (key == "--top-attn") args.top_attn = std::stoi(need());
        else if (key == "--threads") args.threads = std::stoi(need());
        else if (key == "--seed") args.seed = std::stoi(need());
        else if (key == "--lloyd-grid") args.lloyd_grid = std::stoi(need());
        else if (key == "--csv-out") args.csv_out = need();
    }
    return args;
}

static Eigen::VectorXf softmax(const Eigen::VectorXf& logits) {
    Eigen::VectorXf output = logits;
    float max_value = output.maxCoeff();
    output = (output.array() - max_value).exp();
    float normalizer = output.sum();
    output /= std::max(normalizer, 1e-30f);
    return output;
}

static MatrixXfRM make_prefix_values(const MatrixXfRM& keys, int value_dim) {
    MatrixXfRM values(keys.rows(), value_dim);
    values.setZero();
    const int copied_dim = std::min(value_dim, static_cast<int>(keys.cols()));
    values.leftCols(copied_dim) = keys.leftCols(copied_dim);
    return values;
}

struct AttentionGold {
    std::vector<Eigen::VectorXf> logits;
    std::vector<Eigen::VectorXf> outputs;
    double sec = 0.0;
};

static AttentionGold compute_gold_attention(
    const MatrixXfRM& keys,
    const MatrixXfRM& queries,
    const MatrixXfRM& values
) {
    const int key_count = static_cast<int>(keys.rows());
    const int query_count = static_cast<int>(queries.rows());
    const int key_dim = static_cast<int>(keys.cols());
    AttentionGold gold;
    gold.logits.resize(query_count);
    gold.outputs.resize(query_count);
    Timer timer;
    for (int query_id = 0; query_id < query_count; ++query_id) {
        Eigen::VectorXf logits(key_count);
        for (int key_id = 0; key_id < key_count; ++key_id) {
            logits(key_id) = queries.row(query_id).dot(keys.row(key_id)) /
                             std::sqrt(static_cast<float>(key_dim));
        }
        Eigen::VectorXf weights = softmax(logits);
        gold.logits[query_id] = logits;
        gold.outputs[query_id] = (weights.transpose() * values).transpose();
    }
    gold.sec = timer.elapsed_seconds();
    return gold;
}

struct AttentionResult {
    std::string method;
    double sec = 0.0;
    double qps = 0.0;
    double score_rmse = 0.0;
    double output_rel_l2 = 0.0;
};

static AttentionResult evaluate_logits(
    const std::string& method,
    const AttentionGold& gold,
    const MatrixXfRM& values,
    const std::vector<Eigen::VectorXf>& predicted_logits,
    double sec
) {
    double score_sq_error = 0.0;
    double output_sq_error = 0.0;
    double output_sq_base = 0.0;
    long long score_count = 0;
    const int query_count = static_cast<int>(predicted_logits.size());
    for (int query_id = 0; query_id < query_count; ++query_id) {
        Eigen::VectorXf weights = softmax(predicted_logits[query_id]);
        Eigen::VectorXf output = (weights.transpose() * values).transpose();
        for (int logit_id = 0; logit_id < predicted_logits[query_id].size(); ++logit_id) {
            float predicted = predicted_logits[query_id](logit_id);
            if (predicted < -1e20f) continue;
            double diff = static_cast<double>(predicted - gold.logits[query_id](logit_id));
            score_sq_error += diff * diff;
            ++score_count;
        }
        output_sq_error += (output - gold.outputs[query_id]).squaredNorm();
        output_sq_base += gold.outputs[query_id].squaredNorm();
    }
    AttentionResult result;
    result.method = method;
    result.sec = sec;
    result.qps = static_cast<double>(query_count) / std::max(sec, 1e-12);
    result.score_rmse = std::sqrt(score_sq_error / std::max(1LL, score_count));
    result.output_rel_l2 = std::sqrt(output_sq_error / std::max(output_sq_base, 1e-30));
    return result;
}

static std::vector<Eigen::VectorXf> dense_logits_from_keys(
    const MatrixXfRM& approx_keys,
    const MatrixXfRM& queries,
    double* sec_out
) {
    const int key_count = static_cast<int>(approx_keys.rows());
    const int query_count = static_cast<int>(queries.rows());
    const int key_dim = static_cast<int>(approx_keys.cols());
    std::vector<Eigen::VectorXf> logits(query_count);
    Timer timer;
    for (int query_id = 0; query_id < query_count; ++query_id) {
        logits[query_id].resize(key_count);
        for (int key_id = 0; key_id < key_count; ++key_id) {
            logits[query_id](key_id) = queries.row(query_id).dot(approx_keys.row(key_id)) /
                                       std::sqrt(static_cast<float>(key_dim));
        }
    }
    *sec_out = timer.elapsed_seconds();
    return logits;
}

static std::vector<Eigen::VectorXf> frequant_full_logits(
    const MatrixXfRM& keys,
    const MatrixXfRM& queries,
    const FreQuantCpu& quantizer,
    const FreQuantCode& key_code,
    const FreQuantCode& query_code,
    double* sec_out
) {
    const int key_count = static_cast<int>(keys.rows());
    const int query_count = static_cast<int>(queries.rows());
    const int key_dim = static_cast<int>(keys.cols());
    VectorXf key_norms = row_squared_norms(keys);
    VectorXf query_norms = row_squared_norms(queries);
    std::vector<Eigen::VectorXf> logits(query_count);
    Timer timer;
    for (int query_id = 0; query_id < query_count; ++query_id) {
        logits[query_id].resize(key_count);
        for (int key_id = 0; key_id < key_count; ++key_id) {
            float distance = quantizer.estimate_closed_form(query_code, query_id, key_code, key_id);
            float inner_product = 0.5f * (query_norms(query_id) + key_norms(key_id) - distance * distance);
            logits[query_id](key_id) = inner_product / std::sqrt(static_cast<float>(key_dim));
        }
    }
    *sec_out = timer.elapsed_seconds();
    return logits;
}

static std::vector<Eigen::VectorXf> frequant_topm_logits(
    const MatrixXfRM& keys,
    const MatrixXfRM& queries,
    const FreQuantCpu& quantizer,
    const FreQuantCode& key_code,
    const FreQuantCode& query_code,
    int top_count,
    bool use_collision,
    double* sec_out
) {
    const int key_count = static_cast<int>(keys.rows());
    const int query_count = static_cast<int>(queries.rows());
    const int key_dim = static_cast<int>(keys.cols());
    const int effective_top_count = std::min(top_count, key_count);
    VectorXf key_norms = row_squared_norms(keys);
    VectorXf query_norms = row_squared_norms(queries);
    std::vector<Eigen::VectorXf> logits(query_count);
    Timer timer;
    for (int query_id = 0; query_id < query_count; ++query_id) {
        std::vector<std::pair<int, int>> scored(key_count);
        for (int key_id = 0; key_id < key_count; ++key_id) {
            int score = use_collision
                ? -FreQuantCpu::collision_count(query_code, query_id, key_code, key_id)
                : FreQuantCpu::rank_score(query_code, query_id, key_code, key_id);
            scored[key_id] = {score, key_id};
        }
        std::partial_sort(scored.begin(), scored.begin() + effective_top_count, scored.end(),
                          [](const auto& left, const auto& right) { return left.first < right.first; });
        logits[query_id] = Eigen::VectorXf::Constant(key_count, -1e30f);
        for (int rank = 0; rank < effective_top_count; ++rank) {
            int key_id = scored[rank].second;
            float distance = quantizer.estimate_closed_form(query_code, query_id, key_code, key_id);
            float inner_product = 0.5f * (query_norms(query_id) + key_norms(key_id) - distance * distance);
            logits[query_id](key_id) = inner_product / std::sqrt(static_cast<float>(key_dim));
        }
    }
    *sec_out = timer.elapsed_seconds();
    return logits;
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
#ifdef _OPENMP
    omp_set_num_threads(args.threads);
#endif
    Eigen::setNbThreads(args.threads);

    MatrixXfRM keys;
    MatrixXfRM queries;
    if (!args.keys_fbin.empty() && !args.queries_fbin.empty()) {
        keys = load_fbin_matrix(args.keys_fbin, args.max_keys, 0);
        queries = load_fbin_matrix(args.queries_fbin, args.max_query, 0);
    } else {
        keys = load_fbin_matrix(args.dataset_prefix + ".fbin", args.max_keys, 0);
        queries = load_fbin_matrix(args.dataset_prefix + "_query.fbin", args.max_query, 0);
    }

    MatrixXfRM values;
    if (!args.values_fbin.empty()) {
        values = load_fbin_matrix(args.values_fbin, args.max_keys, 0);
        if (values.rows() != keys.rows()) {
            throw std::runtime_error("values_fbin row count must match keys");
        }
    } else {
        values = make_prefix_values(keys, args.dv);
    }

    const int key_dim = static_cast<int>(keys.cols());
    std::cout << "FreQuant attention kernel runner\n"
              << "  keys=" << keys.rows() << " queries=" << queries.rows()
              << " dq=" << key_dim << " dv=" << values.cols()
              << " top_attn=" << args.top_attn
              << " s=" << args.s << " B=" << args.B << '\n';

    AttentionGold gold = compute_gold_attention(keys, queries, values);
    std::vector<AttentionResult> results;
    results.push_back({"fp32_dense", gold.sec,
                       static_cast<double>(queries.rows()) / std::max(gold.sec, 1e-12), 0.0, 0.0});

    TurboQuantMSECpu tq_mse(key_dim, args.B, static_cast<uint32_t>(args.seed), args.lloyd_grid);
    Timer tq_mse_encode_timer;
    MatrixXfRM tq_mse_keys = tq_mse.quantize_dequantize(keys);
    double tq_mse_encode_sec = tq_mse_encode_timer.elapsed_seconds();
    double tq_mse_score_sec = 0.0;
    auto tq_mse_logits = dense_logits_from_keys(tq_mse_keys, queries, &tq_mse_score_sec);
    results.push_back(evaluate_logits("turboquant_mse_dequant_matmul", gold, values, tq_mse_logits, tq_mse_score_sec));

    TurboQuantProdCpu tq_prod(key_dim, args.B, static_cast<uint32_t>(args.seed), args.lloyd_grid);
    Timer tq_prod_encode_timer;
    MatrixXfRM tq_prod_keys = tq_prod.quantize_dequantize(keys);
    double tq_prod_encode_sec = tq_prod_encode_timer.elapsed_seconds();
    double tq_prod_score_sec = 0.0;
    auto tq_prod_logits = dense_logits_from_keys(tq_prod_keys, queries, &tq_prod_score_sec);
    results.push_back(evaluate_logits("turboquant_prod_dequant_matmul", gold, values, tq_prod_logits, tq_prod_score_sec));

    FreQuantConfig config;
    config.s = args.s;
    config.B = args.B;
    config.seed = static_cast<uint32_t>(args.seed);
    FreQuantCpu quantizer(key_dim, config);
    Timer fq_fit_timer;
    quantizer.fit(keys);
    double fq_fit_sec = fq_fit_timer.elapsed_seconds();
    Timer fq_encode_timer;
    FreQuantCode key_code = quantizer.encode(keys);
    FreQuantCode query_code = quantizer.encode(queries);
    double fq_encode_sec = fq_encode_timer.elapsed_seconds();

    double fq_full_sec = 0.0;
    auto fq_full = frequant_full_logits(keys, queries, quantizer, key_code, query_code, &fq_full_sec);
    results.push_back(evaluate_logits("frequant_full_m1", gold, values, fq_full, fq_full_sec));

    double fq_m2_top_sec = 0.0;
    auto fq_m2_top = frequant_topm_logits(keys, queries, quantizer, key_code, query_code,
                                          args.top_attn, false, &fq_m2_top_sec);
    results.push_back(evaluate_logits("frequant_m2_topm", gold, values, fq_m2_top, fq_m2_top_sec));

    double fq_collision_top_sec = 0.0;
    auto fq_collision_top = frequant_topm_logits(keys, queries, quantizer, key_code, query_code,
                                                 args.top_attn, true, &fq_collision_top_sec);
    results.push_back(evaluate_logits("frequant_collision_topm", gold, values, fq_collision_top, fq_collision_top_sec));

    std::cout << "  encode/setup seconds: turbo_mse=" << tq_mse_encode_sec
              << " turbo_prod=" << tq_prod_encode_sec
              << " frequant_fit=" << fq_fit_sec
              << " frequant_encode=" << fq_encode_sec << '\n';
    std::cout << std::fixed << std::setprecision(6)
              << std::left << std::setw(32) << "method"
              << std::setw(12) << "score_s"
              << std::setw(12) << "qps"
              << std::setw(14) << "score_rmse"
              << std::setw(14) << "out_rel_l2"
              << '\n';
    for (const auto& result : results) {
        std::cout << std::left << std::setw(32) << result.method
                  << std::setw(12) << result.sec
                  << std::setw(12) << result.qps
                  << std::setw(14) << result.score_rmse
                  << std::setw(14) << result.output_rel_l2
                  << '\n';
    }

    if (!args.csv_out.empty()) {
        std::ofstream csv(args.csv_out);
        csv << "method,key_rows,query_rows,dq,dv,s,B,top_attn,setup_sec,score_sec,qps,score_rmse,output_rel_l2\n";
        for (const auto& result : results) {
            double setup_sec = 0.0;
            if (result.method == "turboquant_mse_dequant_matmul") setup_sec = tq_mse_encode_sec;
            else if (result.method == "turboquant_prod_dequant_matmul") setup_sec = tq_prod_encode_sec;
            else if (result.method.rfind("frequant", 0) == 0) setup_sec = fq_fit_sec + fq_encode_sec;
            csv << result.method << ',' << keys.rows() << ',' << queries.rows() << ','
                << key_dim << ',' << values.cols() << ',' << args.s << ',' << args.B << ','
                << args.top_attn << ',' << setup_sec << ',' << result.sec << ','
                << result.qps << ',' << result.score_rmse << ',' << result.output_rel_l2 << '\n';
        }
        std::cout << "\nWrote " << args.csv_out << '\n';
    }
    return 0;
}
