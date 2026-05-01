#include "common.hpp"
#include "exrabitq_cpu.hpp"
#include "turboquant_cpu.hpp"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace cpu_cpp_baselines;

struct Args {
    std::string method = "all";
    std::string dataset;
    std::string dataset_root = "/home/xizhao/dataset";
    std::string metric = "auto";
    int dim = 64;
    int db = 512;
    int query = 64;
    int bits = 4;
    int k = 10;
    int seed = 42;
    int threads = 1;
    int lloyd_grid = 1024;
    int max_base = -1;
    int max_query = -1;
    int varied_n = 0;
};

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (i + 1 >= argc) {
            break;
        }
        std::string value = argv[i + 1];
        if (key == "--method") {
            args.method = value;
        } else if (key == "--dataset") {
            args.dataset = value;
        } else if (key == "--dataset-root") {
            args.dataset_root = value;
        } else if (key == "--metric") {
            args.metric = value;
        } else if (key == "--dim") {
            args.dim = std::stoi(value);
        } else if (key == "--db") {
            args.db = std::stoi(value);
        } else if (key == "--query") {
            args.query = std::stoi(value);
        } else if (key == "--bits") {
            args.bits = std::stoi(value);
        } else if (key == "--k") {
            args.k = std::stoi(value);
        } else if (key == "--seed") {
            args.seed = std::stoi(value);
        } else if (key == "--threads") {
            args.threads = std::stoi(value);
        } else if (key == "--lloyd-grid") {
            args.lloyd_grid = std::stoi(value);
        } else if (key == "--max-base") {
            args.max_base = std::stoi(value);
        } else if (key == "--max-query") {
            args.max_query = std::stoi(value);
        } else if (key == "--varied-n") {
            args.varied_n = std::stoi(value);
        }
        ++i;
    }
    return args;
}

template <typename Quantizer>
void run_quantizer(
    const std::string& name,
    const Quantizer& quantizer,
    const MatrixXfRM& db,
    const MatrixXfRM& queries,
    int k,
    const std::string& metric
) {
    Timer timer;
    MatrixXfRM approx_db = quantizer.quantize_dequantize(db);
    double seconds = timer.elapsed_seconds();
    float mse = mean_squared_error(db, approx_db);
    RecallMetrics recall_metrics = metric == "l2" ? recall_at_k_l2(queries, db, approx_db, k)
                                                   : recall_at_k_ip(queries, db, approx_db, k);

    std::cout << name << '\n';
    std::cout << "  quantize_dequantize_time_sec: " << seconds << '\n';
    std::cout << "  mse: " << mse << '\n';
    std::cout << "  metric: " << metric << '\n';
    std::cout << "  top1_hit@" << k << ": " << recall_metrics.top1_hit_rate << '\n';
    std::cout << "  recall@" << k << ": " << recall_metrics.overlap_recall << '\n';
}

RecallMetrics recall_at_k_l2_turboquant_prod(
    const TurboQuantProdCpu& quantizer,
    const TurboQuantProdCode& code,
    const MatrixXfRM& approx_db,
    const MatrixXfRM& queries,
    const MatrixXfRM& db,
    int k
) {
    float hit_sum = 0.0f;
    float recall_sum = 0.0f;
    VectorXf true_norms = row_squared_norms(db);
    VectorXf query_norms = row_squared_norms(queries);

#ifdef _OPENMP
#pragma omp parallel for reduction(+ : hit_sum, recall_sum) schedule(dynamic, 1)
#endif
    for (int qi = 0; qi < queries.rows(); ++qi) {
        std::vector<std::pair<float, int>> true_scored(db.rows());
        std::vector<std::pair<float, int>> scored(db.rows());
        Eigen::VectorXf true_ip = db * queries.row(qi).transpose();
        VectorXf approx_distances = quantizer.estimate_l2_distances(code, approx_db, queries, query_norms, qi);

        for (int i = 0; i < true_ip.size(); ++i) {
            float distance = true_norms(i) - 2.0f * true_ip(i) + query_norms(qi);
            true_scored[i] = {distance, i};
        }

        for (int i = 0; i < approx_distances.size(); ++i) {
            scored[i] = {approx_distances(i), i};
        }

        int effective_k = std::min(k, static_cast<int>(scored.size()));
        std::partial_sort(
            true_scored.begin(),
            true_scored.begin() + effective_k,
            true_scored.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; }
        );
        std::partial_sort(
            scored.begin(),
            scored.begin() + effective_k,
            scored.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; }
        );

        RecallMetrics per_query = evaluate_topk_lists(true_scored, scored, effective_k);
        hit_sum += per_query.top1_hit_rate;
        recall_sum += per_query.overlap_recall;
    }

    RecallMetrics metrics;
    metrics.top1_hit_rate = hit_sum / static_cast<float>(queries.rows());
    metrics.overlap_recall = recall_sum / static_cast<float>(queries.rows());
    return metrics;
}

void run_turboquant_prod_quantizer(
    const TurboQuantProdCpu& quantizer,
    const MatrixXfRM& db,
    const MatrixXfRM& queries,
    int k,
    const std::string& metric
) {
    Timer timer;
    TurboQuantProdCode code = quantizer.encode(db);
    MatrixXfRM approx_db = quantizer.decode(code);
    double seconds = timer.elapsed_seconds();
    float mse = mean_squared_error(db, approx_db);
    RecallMetrics recall_metrics = metric == "l2" ? recall_at_k_l2_turboquant_prod(quantizer, code, approx_db, queries, db, k)
                                                   : recall_at_k_ip(queries, db, approx_db, k);

    std::cout << "TurboQuantProdCpu" << '\n';
    std::cout << "  quantize_dequantize_time_sec: " << seconds << '\n';
    std::cout << "  mse: " << mse << '\n';
    std::cout << "  metric: " << metric << '\n';
    std::cout << "  top1_hit@" << k << ": " << recall_metrics.top1_hit_rate << '\n';
    std::cout << "  recall@" << k << ": " << recall_metrics.overlap_recall << '\n';
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    Eigen::setNbThreads(args.threads);
#ifdef _OPENMP
    omp_set_num_threads(args.threads);
#endif

    std::cout << "CPU C++ baselines\n";
    std::cout << "  method=" << args.method << " bits=" << args.bits << " k=" << args.k
              << " threads=" << args.threads << '\n';

    MatrixXfRM db;
    MatrixXfRM queries;
    std::string metric = args.metric;

    if (!args.dataset.empty()) {
        DatasetBundle bundle = load_dataset(
            args.dataset_root,
            args.dataset,
            args.max_base,
            args.max_query,
            args.varied_n
        );
        db = std::move(bundle.db);
        queries = std::move(bundle.queries);
        if (metric == "auto") {
            metric = "l2";
        }

        std::cout << "  dataset=" << bundle.dataset_name << " source=" << bundle.source_path << '\n';
        std::cout << "  dim=" << db.cols() << " db=" << db.rows() << " query=" << queries.rows() << '\n';
    } else {
        if (metric == "auto") {
            metric = "ip";
        }
        std::cout << "  synthetic dim=" << args.dim << " db=" << args.db << " query=" << args.query << '\n';
        std::mt19937 rng(args.seed);
        db = generate_unit_vectors(args.db, args.dim, rng);
        queries = generate_unit_vectors(args.query, args.dim, rng);
    }

    std::cout << "  metric=" << metric << '\n';

    int dim = db.cols();

    if (args.method == "all" || args.method == "turboquant_mse") {
        TurboQuantMSECpu turboquant_mse(dim, args.bits, args.seed, args.lloyd_grid);
        run_quantizer("TurboQuantMSECpu", turboquant_mse, db, queries, args.k, metric);
    }

    if (args.method == "all" || args.method == "turboquant_prod") {
        TurboQuantProdCpu turboquant_prod(dim, args.bits, args.seed, args.lloyd_grid);
        run_turboquant_prod_quantizer(turboquant_prod, db, queries, args.k, metric);
    }

    if (args.method == "all" || args.method == "exrabitq") {
        ExRaBitQCpuReference exrabitq(dim, args.bits, args.seed);
        run_quantizer("ExRaBitQCpuReference", exrabitq, db, queries, args.k, metric);
    }

    return 0;
}