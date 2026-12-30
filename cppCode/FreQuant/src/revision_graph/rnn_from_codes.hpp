// The revision's RNN-Descent run reused encodings from the PiPNN encoder.
namespace cached_rnn {

namespace fs = std::filesystem;

static void read_floats(const fs::path& path, float* values, size_t count) {
    std::ifstream stream(path, std::ios::binary);
    uint64_t stored = 0;
    stream.read(reinterpret_cast<char*>(&stored), sizeof(stored));
    if (!stream || stored != count || fs::file_size(path) != sizeof(stored) + count * sizeof(float)) {
        throw std::runtime_error("Wrong model array size: " + path.string());
    }
    stream.read(reinterpret_cast<char*>(values), count * sizeof(float));
    if (!stream || !std::all_of(values, values + count, [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("Invalid model array: " + path.string());
    }
}

// Match the frozen FP32 comparator's reduction over eight accumulators.
static float squared_l2(const float* a, const float* b, int dimension) {
    std::array<float, 8> lanes{};
    int j = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 accum = _mm256_setzero_ps();
    for (; j + 8 <= dimension; j += 8) {
        const __m256 delta = _mm256_sub_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j));
        accum = _mm256_fmadd_ps(delta, delta, accum);
    }
    _mm256_storeu_ps(lanes.data(), accum);
#else
    for (; j + 8 <= dimension; j += 8) {
        for (int lane = 0; lane < 8; ++lane) {
            const float delta = a[j + lane] - b[j + lane];
            lanes[lane] = std::fma(delta, delta, lanes[lane]);
        }
    }
#endif
    float total = std::accumulate(lanes.begin(), lanes.end(), 0.0f);
    for (; j < dimension; ++j) {
        const float delta = a[j] - b[j];
        total += delta * delta;
    }
    return total;
}

static int run(int argc, char** argv) {
    if (argc != 7) {
        throw std::invalid_argument(
            "Usage: frequant_revision_graph rnn-from-codes BASE ROWS DIM ENCODED METHOD OUTPUT THREADS");
    }
    const fs::path base = argv[0], encoded = argv[3], output = argv[5];
    const int rows = std::stoi(argv[1]), dim = std::stoi(argv[2]), threads = std::stoi(argv[6]);
    const std::string method = argv[4];
    const std::vector<std::string> methods{"fp32", "frequant", "sq4", "pq4"};
    const auto method_iterator = std::find(methods.begin(), methods.end(), method);
    if (method_iterator == methods.end() || rows < 2 || dim < 1 || threads < 1) {
        throw std::invalid_argument("Invalid rows, dimension, threads, or method");
    }
    const int kind = static_cast<int>(method_iterator - methods.begin());
    if (kind != 0 && dim % 2 != 0) {
        throw std::invalid_argument("Cached codes require an even dimension");
    }
    if (fs::exists(output) && !fs::is_empty(output)) {
        throw std::runtime_error("Output directory must be empty: " + output.string());
    }
    std::ifstream base_file(base, std::ios::binary);
    std::array<uint32_t, 2> base_shape{};
    base_file.read(reinterpret_cast<char*>(base_shape.data()), sizeof(base_shape));
    if (!base_file || base_shape[0] < uint32_t(rows) || base_shape[1] < uint32_t(dim)
        || (fs::file_size(base) - sizeof(base_shape)) / sizeof(float) / base_shape[1] != base_shape[0]
        || (fs::file_size(base) - sizeof(base_shape)) % (uint64_t(base_shape[1]) * sizeof(float)) != 0) {
        throw std::runtime_error("Invalid base shape: " + base.string());
    }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);
    const size_t code_width = dim / 2;
    MatrixXfRM database;
    std::vector<uint8_t> codes;
    std::vector<float> book;
    float width = 1.0f;
    if (kind == 0) {
        database = load_fbin_matrix(base.string(), rows, 0);
    } else {
        std::array<float, 3> model{};
        read_floats(encoded / "model/meta.bin", model.data(), model.size());
        if (model[0] != float(kind) || model[1] != float(dim) || model[2] <= 0) {
            throw std::runtime_error("Model method, dimension, or width is incompatible");
        }
        width = model[2];
        const auto codes_path = encoded / "codes.bin";
        if (fs::file_size(codes_path) != size_t(rows) * code_width) {
            throw std::runtime_error("Code payload size does not match rows and dimension");
        }
        codes.resize(size_t(rows) * code_width);
        std::ifstream code_file(codes_path, std::ios::binary);
        code_file.read(reinterpret_cast<char*>(codes.data()), codes.size());
        if (!code_file) throw std::runtime_error("Cannot read code payload");
        if (kind >= 2) {
            book.resize(size_t(dim) * 16);
            read_floats(encoded / "model/book.bin", book.data(), book.size());
        }
    }
    const auto distance = [&](int a, int b) -> double {
        if (kind == 0) {
            return squared_l2(database.row(a).data(), database.row(b).data(), dim);
        }
        const auto* x = codes.data() + size_t(a) * code_width;
        const auto* y = codes.data() + size_t(b) * code_width;
        if (kind == 1) {
            return double(width) * width * freqq_simd_detail::sq_diff_b4_packed(x, y, dim);
        }
        float total = 0;
        for (int j = 0; j < dim; ++j) {
            const auto* centers = book.data() + size_t(j) * 16;
            const float delta = centers[unpack_nibble(x, j)] - centers[unpack_nibble(y, j)];
            total += delta * delta;
        }
        return total;
    };

    constexpr int search_degree = 16, initial_degree = 20, pool_capacity = 96;
    constexpr int outer_iterations = 2, inner_iterations = 8, seed = 42;
    JoinPhaseStats phases;
    Timer timer;
    const auto graph = build_lock_free_rnndescent_graph(
        rows, search_degree, initial_degree, pool_capacity, outer_iterations, inner_iterations,
        1.0, seed, distance, 80, &phases, method, threads, nullptr, nullptr, 128);
    const double seconds = timer.elapsed_seconds();

    size_t max_degree = 0;
    for (const auto& row : graph) max_degree = std::max(max_degree, row.size());
    const bool fixed = max_degree <= pool_capacity;
    const std::string filename = fixed ? "adjacency.bin" : "rnn.graph.bin";
    fs::create_directories(output);
    const auto partial = output / (filename + ".partial");
    if (fixed) {
        std::ofstream graph_file(partial, std::ios::binary);
        graph_file.exceptions(std::ios::badbit | std::ios::failbit);
        for (const auto& row : graph) {
            std::array<uint32_t, pool_capacity + 1> record{};
            record.front() = row.size();
            std::copy(row.begin(), row.end(), record.begin() + 1);
            graph_file.write(reinterpret_cast<const char*>(record.data()), sizeof(record));
        }
        graph_file.close();
    } else {
        save_graph_binary(graph, partial.string());
    }
    const auto edges = directed_edge_count(graph);
    const uint64_t expected_size = fixed ? uint64_t(rows) * (pool_capacity + 1) * sizeof(uint32_t)
                                         : 32 + (rows + edges) * sizeof(uint32_t);
    if (fs::file_size(partial) != expected_size) throw std::runtime_error("Incomplete graph output");
    fs::rename(partial, output / filename);

    const auto receipt_partial = output / "complete.json.partial";
    std::ofstream receipt(receipt_partial);
    receipt.exceptions(std::ios::badbit | std::ios::failbit);
    receipt << std::setprecision(14)
        << "{\"status\":\"complete\",\"rows\":" << rows << ",\"dimension\":" << dim
        << ",\"method\":\"" << method << "\",\"threads\":" << threads
        << ",\"graph_file\":\"" << filename << "\",\"graph_format\":\"" << (fixed ? "fixed96" : "FQGRAPH1")
        << "\",\"max_degree\":" << (fixed ? pool_capacity : max_degree)
        << ",\"observed_max_degree\":" << max_degree << ",\"directed_edges\":" << edges
        << ",\"entry_point\":0,\"S\":" << initial_degree << ",\"R\":" << pool_capacity
        << ",\"T1\":" << outer_iterations << ",\"T2\":" << inner_iterations
        << ",\"seed\":" << seed << ",\"search_degree\":" << search_degree
        << ",\"build_seconds\":" << seconds << ",\"build_style\":\"rnn_descent\""
        << ",\"existing_encoding_reused\":" << (kind ? "true" : "false") << "}\n";
    receipt.close();
    fs::rename(receipt_partial, output / "complete.json");
    std::cout << "RNN-Descent built " << edges << " edges in " << seconds << " s\n";
    return 0;
}

} // namespace cached_rnn
