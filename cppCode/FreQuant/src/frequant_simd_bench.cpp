// Microbenchmark: scalar vs AVX2 squared_code_distance for B = 2 / 4 / 8.
// Generates random packed codes, runs N pair-distance evaluations, reports
// ns/pair for each path. Confirms numerical equivalence to scalar.
#include "frequant_cpu.hpp"

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace cpu_cpp_baselines;

static int scalar_sq_diff(const uint8_t* pa, const uint8_t* pb, int n) {
    int sum = 0;
    for (int j = 0; j < n; ++j) {
        int d = static_cast<int>(pa[j]) - static_cast<int>(pb[j]);
        sum += d * d;
    }
    return sum;
}

struct BenchRow {
    int B = 0;
    int s = 0;
    double scalar_ns = 0.0;
    double simd_ns = 0.0;
    double speedup = 0.0;
    int mismatches = 0;
};

static BenchRow bench(int bits, int s, int n_pairs) {
    const int max_lvl = (1 << bits) - 1;
    std::mt19937 rng(123 + bits);
    std::uniform_int_distribution<int> u(0, max_lvl);

    // Build two batches.
    const int n_vec = 1024;
    std::vector<uint8_t> A(static_cast<size_t>(n_vec) * s);
    std::vector<uint8_t> Bv(static_cast<size_t>(n_vec) * s);
    for (auto& x : A) x = static_cast<uint8_t>(u(rng));
    for (auto& x : Bv) x = static_cast<uint8_t>(u(rng));

    auto run = [&](auto&& fn) {
        auto t0 = std::chrono::high_resolution_clock::now();
        long long acc = 0;
        for (int k = 0; k < n_pairs; ++k) {
            int ia = (k * 7919) & (n_vec - 1);
            int ib = ((k * 13) ^ 0x55) & (n_vec - 1);
            const uint8_t* pa = A.data() + static_cast<size_t>(ia) * s;
            const uint8_t* pb = Bv.data() + static_cast<size_t>(ib) * s;
            acc += fn(pa, pb, s);
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        // Use acc to prevent dead-code elimination.
        if (acc == 0) std::cerr << "(unused)\n";
        return ns / n_pairs;
    };

    auto simd_fn = (bits <= 4)
        ? &freqq_simd_detail::sq_diff_b1to4
        : &freqq_simd_detail::sq_diff_b5to8;

    double ns_scalar = run(scalar_sq_diff);
    double ns_simd   = run(simd_fn);

    // Cross-check on a handful of pairs.
    int mismatches = 0;
    for (int k = 0; k < 64; ++k) {
        int ia = k & 31, ib = (k * 3) & 31;
        const uint8_t* pa = A.data() + static_cast<size_t>(ia) * s;
        const uint8_t* pb = Bv.data() + static_cast<size_t>(ib) * s;
        if (scalar_sq_diff(pa, pb, s) != simd_fn(pa, pb, s)) ++mismatches;
    }

    BenchRow row;
    row.B = bits;
    row.s = s;
    row.scalar_ns = ns_scalar;
    row.simd_ns = ns_simd;
    row.speedup = ns_scalar / ns_simd;
    row.mismatches = mismatches;

    std::cout << std::setw(4) << bits << " " << std::setw(6) << s
              << "  scalar=" << std::fixed << std::setprecision(1) << std::setw(8) << ns_scalar
              << " ns  SIMD=" << std::setw(8) << ns_simd
              << " ns  speedup=" << std::setprecision(2) << std::setw(5)
              << row.speedup << "x"
              << "  mismatches=" << mismatches << '\n';
    return row;
}

int main(int argc, char** argv) {
    std::string csv_out;
    int n_pairs = 200000;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        auto need = [&]() { return std::string(argv[++i]); };
        if (key == "--csv-out") csv_out = need();
        else if (key == "--pairs") n_pairs = std::stoi(need());
    }
    std::cout << "  B    s      timing                                    correctness\n";
    std::cout << "----------------------------------------------------------------\n";
    std::vector<BenchRow> rows;
    for (int s : {256, 960, 1536, 3840}) {
        rows.push_back(bench(2, s, n_pairs));
        rows.push_back(bench(4, s, n_pairs));
        rows.push_back(bench(8, s, n_pairs));
        std::cout << '\n';
    }
    if (!csv_out.empty()) {
        std::ofstream out(csv_out);
        out << "B,s,scalar_ns,simd_ns,speedup,mismatches\n";
        for (const BenchRow& row : rows) {
            out << row.B << ',' << row.s << ',' << row.scalar_ns << ',' << row.simd_ns << ','
                << row.speedup << ',' << row.mismatches << '\n';
        }
        std::cout << "Wrote " << csv_out << '\n';
    }
    return 0;
}
