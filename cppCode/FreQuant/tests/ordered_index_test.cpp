#include "frequant_ordered_index.hpp"

#include <iostream>
#include <stdexcept>

using namespace cpu_cpp_baselines;

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void test_manuscript_example() {
    FreQuantCode base;
    base.bits = 2;
    base.codes.resize(3, 3);
    base.codes << 1, 1, 1, 1, 3, 3, 2, 2, 1;
    FreQuantCode query;
    query.bits = 2;
    query.codes.resize(1, 3);
    query.codes << 1, 2, 1;
    const FreQuantOrderedIndex index(base, {{0, 1}, {0, 1}});

    const auto first = index.search(query, 0, 1, 1, 3);
    require(first.entries_visited == 1 && first.distinct_candidates == 1 &&
            first.ranked == std::vector<std::pair<int, int>>{{5, 1}},
            "The successor with the longest common prefix must be visited first");
    const auto two = index.search(query, 0, 1, 2, 3);
    require(two.entries_visited == 2 && two.distinct_candidates == 2 &&
            two.ranked == std::vector<std::pair<int, int>>{{1, 0}, {5, 1}},
            "Full-code squared distance must reverse the order of the two candidates");
    const auto repeated = index.search(query, 0, 2, 2, 3);
    require(repeated.entries_visited == 2 && repeated.distinct_candidates == 1 &&
            repeated.ranked == first.ranked,
            "Repeated IDs consume the global entry budget but are scored only once");
}

void test_full_width_key() {
    FreQuantCode base;
    base.bits = 4;
    base.packed4.resize(2, 16);
    FreQuantCode query;
    query.bits = 4;
    query.packed4.resize(1, 16);
    for (int j = 0; j < 16; ++j) {
        base.packed4.set(0, j, 7);
        base.packed4.set(1, j, 15);
        query.packed4.set(0, j, 15);
    }
    const FreQuantOrderedIndex index(base, 16, 1, 42);
    const auto found = index.search(query, 0, 1, 1, 1);
    require(found.ranked == std::vector<std::pair<int, int>>{{0, 1}},
            "An exact 64-bit key match must retain its most significant bits");
}

}  // namespace

int main() {
    test_manuscript_example();
    test_full_width_key();
    std::cout << "Ordered Morton lookup tests passed\n";
}
