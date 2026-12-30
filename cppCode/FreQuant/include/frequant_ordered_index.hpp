#pragma once

#include "frequant_cpu.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cpu_cpp_baselines {

struct OrderedLookupResult {
    // Sorted in ascending order by full-code squared distance, then point ID.
    std::vector<std::pair<int, int>> ranked;
    size_t entries_visited = 0;
    size_t distinct_candidates = 0;
};

class FreQuantOrderedIndex {
public:
    using Entry = std::pair<uint64_t, int>;

    FreQuantOrderedIndex(const FreQuantCode& base, int key_dimensions, int list_count, uint32_t seed)
        : FreQuantOrderedIndex(base, sample_dimensions(base.cols(), key_dimensions, list_count, seed)) {}

    // Callers may supply dimensions to replay the same lists or test fixed keys.
    // The base codes must remain alive and unchanged for the lifetime of the index.
    FreQuantOrderedIndex(const FreQuantCode& base, std::vector<std::vector<int>> dimensions)
        : base_(base), dimensions_(std::move(dimensions)) {
        if (base_.rows() <= 0 || base_.cols() <= 0 || base_.bits < 1 || base_.bits > 16 ||
            dimensions_.empty() || dimensions_.front().empty() ||
            dimensions_.front().size() > static_cast<size_t>(64 / base_.bits)) {
            throw std::invalid_argument("Ordered index requires nonempty codes and 1 <= B * K <= 64");
        }
        const uint64_t max_difference = (uint64_t{1} << base_.bits) - 1;
        if (uint64_t(base_.cols()) * max_difference * max_difference >
            uint64_t(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("Full-code squared distance would exceed the supported integer range");
        }
        key_bits_ = base_.bits * static_cast<int>(dimensions_.front().size());
        lists_.resize(dimensions_.size());
        for (size_t list_id = 0; list_id < dimensions_.size(); ++list_id) {
            const auto& dims = dimensions_[list_id];
            if (dims.size() != dimensions_.front().size()) {
                throw std::invalid_argument("Ordered index lists must all have the same key length");
            }
            std::unordered_set<int> seen_dimensions;
            for (int dim : dims) {
                if (dim < 0 || dim >= base_.cols() || !seen_dimensions.insert(dim).second) {
                    throw std::invalid_argument("List dimensions must be distinct and in range");
                }
            }
            auto& list = lists_[list_id];
            list.reserve(base_.rows());
            for (int row = 0; row < base_.rows(); ++row) {
                list.emplace_back(morton_key(base_, row, dims), row);
            }
            std::sort(list.begin(), list.end());
        }
    }

    OrderedLookupResult search(const FreQuantCode& query, int row, int list_count,
                               size_t entry_budget, size_t shortlist_size) const {
        if (query.bits != base_.bits || query.cols() != base_.cols() || row < 0 ||
            row >= query.rows() || list_count <= 0 || static_cast<size_t>(list_count) > lists_.size() ||
            entry_budget == 0 || shortlist_size == 0) {
            throw std::invalid_argument("Invalid ordered search configuration");
        }
        struct Cursor {
            int prefix;
            uint64_t ticket;
            int list_id;
            int pos;
            int step;
        };
        auto lower_priority = [](const Cursor& a, const Cursor& b) {
            if (a.prefix != b.prefix) return a.prefix < b.prefix;
            return a.ticket > b.ticket;
        };
        std::priority_queue<Cursor, std::vector<Cursor>, decltype(lower_priority)> frontier(lower_priority);
        std::vector<uint64_t> query_keys(list_count);
        uint64_t ticket = 0;
        auto push = [&](int list_id, int pos, int step) {
            if (pos < 0 || pos >= base_.rows()) return;
            const auto difference = query_keys[list_id] ^ lists_[list_id][pos].first;
            const int prefix = difference ? __builtin_clzll(difference) - (64 - key_bits_) : key_bits_;
            frontier.push({prefix, ticket++, list_id, pos, step});
        };
        for (int list_id = 0; list_id < list_count; ++list_id) {
            query_keys[list_id] = morton_key(query, row, dimensions_[list_id]);
            const auto& list = lists_[list_id];
            const auto split = std::lower_bound(list.begin(), list.end(), Entry{query_keys[list_id], 0});
            const int pos = static_cast<int>(split - list.begin());
            push(list_id, pos - 1, -1);
            push(list_id, pos, 1);
        }

        OrderedLookupResult result;
        std::unordered_set<int> seen;
        seen.reserve(std::min(entry_budget, static_cast<size_t>(base_.rows())));
        std::priority_queue<std::pair<int, int>> best;
        while (!frontier.empty() && result.entries_visited < entry_budget) {
            const auto cursor = frontier.top();
            frontier.pop();
            ++result.entries_visited;
            const int id = lists_[cursor.list_id][cursor.pos].second;
            if (seen.insert(id).second) {
                const std::pair<int, int> item{FreQuantCpu::rank_score(query, row, base_, id), id};
                if (best.size() < shortlist_size) best.push(item);
                else if (item < best.top()) {
                    best.pop();
                    best.push(item);
                }
            }
            push(cursor.list_id, cursor.pos + cursor.step, cursor.step);
        }
        result.distinct_candidates = seen.size();
        result.ranked.resize(best.size());
        for (auto it = result.ranked.rbegin(); it != result.ranked.rend(); ++it) {
            *it = best.top();
            best.pop();
        }
        return result;
    }

private:
    static std::vector<std::vector<int>> sample_dimensions(int dimensions, int key_dimensions,
                                                            int list_count, uint32_t seed) {
        if (key_dimensions <= 0 || key_dimensions > dimensions || list_count <= 0) {
            throw std::invalid_argument("Ordered index requires positive K and L and K <= s");
        }
        std::vector<std::vector<int>> selected;
        selected.reserve(list_count);
        for (int list_id = 0; list_id < list_count; ++list_id) {
            std::vector<int> dims(dimensions);
            std::iota(dims.begin(), dims.end(), 0);
            std::mt19937 generator(seed + 1000003u * static_cast<uint32_t>(list_id));
            std::shuffle(dims.begin(), dims.end(), generator);
            dims.resize(key_dimensions);
            selected.push_back(std::move(dims));
        }
        return selected;
    }

    static uint64_t morton_key(const FreQuantCode& code, int row, const std::vector<int>& dimensions) {
        uint64_t key = 0;
        for (int bit = code.bits - 1; bit >= 0; --bit) {
            for (int dim : dimensions) {
                key = (key << 1) | ((code.value(row, dim) >> bit) & 1u);
            }
        }
        return key;
    }

    const FreQuantCode& base_;
    std::vector<std::vector<int>> dimensions_;
    std::vector<std::vector<Entry>> lists_;
    int key_bits_;
};

}  // namespace cpu_cpp_baselines
