#pragma once
#include "common.hpp"
#include <filesystem>
#include <map>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace prep {
using namespace cpu_cpp_baselines;
inline void require_new_file(const std::string& path) {
    if (path.empty() || std::filesystem::exists(path))
        throw std::runtime_error("Output must be a new path: " + path);
}
inline MatrixXfRM fit_from_active_base(const MatrixXfRM& db,const std::string& ids_path) {
    if(db.rows()<16)throw std::runtime_error("Active base has fewer than 16 points");
    require_new_file(ids_path);
    const int count=std::min(50000,int(db.rows()));
    // Floyd sampling: O(fit_rows) memory, sampled ONLY from the active base.
    // Same fit seed for every projection seed, topology, and scoring method.
    std::mt19937 rng(20261106);std::unordered_set<int> chosen;chosen.reserve(2*count);
    for(int j=int(db.rows())-count;j<db.rows();++j) {
        const int candidate=std::uniform_int_distribution<int>(0,j)(rng);
        if(!chosen.insert(candidate).second)chosen.insert(j);
    }
    std::vector<int> ids(chosen.begin(),chosen.end());std::sort(ids.begin(),ids.end());
    MatrixXfRM fit(count,db.cols());std::ofstream output(ids_path);
    if(!output)throw std::runtime_error("Cannot create fit base-ID audit");
    for(int i=0;i<count;++i){fit.row(i)=db.row(ids[i]);output<<ids[i]<<'\n';}
    return fit;
}
inline double exact_l2(const MatrixXfRM& a, int i, const MatrixXfRM& b, int j) {
    double sum = 0;
    for (int d = 0; d < a.cols(); ++d) {
        const double delta = double(a(i,d)) - double(b(j,d));
        sum += delta * delta;
    }
    return sum;
}
inline std::vector<std::vector<int>> exact_truth(const MatrixXfRM& db, const MatrixXfRM& queries, int k) {
    if (db.rows() < k || queries.rows() == 0 || db.cols() != queries.cols())
        throw std::runtime_error("Invalid base/query dimensions");
    std::vector<std::vector<int>> truth(queries.rows());
    // Heap memory is O(k) per worker; never materialize base x query distances.
#pragma omp parallel for schedule(dynamic,1)
    for (int q = 0; q < queries.rows(); ++q) {
        std::priority_queue<std::pair<double,int>> best;
        for (int id = 0; id < db.rows(); ++id) {
            const auto candidate = std::make_pair(exact_l2(queries,q,db,id),id);
            if (best.size() < size_t(k)) best.push(candidate);
            else if (candidate < best.top()) { best.pop(); best.push(candidate); }
        }
        while (!best.empty()) { truth[q].push_back(best.top().second); best.pop(); }
        std::reverse(truth[q].begin(),truth[q].end());
    }
    return truth;
}
inline std::vector<int> integers(const std::string& text) {
    std::vector<int> out; std::stringstream s(text); std::string token;
    while (std::getline(s,token,',')) {
        size_t end=0; const int value=std::stoi(token,&end);
        if (end != token.size() || value < 0) throw std::runtime_error("Invalid integer list");
        out.push_back(value);
    }
    if (out.empty()) throw std::runtime_error("Empty integer list");
    return out;
}
inline std::map<std::string,std::string> arguments(int argc,char** argv,const std::vector<std::string>& allowed) {
    std::map<std::string,std::string> result;
    for (int i=1;i<argc;i+=2) {
        const std::string key=argv[i];
        if (i+1>=argc || std::find(allowed.begin(),allowed.end(),key)==allowed.end() || result.count(key))
            throw std::runtime_error("Unknown, repeated, or incomplete argument: " + key);
        result[key]=argv[i+1];
    }
    return result;
}
inline std::string required(const std::map<std::string,std::string>& args,const std::string& key) {
    const auto found=args.find(key);
    if (found==args.end()) throw std::runtime_error("Missing " + key);
    return found->second;
}
}  // namespace prep
