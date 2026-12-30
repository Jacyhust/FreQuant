// Search each saved topology with its native score and with shared FP32 distances.
#define main controlled_builder_main
#include "controlled_graph.cpp"
#undef main

namespace crossprep {
static std::vector<std::vector<int>> read_graph(const std::string& path,int expected_rows) {
    std::ifstream in(path,std::ios::binary); char magic[8]; uint64_t rows=0,edges=0;
    uint32_t base=0,reserved=0;
    in.read(magic,8); in.read(reinterpret_cast<char*>(&rows),8);
    in.read(reinterpret_cast<char*>(&edges),8); in.read(reinterpret_cast<char*>(&base),4);
    in.read(reinterpret_cast<char*>(&reserved),4);
    if (!in || std::memcmp(magic,"FQGRAPH1",8) || base || rows!=uint64_t(expected_rows))
        throw std::runtime_error("Incompatible graph header: " + path);
    std::vector<std::vector<int>> graph(rows); uint64_t actual=0;
    for (auto& row:graph) {
        uint32_t degree=0; in.read(reinterpret_cast<char*>(&degree),4);
        if (!in || degree>rows) throw std::runtime_error("Invalid degree");
        row.resize(degree); in.read(reinterpret_cast<char*>(row.data()),4*size_t(degree));
        if (!in) throw std::runtime_error("Truncated graph");
        for (int id:row) if (id<0 || id>=expected_rows) throw std::runtime_error("Invalid graph id");
        actual+=degree;
    }
    if (actual!=edges || in.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("Graph edge count or trailing bytes mismatch");
    return graph;
}
struct Measurement {double search=0,refinement=0,wall=0,recall=0; uint64_t score_calls=0,exact_calls=0;};
template<class Score,class Exact>
Measurement measure(const std::vector<std::vector<int>>& graph,const std::vector<std::vector<int>>& truth,
                    int ef,int refine,Score&& score,Exact&& exact) {
    Measurement result;
    const int workers=omp_get_max_threads();
    std::vector<SearchScratch> scratch(workers);
    std::vector<Measurement> partial(workers);
    std::vector<std::vector<int>> found(truth.size());
    Timer wall_timer;
#pragma omp parallel num_threads(workers)
    {
        const int worker=omp_get_thread_num();auto& local=partial[worker];
#pragma omp for schedule(dynamic,1)
        for (int q=0;q<int(truth.size());++q) {
            Timer search_timer;
            auto visit = [&](auto&& scorer) {
                return search_graph_with_scratch(graph,0,std::max(10,ef),int(graph.size()),-1,
                                                 scorer,scratch[worker]);
            };
            auto scored = [&](int id) { ++local.score_calls; return double(score(q,id)); };
            std::vector<std::pair<double,int>> candidates;
            if (ef < refine) {
                // Keep the best scored IDs independently of the traversal beam.
                std::priority_queue<std::pair<double,int>> shortlist;
                visit([&](int id) {
                    const double distance = scored(id);
                    const auto item = std::make_pair(distance,id);
                    if (int(shortlist.size()) < refine) shortlist.push(item);
                    else if (item < shortlist.top()) { shortlist.pop(); shortlist.push(item); }
                    return distance;
                });
                while (!shortlist.empty()) { candidates.push_back(shortlist.top()); shortlist.pop(); }
            } else {
                candidates = visit(scored);
            }
            local.search+=search_timer.elapsed_seconds();
            Timer refine_timer;
            if (refine) {
                candidates.resize(std::min(candidates.size(),size_t(refine)));
                for (auto& candidate:candidates) {candidate.first=exact(q,candidate.second);++local.exact_calls;}
                std::sort(candidates.begin(),candidates.end());
            }
            local.refinement+=refine ? refine_timer.elapsed_seconds() : 0.0;
            for (int rank=0;rank<std::min(10,int(candidates.size()));++rank)
                found[q].push_back(candidates[rank].second);
        }
    }
    result.wall=wall_timer.elapsed_seconds();
    int hits=0;
    for(int q=0;q<int(truth.size());++q)for(int id:found[q])
        hits+=std::find(truth[q].begin(),truth[q].end(),id)!=truth[q].end();
    for(const auto& local:partial) {
        result.search+=local.search;result.refinement+=local.refinement;
        result.score_calls+=local.score_calls;result.exact_calls+=local.exact_calls;
    }
    result.recall=double(hits)/(10*truth.size());return result;
}
template<class Score,class Exact>
void bench(std::ostream& out,const std::string& topology,const std::string& method,int seed,
           const std::vector<std::vector<int>>& graph,const std::vector<std::vector<int>>& truth,
           const std::vector<int>& widths,const std::vector<int>& refinements,int repeats,
           double encode,double fit,double base_encode,Score&& score,Exact&& exact) {
    for (int ef:widths) for (int refine:refinements) {
        if (ef<10 || (refine && refine<10)) throw std::runtime_error("efS/refinement below k=10");
        if (method=="fp32" && refine) continue;
        measure(graph,truth,ef,refine,score,exact); // One untimed warmup.
        for (int repeat=0;repeat<repeats;++repeat) {
            auto m=measure(graph,truth,ef,refine,score,exact);
            out<<topology<<','<<method<<','<<seed<<','<<graph.size()<<','<<truth.size()<<','<<ef<<','<<refine
               <<','<<repeat<<','<<m.recall<<','<<fit<<','<<base_encode<<','<<encode<<','<<m.search<<','<<m.refinement
               <<','<<truth.size()/(m.wall+encode)<<','<<double(m.score_calls)/truth.size()
               <<','<<double(m.exact_calls)/truth.size()<<','<<m.wall<<','<<omp_get_max_threads()<<'\n'; out.flush();
        }
    }
}
}
int main(int argc,char** argv) {
 try {
    auto args=prep::arguments(argc,argv,{"--dataset-prefix","--graph-prefix","--max-base","--max-query","--seed",
        "--threads","--query-threads","--efS-list","--refine-list","--repeats","--csv-out"});
    const auto prefix=prep::required(args,"--dataset-prefix"),graphprefix=prep::required(args,"--graph-prefix");
    const auto output=prep::required(args,"--csv-out"); prep::require_new_file(output);
    const int seed=std::stoi(prep::required(args,"--seed")),threads=std::stoi(prep::required(args,"--threads"));
    const int query_threads=std::stoi(prep::required(args,"--query-threads"));
    const int repeats=std::stoi(prep::required(args,"--repeats"));
    if (threads<1 || query_threads<1 || repeats<1) throw std::runtime_error("Counts must be positive");
    omp_set_num_threads(threads); Eigen::setNbThreads(threads); fq_set_blas_threads(1);
    auto dataset=load_fbin_dataset(prefix,prefix,std::stoi(prep::required(args,"--max-base")),std::stoi(prep::required(args,"--max-query")),0);
    const auto& db=dataset.db; const auto& queries=dataset.queries; const int d=db.cols();
    auto fit=prep::fit_from_active_base(db,output+".fit_base_ids.txt"); auto truth=prep::exact_truth(db,queries,10);
    auto exact=[&](int q,int id){return prep::exact_l2(queries,q,db,id);};
    auto fp32_score=[&](int q,int id){return double((queries.row(q)-db.row(id)).squaredNorm());};
    FreQuantConfig cfg;cfg.s=d;cfg.B=4;cfg.seed=seed;cfg.p_tau=.005f;
    Timer ft; FreQuantCpu fq(d,cfg,true);fq.fit(fit);const double ff=ft.elapsed_seconds();
    Timer fe;auto fc=fq.encode(db,true);const double fbe=fe.elapsed_seconds();
    Timer st;SQ4Cpu sq(d);sq.fit(fit);const double sf=st.elapsed_seconds();
    Timer se;auto sc=sq.encode(db);const double sbe=se.elapsed_seconds();
    Timer pt;PQ4Cpu pq(d,d,seed,50000,8);pq.fit(fit);const double pf=pt.elapsed_seconds();
    Timer pe;auto pc=pq.encode(db);const double pbe=pe.elapsed_seconds();
    omp_set_num_threads(query_threads);Eigen::setNbThreads(query_threads);
    auto fqm=benchmark_encoding(1,3,[&](){return fq.encode(queries,true);});
    auto sqm=benchmark_encoding(1,3,[&](){return sq.encode(queries);});
    auto pqm=benchmark_encoding(1,3,[&](){return pq.encode(queries);});
    omp_set_num_threads(query_threads);Eigen::setNbThreads(1);
    std::ofstream out(output);if(!out)throw std::runtime_error("Cannot create output");out<<std::setprecision(12);
    out<<"topology,score,seed,base_rows,query_rows,efS,refine_N,repeat,recall10,fit_sec,base_encode_sec,query_prepare_sec,search_worker_seconds_sum,refine_worker_seconds_sum,end_to_end_qps,score_calls_per_query,exact_calls_per_query,query_batch_wall_sec,query_threads\n";
    const auto widths=prep::integers(prep::required(args,"--efS-list")),refines=prep::integers(prep::required(args,"--refine-list"));
    for(const std::string topology:{"fp32","frequant","sq4","pq4"}) {
        auto graph=crossprep::read_graph(graphprefix+"_"+topology+".graph.bin",db.rows());
        if (std::find(refines.begin(),refines.end(),0)!=refines.end())
            crossprep::bench(out,topology,"fp32",seed,graph,truth,widths,refines,repeats,0,0,0,fp32_score,exact);
        if (topology=="frequant")
            crossprep::bench(out,topology,"frequant_sdc",seed,graph,truth,widths,refines,repeats,fqm.second,ff,fbe,[&](int q,int id){return FreQuantCpu::rank_score(fqm.first,q,fc,id);},exact);
        if (topology=="sq4")
            crossprep::bench(out,topology,"sq4_sdc",seed,graph,truth,widths,refines,repeats,sqm.second,sf,sbe,[&](int q,int id){return sq.squared_distance(sqm.first,q,sc,id);},exact);
        if (topology=="pq4")
            crossprep::bench(out,topology,"pq4_sdc",seed,graph,truth,widths,refines,repeats,pqm.second,pf,pbe,[&](int q,int id){return pq.squared_distance(pqm.first,q,pc,id);},exact);
    }
    return 0;
 } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
