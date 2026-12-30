#include "large_scorer.h"
#include "utils/prune_neighbors.h"
using namespace large;
int main(int argc,char** argv){try{
  check(argc==11,"Usage: validate_large base rows dtype metric shared output method encoded threads R");
  Source src(argv[1],std::stoull(argv[2]),std::string(argv[3])=="u8");std::string metric=argv[4],method=argv[7];fs::path shared=argv[5],root=argv[6],encoded=argv[8];int nt=std::stoi(argv[9]);unsigned R=std::stoul(argv[10]);omp_set_num_threads(nt);omp_set_dynamic(0);Eigen::setNbThreads(nt);
  MatrixXfRM raw(src.n,src.d);src.rows(0,src.n,raw.data());Scorer score(src,argv[1],method,encoded,metric);
  if(method!="fp32"){
    auto ids=load_array<uint32_t>(encoded/"fit_ids.bin");MatrixXfRM train(ids.size(),src.d);for(size_t i=0;i<ids.size();++i)train.row(i)=raw.row(ids[i]);MatrixXfRM sample=raw.topRows(std::min<uint64_t>(1000,src.n));
    auto actual=score.model.encode(sample);std::vector<uint8_t> expected;
    if(method=="frequant"){cpu_cpp_baselines::FreQuantConfig cfg;cfg.B=4;cfg.s=src.d;cfg.p_tau=.005;cfg.seed=42;cpu_cpp_baselines::FreQuantCpu q(src.d,cfg,true);q.fit(train);auto c=q.encode(sample,true);
      expected.assign(c.packed4.row_data(0),c.packed4.row_data(0)+actual.size());}
    else if(method=="sq4"){cpu_cpp_baselines::SQ4Cpu q(src.d);q.fit(train);auto c=q.encode(sample);expected.assign(c.codes.row_data(0),c.codes.row_data(0)+actual.size());}
    else{cpu_cpp_baselines::PQ4Cpu q(src.d,src.d,42,50000,8);q.fit(train);auto c=q.encode(sample);expected.assign(c.codes.row_data(0),c.codes.row_data(0)+actual.size());}
    check(actual==expected,"Streaming encoder differs from existing quantizer");check(!memcmp(actual.data(),score.payload.data,actual.size()),"Saved codes differ from encoder");std::cout<<"ENCODER_REFERENCE_MATCH method="<<method<<" rows="<<sample.rows()<<std::endl;
  }
  std::vector<uint32_t> ids(128);for(size_t i=0;i<ids.size();++i)ids[i]=uint64_t(i)*(src.n-1)/(ids.size()-1);auto matrix=score.bulk(ids);double err=0;
  // Upstream SYRK sets the diagonal to zero even for nonunit MIPS vectors.
  // PiPNN excludes self edges before top-k, so compare all off-diagonal entries.
  for(size_t i=0;i<ids.size();++i)for(size_t j=0;j<ids.size();++j){if(i==j)continue;float a=matrix[i*ids.size()+j],b=score.pair(ids[i],ids[j]);double diff=std::abs(double(a)-b);err=std::max(err,diff);check(std::isfinite(a)&&std::isfinite(b),"Non-finite score");
    check(diff<=2e-4*(1+std::max(std::abs(a),std::abs(b))),"GEMM differs from pair kernel");}
  std::cout<<"BULK_PAIR_MATCH method="<<method<<" max_absolute_error="<<err<<std::endl;
  pipeann::HashPruner reference(src.n,src.d,12,128,raw.data(),42);auto sketch=load_array<float>(shared/"stage1/sketch.bin");double sketch_error=0;
  for(uint64_t j=0;j<src.n*12;++j){sketch_error=std::max(sketch_error,std::abs(double(reference._sketch[j])-sketch[j]));check(std::abs(reference._sketch[j]-sketch[j])<.02f+std::abs(sketch[j])*1e-5f,"Streamed sketch differs from upstream");reference._sketch[j]=sketch[j];}
  std::vector<fs::path> files;for(auto& f:fs::directory_iterator(root/"candidates"))if(f.path().extension()==".bin")files.push_back(f.path());std::sort(files.begin(),files.end());check(!files.empty(),"Missing journals");
  uint64_t owner_span=(src.n+nt-1)/nt;
  for(auto& p:files){std::ifstream in(p,std::ios::binary);in.exceptions(std::ios::badbit|std::ios::failbit);char magic[8];in.read(magic,8);check(!memcmp(magic,"PIPEDGE1",8),"Bad journal");uint64_t il,nb,ne;in.read((char*)&il,8);in.read((char*)&nb,8);in.read((char*)&ne,8);in.seekg(il+8*(nb+1),std::ios::cur);std::vector<pipeann::WeightedEdge> all(ne);in.read((char*)all.data(),all.size()*sizeof(pipeann::WeightedEdge));std::vector<std::vector<pipeann::WeightedEdge>> owners(nt);
    for(auto e:all)owners[e.u/owner_span].push_back(e);
    #pragma omp parallel for schedule(static,1)
    for(int t=0;t<nt;++t)reference.update(owners[t]);
  }
  std::vector<std::vector<unsigned>> graph;reference.to_graph(graph);auto par=params(nt);par.R=R;
  #pragma omp parallel for schedule(dynamic,256)
  for(uint64_t u=0;u<src.n;++u)if(graph[u].size()>R){std::vector<pipeann::Neighbor> pool;for(auto v:graph[u])pool.emplace_back(v,score.pair(u,v),true);std::vector<unsigned> out;
    pipeann::prune_neighbors(pool,out,par,score.index._dist_metric,[&](uint32_t a,uint32_t b){return score.pair(a,b);});graph[u]=std::move(out);}
  std::ifstream in(root/"adjacency.bin",std::ios::binary);uint64_t ne=0;std::vector<uint32_t> row(R+1);
  for(uint64_t u=0;u<src.n;++u){in.read((char*)row.data(),row.size()*4);check(bool(in)&&row[0]==graph[u].size(),"Degree mismatch against upstream");for(size_t k=0;k<graph[u].size();++k)check(row[k+1]==graph[u][k],"Neighbor mismatch against upstream");ne+=row[0];}
  check(in.peek()==EOF,"Trailing adjacency bytes");std::cout<<"REFERENCE_MATCH rows="<<src.n<<" edges="<<ne<<" method="<<method<<" sketch_error="<<sketch_error<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
