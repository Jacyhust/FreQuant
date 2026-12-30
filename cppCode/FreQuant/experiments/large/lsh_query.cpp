#define main unused_query_main
#include "pipnn_query.cpp"
#undef main
#include "lsh_index.hpp"
int main(int argc,char** argv){try{
 check(argc>1&&argc%2==1,"Usage: pipnn_query --base ... --dtype ... --metric ... --adj ... --R ... --entry ... --encoded ... --method ... --mode ram|disk --query ... --gt ... --out ... --threads ... --Ls ... --repeats ... --reranks ... --memory-gib ... --tune ... --test ...");
 std::map<std::string,std::string> a;for(int i=1;i<argc;i+=2){std::string key=argv[i];check(key.rfind("--",0)==0,"Invalid argument");a[key.substr(2)]=argv[i+1];}
 int nt=std::stoi(a.at("threads"));omp_set_dynamic(0);omp_set_num_threads(nt);check(nt>0,"Invalid thread count");check(a.at("mode")=="ram"||a.at("mode")=="disk","Invalid storage mode");
 fs::path out=a.at("out");fs::create_directories(out);check(!fs::exists(out/"complete.json"),"Query output already complete; reuse it");
 int fd=open(a.at("query").c_str(),O_RDONLY);check(fd>=0,"Queries missing");uint32_t qh[2];pread_all(fd,qh,8,0);std::vector<float> queries(uint64_t(qh[0])*qh[1]);pread_all(fd,queries.data(),queries.size()*4,8);close(fd);
 unsigned tune=std::stoul(a.at("tune")),test=std::stoul(a.at("test"));check(tune+test==qh[0],"Query split mismatch");
 fs::path gt=a.at("gt");uint32_t gh[2];fd=open((gt/"truth.ibin").c_str(),O_RDONLY);check(fd>=0&&fs::exists(gt/"complete.json"),"Exact GT not complete");pread_all(fd,gh,8,0);check(gh[0]==qh[0]&&gh[1]>=10,"GT dimensions invalid");std::vector<uint32_t> truth(uint64_t(gh[0])*gh[1]);pread_all(fd,truth.data(),truth.size()*4,8);close(fd);
 fd=open((gt/"distances.f64bin").c_str(),O_RDONLY);check(fd>=0,"GT distances missing");std::vector<double> truth_dist(truth.size());pread_all(fd,truth_dist.data(),truth_dist.size()*8,8);close(fd);
 auto load_start=Clock::now();Engine e(a);ClassicalLSHIndex index(e,a);double load_seconds=elapsed(load_start);check(e.d==qh[1],"Query dimension mismatch");Source eval_base(a.at("base"),e.n,e.u8);
 auto Ls=numbers(a.at("table-counts")),reranks=numbers(a.at("reranks"));unsigned repeats=std::stoul(a.at("repeats"));uint64_t per_table=std::stoull(a.at("entries-per-table"));check(per_table>=10,"Entry budget too small");for(auto L:Ls)check(L>=1&&L<=320,"Invalid table count");
 for(auto rr:reranks)check(rr==0||((!e.memory||e.ram_refine)&&e.kind&&rr>=10),"Invalid reranking mode");
 // Initialize lazy BLAS dispatch and search code using one tuning query only.
 if(tune){Scratch scratch;Stats warm_stats;auto warm=e.prepare(queries.data());index.search(e,warm,per_table*Ls.front(),Ls.front(),scratch,warm_stats);std::cout<<"TUNE_WARMUP_COMPLETE queries=1"<<std::endl;}
 std::ofstream csv(out/"results.csv");csv<<"split,mode,method,K,L,entry_budget,rerank,repeat,queries,threads,wall_seconds,qps,mean_latency_ms,p50_ms,p95_ms,p99_ms,recall10_id,recall10_tieaware,mean_comparisons,mean_expanded,logical_ios,io_bytes,process_read_bytes,load_seconds,hash_family\n";
 for(int split=0;split<2;++split){unsigned offset=split?tune:0,nq=split?test:tune;if(nq==0)continue;std::string split_name=split?"test":"tune";
  for(auto L:Ls)for(auto rr:reranks)for(unsigned repeat=0;repeat<(split?repeats:1);++repeat){
   std::vector<uint32_t> output(uint64_t(nq)*10,UINT32_MAX);std::vector<double> latency(nq);std::vector<Stats> stats(nq);std::atomic<bool> failed(false);
   uint64_t io_begin=read_bytes();auto begin=Clock::now();
   #pragma omp parallel
   {Scratch scratch;
    #pragma omp for schedule(dynamic,1)
    for(unsigned i=0;i<nq;++i){try{auto t=Clock::now();auto q=e.prepare(queries.data()+uint64_t(offset+i)*e.d);auto found=index.search(e,q,per_table*L,L,scratch,stats[i]);if(rr)found=e.refine(found,q,rr,scratch,stats[i]);check(found.size()>=10,"Graph returned fewer than k neighbors");for(int k=0;k<10;++k)output[uint64_t(i)*10+k]=found[k].second;latency[i]=elapsed(t)*1000;
    }catch(const std::exception& ex){failed=true;std::cerr<<ex.what()<<std::endl;}}
   }
   double seconds=elapsed(begin);uint64_t actual_read=read_bytes()-io_begin;check(!failed,"Query worker failed");
   uint64_t ios=0,bytes=0,comparisons=0,expanded=0;for(auto s:stats){ios+=s.ios;bytes+=s.bytes;comparisons+=s.comparisons;expanded+=s.expanded;}
   if(e.memory)check(ios==0&&bytes==0&&actual_read==0,"Pure RAM query performed storage IO");else if(rr)check(ios>0&&bytes>0,"Refinement did not issue direct IO");
   // Exact recall evaluation is deliberately outside every latency/QPS timer.
   uint64_t hits=0,tiehits=0;
   #pragma omp parallel for reduction(+:hits,tiehits) schedule(static)
   for(unsigned i=0;i<nq;++i){unsigned qi=offset+i;std::vector<float> row(e.d);const float* q=queries.data()+uint64_t(qi)*e.d;double boundary=truth_dist[uint64_t(qi)*gh[1]+9];
    for(unsigned k=0;k<10;++k){uint32_t id=output[uint64_t(i)*10+k];bool hit=false;for(unsigned j=0;j<10;++j)hit|=id==truth[uint64_t(qi)*gh[1]+j];hits+=hit;
     if(hit){++tiehits;continue;}eval_base.rows(id,1,row.data());double dist=e.ip?1.:0.;for(uint32_t j=0;j<e.d;++j){if(e.ip)dist-=double(row[j])*q[j];else {double z=double(row[j])-q[j];dist+=z*z;}}
     if(dist<=boundary+1e-10*std::max(1.,std::abs(boundary)))++tiehits;
    }}
   std::string tag=split_name+"_L"+std::to_string(L)+"_rerank"+std::to_string(rr)+"_r"+std::to_string(repeat);std::ofstream ids(out/(tag+".ibin"),std::ios::binary);uint32_t h[]={nq,10};ids.write((char*)h,8);ids.write((char*)output.data(),output.size()*4);ids.close();
   csv<<std::setprecision(12)<<split_name<<','<<a.at("mode")<<','<<a.at("method")<<','<<a.at("key-dims")<<','<<L<<','<<per_table*L<<','<<rr<<','<<repeat<<','<<nq<<','<<nt<<','<<seconds<<','<<nq/seconds<<','<<std::accumulate(latency.begin(),latency.end(),0.)/nq<<','<<percentile(latency,.5)<<','<<percentile(latency,.95)<<','<<percentile(latency,.99)<<','<<double(hits)/(nq*10)<<','<<double(tiehits)/(nq*10)<<','<<double(comparisons)/nq<<','<<double(expanded)/nq<<','<<ios<<','<<bytes<<','<<actual_read<<','<<load_seconds<<",gaussian_pstable\n";csv.flush();
   std::cout<<"QUERY_RESULT split="<<split_name<<" method="<<a.at("method")<<" mode="<<a.at("mode")<<" K="<<a.at("key-dims")<<" L="<<L<<" entry_budget="<<per_table*L<<" rerank="<<rr<<" repeat="<<repeat<<" qps="<<nq/seconds<<" recall10="<<double(hits)/(nq*10)<<" tie_recall10="<<double(tiehits)/(nq*10)<<" direct_io_bytes="<<bytes<<std::endl;
  }
 }
 csv.close();sync_file(out/"results.csv");atomic_text(out/"complete.json","{\"status\":\"complete\",\"threads\":"+std::to_string(nt)+",\"rows\":"+std::to_string(e.n)+",\"dimension\":"+std::to_string(e.d)+",\"index_rebuilt\":false,\"query_preprocessing_in_timed_region\":true,\"evaluation_outside_timing\":true}\n");return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
