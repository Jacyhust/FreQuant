#include "quant_store.h"
#include <queue>
#include <unordered_set>
#include <map>
#include <numeric>
#include <immintrin.h>
using namespace large;
using Item=std::pair<float,uint32_t>;
struct Stats {uint64_t ios=0,bytes=0,comparisons=0,expanded=0;};
struct Scratch {
 uint8_t* buffer=nullptr;
 Scratch(){check(posix_memalign((void**)&buffer,4096,131072)==0,"IO scratch allocation failed");}
 ~Scratch(){free(buffer);}
};
struct File {
 std::string path;uint64_t bytes;int fd=-1;bool direct=false;Resident ram;
 File(const std::string& p,bool memory,bool use_direct):path(p),bytes(fs::file_size(p)),direct(use_direct){
  if(memory)ram.load(p,0,bytes);
  else {fd=open(p.c_str(),O_RDONLY|(direct?O_DIRECT:0));check(fd>=0,"Cannot open query input (O_DIRECT is required in disk mode)");}
 }
 ~File(){if(fd>=0)close(fd);}
 const uint8_t* at(uint64_t offset,uint64_t length,Scratch& s,Stats& stats)const{
  check(offset+length<=bytes,"Input row out of bounds");if(ram.data)return ram.data+offset;
  check(direct,"Timed nonresident read must use O_DIRECT");uint64_t lo=offset/4096*4096,count=((offset+length+4095)/4096)*4096-lo;
  check(count<=131072,"IO scratch too small");ssize_t got;do {got=pread(fd,s.buffer,count,lo);}while(got<0&&errno==EINTR);
  check(got>=0&&uint64_t(got)>=offset-lo+length,"Direct read failed or was short");++stats.ios;stats.bytes+=got;return s.buffer+offset-lo;
 }
};
inline float raw_distance(const uint8_t* p,const float* q,uint32_t d,bool u8,bool ip){
 __m256 acc=_mm256_setzero_ps();uint32_t j=0;
 for(;j+8<=d;j+=8){__m256 a=u8?_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(p+j)))):_mm256_loadu_ps((const float*)p+j);__m256 b=_mm256_loadu_ps(q+j);
  if(ip)acc=_mm256_fmadd_ps(a,b,acc);else {auto diff=_mm256_sub_ps(a,b);acc=_mm256_fmadd_ps(diff,diff,acc);}}
 float sums[8];_mm256_storeu_ps(sums,acc);float result=std::accumulate(sums,sums+8,0.f);
 for(;j<d;++j){float a=u8?p[j]:((const float*)p)[j];result+=ip?a*q[j]:(a-q[j])*(a-q[j]);}return ip?1.f-result:result;
}
struct Query {const float* raw;std::vector<uint8_t> code;std::vector<float> lut;float norm=0;};
struct Engine {
 uint64_t n;uint32_t d,R,entry;int kind;bool u8,ip,memory,ram_refine=false,scan=false;std::string base;Model model;
 std::unique_ptr<File> graph,payload,raw;Resident norms;
 Engine(const std::map<std::string,std::string>& a){
  scan=a.count("fullscan")&&a.at("fullscan")=="true";ram_refine=a.count("ram-refine")&&a.at("ram-refine")=="true";base=a.at("base");u8=a.at("dtype")=="u8";ip=a.at("metric")=="mips";memory=a.at("mode")=="ram";kind=method_id(a.at("method"));
  int fd=open(base.c_str(),O_RDONLY);check(fd>=0,"Base missing");uint32_t h[2];pread_all(fd,h,8,0);close(fd);n=h[0];d=h[1];R=std::stoul(a.at("R"));entry=std::stoul(a.at("entry"));check(n>0&&d>0&&entry<n&&R<=128,"Bad graph parameters");
  check(fs::file_size(base)==8+n*d*(u8?1:4),"Base length mismatch");if(!scan)check(fs::file_size(a.at("adj"))==n*(R+1)*4,"Adjacency length mismatch");
  uint64_t representation=kind?n*d/2:8+n*d*(u8?1:4);uint64_t resident=(memory&&!scan?n*(R+1)*4:0)+(kind?representation:((memory||u8)?representation:0))+(kind==1&&ip?n*4:0)+(kind&&memory&&ram_refine?8+n*d*(u8?1:4):0);
  check(resident<uint64_t(std::stoull(a.at("memory-gib")))*(1ULL<<30),"Pure-RAM input does not fit memory budget");
  if(!scan)graph=std::make_unique<File>(a.at("adj"),memory,!memory);
  if(kind){auto root=fs::path(a.at("encoded"));check(fs::exists(root/"complete.json"),"Encoding incomplete");model.load(root/"model");check(model.d==int(d)&&model.method==kind,"Encoding model mismatch");
   payload=std::make_unique<File>((root/"codes.bin").string(),true,false);check(payload->bytes==representation,"Code length mismatch");if(kind==1&&ip)norms.load(root/"norms.bin",0,n*4);
   if(!memory||ram_refine)raw=std::make_unique<File>(base,memory,!memory);
  }else payload=std::make_unique<File>(base,memory||u8,!(memory||u8));
  std::cout<<"LOADED n="<<n<<" d="<<d<<" method="<<a.at("method")<<" mode="<<a.at("mode")<<" resident_bytes="<<resident<<std::endl;
 }
 Query prepare(const float* q)const{
  Query x;x.raw=q;double norm=0;for(uint32_t j=0;j<d;++j)norm+=double(q[j])*q[j];x.norm=norm;if(!kind)return x;
  x.code.resize(d/2);std::vector<float> projected;const float* v=q;
  if(kind==1){projected.resize(d);cblas_sgemv(CblasRowMajor,CblasNoTrans,d,d,1.f,model.rotation.data(),d,q,1,0.f,projected.data(),1);v=projected.data();}
  for(uint32_t j=0;j<d;j+=2)x.code[j/2]=model.quantize(v[j],j)|(model.quantize(v[j+1],j+1)<<4);
  if(kind>=2){x.lut.resize(d*16);for(uint32_t j=0;j<d;++j){float a=model.book[j*16+((x.code[j/2]>>(4*(j&1)))&15)];for(int k=0;k<16;++k){float b=model.book[j*16+k];x.lut[j*16+k]=ip?-a*b:(a-b)*(a-b);}}}
  return x;
 }
 float distance(uint32_t u,const Query& q,Scratch& scratch,Stats& stats)const{
  check(u<n,"Neighbor ID out of bounds");++stats.comparisons;
  if(!kind)return raw_distance(payload->at(8+uint64_t(u)*d*(u8?1:4),d*(u8?1:4),scratch,stats),q.raw,d,u8,ip);
  const uint8_t* c=payload->ram.data+uint64_t(u)*(d/2);
  if(kind==1){float dist=model.w*model.w*cpu_cpp_baselines::freqq_simd_detail::sq_diff_b4_packed(c,q.code.data(),d);return ip?1.f-.5f*(((float*)norms.data)[u]+q.norm-dist):dist;}
  float sum=0;for(uint32_t j=0;j<d;j+=2){unsigned b=c[j/2];sum+=q.lut[j*16+(b&15)];sum+=q.lut[(j+1)*16+(b>>4)];}return ip?1.f+sum:sum;
 }
 std::vector<Item> search(const Query& q,unsigned L,Scratch& scratch,Stats& stats)const{
  if(scan){std::priority_queue<Item> top;for(uint64_t u=0;u<n;++u){Item item{distance(u,q,scratch,stats),uint32_t(u)};if(top.size()<L)top.push(item);else if(item<top.top()){top.pop();top.push(item);}}std::vector<Item> answer;while(!top.empty()){answer.push_back(top.top());top.pop();}std::reverse(answer.begin(),answer.end());return answer;}
  std::priority_queue<Item,std::vector<Item>,std::greater<Item>> candidates;std::priority_queue<Item> best;std::unordered_set<uint32_t> seen;seen.reserve(L*64);
  Item start{distance(entry,q,scratch,stats),entry};candidates.push(start);best.push(start);seen.insert(entry);uint32_t neighbors[129];
  while(!candidates.empty()){
   Item cur=candidates.top();candidates.pop();if(best.size()==L&&cur>best.top())break;
   auto p=graph->at(uint64_t(cur.second)*(R+1)*4,(R+1)*4,scratch,stats);memcpy(neighbors,p,(R+1)*4);check(neighbors[0]<=R,"Invalid graph degree");++stats.expanded;
   for(uint32_t j=1;j<=neighbors[0];++j){uint32_t u=neighbors[j];if(!seen.insert(u).second)continue;Item item{distance(u,q,scratch,stats),u};
    if(best.size()<L||item<best.top()){candidates.push(item);best.push(item);if(best.size()>L)best.pop();}}
  }
  std::vector<Item> result;while(!best.empty()){result.push_back(best.top());best.pop();}std::reverse(result.begin(),result.end());return result;
 }
 std::vector<Item> refine(const std::vector<Item>& found,const Query& q,unsigned limit,Scratch& s,Stats& stats)const{
  check(kind&&raw&&(!memory||ram_refine),"Refinement requires explicit resident originals or disk mode");std::vector<Item> result;limit=std::min<unsigned>(limit,found.size());
  for(unsigned j=0;j<limit;++j){auto id=found[j].second;auto p=raw->at(8+uint64_t(id)*d*(u8?1:4),d*(u8?1:4),s,stats);result.push_back({raw_distance(p,q.raw,d,u8,ip),id});}
  std::sort(result.begin(),result.end());return result;
 }
};
std::vector<unsigned> numbers(const std::string& s){std::vector<unsigned> v;std::istringstream in(s);std::string x;while(std::getline(in,x,','))v.push_back(std::stoul(x));return v;}
uint64_t read_bytes(){std::ifstream f("/proc/self/io");std::string key;uint64_t n;while(f>>key>>n)if(key=="read_bytes:")return n;return 0;}
double percentile(std::vector<double> x,double p){std::sort(x.begin(),x.end());return x[std::min(x.size()-1,size_t(std::ceil(p*x.size())-1))];}
int main(int argc,char** argv){try{
 check(argc>1&&argc%2==1,"Usage: pipnn_query --base ... --dtype ... --metric ... --adj ... --R ... --entry ... --encoded ... --method ... --mode ram|disk --query ... --gt ... --out ... --threads ... --Ls ... --repeats ... --reranks ... --memory-gib ... --tune ... --test ...");
 std::map<std::string,std::string> a;for(int i=1;i<argc;i+=2){std::string key=argv[i];check(key.rfind("--",0)==0,"Invalid argument");a[key.substr(2)]=argv[i+1];}
 int nt=std::stoi(a.at("threads"));omp_set_dynamic(0);omp_set_num_threads(nt);check(nt>0,"Invalid thread count");check(a.at("mode")=="ram"||a.at("mode")=="disk","Invalid storage mode");
 fs::path out=a.at("out");fs::create_directories(out);check(!fs::exists(out/"complete.json"),"Query output already complete; reuse it");
 int fd=open(a.at("query").c_str(),O_RDONLY);check(fd>=0,"Queries missing");uint32_t qh[2];pread_all(fd,qh,8,0);std::vector<float> queries(uint64_t(qh[0])*qh[1]);pread_all(fd,queries.data(),queries.size()*4,8);close(fd);
 unsigned tune=std::stoul(a.at("tune")),test=std::stoul(a.at("test"));check(tune+test==qh[0],"Query split mismatch");
 fs::path gt=a.at("gt");uint32_t gh[2];fd=open((gt/"truth.ibin").c_str(),O_RDONLY);check(fd>=0&&fs::exists(gt/"complete.json"),"Exact GT not complete");pread_all(fd,gh,8,0);check(gh[0]==qh[0]&&gh[1]>=10,"GT dimensions invalid");std::vector<uint32_t> truth(uint64_t(gh[0])*gh[1]);pread_all(fd,truth.data(),truth.size()*4,8);close(fd);
 fd=open((gt/"distances.f64bin").c_str(),O_RDONLY);check(fd>=0,"GT distances missing");std::vector<double> truth_dist(truth.size());pread_all(fd,truth_dist.data(),truth_dist.size()*8,8);close(fd);
 auto load_start=Clock::now();Engine e(a);double load_seconds=elapsed(load_start);check(e.d==qh[1],"Query dimension mismatch");Source eval_base(a.at("base"),e.n,e.u8);
 auto Ls=numbers(a.at("Ls")),reranks=numbers(a.at("reranks"));unsigned repeats=std::stoul(a.at("repeats"));for(auto L:Ls)check(L>=10,"Search L too small");
 for(auto rr:reranks)check(rr==0||((!e.memory||e.ram_refine)&&e.kind&&rr>=10),"Invalid reranking mode");
 // Initialize lazy BLAS dispatch and search code using one tuning query only.
 if(tune){Scratch scratch;Stats warm_stats;auto warm=e.prepare(queries.data());e.search(warm,Ls.front(),scratch,warm_stats);std::cout<<"TUNE_WARMUP_COMPLETE queries=1"<<std::endl;}
 std::ofstream csv(out/"results.csv");csv<<"split,mode,method,L,rerank,repeat,queries,threads,wall_seconds,qps,mean_latency_ms,p50_ms,p95_ms,p99_ms,recall10_id,recall10_tieaware,mean_comparisons,mean_expanded,logical_ios,io_bytes,process_read_bytes,load_seconds\n";
 for(int split=0;split<2;++split){unsigned offset=split?tune:0,nq=split?test:tune;if(nq==0)continue;std::string split_name=split?"test":"tune";
  for(auto L:Ls)for(auto rr:reranks)for(unsigned repeat=0;repeat<(split?repeats:1);++repeat){
   std::vector<uint32_t> output(uint64_t(nq)*10,UINT32_MAX);std::vector<double> latency(nq);std::vector<Stats> stats(nq);std::atomic<bool> failed(false);
   uint64_t io_begin=read_bytes();auto begin=Clock::now();
   #pragma omp parallel
   {Scratch scratch;
    #pragma omp for schedule(dynamic,1)
    for(unsigned i=0;i<nq;++i){try{auto t=Clock::now();auto q=e.prepare(queries.data()+uint64_t(offset+i)*e.d);auto found=e.search(q,L,scratch,stats[i]);if(rr)found=e.refine(found,q,rr,scratch,stats[i]);check(found.size()>=10,"Graph returned fewer than k neighbors");for(int k=0;k<10;++k)output[uint64_t(i)*10+k]=found[k].second;latency[i]=elapsed(t)*1000;
    }catch(const std::exception& ex){failed=true;std::cerr<<ex.what()<<std::endl;}}
   }
   double seconds=elapsed(begin);uint64_t actual_read=read_bytes()-io_begin;check(!failed,"Query worker failed");
   uint64_t ios=0,bytes=0,comparisons=0,expanded=0;for(auto s:stats){ios+=s.ios;bytes+=s.bytes;comparisons+=s.comparisons;expanded+=s.expanded;}
   if(e.memory)check(ios==0&&bytes==0&&actual_read==0,"Pure RAM query performed storage IO");else check(ios>0&&bytes>0,"Disk query did not issue direct IO");
   // Exact recall evaluation is deliberately outside every latency/QPS timer.
   uint64_t hits=0,tiehits=0;
   #pragma omp parallel for reduction(+:hits,tiehits) schedule(static)
   for(unsigned i=0;i<nq;++i){unsigned qi=offset+i;std::vector<float> row(e.d);const float* q=queries.data()+uint64_t(qi)*e.d;double boundary=truth_dist[uint64_t(qi)*gh[1]+9];
    for(unsigned k=0;k<10;++k){uint32_t id=output[uint64_t(i)*10+k];bool hit=false;for(unsigned j=0;j<10;++j)hit|=id==truth[uint64_t(qi)*gh[1]+j];hits+=hit;
     if(hit){++tiehits;continue;}eval_base.rows(id,1,row.data());double dist=e.ip?1.:0.;for(uint32_t j=0;j<e.d;++j){if(e.ip)dist-=double(row[j])*q[j];else {double z=double(row[j])-q[j];dist+=z*z;}}
     if(dist<=boundary+1e-10*std::max(1.,std::abs(boundary)))++tiehits;
    }}
   std::string tag=split_name+"_L"+std::to_string(L)+"_rerank"+std::to_string(rr)+"_r"+std::to_string(repeat);std::ofstream ids(out/(tag+".ibin"),std::ios::binary);uint32_t h[]={nq,10};ids.write((char*)h,8);ids.write((char*)output.data(),output.size()*4);ids.close();
   csv<<std::setprecision(12)<<split_name<<','<<a.at("mode")<<','<<a.at("method")<<','<<L<<','<<rr<<','<<repeat<<','<<nq<<','<<nt<<','<<seconds<<','<<nq/seconds<<','<<std::accumulate(latency.begin(),latency.end(),0.)/nq<<','<<percentile(latency,.5)<<','<<percentile(latency,.95)<<','<<percentile(latency,.99)<<','<<double(hits)/(nq*10)<<','<<double(tiehits)/(nq*10)<<','<<double(comparisons)/nq<<','<<double(expanded)/nq<<','<<ios<<','<<bytes<<','<<actual_read<<','<<load_seconds<<'\n';csv.flush();
   std::cout<<"QUERY_RESULT split="<<split_name<<" method="<<a.at("method")<<" mode="<<a.at("mode")<<" L="<<L<<" rerank="<<rr<<" repeat="<<repeat<<" qps="<<nq/seconds<<" recall10="<<double(hits)/(nq*10)<<" tie_recall10="<<double(tiehits)/(nq*10)<<" direct_io_bytes="<<bytes<<std::endl;
  }
 }
 csv.close();sync_file(out/"results.csv");atomic_text(out/"complete.json","{\"status\":\"complete\",\"threads\":"+std::to_string(nt)+",\"rows\":"+std::to_string(e.n)+",\"dimension\":"+std::to_string(e.d)+",\"index_rebuilt\":false,\"query_preprocessing_in_timed_region\":true,\"evaluation_outside_timing\":true}\n");return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
