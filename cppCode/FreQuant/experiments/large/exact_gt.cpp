#include <cblas.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using Item=std::pair<double,uint32_t>;
using Heap=std::priority_queue<Item>;
void check(bool b,const std::string& s){if(!b)throw std::runtime_error(s);}
void rd(int fd,void* dst,uint64_t bytes,uint64_t off){char* p=(char*)dst;while(bytes){ssize_t n=pread(fd,p,bytes,off);if(n<0&&errno==EINTR)continue;check(n>0,"Short input read");p+=n;off+=n;bytes-=n;}}
void sync(const fs::path& p){int fd=open(p.c_str(),O_RDONLY);check(fd>=0&&fsync(fd)==0,"fsync failed");close(fd);}
template<class T> void save(const fs::path& p,const std::vector<T>& v,uint32_t n,uint32_t d){std::ofstream f(p,std::ios::binary);f.exceptions(std::ios::badbit|std::ios::failbit);uint32_t h[]={n,d};f.write((char*)h,8);f.write((char*)v.data(),v.size()*sizeof(T));f.close();sync(p);}
void text(const fs::path& p,const std::string& s){auto t=p.string()+".tmp";std::ofstream f(t);f.exceptions(std::ios::badbit|std::ios::failbit);f<<s;f.close();sync(t);fs::rename(t,p);}
std::string read(const fs::path& p){std::ifstream f(p);return std::string(std::istreambuf_iterator<char>(f),{});}
void add(Heap& h,Item x,size_t k){if(h.size()<k)h.push(x);else if(x<h.top()){h.pop();h.push(x);}}
int main(int argc,char** argv){try{
 check(argc==10,"Usage: exact_gt base dtype metric queries_fbin output threads k block_rows identity");
 fs::path base=argv[1],qp=argv[4],out=argv[5];bool u8=std::string(argv[2])=="u8",ip=std::string(argv[3])=="mips";int nt=std::stoi(argv[6]);uint32_t k=std::stoul(argv[7]),block=std::stoul(argv[8]);std::string identity=argv[9];
 check(nt>0&&block>=k&&(ip||std::string(argv[3])=="l2"),"Invalid GT parameters");omp_set_dynamic(0);omp_set_num_threads(nt);fs::create_directories(out);
 if(fs::exists(out/"identity.txt"))check(read(out/"identity.txt")==identity,"GT identity mismatch");else text(out/"identity.txt",identity);
 if(fs::exists(out/"complete.json")){std::cout<<"GT_REUSED"<<std::endl;return 0;}
 int fd=open(base.c_str(),O_RDONLY),qfd=open(qp.c_str(),O_RDONLY);check(fd>=0&&qfd>=0,"Input missing");uint32_t bh[2],qh[2];rd(fd,bh,8,0);rd(qfd,qh,8,0);uint64_t n=bh[0];uint32_t d=bh[1],nq=qh[0];
 check(d==qh[1]&&n>=k&&k>0&&nq>0&&fs::file_size(base)==8+n*d*(u8?1:4)&&fs::file_size(qp)==8+uint64_t(nq)*d*4,"Bad input dimensions/length");
 std::vector<float> qf(uint64_t(nq)*d);rd(qfd,qf.data(),qf.size()*4,8);close(qfd);std::vector<double> q(qf.begin(),qf.end()),qn(nq);
 for(uint32_t i=0;i<nq;++i)for(uint32_t j=0;j<d;++j){double x=q[uint64_t(i)*d+j];check(std::isfinite(x),"Nonfinite query");qn[i]+=x*x;}
 std::vector<std::vector<Heap>> heaps(nt,std::vector<Heap>(nq));uint64_t first=0;fs::path latest;
 if(fs::exists(out/"progress.json")){
  std::ifstream f(out/"committed_rows.txt");f>>first;check(first<=n,"Invalid checkpoint");latest=out/("checkpoint_"+std::to_string(first));check(fs::exists(latest/"complete"),"Missing GT checkpoint");
  std::ifstream ids(latest/"truth.ibin",std::ios::binary),ds(latest/"distances.f64bin",std::ios::binary);ids.seekg(8);ds.seekg(8);
  for(uint32_t i=0;i<nq;++i)for(uint32_t j=0;j<k;++j){uint32_t id;double dist;ids.read((char*)&id,4);ds.read((char*)&dist,8);check(bool(ids)&&bool(ds)&&id<n&&std::isfinite(dist),"Bad GT checkpoint payload");heaps[0][i].push({dist,id});}
 }
 auto started=Clock::now();uint64_t wave_rows=uint64_t(nt)*block;
 for(uint64_t wave=first;wave<n;wave+=wave_rows){std::atomic<bool> failed(false);
  #pragma omp parallel for schedule(static,1)
  for(int worker=0;worker<nt;++worker){try{
   uint64_t at=wave+uint64_t(worker)*block;if(at>=n)continue;uint32_t nr=std::min<uint64_t>(block,n-at);std::vector<double> x(uint64_t(nr)*d),norm(nr);
   if(u8){std::vector<uint8_t> raw(x.size());rd(fd,raw.data(),raw.size(),8+at*d);for(size_t j=0;j<x.size();++j)x[j]=raw[j];}
   else{std::vector<float> raw(x.size());rd(fd,raw.data(),raw.size()*4,8+at*d*4);for(size_t j=0;j<x.size();++j){check(std::isfinite(raw[j]),"Nonfinite base");x[j]=raw[j];}}
   if(!ip)for(uint32_t i=0;i<nr;++i)for(uint32_t j=0;j<d;++j){double v=x[uint64_t(i)*d+j];norm[i]+=v*v;}
   std::vector<double> score(uint64_t(nq)*nr);cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasTrans,nq,nr,d,ip?-1.:-2.,q.data(),d,x.data(),d,0.,score.data(),nr);
   for(uint32_t qi=0;qi<nq;++qi){auto& h=heaps[worker][qi];for(uint32_t j=0;j<nr;++j){double v=score[uint64_t(qi)*nr+j]+(ip?1.:qn[qi]+norm[j]);check(std::isfinite(v),"Nonfinite distance");add(h,{v,uint32_t(at+j)},k);}}
  }catch(const std::exception& e){failed=true;std::cerr<<e.what()<<std::endl;}}
  check(!failed,"Worker failed; checkpoint not committed");uint64_t done=std::min(n,wave+wave_rows);
  if((done-first)/wave_rows%4==0||done==n){
   std::vector<uint32_t> ids(uint64_t(nq)*k);std::vector<double> dist(ids.size());
   #pragma omp parallel for schedule(static)
   for(uint32_t qi=0;qi<nq;++qi){std::vector<Item> all;all.reserve(nt*k);for(int t=0;t<nt;++t){auto h=heaps[t][qi];while(!h.empty()){all.push_back(h.top());h.pop();}}
    std::partial_sort(all.begin(),all.begin()+k,all.end());for(uint32_t j=0;j<k;++j){dist[uint64_t(qi)*k+j]=all[j].first;ids[uint64_t(qi)*k+j]=all[j].second;}}
   latest=out/("checkpoint_"+std::to_string(done));fs::create_directories(latest);save(latest/"truth.ibin",ids,nq,k);save(latest/"distances.f64bin",dist,nq,k);text(latest/"complete","complete\n");text(out/"committed_rows.txt",std::to_string(done));
   double seconds=std::chrono::duration<double>(Clock::now()-started).count();text(out/"progress.json","{\"rows_done\":"+std::to_string(done)+",\"total_rows\":"+std::to_string(n)+",\"threads\":"+std::to_string(nt)+",\"invocation_seconds\":"+std::to_string(seconds)+"}\n");std::cout<<"GT_PROGRESS "<<done<<"/"<<n<<" seconds="<<seconds<<std::endl;
  }
 }
 check(!latest.empty(),"Missing final checkpoint");fs::copy_file(latest/"truth.ibin",out/"truth.ibin",fs::copy_options::overwrite_existing);fs::copy_file(latest/"distances.f64bin",out/"distances.f64bin",fs::copy_options::overwrite_existing);sync(out/"truth.ibin");sync(out/"distances.f64bin");
 text(out/"complete.json","{\"status\":\"complete\",\"rows\":"+std::to_string(n)+",\"dimension\":"+std::to_string(d)+",\"queries\":"+std::to_string(nq)+",\"k\":"+std::to_string(k)+",\"threads\":"+std::to_string(nt)+",\"arithmetic\":\"exhaustive_float64_DGEMM\",\"metric\":\""+std::string(argv[3])+"\"}\n");close(fd);std::cout<<"GT_COMPLETE"<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
