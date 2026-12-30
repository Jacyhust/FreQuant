#define main unused_query_main
#include "pipnn_query.cpp"
#undef main
#include "lsh_common.hpp"

int main(int argc,char** argv){try{
 check(argc>1&&argc%2==1,"Use key/value arguments");std::map<std::string,std::string>a;
 for(int i=1;i<argc;i+=2)a[std::string(argv[i]).substr(2)]=argv[i+1];
 int threads=std::stoi(a.at("threads"));check(threads>0,"Invalid thread count");omp_set_dynamic(0);omp_set_num_threads(threads);
 fs::path root=a.at("index-dir");fs::create_directories(root);check(!fs::exists(root/"complete.json"),"Reuse completed LSH index");
 uint32_t h[2];int fd=open(a.at("base").c_str(),O_RDONLY);check(fd>=0,"Base missing");pread_all(fd,h,8,0);close(fd);
 bool u8=a.at("dtype")=="u8";check(fs::file_size(a.at("base"))==8+uint64_t(h[0])*h[1]*(u8?1:4),"Base length mismatch");
 Source source(a.at("base"),h[0],u8);LshModel m;bool cached=fs::exists(root/"model.bin");auto started=Clock::now();
 if(cached){m.load(root/"model.bin");check(m.n==h[0]&&m.d==h[1]&&m.seed==std::stoul(a.at("seed")),"Cached LSH model mismatch");}
 else{
  m.n=h[0];m.d=h[1];m.seed=std::stoul(a.at("seed"));auto meta=load_array<float>(fs::path(a.at("encoded"))/"model/meta.bin");
  check(meta.size()==3&&int(meta[0])==1&&int(meta[1])==int(m.d),"Bad FreQuant width source");m.width=meta[2];check(m.width>0,"Invalid width");
  m.projection.resize(uint64_t(m.functions())*m.d);m.offset.resize(m.functions());m.lower.assign(m.functions(),INT64_MAX);m.upper.assign(m.functions(),INT64_MIN);
  std::mt19937 gen(m.seed);std::normal_distribution<float> normal(0,1.f/std::sqrt(float(m.d)));std::uniform_real_distribution<float> shift(0,m.width);
  for(unsigned j=0;j<m.functions();++j){for(unsigned k=0;k<m.d;++k)m.projection[uint64_t(j)*m.d+k]=normal(gen);m.offset[j]=shift(gen);}
 }
 constexpr uint64_t block=32768;std::vector<float> x(block*m.d),projected(block*m.functions());
 auto project=[&](uint64_t at,unsigned count){source.rows(at,count,x.data());
  #pragma omp parallel for schedule(static)
  for(unsigned i=0;i<count;i+=256){unsigned nr=std::min(256u,count-i);cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,nr,m.functions(),m.d,1.f,x.data()+uint64_t(i)*m.d,m.d,m.projection.data(),m.d,0.f,projected.data()+uint64_t(i)*m.functions(),m.functions());}
 };
 if(!cached){
  for(uint64_t at=0;at<m.n;at+=block){unsigned count=std::min<uint64_t>(block,m.n-at);project(at,count);std::atomic<bool> failed(false);
   #pragma omp parallel for schedule(static)
   for(unsigned j=0;j<m.functions();++j){try{int64_t lo=m.lower[j],hi=m.upper[j];for(unsigned i=0;i<count;++i){auto b=m.bucket(projected[uint64_t(i)*m.functions()+j],j);lo=std::min(lo,b);hi=std::max(hi,b);}m.lower[j]=lo;m.upper[j]=hi;}catch(...){failed=true;}}
   check(!failed,"Invalid projection in bounds scan");if(at%(block*32)==0)std::cout<<"BOUNDS_PROGRESS rows="<<at+count<<" total="<<m.n<<" seconds="<<elapsed(started)<<std::endl;
  }
  uint64_t largest=0;for(unsigned j=0;j<m.functions();++j)largest=std::max(largest,uint64_t(m.upper[j]-m.lower[j]+2));
  m.bits=1;while((1ULL<<m.bits)<=largest)++m.bits;
  check(m.bits<=8,"Lossless LSH buckets need more than 8 bits: inspect before changing representation");m.save(root/"model.bin");
  std::cout<<"BOUNDS_COMPLETE bits="<<m.bits<<" width="<<m.width<<" seconds="<<elapsed(started)<<std::endl;
 }
 std::vector<unsigned> missing;for(unsigned t=0;t<m.trees;++t)if(!fs::exists(root/("tree_"+std::to_string(t)+".zst")))missing.push_back(t);
 uint64_t required=uint64_t(missing.size())*m.n*sizeof(LshKey)+uint64_t(m.n)*sizeof(LshEntry)+(8ULL<<30);
 check(required<std::stoull(a.at("memory-gib"))*(1ULL<<30),"LSH build exceeds memory budget");
 std::vector<LshKey*> keys(m.trees,nullptr);for(unsigned t:missing)check(posix_memalign((void**)&keys[t],4096,uint64_t(m.n)*sizeof(LshKey))==0,"Key allocation failed");
 if(!missing.empty())for(uint64_t at=0;at<m.n;at+=block){unsigned count=std::min<uint64_t>(block,m.n-at);project(at,count);std::atomic<bool> failed(false);
  #pragma omp parallel for schedule(static)
  for(unsigned i=0;i<count;++i){try{for(unsigned t:missing)keys[t][at+i]=m.make_key(projected.data()+uint64_t(i)*m.functions()+t*16,t,false);}catch(...){failed=true;}}
  check(!failed,"Invalid lossless bucket encoding");if(at%(block*32)==0)std::cout<<"KEYS_PROGRESS rows="<<at+count<<" total="<<m.n<<" seconds="<<elapsed(started)<<std::endl;
 }
 for(unsigned t:missing){auto begin=Clock::now();std::vector<LshEntry> entries(m.n);
  #pragma omp parallel for schedule(static)
  for(uint64_t i=0;i<m.n;++i)entries[i]={keys[t][i],uint32_t(i)};
  free(keys[t]);keys[t]=nullptr;
  __gnu_parallel::sort(entries.begin(),entries.end(),[](const LshEntry& a,const LshEntry& b){return a.key<b.key||(a.key==b.key&&a.id<b.id);});
  save_lsh_tree(root/("tree_"+std::to_string(t)+".zst"),m,t,entries);
  std::cout<<"LSH_TREE_COMPLETE tree="<<t<<" seconds="<<elapsed(begin)<<std::endl;
 }
 atomic_text(root/"complete.json","{\"status\":\"complete\",\"rows\":"+std::to_string(m.n)+",\"dimension\":"+std::to_string(m.d)+",\"K\":16,\"tables\":32,\"seed\":"+std::to_string(m.seed)+",\"bits_per_integer\":"+std::to_string(m.bits)+",\"bucket_width\":"+std::to_string(m.width)+",\"base_bucket_clipping\":false,\"threads\":"+std::to_string(threads)+",\"wall_seconds\":"+std::to_string(elapsed(started))+"}\n");return 0;
}catch(const std::exception& ex){std::cerr<<"ERROR "<<ex.what()<<std::endl;return 1;}}
