#include "outcore_common.h"
#include <cblas.h>

int main(int argc,char** argv){try{
  using namespace oc;
  require(argc==8,"Usage: pipnn_stage1 base.fbin rows output_dir threads input_identity dtype metric");
  Source src(argv[1],std::stoull(argv[2]),std::string(argv[6])=="u8");fs::path root=argv[3];int nt=std::stoi(argv[4]);
  require(nt>0,"Bad thread count");omp_set_dynamic(0);omp_set_num_threads(nt);fs::create_directories(root);
  const auto id=std::string("pipnn_shared_v2:")+argv[5]+":"+std::to_string(src.n)+":"+std::to_string(src.d)+":"+argv[6]+":"+argv[7]+":10:3:1:42";const fs::path done=root/"stage1";
  if(fs::exists(done/"complete.json")){
    auto p=pipeann::load_partitions((done/"level1.partitions.bin").string(),id,src.n);
    require(fs::file_size(done/"sketch.bin")==8+src.n*12*4,"Bad saved sketch size");
    std::cout<<"STAGE1_REUSED blocks="<<p.size()<<std::endl;return 0;
  }
  fs::path tmp=root/"stage1.partial";
  if(fs::exists(tmp))fs::rename(tmp,root/("stage1.interrupted."+std::to_string(std::time(nullptr))));
  fs::create_directories(tmp);auto total=Clock::now();
  std::mt19937 rng(42);const int nl=std::min<int>(1000,std::max<int>(10,src.n*.01));
  std::vector<uint32_t> ids(src.n);std::iota(ids.begin(),ids.end(),0);
  std::vector<uint32_t> leaders(nl);std::sample(ids.begin(),ids.end(),leaders.begin(),nl,rng);
  std::vector<uint32_t>().swap(ids);
  std::vector<float> centers(uint64_t(nl)*src.d);
  #pragma omp parallel for schedule(dynamic)
  for(int i=0;i<nl;++i)src.rows(leaders[i],1,centers.data()+uint64_t(i)*src.d);
  save_array(tmp/"leaders.bin",leaders.data(),leaders.size());
  save_array(tmp/"leader_vectors.bin",centers.data(),centers.size());
  std::vector<float> planes(src.d*12);std::mt19937 gen(42);std::uniform_real_distribution<float> dist(-1.f,1.f);
  for(auto& x:planes)x=dist(gen);
  std::unique_ptr<float[]> sketch(new float[src.n*12]);std::vector<uint16_t> owners(src.n);
  std::vector<std::vector<double>> sums(nt,std::vector<double>(src.d,0));
  std::vector<Parts> local(nt,Parts(nl));std::atomic<uint64_t> progress{0};
  constexpr uint64_t B=10000;pipeann::Index<float> idx(pipeann::get_metric(argv[7]),src.d);
  std::cout<<"STAGE1 n="<<src.n<<" d="<<src.d<<" threads="<<nt<<" leaders="<<nl<<" fanout=10"<<std::endl;
  auto t=Clock::now();
  #pragma omp parallel
  {
    int tid=omp_get_thread_num();std::vector<float> data(B*src.d),scores(B*nl);std::vector<std::pair<float,int>> nearest(nl);
    #pragma omp for schedule(dynamic,1)
    for(uint64_t first=0;first<src.n;first+=B){
      uint64_t rows=std::min(B,src.n-first);src.rows(first,rows,data.data());
      idx._distance->bulk_compare(data.data(),rows,centers.data(),nl,src.d,scores.data());
      cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,rows,12,src.d,1.f,data.data(),src.d,planes.data(),src.d,0.f,sketch.get()+first*12,12);
      for(uint64_t i=0;i<rows;++i){
        for(int j=0;j<nl;++j)nearest[j]={scores[i*nl+j],j};
        std::partial_sort(nearest.begin(),nearest.begin()+10,nearest.end());
        owners[first+i]=nearest[0].second;
        for(int k=0;k<10;++k)local[tid][nearest[k].second].push_back(first+i);
        const float* row=data.data()+i*src.d;double* sum=sums[tid].data();
        #pragma omp simd
        for(uint64_t j=0;j<src.d;++j)sum[j]+=row[j];
      }
      auto count=progress.fetch_add(rows)+rows;
      if(count%1000000<B||count==src.n){
        #pragma omp critical(log)
        std::cout<<"STAGE1_PROGRESS "<<count<<"/"<<src.n<<" seconds="<<elapsed(t)<<std::endl;
      }
    }
  }
  phase(root,"stream_first_partition_sketch_centroid",elapsed(t));t=Clock::now();
  Parts parts(nl);
  #pragma omp parallel for schedule(dynamic)
  for(int j=0;j<nl;++j){size_t count=0;for(int t=0;t<nt;++t)count+=local[t][j].size();parts[j].reserve(count);
    for(int t=0;t<nt;++t){parts[j].insert(parts[j].end(),local[t][j].begin(),local[t][j].end());std::vector<uint32_t>().swap(local[t][j]);}
    std::sort(parts[j].begin(),parts[j].end());
  }
  merge_small(parts,rng);
  std::vector<float> centroid(src.d);
  for(uint64_t j=0;j<src.d;++j){double sum=0;for(int t=0;t<nt;++t)sum+=sums[t][j];centroid[j]=sum/src.n;}
  save_array(tmp/"sketch.bin",sketch.get(),src.n*12);save_array(tmp/"centroid.bin",centroid.data(),centroid.size());
  save_array(tmp/"primary_owner.bin",owners.data(),owners.size());
  pipeann::save_partitions((tmp/"level1.partitions.bin").string(),parts,id);
  atomic_text(tmp/"complete.json","{\"status\":\"complete\",\"rows\":"+std::to_string(src.n)+",\"dimension\":"+std::to_string(src.d)+",\"identity\":\""+id+"\"}\n");
  fs::rename(tmp,done);phase(root,"stage1_save",elapsed(t));phase(root,"stage1_total",elapsed(total));
  std::cout<<"STAGE1_COMPLETE blocks="<<parts.size()<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
