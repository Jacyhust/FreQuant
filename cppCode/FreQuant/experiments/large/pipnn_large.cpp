#include "large_scorer.h"
#include "vector_cache.h"
#include "utils/prune_neighbors.h"
using namespace large;
static std::string number(uint64_t i){std::ostringstream s;s<<std::setfill('0')<<std::setw(4)<<i;return s.str();}
static std::vector<pipeann::WeightedEdge> bucket(const fs::path& path,const std::string& identity,unsigned which,unsigned count,uint64_t total){
  std::ifstream in(path,std::ios::binary);in.exceptions(std::ios::badbit|std::ios::failbit);char magic[8];in.read(magic,8);check(!memcmp(magic,"PIPEDGE1",8),"Bad journal magic");
  uint64_t il,nb,ne;in.read((char*)&il,8);in.read((char*)&nb,8);in.read((char*)&ne,8);check(il<8192&&nb==count,"Journal shard mismatch");
  std::string stored(il,'\0');in.read(stored.data(),il);check(stored==identity,"Journal identity mismatch");
  std::vector<uint64_t> offsets(nb+1);in.read((char*)offsets.data(),offsets.size()*8);check(offsets.front()==0&&offsets.back()==ne,"Bad journal offsets");
  for(size_t i=1;i<offsets.size();++i)check(offsets[i]>=offsets[i-1],"Non-monotonic journal offsets");
  check(fs::file_size(path)==32+il+8*(nb+1)+ne*sizeof(pipeann::WeightedEdge),"Journal length mismatch");
  std::vector<pipeann::WeightedEdge> out(offsets[which+1]-offsets[which]);in.seekg(32+il+8*(nb+1)+offsets[which]*sizeof(pipeann::WeightedEdge));in.read((char*)out.data(),out.size()*sizeof(pipeann::WeightedEdge));
  uint64_t span=(total+count-1)/count;
  for(auto e:out)check(e.u<total&&e.v<total&&e.u!=e.v&&e.u/span==which,"Wrong edge shard ownership");return out;
}
int main(int argc,char** argv){try{
  check(argc==15,"Usage: pipnn_large base rows dtype metric shared_root partition_identity output method encoded_root threads shard_rows R entrypoint input_identity");
  Source src(argv[1],std::stoull(argv[2]),std::string(argv[3])=="u8");std::string metric=argv[4];fs::path shared=argv[5],root=argv[7],encoded=argv[9];std::string part_id=argv[6],method=argv[8];int nt=std::stoi(argv[10]);uint64_t shard_rows=std::stoull(argv[11]);unsigned R=std::stoul(argv[12]);int64_t entry=std::stoll(argv[13]);
  check(nt>0&&shard_rows>0&&R>0&&R<=128&&(metric=="l2"||metric=="mips"),"Invalid build parameters");omp_set_dynamic(0);omp_set_num_threads(nt);fs::create_directories(root/"candidates");fs::create_directories(root/"prune");fs::create_directories(shared/"coarse");
  unsigned ns=(src.n+shard_rows-1)/shard_rows;uint64_t span=(src.n+ns-1)/ns;
  std::string codec=method=="fp32"?"fp32":read_text(encoded/"identity.txt");
  std::string key="pipnn_large_v1:"+std::string(argv[14])+":"+part_id+":"+codec+":"+metric+":R"+std::to_string(R)+":shards"+std::to_string(ns);
  if(fs::exists(root/"identity.txt"))check(read_text(root/"identity.txt")==key,"Build identity mismatch");else atomic_text(root/"identity.txt",key);
  if(fs::exists(root/"complete.json")){check(fs::file_size(root/"adjacency.bin")==src.n*(R+1)*4,"Completed graph size mismatch");std::cout<<"GRAPH_REUSED"<<std::endl;return 0;}
  auto start=Clock::now();auto coarse=pipeann::load_partitions((shared/"stage1/level1.partitions.bin").string(),part_id,src.n);
  auto load_start=Clock::now();Scorer score(src,argv[1],method,encoded,metric);Resident sketch;sketch.load(shared/"stage1/sketch.bin",8,src.n*12*4);phase(root,"resident_codes_or_u8_and_sketch",elapsed(load_start));
  if(fs::exists(root/"entrypoint.bin")){auto saved=load_array<uint64_t>(root/"entrypoint.bin");check(saved.size()==1&&saved[0]<src.n,"Bad entrypoint");entry=saved[0];}
  if(entry<0){check(method=="fp32","Quantized build needs shared FP32 entrypoint");auto center=load_array<float>(shared/"stage1/centroid.bin");check(center.size()==src.d,"Bad centroid");
    std::vector<std::pair<float,uint32_t>> best(nt,{std::numeric_limits<float>::infinity(),UINT32_MAX});
    #pragma omp parallel
    {int tid=omp_get_thread_num();std::vector<float> row(src.d);
      #pragma omp for schedule(static)
      for(uint64_t u=0;u<src.n;++u){score.raw_row(u,row.data());float d=score.index._distance->compare(row.data(),center.data(),src.d);best[tid]=std::min(best[tid],std::make_pair(d,uint32_t(u)));}}
    entry=std::min_element(best.begin(),best.end())->second;
  }check(uint64_t(entry)<src.n,"Entrypoint outside graph");uint64_t ep=entry;save_array(root/"entrypoint.bin",&ep,1);
  auto par=params(nt);par.R=R;score.index._nd=src.n;
  score.index.external_vector=[&](uint32_t u){thread_local std::vector<float> row;row.resize(src.d);score.raw_row(u,row.data());return row.data();};
  std::vector<uint8_t> coverage(src.n,0);uint64_t memberships=0,leaf_count=0;auto candidate_start=Clock::now();
  bool missing=false;for(size_t c=0;c<coarse.size();++c){bool present=fs::exists(root/"candidates"/(number(c)+".edges.bin"));check(!missing||!present,"Non-prefix journal checkpoints");missing|=!present;}
  for(size_t c=0;c<coarse.size();++c){auto name=number(c);auto partkey=part_id+":coarse:"+name;auto leafpath=shared/"coarse"/(name+".leaves.bin");Parts leaves;
    if(fs::exists(leafpath))leaves=pipeann::load_partitions(leafpath.string(),partkey,src.n);
    else{check(method=="fp32","Shared FP32 partition is missing; refusing quantized repartition");auto sub=params(nt);sub.pipnn_config.first_layer_fanout=3;sub.pipnn_config.second_layer_fanout=1;sub.pipnn_config.seed=42+c;
      leaves=coarse[c].size()<=2048?Parts{coarse[c]}:score.index.pipnn_partition(coarse[c],sub);pipeann::save_partitions(leafpath.string(),leaves,partkey);}
    leaf_count+=leaves.size();for(auto& leaf:leaves){check(!leaf.empty()&&leaf.size()<=2048,"Invalid leaf size");memberships+=leaf.size();for(auto u:leaf){check(u<src.n&&coverage[u]<30,"Invalid leaf membership");++coverage[u];}}
    auto edgepath=root/"candidates"/(name+".edges.bin");if(fs::exists(edgepath)){std::cout<<"CANDIDATE_REUSED "<<c+1<<"/"<<coarse.size()<<std::endl;continue;}
    auto t=Clock::now();EdgeBuckets journal(ns);
    for(size_t first=0;first<leaves.size();first+=1000){size_t end=std::min(first+1000,leaves.size());std::vector<std::vector<pipeann::WeightedEdge>> edges(end-first);
      #pragma omp parallel for schedule(dynamic,1)
      for(size_t b=first;b<end;++b)edges[b-first]=score.leaf(leaves[b]);
      // Commit in leaf order, independent of OpenMP worker scheduling.
      for(auto& list:edges)for(auto e:list)journal[e.u/span].push_back(e);
    }
    save_edges(edgepath,journal,key+":coarse:"+name);uint64_t ne=0;for(auto& v:journal)ne+=v.size();
    std::ostringstream m;m<<"{\"coarse_id\":"<<c<<",\"leaves\":"<<leaves.size()<<",\"edges\":"<<ne<<",\"seconds\":"<<elapsed(t)<<"}\n";atomic_text(root/"candidates"/(name+".complete.json"),m.str());
    std::cout<<"COARSE_COMPLETE "<<c+1<<"/"<<coarse.size()<<" edges="<<ne<<" seconds="<<elapsed(t)<<std::endl;
    if(const char* x=getenv("OC_TEST_STOP_AFTER_COARSE"))if(c+1==std::stoull(x))throw std::runtime_error("Intentional coarse checkpoint test");
  }
  auto mm=std::minmax_element(coverage.begin(),coverage.end());check(*mm.first>0,"Partitions omit points");
  std::ostringstream p;p<<"{\"rows\":"<<src.n<<",\"coarse_blocks\":"<<coarse.size()<<",\"leaf_blocks\":"<<leaf_count<<",\"memberships\":"<<memberships<<",\"min_fanout\":"<<int(*mm.first)<<",\"max_fanout\":"<<int(*mm.second)<<"}\n";atomic_text(root/"partitions.complete.json",p.str());phase(root,"candidate_phase_including_partition_reuse",elapsed(candidate_start));
  std::vector<uint8_t>().swap(coverage);size_t nc=coarse.size();Parts().swap(coarse);
  auto adjpath=root/"adjacency.bin.partial";if(!fs::exists(adjpath)&&fs::exists(root/"adjacency.bin"))fs::rename(root/"adjacency.bin",adjpath);
  if(!fs::exists(adjpath))check(fs::is_empty(root/"prune"),"Adjacency missing but committed prune shards exist");
  int fd=open(adjpath.c_str(),O_RDWR|O_CREAT,0644);check(fd>=0,"Cannot open adjacency");uint64_t bytes=src.n*(R+1)*4;
  check(ftruncate(fd,bytes)==0,"Cannot reserve adjacency length");auto adj=(uint32_t*)mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);check(adj!=MAP_FAILED,"Cannot map adjacency");
  uint64_t total_edges=0;auto prune_start=Clock::now();
  for(unsigned s=0;s<ns;++s){auto marker=root/"prune"/(number(s)+".complete.bin");uint64_t begin=uint64_t(s)*span,n=std::min(span,src.n-begin);
    if(fs::exists(marker)){auto m=load_array<uint64_t>(marker);check(m.size()==3&&m[0]==begin&&m[1]==n,"Bad prune checkpoint");total_edges+=m[2];std::cout<<"SHARD_REUSED "<<s+1<<"/"<<ns<<std::endl;continue;}
    auto t=Clock::now();ShardPruner pruner(begin,n,(float*)sketch.data);uint64_t owner_span=(n+nt-1)/nt;
    for(size_t c=0;c<nc;++c){auto name=number(c);auto edges=bucket(root/"candidates"/(name+".edges.bin"),key+":coarse:"+name,s,ns,src.n);EdgeBuckets owners(nt);
      for(auto e:edges)owners[(e.u-begin)/owner_span].push_back(e);
      #pragma omp parallel for schedule(static,1)
      for(int owner=0;owner<nt;++owner)for(auto e:owners[owner])pruner.update(e);
      if((c+1)%50==0||c+1==nc)std::cout<<"SHARD_REPLAY shard="<<s<<" coarse="<<c+1<<"/"<<nc<<std::endl;
    }
    uint64_t ne=0,invalid=0;
    #pragma omp parallel for schedule(dynamic,256) reduction(+:ne,invalid)
    for(uint64_t uu=begin;uu<begin+n;++uu){uint32_t u=uu;auto row=pruner.row(u);auto count=pruner.size(u);auto dst=adj+uu*(R+1);std::vector<uint32_t> out;
      if(count<=R){for(unsigned j=0;j<count;++j)out.push_back(row[j].id);}
      else{std::vector<pipeann::Neighbor> pool;pool.reserve(count);for(unsigned j=0;j<count;++j)pool.emplace_back(row[j].id,score.pair(u,row[j].id),true);
        pipeann::prune_neighbors(pool,out,par,score.index._dist_metric,[&](uint32_t a,uint32_t b){return score.pair(a,b);});}
      if(out.empty()||out.size()>R){++invalid;continue;}dst[0]=out.size();std::copy(out.begin(),out.end(),dst+1);ne+=out.size();
      for(size_t j=0;j<out.size();++j){if(out[j]>=src.n||out[j]==u)++invalid;for(size_t k=0;k<j;++k)if(out[j]==out[k])++invalid;}
    }
    check(invalid==0,"Pruned graph validation failed");uint64_t lo=begin*(R+1)*4/4096*4096,hi=std::min(bytes,((begin+n)*(R+1)*4+4095)/4096*4096);
    check(msync((char*)adj+lo,hi-lo,MS_SYNC)==0&&fsync(fd)==0,"Adjacency sync failed");uint64_t saved[]={begin,n,ne};save_array(marker,saved,3);total_edges+=ne;
    madvise((char*)adj+lo,hi-lo,MADV_DONTNEED);
    std::cout<<"SHARD_COMPLETE "<<s+1<<"/"<<ns<<" rows="<<n<<" edges="<<ne<<" seconds="<<elapsed(t)<<std::endl;
    if(const char* x=getenv("OC_TEST_STOP_AFTER_SHARD"))if(s+1==std::stoull(x))throw std::runtime_error("Intentional shard checkpoint test");
  }
  check(fsync(fd)==0,"Final adjacency sync failed");munmap(adj,bytes);close(fd);fs::rename(adjpath,root/"adjacency.bin");phase(root,"sharded_hash_and_final_prune",elapsed(prune_start));
  struct rusage usage{};getrusage(RUSAGE_SELF,&usage);std::ostringstream result;
  result<<"{\"status\":\"complete\",\"rows\":"<<src.n<<",\"dimension\":"<<src.d<<",\"method\":\""<<method<<"\",\"metric\":\""<<metric<<"\",\"edges\":"<<total_edges<<",\"max_degree\":"<<R<<",\"entry_point\":"<<ep<<",\"shards\":"<<ns<<",\"adjacency_bytes\":"<<bytes<<",\"wall_seconds\":"<<elapsed(start)<<",\"max_rss_kib\":"<<usage.ru_maxrss<<",\"layout\":\"split_source_and_fixed_adjacency\",\"queries_run\":0}\n";
  atomic_text(root/"complete.json",result.str());std::cout<<"BUILD_COMPLETE "<<result.str();return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
