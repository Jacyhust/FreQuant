#pragma once
#include "outcore_common.h"

namespace oc {
// Avoid allocating a std::string for successful checks in billion-edge loops.
inline void require(bool b,const char* message){if(!b)throw std::runtime_error(message);}
// All vectors needed by one computation batch are pinned before its workers run.
// No file reads or eviction occur from inside a distance computation.
struct VectorCache {
  Source& src;uint64_t capacity;float* data=nullptr;int direct=-1;
  std::vector<uint32_t> slot,owner,mark;uint32_t epoch=0;uint64_t hand=0;
  uint64_t total_read_bytes=0,total_misses=0,total_hits=0;
  static constexpr uint32_t invalid=UINT32_MAX;
  VectorCache(Source& s,const std::string& path,uint64_t rows):src(s),capacity(std::min(rows,s.n)),
      slot(s.n,invalid),owner(capacity,invalid),mark(s.n,0){
    require(capacity>=256,"Vector cache too small");
    require(posix_memalign((void**)&data,4096,capacity*src.d*4)==0,"Cannot allocate vector cache");
    const bool test_buffered=getenv("OC_TEST_BUFFERED_IO")!=nullptr;
    direct=open(path.c_str(),O_RDONLY|(test_buffered?0:O_DIRECT));
    require(direct>=0,"Direct I/O unavailable; refuse a silently different I/O path");
    std::cout<<"CACHE capacity_rows="<<capacity<<" vector_bytes="<<capacity*src.d*4
             <<" io="<<(test_buffered?"buffered_test_only":"direct")<<std::endl;
  }
  ~VectorCache(){if(data)madvise(data,(capacity*src.d*4/4096)*4096,MADV_DONTNEED);free(data);if(direct>=0)close(direct);}
  const float* at(uint32_t id)const{
    if(id>=src.n||slot[id]==invalid)throw std::runtime_error("Vector not pinned: "+std::to_string(id));
    return data+uint64_t(slot[id])*src.d;
  }
  void ensure(const std::vector<uint32_t>& needed){
    require(needed.size()<=capacity,"Requested working set exceeds vector-cache budget");
    if(++epoch==0){std::fill(mark.begin(),mark.end(),0);++epoch;}
    for(auto id:needed){require(id<src.n,"Bad cache ID");mark[id]=epoch;}
    struct Request{uint32_t id,dst;};std::vector<Request> missing;missing.reserve(needed.size());uint64_t hits=0;
    for(auto id:needed){if(slot[id]!=invalid){++hits;continue;}
      uint64_t walked=0;
      while(owner[hand]!=invalid&&mark[owner[hand]]==epoch){hand=(hand+1)%capacity;require(++walked<=capacity,"No evictable cache slot");}
      if(owner[hand]!=invalid)slot[owner[hand]]=invalid;
      owner[hand]=id;slot[id]=hand;missing.push_back({id,uint32_t(hand)});hand=(hand+1)%capacity;
    }
    std::sort(missing.begin(),missing.end(),[](auto a,auto b){return a.id<b.id;});
    struct Extent{size_t lo,hi;};std::vector<Extent> extents;
    const uint64_t max_rows=std::max<uint64_t>(1,(64ULL<<20)/(src.d*4));
    for(size_t lo=0;lo<missing.size();){size_t hi=lo+1;
      while(hi<missing.size()&&missing[hi].id<=uint64_t(missing[hi-1].id)+9&&
            uint64_t(missing[hi].id)-missing[lo].id+1<=max_rows)++hi;
      extents.push_back({lo,hi});lo=hi;
    }
    std::atomic<uint64_t> bytes{0};std::atomic<bool> bad{false};auto t=Clock::now();
    #pragma omp parallel
    {
      void* buffer=nullptr;int ok=posix_memalign(&buffer,4096,max_rows*src.d*4+8192);
      if(ok)bad.store(true);
      #pragma omp for schedule(dynamic,1)
      for(size_t x=0;x<extents.size();++x){if(!buffer)continue;
        auto e=extents[x];uint64_t first=missing[e.lo].id,last=missing[e.hi-1].id;
        uint64_t begin=8+first*src.d*4,aligned=begin&~uint64_t(4095),skip=begin-aligned;
        uint64_t payload=(last-first+1)*src.d*4,len=(skip+payload+4095)&~uint64_t(4095);
        ssize_t got;do{got=pread(direct,buffer,len,aligned);}while(got<0&&errno==EINTR);
        if(got<0||uint64_t(got)<skip+payload){bad.store(true);continue;}
        bytes.fetch_add(got);
        for(size_t j=e.lo;j<e.hi;++j)std::memcpy(data+uint64_t(missing[j].dst)*src.d,
          (char*)buffer+skip+(uint64_t(missing[j].id)-first)*src.d*4,src.d*4);
      }
      free(buffer);
    }
    require(!bad.load(),"Direct cache prefetch failed or was short");
    total_read_bytes+=bytes;total_misses+=missing.size();total_hits+=hits;
    std::cout<<"CACHE_PREFETCH needed="<<needed.size()<<" hits="<<hits<<" misses="<<missing.size()
             <<" read_bytes="<<bytes.load()<<" seconds="<<elapsed(t)<<std::endl;
  }
};

// Dense bounded storage avoids per-vertex capacity growth at 100M scale.
struct FixedPruner {
  using Slot=pipeann::HashPruneSlot;uint64_t n;Slot* slots=nullptr;
  std::vector<uint16_t> count;const std::vector<float>& sketch;
  FixedPruner(uint64_t rows,const std::vector<float>& projections):n(rows),count(rows,0),sketch(projections){
    static_assert(sizeof(Slot)==12);require(sketch.size()==n*12,"Wrong sketch size");
    require(posix_memalign((void**)&slots,4096,n*128*sizeof(Slot))==0,"Cannot allocate bounded HashPrune reservoirs");
  }
  ~FixedPruner(){if(slots)madvise(slots,(n*128*sizeof(Slot)/4096)*4096,MADV_DONTNEED);free(slots);}
  Slot* row(uint32_t u){return slots+uint64_t(u)*128;}
  void update(const pipeann::WeightedEdge& e){
    require(e.u<n&&e.v<n&&e.u!=e.v,"Bad candidate edge");
    uint16_t h=0;
    for(int j=0;j<12;++j)h=(h<<1)|(sketch[uint64_t(e.u)*12+j]-sketch[uint64_t(e.v)*12+j]>=0);
    Slot* a=row(e.u);uint16_t& size=count[e.u];
    auto at=std::lower_bound(a,a+size,Slot{h,0,0});
    if(at!=a+size&&at->hash==h){if(e.dist<at->dist){at->id=e.v;at->dist=e.dist;}return;}
    if(size==128){auto far=std::max_element(a,a+size,[](auto x,auto y){return x.dist<y.dist;});
      if(e.dist>=far->dist)return;
      std::move(far+1,a+size,far);--size;at=std::lower_bound(a,a+size,Slot{h,0,0});
    }
    std::move_backward(at,a+size,a+size+1);*at={h,e.v,e.dist};++size;
  }
};

using EdgeBuckets=std::vector<std::vector<pipeann::WeightedEdge>>;
inline void save_edges(const fs::path& path,const EdgeBuckets& buckets,const std::string& id){
  require(!fs::exists(path),"Refuse to overwrite completed edge checkpoint");
  std::ofstream out(path.string()+".partial",std::ios::binary);out.exceptions(std::ios::badbit|std::ios::failbit);
  uint64_t il=id.size(),nb=buckets.size(),ne=0;for(auto& b:buckets)ne+=b.size();
  out.write("PIPEDGE1",8);for(auto x:{il,nb,ne})out.write((char*)&x,8);out.write(id.data(),il);
  uint64_t pos=0;out.write((char*)&pos,8);for(auto& b:buckets){pos+=b.size();out.write((char*)&pos,8);}
  for(auto& b:buckets)out.write((char*)b.data(),b.size()*sizeof(pipeann::WeightedEdge));
  out.close();sync_file(path.string()+".partial");fs::rename(path.string()+".partial",path);
}
inline EdgeBuckets load_edges(const fs::path& path,const std::string& id,int threads,uint64_t n){
  std::ifstream in(path,std::ios::binary);in.exceptions(std::ios::badbit|std::ios::failbit);char magic[8];in.read(magic,8);
  require(!memcmp(magic,"PIPEDGE1",8),"Bad edge checkpoint magic");uint64_t il,nb,ne;
  in.read((char*)&il,8);in.read((char*)&nb,8);in.read((char*)&ne,8);
  require(il<8192&&nb==uint64_t(threads),"Bad edge checkpoint parameters");std::string stored(il,'\0');in.read(stored.data(),il);
  require(stored==id,"Edge checkpoint identity mismatch");
  require(fs::file_size(path)==32+il+8*(nb+1)+ne*sizeof(pipeann::WeightedEdge),"Bad edge checkpoint length");
  std::vector<uint64_t> offsets(nb+1);in.read((char*)offsets.data(),8*(nb+1));require(offsets.front()==0&&offsets.back()==ne,"Bad edge offsets");
  EdgeBuckets buckets(nb);uint64_t range=(n+threads-1)/threads;
  for(size_t t=0;t<nb;++t){require(offsets[t+1]>=offsets[t],"Bad edge offsets");buckets[t].resize(offsets[t+1]-offsets[t]);
    in.read((char*)buckets[t].data(),buckets[t].size()*sizeof(pipeann::WeightedEdge));
    for(auto e:buckets[t])require(e.u<n&&e.v<n&&e.u!=e.v&&std::min<uint64_t>(e.u/range,threads-1)==t,"Bad bucket ownership");
  }return buckets;
}
inline void apply_edges(FixedPruner& p,const EdgeBuckets& buckets){
  #pragma omp parallel for schedule(static,1)
  for(size_t t=0;t<buckets.size();++t)for(auto e:buckets[t])p.update(e);
}
struct Needed {
  std::vector<uint32_t> mark,ids;uint32_t epoch=1;
  explicit Needed(uint64_t n):mark(n,0){}
  void clear(){ids.clear();if(++epoch==0){std::fill(mark.begin(),mark.end(),0);epoch=1;}}
  void add(uint32_t u){if(mark[u]!=epoch){mark[u]=epoch;ids.push_back(u);}}
};
}
