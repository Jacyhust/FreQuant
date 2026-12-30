#pragma once
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <omp.h>
#include "index.h"
#include "partition_cache.h"
#include "ssd_index_defs.h"

namespace oc {
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using Parts=std::vector<std::vector<uint32_t>>;
inline void require(bool b,const std::string& s){if(!b)throw std::runtime_error(s);}
inline void pread_all(int fd,void* ptr,uint64_t bytes,uint64_t off){
  auto p=static_cast<char*>(ptr);
  while(bytes){ssize_t got=pread(fd,p,std::min<uint64_t>(bytes,64ULL<<20),off);
    if(got<0&&errno==EINTR)continue;
    require(got>0,"Short read at "+std::to_string(off));p+=got;bytes-=got;off+=got;}
}
inline void sync_file(const fs::path& p){int fd=open(p.c_str(),O_RDONLY);require(fd>=0,"Open for fsync");
  int rc=fsync(fd);close(fd);require(rc==0,"fsync failed");}
inline void atomic_text(const fs::path& p,const std::string& text){
  std::ofstream o(p.string()+".partial");o.exceptions(std::ios::badbit|std::ios::failbit);o<<text;o.close();
  sync_file(p.string()+".partial");fs::rename(p.string()+".partial",p);
}
template<class T> void save_array(const fs::path& p,const T* a,uint64_t count){
  std::ofstream o(p.string()+".partial",std::ios::binary);o.exceptions(std::ios::badbit|std::ios::failbit);
  o.write((char*)&count,8);o.write((char*)a,count*sizeof(T));o.close();sync_file(p.string()+".partial");
  fs::rename(p.string()+".partial",p);
}
template<class T> std::vector<T> load_array(const fs::path& p){
  std::ifstream in(p,std::ios::binary);in.exceptions(std::ios::badbit|std::ios::failbit);
  uint64_t n;in.read((char*)&n,8);require(fs::file_size(p)==8+n*sizeof(T),"Bad array size: "+p.string());
  std::vector<T> v(n);in.read((char*)v.data(),n*sizeof(T));return v;
}
struct Source {
  int fd=-1;uint64_t n,d,source_n;bool u8;
  Source(const std::string& path,uint64_t rows,bool is_u8=false):u8(is_u8){
    fd=open(path.c_str(),O_RDONLY);require(fd>=0,"Cannot open base");uint32_t h[2];pread_all(fd,h,8,0);
    source_n=h[0];n=rows?rows:source_n;d=h[1];
    require(n>=1000&&n<=source_n&&n<=UINT32_MAX&&d>0,"Bad rows/dimension");
    require(fs::file_size(path)==8+source_n*d*(u8?1:4),"Bad base file size");
  }
  ~Source(){if(fd>=0)close(fd);}
  void rows(uint64_t first,uint64_t count,float* out)const{require(first+count<=n,"Rows out of bounds");if(!u8){pread_all(fd,out,count*d*4,8+first*d*4);return;}std::vector<uint8_t> raw(count*d);pread_all(fd,raw.data(),raw.size(),8+first*d);for(uint64_t i=0;i<count*d;++i)out[i]=raw[i];}
};
inline pipeann::IndexBuildParameters params(int threads){pipeann::IndexBuildParameters p;
  p.set(64,0,750,1.2f,threads,true);p.pipnn_set(2048,256,0.01f,1000,10,3,2,12,128,42);return p;}
inline std::string identity(const std::string& input,uint64_t n,uint64_t d){
  return "external_cache_v1:"+input+":"+std::to_string(n)+":"+std::to_string(d)+":mips:10:3:1:2048:256:1000:0.01:2:12:128:42";
}
inline void phase(const fs::path& root,const std::string& name,double s){
  std::cout<<"PHASE "<<name<<" seconds="<<s<<std::endl;
  std::ofstream o(root/"phases.jsonl",std::ios::app);
  o<<"{\"phase\":\""<<name<<"\",\"wall_seconds\":"<<std::setprecision(12)<<s<<"}\n";
}
inline double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
inline void merge_small(Parts& parts,std::mt19937& rng){
  std::vector<int> small;
  for(int i=0;i<(int)parts.size();++i)if(parts[i].size()<256)small.push_back(i);
  std::shuffle(small.begin(),small.end(),rng);
  for(int i:small){if(parts[i].empty())continue;std::vector<int> cand;
    for(int j=0;j<(int)parts.size();++j)if(i!=j&&!parts[j].empty()&&parts[j].size()<2048)cand.push_back(j);
    std::shuffle(cand.begin(),cand.end(),rng);
    for(int j:cand)if(parts[i].size()+parts[j].size()<=2048){auto& v=parts[j];v.insert(v.end(),parts[i].begin(),parts[i].end());
      std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end()),v.end());parts[i].clear();break;}
  }
  parts.erase(std::remove_if(parts.begin(),parts.end(),[](const auto& x){return x.empty();}),parts.end());
}
}
