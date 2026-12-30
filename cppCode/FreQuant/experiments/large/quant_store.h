#pragma once
#include "outcore_common.h"
#include "quant/frequant_cpu.hpp"
#include "quant/classic_quant_cpu.hpp"
#include <unordered_set>
namespace large {
using namespace oc;
using cpu_cpp_baselines::MatrixXfRM;
inline void check(bool b,const char* m){if(!b)throw std::runtime_error(m);}
inline std::string read_text(const fs::path& p){std::ifstream f(p);check(bool(f),"Missing text file");return std::string(std::istreambuf_iterator<char>(f),{});}
struct Resident {
  uint8_t* data=nullptr;uint64_t size=0;
  Resident()=default;Resident(const Resident&)=delete;
  void load(const fs::path& p,uint64_t offset,uint64_t bytes){
    check(!data,"Resident buffer already allocated");size=bytes;
    check(posix_memalign((void**)&data,4096,bytes)==0,"Resident allocation failed");
    int fd=open(p.c_str(),O_RDONLY);check(fd>=0,"Resident input missing");
    check(fs::file_size(p)==offset+bytes,"Resident input length mismatch");
    #pragma omp parallel for schedule(dynamic,1)
    for(uint64_t at=0;at<bytes;at+=(64ULL<<20))pread_all(fd,data+at,std::min<uint64_t>(64ULL<<20,bytes-at),offset+at);
    close(fd);
  }
  ~Resident(){if(data)madvise(data,size/4096*4096,MADV_DONTNEED);free(data);}
};
inline int method_id(const std::string& s){if(s=="fp32")return 0;if(s=="frequant")return 1;if(s=="sq4")return 2;if(s=="pq4")return 3;throw std::runtime_error("Unknown method");}
struct Model {
  int method=0,d=0;float w=1;
  std::vector<float> rotation,offset,book,mins,scales;
  std::vector<std::vector<std::pair<float,uint8_t>>> sorted;
  void prepare(){if(method!=3)return;sorted.resize(d);
    for(int j=0;j<d;++j){auto& v=sorted[j];for(int k=0;k<16;++k)v.push_back({book[j*16+k],uint8_t(k)});
      std::sort(v.begin(),v.end());v.erase(std::unique(v.begin(),v.end(),[](auto a,auto b){return a.first==b.first;}),v.end());}}
  void save(const fs::path& root){fs::create_directories(root);std::vector<float> meta={float(method),float(d),w};
    save_array(root/"meta.bin",meta.data(),meta.size());
    for(auto entry:{std::pair<const char*,std::vector<float>*>{"rotation",&rotation},{"offset",&offset},{"book",&book},{"mins",&mins},{"scales",&scales}})
      save_array(root/(std::string(entry.first)+".bin"),entry.second->data(),entry.second->size());}
  void load(const fs::path& root){auto m=load_array<float>(root/"meta.bin");check(m.size()==3,"Bad model header");method=int(m[0]);d=int(m[1]);w=m[2];
    rotation=load_array<float>(root/"rotation.bin");offset=load_array<float>(root/"offset.bin");book=load_array<float>(root/"book.bin");mins=load_array<float>(root/"mins.bin");scales=load_array<float>(root/"scales.bin");
    check(d>0&&d%2==0&&w>0,"Invalid model");
    if(method==1)check(rotation.size()==uint64_t(d)*d&&offset.size()==uint64_t(d),"Bad FreQuant model");
    else check(book.size()==uint64_t(d)*16,"Bad codebook");
    if(method==2)check(mins.size()==uint64_t(d)&&scales.size()==uint64_t(d),"Bad SQ model");prepare();}
  void fit(const MatrixXfRM& x,int kind,unsigned seed){method=kind;d=x.cols();
    if(method==1){cpu_cpp_baselines::FreQuantConfig cfg;cfg.s=d;cfg.B=4;cfg.p_tau=.005;cfg.seed=seed;
      cpu_cpp_baselines::FreQuantCpu q(d,cfg,true);q.fit(x);w=q.w();rotation.assign(q.projection().data(),q.projection().data()+uint64_t(d)*d);offset.assign(q.offsets().data(),q.offsets().data()+d);
    }else if(method==2){cpu_cpp_baselines::SQ4Cpu q(d);q.fit(x);mins.assign(q.mins().data(),q.mins().data()+d);scales.assign(q.scales().data(),q.scales().data()+d);book.resize(d*16);
      for(int j=0;j<d;++j)for(int k=0;k<16;++k)book[j*16+k]=mins[j]+float(k)*scales[j];
    }else if(method==3){cpu_cpp_baselines::PQ4Cpu q(d,d,seed,50000,8);q.fit(x);book=q.codebooks();}
    else throw std::runtime_error("FP32 does not need a quantizer");prepare();}
  uint8_t quantize(float x,int j)const{
    if(method==1){int v=int(std::floor((x+offset[j])*(1.f/w)+8.f));return uint8_t(std::clamp(v,0,15));}
    if(method==2)return uint8_t(std::clamp(int(std::lround((x-mins[j])/scales[j])),0,15));
    const auto& v=sorted[j];auto it=std::lower_bound(v.begin(),v.end(),x,[](auto a,float b){return a.first<b;});
    if(it==v.begin())return it->second;if(it==v.end())return v.back().second;
    auto a=*(it-1),b=*it;float da=x-a.first,db=x-b.first;da*=da;db*=db;
    return da<db?a.second:(db<da?b.second:std::min(a.second,b.second));
  }
  std::vector<uint8_t> encode(const MatrixXfRM& x)const{
    check(x.cols()==d,"Encode dimension mismatch");MatrixXfRM projected;
    const float* values=x.data();if(method==1){projected.resize(x.rows(),d);
      #pragma omp parallel for schedule(static)
      for(int at=0;at<x.rows();at+=2048){int nr=std::min(2048,int(x.rows())-at);
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,nr,d,d,1.f,x.data()+uint64_t(at)*d,d,rotation.data(),d,0.f,projected.data()+uint64_t(at)*d,d);}
      values=projected.data();}
    std::vector<uint8_t> out(uint64_t(x.rows())*(d/2));
    #pragma omp parallel for schedule(static)
    for(int i=0;i<x.rows();++i)for(int j=0;j<d;j+=2)out[uint64_t(i)*(d/2)+j/2]=quantize(values[uint64_t(i)*d+j],j)|(quantize(values[uint64_t(i)*d+j+1],j+1)<<4);
    return out;
  }
};
inline std::vector<uint32_t> fit_ids(uint64_t n){uint64_t count=std::min<uint64_t>(50000,n);std::mt19937 gen(20261106);std::unordered_set<uint32_t> chosen;chosen.reserve(count*2);
  for(uint64_t j=n-count;j<n;++j){std::uniform_int_distribution<uint32_t> draw(0,j);uint32_t k=draw(gen);if(!chosen.insert(k).second)chosen.insert(j);}
  std::vector<uint32_t> ids(chosen.begin(),chosen.end());std::sort(ids.begin(),ids.end());return ids;}
inline std::string encoder_key(const std::string& input,const std::string& method,unsigned seed,uint64_t n,uint64_t d){return "pipnn_codes_v1:"+input+":"+method+":"+std::to_string(seed)+":"+std::to_string(n)+":"+std::to_string(d)+":B4:sD:ortho:p0.005:fit50000seed20261106:pqD:iters8";}
}
