#pragma once
#include "quant_store.h"
namespace large {
struct Scorer {
  Source& src;int kind;bool ip;Resident payload,norms;Model model;std::vector<float> table;
  pipeann::Index<float> index;
  Scorer(Source& s,const std::string& source,const std::string& method,const fs::path& encoded,const std::string& metric)
    :src(s),kind(method_id(method)),ip(metric=="mips"),index(pipeann::get_metric(metric.c_str()),s.d){
    if(!kind)payload.load(source,8,src.n*src.d*(src.u8?1:4));
    else {check(fs::exists(encoded/"complete.json"),"Encoding incomplete");model.load(encoded/"model");check(model.d==int(src.d)&&model.method==kind,"Encoder mismatch");
      payload.load(encoded/"codes.bin",0,src.n*(src.d/2));if(kind==1&&ip)norms.load(encoded/"norms.bin",0,src.n*4);
      if(kind>=2){table.resize(src.d*256);for(uint64_t j=0;j<src.d;++j)for(int a=0;a<16;++a)for(int b=0;b<16;++b){float x=model.book[j*16+a],y=model.book[j*16+b];table[j*256+a*16+b]=ip?-x*y:(x-y)*(x-y);}}}
    std::cout<<"SCORER_RESIDENT method="<<method<<" bytes="<<payload.size<<" metric="<<metric<<std::endl;
  }
  const uint8_t* code(uint32_t u)const{return payload.data+uint64_t(u)*(src.d/2);}
  void raw_row(uint32_t u,float* out)const{check(!kind,"Raw row unavailable in quantized scorer");
    if(src.u8){const auto p=payload.data+uint64_t(u)*src.d;for(uint64_t j=0;j<src.d;++j)out[j]=p[j];}
    else std::memcpy(out,payload.data+uint64_t(u)*src.d*4,src.d*4);}
  float frequency_score(uint32_t u,uint32_t v,int32_t squared)const{
    float l2=model.w*model.w*float(squared);if(!ip)return l2;
    const auto ns=(const float*)norms.data;return 1.f-.5f*(ns[u]+ns[v]-l2);
  }
  float pair(uint32_t u,uint32_t v)const{
    if(!kind){if(!src.u8)return index._distance->compare((float*)payload.data+uint64_t(u)*src.d,(float*)payload.data+uint64_t(v)*src.d,src.d);
      // Integer coordinates are exactly representable by FP32. Keep source uint8 resident.
      thread_local std::vector<float> a,b;a.resize(src.d);b.resize(src.d);raw_row(u,a.data());raw_row(v,b.data());return index._distance->compare(a.data(),b.data(),src.d);}
    auto a=code(u),b=code(v);
    if(kind==1)return frequency_score(u,v,cpu_cpp_baselines::freqq_simd_detail::sq_diff_b4_packed(a,b,src.d));
    float sum=0;
    for(uint64_t j=0;j<src.d;j+=2){unsigned x=a[j/2],y=b[j/2];sum+=table[j*256+(x&15)*16+(y&15)];sum+=table[(j+1)*256+(x>>4)*16+(y>>4)];}
    return ip?1.f+sum:sum;
  }
  std::vector<float> bulk(const std::vector<uint32_t>& ids)const{
    const int n=ids.size(),d=src.d;std::vector<float> out(uint64_t(n)*n);
    if(kind==1){std::vector<uint8_t> unpacked(uint64_t(n)*d);std::vector<int32_t> dot(uint64_t(n)*n),ns(n,0);
      for(int i=0;i<n;++i){auto p=code(ids[i]);for(int j=0;j<d;++j){int x=(p[j/2]>>(4*(j&1)))&15;unpacked[uint64_t(i)*d+j]=x;ns[i]+=x*x;}}
      const int32_t zero=0;
      cblas_gemm_s8u8s32(CblasRowMajor,CblasNoTrans,CblasTrans,CblasFixOffset,n,n,d,1.f,unpacked.data(),d,0,unpacked.data(),d,0,0.f,dot.data(),n,&zero);
      for(int i=0;i<n;++i)for(int j=0;j<n;++j)out[uint64_t(i)*n+j]=frequency_score(ids[i],ids[j],ns[i]+ns[j]-2*dot[uint64_t(i)*n+j]);
    }else{std::vector<float> decoded(uint64_t(n)*d);
      for(int i=0;i<n;++i){auto row=decoded.data()+uint64_t(i)*d;if(!kind)raw_row(ids[i],row);
        else{auto p=code(ids[i]);for(int j=0;j<d;++j)row[j]=model.book[j*16+((p[j/2]>>(4*(j&1)))&15)];}}
      index._distance->bulk_compare(decoded.data(),n,decoded.data(),n,d,out.data());
    }return out;
  }
  std::vector<pipeann::WeightedEdge> leaf(const std::vector<uint32_t>& ids)const{
    std::vector<pipeann::WeightedEdge> edges;if(ids.size()<2)return edges;auto matrix=bulk(ids);size_t n=ids.size();edges.reserve(n*4);
    for(size_t i=0;i<n;++i){std::vector<std::pair<float,size_t>> nearest;nearest.reserve(n-1);for(size_t j=0;j<n;++j)if(i!=j)nearest.push_back({matrix[i*n+j],j});
      size_t k=std::min<size_t>(2,nearest.size());std::partial_sort(nearest.begin(),nearest.begin()+k,nearest.end());
      for(size_t j=0;j<k;++j){auto v=ids[nearest[j].second];edges.push_back({ids[i],v,nearest[j].first});edges.push_back({v,ids[i],nearest[j].first});}}
    return edges;
  }
};
struct ShardPruner {
  using Slot=pipeann::HashPruneSlot;uint64_t begin,n;const float* sketch;Slot* slots=nullptr;std::vector<uint16_t> count;
  ShardPruner(uint64_t start,uint64_t rows,const float* projections):begin(start),n(rows),sketch(projections),count(rows,0){
    check(posix_memalign((void**)&slots,4096,n*128*sizeof(Slot))==0,"Shard allocation failed");}
  ~ShardPruner(){if(slots)madvise(slots,n*128*sizeof(Slot)/4096*4096,MADV_DONTNEED);free(slots);}
  Slot* row(uint32_t u){return slots+(uint64_t(u)-begin)*128;}
  uint16_t size(uint32_t u)const{return count[uint64_t(u)-begin];}
  void update(const pipeann::WeightedEdge& e){check(e.u>=begin&&uint64_t(e.u)<begin+n&&e.u!=e.v,"Edge outside shard");uint16_t h=0;
    for(int j=0;j<12;++j)h=(h<<1)|(sketch[uint64_t(e.u)*12+j]-sketch[uint64_t(e.v)*12+j]>=0);
    auto a=row(e.u);auto& size=count[uint64_t(e.u)-begin];auto at=std::lower_bound(a,a+size,Slot{h,0,0});
    if(at!=a+size&&at->hash==h){if(e.dist<at->dist){at->id=e.v;at->dist=e.dist;}return;}
    if(size==128){auto far=std::max_element(a,a+size,[](auto x,auto y){return x.dist<y.dist;});if(e.dist>=far->dist)return;
      std::move(far+1,a+size,far);--size;at=std::lower_bound(a,a+size,Slot{h,0,0});}
    std::move_backward(at,a+size,a+size+1);*at={h,e.v,e.dist};++size;
  }
};
}
