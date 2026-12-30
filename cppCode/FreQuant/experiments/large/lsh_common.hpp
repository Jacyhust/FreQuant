#pragma once
#include <parallel/algorithm>
#include "zstd.h"

// A lossless ordered representation of 16 integer p-stable bucket values.
// Base values are translated by a per-coordinate constant; none are clipped.
struct LshKey {
 uint64_t hi=0,lo=0;
 bool operator<(const LshKey& o)const{return hi<o.hi||(hi==o.hi&&lo<o.lo);}
 bool operator==(const LshKey& o)const{return hi==o.hi&&lo==o.lo;}
 void bit(unsigned b){hi=(hi<<1)|(lo>>63);lo=(lo<<1)|b;}
};
struct LshModel {
 uint32_t n=0,d=0,trees=32,seed=42,bits=0;float width=0;
 std::vector<float> projection,offset;
 std::vector<int64_t> lower,upper;
 unsigned functions()const{return trees*16;}
 unsigned key_bytes()const{return bits*2;}
 int64_t bucket(float value,unsigned j)const{
  double v=std::floor((double(value)+offset[j])/double(width));
  check(std::isfinite(v)&&v>double(INT32_MIN)&&v<double(INT32_MAX),"LSH bucket outside int32 range");
  return int64_t(v);
 }
 LshKey make_key(const float* values,unsigned t,bool query)const{
  unsigned symbols[16],cap=(1u<<bits)-1;
  for(unsigned k=0;k<16;++k){unsigned j=t*16+k;auto raw=bucket(values[k],j);
   if(!query)check(raw>=lower[j]&&raw<=upper[j],"Projection changed outside observed bucket bounds");
   // 0 and cap are reserved for queries outside the indexed range. They never
   // collide with base buckets, whose exact signed integers remain recoverable.
   int64_t shifted=raw-lower[j]+1;
   symbols[k]=unsigned(std::clamp<int64_t>(shifted,0,cap));
   if(!query)check(symbols[k]>0&&symbols[k]<cap,"Base bucket would be clipped");
  }
  LshKey key;for(int b=int(bits)-1;b>=0;--b)for(unsigned x:symbols)key.bit((x>>b)&1);
  return key;
 }
 int prefix(LshKey a,LshKey b)const{
  uint64_t h=a.hi^b.hi,l=a.lo^b.lo;
  return h?__builtin_clzll(h)-(128-int(bits)*16):
   l?64+__builtin_clzll(l)-(128-int(bits)*16):int(bits)*16;
 }
 void save(const fs::path& path)const{
  auto tmp=path.string()+".partial";std::ofstream f(tmp,std::ios::binary);f.exceptions(std::ios::badbit|std::ios::failbit);
  f.write("FQLSHM01",8);uint32_t h[]={n,d,trees,seed,bits};f.write((char*)h,sizeof(h));f.write((char*)&width,4);
  f.write((char*)projection.data(),projection.size()*4);f.write((char*)offset.data(),offset.size()*4);
  f.write((char*)lower.data(),lower.size()*8);f.write((char*)upper.data(),upper.size()*8);
  f.close();sync_file(tmp);fs::rename(tmp,path);
 }
 void load(const fs::path& path){
  std::ifstream f(path,std::ios::binary);f.exceptions(std::ios::badbit|std::ios::failbit);char magic[8];f.read(magic,8);
  check(!memcmp(magic,"FQLSHM01",8),"LSH model magic mismatch");uint32_t h[5];f.read((char*)h,sizeof(h));
  n=h[0];d=h[1];trees=h[2];seed=h[3];bits=h[4];f.read((char*)&width,4);
  check(n&&d&&trees==32&&bits>=1&&bits<=8&&width>0,"Invalid LSH model");
  projection.resize(uint64_t(functions())*d);offset.resize(functions());lower.resize(functions());upper.resize(functions());
  f.read((char*)projection.data(),projection.size()*4);f.read((char*)offset.data(),offset.size()*4);
  f.read((char*)lower.data(),lower.size()*8);f.read((char*)upper.data(),upper.size()*8);
  check(fs::file_size(path)==32+projection.size()*4+offset.size()*4+lower.size()*16,"LSH model length mismatch");
 }
};

struct LshEntry{LshKey key;uint32_t id;};
inline LshKey unpack_lsh_key(const uint8_t* p,unsigned bytes){
 LshKey k;memcpy(&k.lo,p,std::min(bytes,8u));if(bytes>8)memcpy(&k.hi,p+8,bytes-8);return k;
}
inline void save_lsh_tree(const fs::path& path,const LshModel& m,unsigned t,const std::vector<LshEntry>& entries){
 check(!fs::exists(path),"Refuse to overwrite completed LSH list");auto tmp=path.string()+".partial";
 check(!fs::exists(tmp),"Partial LSH list exists; preserve and inspect before retry");
 std::ofstream f(tmp,std::ios::binary);f.exceptions(std::ios::badbit|std::ios::failbit);
 f.write("FQLSHZ01",8);uint32_t h[]={m.n,m.d,t,m.bits};f.write((char*)h,sizeof(h));
 constexpr uint64_t block=262144;unsigned stride=m.key_bytes()+4;uint64_t blocks=(m.n+block-1)/block;
 f.write((char*)&blocks,8);
 for(uint64_t start=0;start<blocks;start+=80){
  unsigned batch=unsigned(std::min<uint64_t>(80,blocks-start));std::vector<std::vector<uint8_t>> compressed(batch);std::vector<uint64_t> lengths(batch);std::atomic<bool> failed(false);
  #pragma omp parallel for schedule(dynamic,1)
  for(unsigned j=0;j<batch;++j){try{uint64_t at=(start+j)*block,count=std::min<uint64_t>(block,m.n-at);auto& out=compressed[j];std::vector<uint8_t> raw(count*stride);
   for(uint64_t i=0;i<count;++i){auto& e=entries[at+i];auto p=raw.data()+i*stride;memcpy(p,&e.key.lo,std::min(m.key_bytes(),8u));if(m.key_bytes()>8)memcpy(p+8,&e.key.hi,m.key_bytes()-8);memcpy(p+m.key_bytes(),&e.id,4);}
   lengths[j]=raw.size();out.resize(ZSTD_compressBound(raw.size()));size_t size=ZSTD_compress(out.data(),out.size(),raw.data(),raw.size(),1);
   check(!ZSTD_isError(size),"Zstd compression failed");out.resize(size);
  }catch(const std::exception& ex){failed=true;std::cerr<<ex.what()<<std::endl;}}
  check(!failed,"Failed compressing LSH list");uint64_t needed=0;for(auto& v:compressed)needed+=v.size()+16;
  check(fs::space(path.parent_path()).available>needed+(16ULL<<30),"Insufficient disk headroom for LSH list");
  for(unsigned j=0;j<batch;++j){uint64_t nbytes=compressed[j].size();f.write((char*)&lengths[j],8);f.write((char*)&nbytes,8);f.write((char*)compressed[j].data(),nbytes);}
 }
 f.close();sync_file(tmp);fs::rename(tmp,path);
}

struct LshResidentTree{
 uint8_t* data=nullptr;uint64_t size=0;unsigned stride=0,bytes=0;
 ~LshResidentTree(){free(data);}
 void load(const fs::path& path,const LshModel& m,unsigned t){
  int fd=open(path.c_str(),O_RDONLY);check(fd>=0,"LSH list missing");uint8_t header[32];pread_all(fd,header,32,0);
  check(!memcmp(header,"FQLSHZ01",8),"LSH list magic mismatch");uint32_t h[4];memcpy(h,header+8,16);uint64_t blocks;memcpy(&blocks,header+24,8);
  check(h[0]==m.n&&h[1]==m.d&&h[2]==t&&h[3]==m.bits,"LSH list header mismatch");
  bytes=m.key_bytes();stride=bytes+4;size=uint64_t(m.n)*stride;check(posix_memalign((void**)&data,4096,size)==0,"LSH allocation failed");
  struct Block{uint64_t file,output,raw,compressed;};std::vector<Block> descriptors;uint64_t file=32,output=0;
  for(uint64_t b=0;b<blocks;++b){uint64_t sizes[2];pread_all(fd,sizes,16,file);file+=16;check(sizes[0]<=262144ULL*stride&&sizes[1]<=ZSTD_compressBound(sizes[0]),"Invalid LSH block size");descriptors.push_back({file,output,sizes[0],sizes[1]});file+=sizes[1];output+=sizes[0];}
  check(file==fs::file_size(path)&&output==size,"LSH compressed length mismatch");std::atomic<bool> failed(false);
  #pragma omp parallel for schedule(dynamic,1)
  for(uint64_t i=0;i<blocks;++i){try{auto b=descriptors[i];std::vector<uint8_t> compressed(b.compressed);pread_all(fd,compressed.data(),b.compressed,b.file);size_t got=ZSTD_decompress(data+b.output,b.raw,compressed.data(),b.compressed);check(!ZSTD_isError(got)&&got==b.raw,"LSH decompression failed");}catch(const std::exception& ex){failed=true;std::cerr<<ex.what()<<std::endl;}}
  close(fd);check(!failed,"Failed to load LSH list");
 }
 LshKey key(uint64_t pos)const{return unpack_lsh_key(data+pos*stride,bytes);}
 uint32_t id(uint64_t pos)const{uint32_t v;memcpy(&v,data+pos*stride+bytes,4);return v;}
};
