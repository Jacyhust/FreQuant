#define main unused_query_main
#include "pipnn_query.cpp"
#undef main
#include "lsh_common.hpp"
int main(int argc,char** argv){try{
 check(argc==3,"lsh_check INDEX BASE");omp_set_num_threads(80);fs::path root=argv[1];LshModel m;m.load(root/"model.bin");
 check(m.n<=100000,"Validation fixture only");double sum=0,squares=0;
 for(float x:m.projection){sum+=x;squares+=double(x)*x;}
 double count=m.projection.size();check(std::abs(sum/count)<.1/std::sqrt(double(m.d)),"Gaussian projection mean invalid");
 check(squares/count*m.d>.8&&squares/count*m.d<1.2,"Gaussian projection variance invalid");
 for(float b:m.offset)check(b>=0&&b<m.width,"LSH offset outside uniform interval");
 Source source(argv[2],m.n,false);std::vector<float> x(uint64_t(m.n)*m.d),projected(uint64_t(m.n)*m.functions());source.rows(0,m.n,x.data());
 #pragma omp parallel for schedule(static)
 for(unsigned i=0;i<m.n;i+=256){unsigned nr=std::min(256u,m.n-i);cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,nr,m.functions(),m.d,1.f,x.data()+uint64_t(i)*m.d,m.d,m.projection.data(),m.d,0.f,projected.data()+uint64_t(i)*m.functions(),m.functions());}
 uint64_t checked=0;
 for(unsigned t=0;t<m.trees;++t){LshResidentTree tree;tree.load(root/("tree_"+std::to_string(t)+".zst"),m,t);std::vector<bool> seen(m.n,false);LshKey previous{};uint32_t previous_id=0;
  for(uint64_t i=0;i<m.n;++i){auto key=tree.key(i);auto id=tree.id(i);check(id<m.n&&!seen[id],"LSH list is not an ID permutation");seen[id]=true;
   if(i)check(previous<key||(previous==key&&previous_id<id),"LSH order invalid");previous=key;previous_id=id;
   auto expected=m.make_key(projected.data()+uint64_t(id)*m.functions()+t*16,t,false);check(expected==key,"Lossless key roundtrip mismatch");
   check(m.prefix(key,key)==int(m.bits)*16,"Full prefix mismatch");
   for(unsigned j=0;j<16;++j){unsigned symbol=0;for(unsigned b=0;b<m.bits;++b){unsigned pos=b*16+(15-j);uint64_t word=pos<64?key.lo:key.hi;symbol|=((word>>(pos%64))&1)<<b;}
    auto bucket=int64_t(symbol)+m.lower[t*16+j]-1;
    check(bucket==m.bucket(projected[uint64_t(id)*m.functions()+t*16+j],t*16+j),"LSH bucket was clipped or aliased");++checked;
   }
  }
 }
 std::cout<<"LSH_ENCODING_AND_COMPRESSION_VALIDATED bucket_values="<<checked<<" bits="<<m.bits<<std::endl;return 0;
}catch(const std::exception& ex){std::cerr<<ex.what()<<std::endl;return 1;}}
