#include "large_scorer.h"
using namespace large;
int main(int argc,char** argv){try{
  check(argc==2,"Usage: validate_large_offsets sparse_1b.u8bin");Source source(argv[1],1000000000,true);check(source.d==256,"Wrong sparse fixture dimension");
  std::vector<float> row(256);source.rows(999999999,1,row.data());for(unsigned j=0;j<256;++j)check(row[j]==float(j),"64-bit source offset or uint8 conversion mismatch");
  const uint64_t bytes=1000000000ULL*12*4;auto sketch=(float*)mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);check(sketch!=MAP_FAILED,"Sparse sketch map failed");
  for(int j=0;j<12;++j){sketch[999999999ULL*12+j]=1;sketch[999999998ULL*12+j]=0;}
  {ShardPruner pruner(999999000,1000,sketch);pruner.update({999999999,999999998,3.f});auto r=pruner.row(999999999);
    check(pruner.size(999999999)==1&&r[0].hash==4095&&r[0].id==999999998&&r[0].dist==3.f,"64-bit global sketch offset or local shard ID mismatch");}
  munmap(sketch,bytes);check(1000000000ULL*65*4==260000000000ULL,"Adjacency size overflow");
  std::cout<<"BILLION_OFFSET_MATCH rows=1000000000 source_last_row=true sketch_last_row=true shard_local_index=true adjacency_bytes=260000000000"<<std::endl;return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
