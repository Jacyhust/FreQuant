#pragma once
#include "lsh_common.hpp"

struct ClassicalLSHIndex{
 LshModel model;std::vector<std::unique_ptr<LshResidentTree>> lists;uint64_t n;
 ClassicalLSHIndex(const Engine& e,const std::map<std::string,std::string>& a):n(e.n){
  fs::path root=a.at("index-dir");check(fs::exists(root/"complete.json"),"Build LSH lists before querying");model.load(root/"model.bin");
  check(model.n==n&&model.d==e.d&&std::stoul(a.at("key-dims"))==16,"LSH model/base mismatch");
  check(model.width==e.model.w,"LSH width must match the FreQuant projection scale");
  auto counts=numbers(a.at("table-counts"));unsigned maximum=*std::max_element(counts.begin(),counts.end());check(maximum<=model.trees,"Missing LSH tables");
  uint64_t bytes=uint64_t(maximum)*n*(model.key_bytes()+4),resident=e.payload->bytes+(e.memory?fs::file_size(e.base):0)+(e.ip?n*4:0)+uint64_t(e.d)*e.d*4;
  uint64_t scratch=80*64*std::min<uint64_t>(n,uint64_t(maximum)*std::stoull(a.at("entries-per-table")));
  check(bytes+resident+scratch+(8ULL<<30)<std::stoull(a.at("memory-gib"))*(1ULL<<30),"LSH query exceeds memory budget");
  for(unsigned t=0;t<maximum;++t){auto p=std::make_unique<LshResidentTree>();p->load(root/("tree_"+std::to_string(t)+".zst"),model,t);lists.push_back(std::move(p));}
  std::cout<<"CLASSICAL_LSH_READY K=16 tables="<<maximum<<" bits="<<model.bits<<" resident_index_bytes="<<bytes<<std::endl;
 }
 std::vector<Item> search(const Engine& e,const Query& q,uint64_t budget,unsigned tables,Scratch& scratch,Stats& stats)const{
  check(tables>0&&tables<=lists.size(),"Invalid active table count");
  struct Cursor{int prefix;uint64_t ticket;unsigned tree;int64_t pos;int step;};
  struct Lower{bool operator()(const Cursor& a,const Cursor& b)const{return a.prefix!=b.prefix?a.prefix<b.prefix:a.ticket>b.ticket;}};
  std::priority_queue<Cursor,std::vector<Cursor>,Lower> frontier;std::vector<LshKey> keys(tables);uint64_t ticket=0;
  std::vector<float> projected(tables*16);
  cblas_sgemv(CblasRowMajor,CblasNoTrans,tables*16,model.d,1.f,model.projection.data(),model.d,q.raw,1,0.f,projected.data(),1);
  std::unordered_set<uint32_t> seen;seen.reserve(std::min<uint64_t>(budget,n));std::priority_queue<Item> best;
  auto push=[&](unsigned t,int64_t pos,int step){if(pos<0||uint64_t(pos)>=n)return;frontier.push({model.prefix(keys[t],lists[t]->key(pos)),ticket++,t,pos,step});};
  for(unsigned t=0;t<tables;++t){keys[t]=model.make_key(projected.data()+t*16,t,true);uint64_t lo=0,hi=n;while(lo<hi){uint64_t mid=(lo+hi)/2;if(lists[t]->key(mid)<keys[t])lo=mid+1;else hi=mid;}push(t,int64_t(lo)-1,-1);push(t,lo,1);}
  while(!frontier.empty()&&stats.expanded<budget){auto c=frontier.top();frontier.pop();++stats.expanded;uint32_t id=lists[c.tree]->id(c.pos);check(id<n,"Invalid LSH row ID");
   if(seen.insert(id).second){Item item{e.distance(id,q,scratch,stats),id};if(best.size()<1000)best.push(item);else if(item<best.top()){best.pop();best.push(item);}}
   push(c.tree,c.pos+c.step,c.step);
  }
  std::vector<Item> found;while(!best.empty()){found.push_back(best.top());best.pop();}std::reverse(found.begin(),found.end());return found;
 }
};
