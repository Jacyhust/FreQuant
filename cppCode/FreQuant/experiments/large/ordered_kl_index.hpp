#pragma once
#include <parallel/algorithm>

// Persist one independently sampled ordered list per file. Smaller L settings
// use prefixes of the same forest; an existing eight-list forest stays intact.
struct OrderedKLIndex {
 struct Entry { uint64_t key; uint32_t id; };
 uint64_t n;
 unsigned d,K,seed,max_tables;
 std::vector<std::unique_ptr<Resident>> storage;
 std::vector<std::vector<int>> dimensions;
 std::vector<const uint8_t*> records;
 static uint64_t key(const uint8_t* code,const std::vector<int>& dims) {
  uint64_t v=0;
  for(int b=3;b>=0;--b) for(int j:dims)
   v=(v<<1)|((((code[j/2]>>(4*(j&1)))&15)>>b)&1);
  return v;
 }
 std::vector<int> tree_dims(unsigned t) const {
  std::vector<int> dims(d);std::iota(dims.begin(),dims.end(),0);
  std::mt19937 rng(seed+1000003u*t);std::shuffle(dims.begin(),dims.end(),rng);
  dims.resize(K);return dims;
 }
 uint64_t at_key(unsigned t,uint64_t i) const {uint64_t k;memcpy(&k,records[t]+i*12,8);return k;}
 uint32_t at_id(unsigned t,uint64_t i) const {uint32_t id;memcpy(&id,records[t]+i*12+8,4);return id;}
 OrderedKLIndex(const Engine& e,const std::map<std::string,std::string>& a)
  :n(e.n),d(e.d),K(std::stoul(a.at("key-dims"))),seed(std::stoul(a.at("index-seed"))) {
  check(e.kind==1&&K>=1&&K<=16&&K<=d,"Invalid hash key dimensions");
  auto counts=numbers(a.at("table-counts"));check(!counts.empty(),"No table counts");
  max_tables=*std::max_element(counts.begin(),counts.end());
  check(max_tables>0&&max_tables<=320,"Invalid table count");
  uint64_t index_bytes=max_tables*(uint64_t(K)*4+12*n+28);
  uint64_t resident=e.payload->bytes+(e.memory&&e.ram_refine?fs::file_size(e.base):0)
                    +(e.ip?n*4:0)+uint64_t(d)*d*4;
  // Includes the temporary sorting array and query scratch headroom.
  check(resident+index_bytes+n*sizeof(Entry)+(8ULL<<30)
        <std::stoull(a.at("memory-gib"))*(1ULL<<30),"Forest exceeds memory budget");
  fs::path root=a.at("index-dir");fs::create_directories(root);
  fs::path legacy=a.at("reuse-index");
  if(!legacy.empty()&&fs::exists(legacy)) {
   check(seed==42,"Legacy forest seed must match validated seed 42");
   check(fs::file_size(legacy)==24+8*(4*K+12*n),"Legacy forest size mismatch");
   auto data=std::make_unique<Resident>();data->load(legacy,0,fs::file_size(legacy));
   check(!memcmp(data->data,"FQMORT01",8),"Legacy forest magic mismatch");
   uint32_t h[4];memcpy(h,data->data+8,16);
   check(h[0]==n&&h[1]==d&&h[2]==K&&h[3]==8,"Legacy forest header mismatch");
   const uint8_t* p=data->data+24;
   for(unsigned t=0;t<std::min(8u,max_tables);++t) {
    std::vector<int> dims(K);memcpy(dims.data(),p,K*4);p+=K*4;
    check(dims==tree_dims(t),"Legacy forest sampled coordinates mismatch");
    dimensions.push_back(dims);records.push_back(p);p+=n*12;
   }
   storage.push_back(std::move(data));
   std::cout<<"REUSED_EXISTING_FOREST K="<<K<<" trees="<<records.size()<<" path="<<legacy<<std::endl;
  }
  for(unsigned t=records.size();t<max_tables;++t) {
   fs::path path=root/("tree_"+std::to_string(t)+".bin");auto dims=tree_dims(t);
   if(!fs::exists(path)) {
    auto start=Clock::now();auto partial=path.string()+".partial";
    // A process lock in the runner excludes concurrent writers. An unfinished
    // tree can be rebuilt without touching any previously completed tree.
    std::vector<Entry> entries(n);
    #pragma omp parallel for schedule(static)
    for(uint64_t i=0;i<n;++i)entries[i]={key(e.payload->ram.data+i*d/2,dims),uint32_t(i)};
    __gnu_parallel::sort(entries.begin(),entries.end(),[](const Entry& a,const Entry& b){return a.key<b.key||(a.key==b.key&&a.id<b.id);});
    std::ofstream out(partial,std::ios::binary);out.exceptions(std::ios::badbit|std::ios::failbit);
    out.write("FQKLT001",8);uint32_t h[]={uint32_t(n),d,K,t,seed};out.write((char*)h,20);out.write((char*)dims.data(),K*4);
    constexpr uint64_t block=1048576;std::vector<uint8_t> bytes(block*12);
    for(uint64_t at=0;at<n;at+=block) {
     uint64_t count=std::min(block,n-at);
     #pragma omp parallel for schedule(static)
     for(uint64_t j=0;j<count;++j){memcpy(bytes.data()+j*12,&entries[at+j].key,8);memcpy(bytes.data()+j*12+8,&entries[at+j].id,4);}
     out.write((char*)bytes.data(),count*12);
    }
    out.close();sync_file(partial);fs::rename(partial,path);
    std::cout<<"HASH_TREE_COMPLETE K="<<K<<" tree="<<t<<" seconds="<<elapsed(start)<<std::endl;
   }
   check(fs::file_size(path)==28+4*K+12*n,"Tree size mismatch");
   auto data=std::make_unique<Resident>();data->load(path,0,fs::file_size(path));
   check(!memcmp(data->data,"FQKLT001",8),"Tree magic mismatch");uint32_t h[5];memcpy(h,data->data+8,20);
   check(h[0]==n&&h[1]==d&&h[2]==K&&h[3]==t&&h[4]==seed,"Tree header mismatch");
   check(!memcmp(data->data+28,dims.data(),K*4),"Tree coordinates mismatch");
   dimensions.push_back(dims);records.push_back(data->data+28+K*4);storage.push_back(std::move(data));
  }
  std::cout<<"FOREST_READY K="<<K<<" tables="<<max_tables<<" index_bytes="<<index_bytes<<std::endl;
 }
 std::vector<Item> search(const Engine& e,const Query& q,uint64_t budget,unsigned tables,Scratch& scratch,Stats& stats) const {
  check(tables>0&&tables<=records.size(),"Invalid active table count");
  struct Cursor{int prefix;uint64_t ticket;unsigned tree;int64_t pos;int step;};
  struct Lower{bool operator()(const Cursor& a,const Cursor& b)const{return a.prefix!=b.prefix?a.prefix<b.prefix:a.ticket>b.ticket;}};
  std::priority_queue<Cursor,std::vector<Cursor>,Lower> frontier;
  std::vector<uint64_t> keys(tables);uint64_t ticket=0;
  std::unordered_set<uint32_t> seen;seen.reserve(std::min<uint64_t>(budget,n));std::priority_queue<Item> best;
  auto push=[&](unsigned t,int64_t pos,int step){if(pos<0||uint64_t(pos)>=n)return;uint64_t x=keys[t]^at_key(t,pos);int prefix=x?__builtin_clzll(x)-(64-4*K):4*K;frontier.push({prefix,ticket++,t,pos,step});};
  for(unsigned t=0;t<tables;++t){keys[t]=key(q.code.data(),dimensions[t]);uint64_t lo=0,hi=n;while(lo<hi){uint64_t mid=(lo+hi)/2;if(at_key(t,mid)<keys[t])lo=mid+1;else hi=mid;}push(t,int64_t(lo)-1,-1);push(t,lo,1);}
  while(!frontier.empty()&&stats.expanded<budget){auto c=frontier.top();frontier.pop();++stats.expanded;uint32_t id=at_id(c.tree,c.pos);check(id<n,"Invalid hash row ID");if(seen.insert(id).second){Item item{e.distance(id,q,scratch,stats),id};if(best.size()<1000)best.push(item);else if(item<best.top()){best.pop();best.push(item);}}push(c.tree,c.pos+c.step,c.step);}
  std::vector<Item> found;while(!best.empty()){found.push_back(best.top());best.pop();}std::reverse(found.begin(),found.end());return found;
 }
};
