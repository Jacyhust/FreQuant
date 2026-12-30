#define main unused_query_main
#include "pipnn_query.cpp"
#undef main
// Bounded-memory batched exhaustive search. The same SGEMM and top-k procedure
// is used for all four representations. Decode one database block at a time;
// include query encoding, decoding, file reads, selection and stated refinement.
int main(int argc,char** argv){try{
 std::map<std::string,std::string> a;for(int i=1;i<argc;i+=2)a[std::string(argv[i]).substr(2)]=argv[i+1];
 int nt=std::stoi(a.at("threads"));omp_set_dynamic(0);omp_set_num_threads(nt);bool u8=a.at("dtype")=="u8",ip=a.at("metric")=="mips";int kind=method_id(a.at("method"));Source base(a.at("base"),0,u8);uint64_t n=base.n;uint32_t d=base.d;
 fs::path out=a.at("out");fs::create_directories(out);check(!fs::exists(out/"complete.json"),"Output already complete");
 Model model;int codefd=-1,normfd=-1;if(kind){model.load(fs::path(a.at("encoded"))/"model");check(model.d==int(d),"Model dimension mismatch");codefd=open((fs::path(a.at("encoded"))/"codes.bin").c_str(),O_RDONLY);check(codefd>=0,"Missing codes");if(kind==1&&ip){normfd=open((fs::path(a.at("encoded"))/"norms.bin").c_str(),O_RDONLY);check(normfd>=0,"Missing original norms");}}
 int qfd=open(a.at("query").c_str(),O_RDONLY);uint32_t qh[2];pread_all(qfd,qh,8,0);check(qh[1]==d,"Bad query dimension");MatrixXfRM queries(qh[0],d);pread_all(qfd,queries.data(),queries.size()*4,8);close(qfd);
 auto gt=fs::path(a.at("gt"));int fd=open((gt/"truth.ibin").c_str(),O_RDONLY);uint32_t gh[2];pread_all(fd,gh,8,0);check(gh[0]==qh[0]&&gh[1]>=10,"Bad truth shape");std::vector<uint32_t> truth(uint64_t(gh[0])*gh[1]);pread_all(fd,truth.data(),truth.size()*4,8);close(fd);fd=open((gt/"distances.f64bin").c_str(),O_RDONLY);std::vector<double> td(truth.size());pread_all(fd,td.data(),td.size()*8,8);close(fd);
 unsigned tune=std::stoul(a.at("tune")),test=std::stoul(a.at("test")),repeats=std::stoul(a.at("repeats"));check(tune+test==qh[0],"Bad split");uint32_t block=256,k=100;
 std::ofstream csv(out/"results.csv");csv<<"split,mode,method,L,rerank,repeat,queries,threads,wall_seconds,qps,recall10_id,recall10_tieaware,mean_comparisons,process_read_bytes,refinement_seconds,unrefined_recall10_id\n";
 for(int split=0;split<2;++split){unsigned offset=split?tune:0,nq=split?test:tune;if(!nq)continue;
  for(unsigned rep=0;rep<(split?repeats:1);++rep){uint64_t io_begin=read_bytes();auto start=Clock::now();MatrixXfRM q(nq,d);std::vector<double> qnorm(nq),qoriginal(nq);
   #pragma omp parallel for schedule(static)
   for(unsigned qi=0;qi<nq;++qi){const float* raw=queries.data()+uint64_t(offset+qi)*d;std::vector<float> z(d);const float* values=raw;for(unsigned j=0;j<d;++j)qoriginal[qi]+=double(raw[j])*raw[j];
    if(kind==1){cblas_sgemv(CblasRowMajor,CblasNoTrans,d,d,1,model.rotation.data(),d,raw,1,0,z.data(),1);values=z.data();}
    for(unsigned j=0;j<d;++j){float v=!kind?values[j]:(kind==1?float(model.quantize(values[j],j)):model.book[j*16+model.quantize(values[j],j)]);q(qi,j)=v;qnorm[qi]+=double(v)*v;}}
   using Heap=std::priority_queue<Item>;std::vector<std::vector<Heap>> heaps(nt,std::vector<Heap>(nq));std::atomic<bool> failed(false);
   #pragma omp parallel
   {unsigned worker=omp_get_thread_num();uint64_t begin=n*worker/nt,end=n*(worker+1)/nt;MatrixXfRM x(block,d);std::vector<uint8_t> codes(uint64_t(block)*d/2);std::vector<float> dots(uint64_t(nq)*block),original(block);std::vector<double> norms(block);
    try{for(uint64_t at=begin;at<end;at+=block){unsigned nr=std::min<uint64_t>(block,end-at);std::fill(norms.begin(),norms.end(),0);
     if(!kind)base.rows(at,nr,x.data());else{pread_all(codefd,codes.data(),uint64_t(nr)*d/2,at*d/2);if(kind==1&&ip)pread_all(normfd,original.data(),nr*4,at*4);
      for(unsigned i=0;i<nr;++i)for(unsigned j=0;j<d;++j){unsigned c=(codes[uint64_t(i)*d/2+j/2]>>(4*(j&1)))&15;x(i,j)=kind==1?float(c):model.book[j*16+c];}}
     if(!ip||kind==1)for(unsigned i=0;i<nr;++i)for(unsigned j=0;j<d;++j)norms[i]+=double(x(i,j))*x(i,j);
     cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,nq,nr,d,1,q.data(),d,x.data(),d,0,dots.data(),nr);
     for(unsigned qi=0;qi<nq;++qi){auto& h=heaps[worker][qi];for(unsigned j=0;j<nr;++j){double v;if(kind==1){double distance=double(model.w)*model.w*std::max(0.,qnorm[qi]+norms[j]-2.*dots[uint64_t(qi)*nr+j]);v=ip?1.-.5*(qoriginal[qi]+original[j]-distance):distance;}else v=ip?1.-dots[uint64_t(qi)*nr+j]:std::max(0.,qnorm[qi]+norms[j]-2.*dots[uint64_t(qi)*nr+j]);Item item{float(v),uint32_t(at+j)};if(h.size()<k)h.push(item);else if(item<h.top()){h.pop();h.push(item);}}}
    }}catch(const std::exception& ex){failed=true;std::cerr<<ex.what()<<std::endl;}}
   check(!failed,"Fullscan worker failed");std::vector<std::vector<Item>> candidates(nq);
   #pragma omp parallel for schedule(static)
   for(unsigned qi=0;qi<nq;++qi){auto& found=candidates[qi];for(int t=0;t<nt;++t){auto& h=heaps[t][qi];while(!h.empty()){found.push_back(h.top());h.pop();}}std::partial_sort(found.begin(),found.begin()+k,found.end());found.resize(k);}
   std::vector<uint32_t> raw_ids(uint64_t(nq)*10);for(unsigned qi=0;qi<nq;++qi)for(unsigned j=0;j<10;++j)raw_ids[uint64_t(qi)*10+j]=candidates[qi][j].second;
   auto refinement=Clock::now();if(kind){
    #pragma omp parallel for schedule(dynamic,1)
    for(unsigned qi=0;qi<nq;++qi){std::vector<float> row(d);for(auto& item:candidates[qi]){base.rows(item.second,1,row.data());item.first=raw_distance((const uint8_t*)row.data(),queries.data()+uint64_t(offset+qi)*d,d,false,ip);}std::sort(candidates[qi].begin(),candidates[qi].end());}}
   double ref_seconds=kind?elapsed(refinement):0,seconds=elapsed(start);uint64_t bytes=read_bytes()-io_begin,hits=0,tiehits=0,rawhits=0;
   // Exact recall and result serialization are outside the measured region.
   #pragma omp parallel for reduction(+:hits,tiehits,rawhits) schedule(static)
   for(unsigned qi=0;qi<nq;++qi){std::vector<float> row(d);for(unsigned j=0;j<10;++j){unsigned id=candidates[qi][j].second;bool hit=false,rawhit=false;for(unsigned k0=0;k0<10;++k0){hit|=id==truth[uint64_t(qi+offset)*gh[1]+k0];rawhit|=raw_ids[uint64_t(qi)*10+j]==truth[uint64_t(qi+offset)*gh[1]+k0];}hits+=hit;rawhits+=rawhit;if(hit){++tiehits;continue;}base.rows(id,1,row.data());double dist=ip?1.:0.;const float* rawq=queries.data()+uint64_t(offset+qi)*d;for(unsigned c=0;c<d;++c)dist+=ip?-double(row[c])*rawq[c]:std::pow(double(row[c])-rawq[c],2);double boundary=td[uint64_t(qi+offset)*gh[1]+9];if(dist<=boundary+1e-10*std::max(1.,std::abs(boundary)))++tiehits;}}
   std::string split_name=split?"test":"tune";csv<<std::setprecision(12)<<split_name<<",streaming_batch,"<<a.at("method")<<",100,"<<(kind?100:0)<<','<<rep<<','<<nq<<','<<nt<<','<<seconds<<','<<nq/seconds<<','<<double(hits)/(10*nq)<<','<<double(tiehits)/(10*nq)<<','<<n<<','<<bytes<<','<<ref_seconds<<','<<double(rawhits)/(10*nq)<<'\n';csv.flush();
   std::ofstream ids(out/(split_name+"_r"+std::to_string(rep)+".ibin"),std::ios::binary);uint32_t header[]={nq,10};ids.write((char*)header,8);for(auto& found:candidates)for(int j=0;j<10;++j)ids.write((char*)&found[j].second,4);
   std::cout<<"FULLSCAN_COMPLETE split="<<split_name<<" method="<<a.at("method")<<" repeat="<<rep<<" seconds="<<seconds<<" recall="<<double(hits)/(10*nq)<<std::endl;
  }}
 csv.close();atomic_text(out/"complete.json","{\"status\":\"complete\",\"threads\":80,\"full_database\":true,\"query_preprocessing_in_timed_region\":true,\"bounded_memory_streaming\":true,\"same_batched_distance_procedure_all_methods\":true}\n");return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
