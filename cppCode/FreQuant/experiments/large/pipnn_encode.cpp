#include "quant_store.h"
using namespace large;
int main(int argc,char** argv){try{
  check(argc==9,"Usage: pipnn_encode base rows dtype output method seed threads input_identity");
  Source src(argv[1],std::stoull(argv[2]),std::string(argv[3])=="u8");fs::path root=argv[4];std::string method=argv[5];unsigned seed=std::stoul(argv[6]);int nt=std::stoi(argv[7]);
  omp_set_dynamic(0);omp_set_num_threads(nt);Eigen::setNbThreads(nt);check(nt>0&&src.d%2==0,"Invalid threads/dimension");fs::create_directories(root);
  const auto key=encoder_key(argv[8],method,seed,src.n,src.d);auto keyfile=root/"identity.txt";
  if(fs::exists(keyfile))check(read_text(keyfile)==key,"Encoder identity mismatch");else atomic_text(keyfile,key);
  if(fs::exists(root/"complete.json")){check(fs::file_size(root/"codes.bin")==src.n*(src.d/2),"Bad completed code size");check(fs::file_size(root/"norms.bin")==src.n*4,"Bad norm size");std::cout<<"ENCODER_REUSED"<<std::endl;return 0;}
  auto total=Clock::now();Model model;
  if(fs::exists(root/"model.complete"))model.load(root/"model");
  else {auto t=Clock::now();auto ids=fit_ids(src.n);save_array(root/"fit_ids.bin",ids.data(),ids.size());MatrixXfRM sample(ids.size(),src.d);
    #pragma omp parallel for schedule(dynamic,16)
    for(size_t i=0;i<ids.size();++i)src.rows(ids[i],1,sample.data()+i*src.d);
    model.fit(sample,method_id(method),seed);model.save(root/"model");atomic_text(root/"model.complete",key);phase(root,"fit",elapsed(t));}
  check(model.method==method_id(method)&&model.d==int(src.d),"Model mismatch");
  uint64_t first=0;if(fs::exists(root/"encoding.checkpoint.bin")){auto saved=load_array<uint64_t>(root/"encoding.checkpoint.bin");check(saved.size()==1&&saved[0]<=src.n,"Bad encoding checkpoint");first=saved[0];}
  if(first==src.n)for(auto name:{"codes","norms"}){auto final=root/(std::string(name)+".bin"),partial=root/(std::string(name)+".bin.partial");if(fs::exists(final)&&!fs::exists(partial))fs::rename(final,partial);}
  for(auto name:{"codes","norms"}){auto p=root/(std::string(name)+".bin.partial");uint64_t size=first*(std::string(name)=="codes"?src.d/2:4);
    if(first){check(fs::exists(p)&&fs::file_size(p)>=size,"Missing committed encoding prefix");fs::resize_file(p,size);}
    else{std::ofstream empty(p,std::ios::binary);}}
  std::ofstream codes(root/"codes.bin.partial",std::ios::binary|std::ios::app),norms(root/"norms.bin.partial",std::ios::binary|std::ios::app);
  codes.exceptions(std::ios::badbit|std::ios::failbit);norms.exceptions(std::ios::badbit|std::ios::failbit);
  constexpr uint64_t batch=163840;
  for(uint64_t at=first;at<src.n;at+=batch){auto t=Clock::now();uint64_t n=std::min(batch,src.n-at);MatrixXfRM data(n,src.d);src.rows(at,n,data.data());auto packed=model.encode(data);std::vector<float> ns(n);
    #pragma omp parallel for schedule(static)
    for(uint64_t i=0;i<n;++i){double v=0;for(uint64_t j=0;j<src.d;++j)v+=double(data(i,j))*data(i,j);ns[i]=v;}
    codes.write((char*)packed.data(),packed.size());norms.write((char*)ns.data(),ns.size()*4);codes.flush();norms.flush();sync_file(root/"codes.bin.partial");sync_file(root/"norms.bin.partial");
    uint64_t done=at+n;save_array(root/"encoding.checkpoint.bin",&done,1);
    std::cout<<"ENCODE_PROGRESS "<<done<<"/"<<src.n<<" seconds="<<elapsed(total)<<" batch_seconds="<<elapsed(t)<<std::endl;
  }
  codes.close();norms.close();fs::rename(root/"codes.bin.partial",root/"codes.bin");fs::rename(root/"norms.bin.partial",root/"norms.bin");
  std::ostringstream result;result<<"{\"status\":\"complete\",\"rows\":"<<src.n<<",\"dimension\":"<<src.d<<",\"seed\":"<<seed<<",\"method\":\""<<method<<"\",\"wall_seconds\":"<<elapsed(total)<<",\"code_bytes\":"<<src.n*(src.d/2)<<",\"queries_run\":0}\n";
  atomic_text(root/"complete.json",result.str());std::cout<<"ENCODE_COMPLETE "<<result.str();return 0;
}catch(const std::exception& e){std::cerr<<"ERROR "<<e.what()<<std::endl;return 1;}}
