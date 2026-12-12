// Local direct inference. Read one prompt per line, score only letters A-H.
#include <llama.h>
#include <ggml-backend.h>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <cmath>
#include <stdexcept>
int main(int argc,char **argv){
 if(argc!=3)return 2;
 ggml_backend_load_all();
 llama_backend_init();
 auto p=llama_model_default_params();p.n_gpu_layers=std::stoi(argv[2]);
 auto *m=llama_model_load_from_file(argv[1],p);if(!m)return 3;
 auto c=llama_context_default_params(); c.n_ctx=512;c.n_batch=512;c.n_ubatch=256;c.n_threads=4;c.n_threads_batch=5;
 auto *ctx=llama_init_from_model(m,c);if(!ctx)return 4;
 auto *v=llama_model_get_vocab(m);
 std::vector<llama_token>tok(512),answer(8); 
 for(int k=0;k<8;k++){
   std::string s(1,'A'+k);
   int n=llama_tokenize(v,s.data(),s.size(),tok.data(),tok.size(),false,false);
   if(n!=1)return 5;
   answer[k]=tok[0];
   std::cerr<<s<<'='<<tok[0]<<" ";
 }
 std::cerr<<"\n";
 std::string line;
 while(std::getline(std::cin,line)){
   llama_memory_clear(llama_get_memory(ctx),true);
   int n=llama_tokenize(v,line.data(),line.size(),tok.data(),tok.size(),true,false);
   if(n<=0 || n>511)return 6;
   if(llama_decode(ctx,llama_batch_get_one(tok.data(),n)))return 7;
   float *z=llama_get_logits_ith(ctx,-1);if(!z)return 8;
   std::cout<<n<<std::setprecision(9);
   for(auto id:answer){if(!std::isfinite(z[id]))return 9;std::cout<<'\t'<<z[id];}
   std::cout<<std::endl;
 }
 llama_free(ctx); llama_model_free(m);llama_backend_free();
}
