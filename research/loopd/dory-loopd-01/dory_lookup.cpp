#include "llama.h"
#include "ggml-backend.h"
#include "nlohmann/json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using json = nlohmann::json;
// Research only: batched verification has exhibited greedy-token mismatches.
using clock_type = std::chrono::steady_clock;
static double seconds(clock_type::time_point a) { return std::chrono::duration<double>(clock_type::now()-a).count(); }
static std::vector<llama_token> lookup(const std::vector<llama_token>& s, int width) {
    for (int n=std::min<int>(8,s.size()-1); n>=2; --n) {
        for (int i=(int)s.size()-n-1; i>=0; --i) {
            if (std::equal(s.end()-n,s.end(),s.begin()+i)) {
                int end=std::min<int>(s.size(),i+n+width);
                return {s.begin()+i+n,s.begin()+end};
            }
        }
    }
    return {};
}
int main(int argc,char**argv) try {
    if(argc!=4) throw std::runtime_error("MODEL LOOPS GPU_LAYERS");
    ggml_backend_load_all(); llama_backend_init();
    llama_model_kv_override ov[2]{}; std::strcpy(ov[0].key,"dory.num_loops"); ov[0].tag=LLAMA_KV_OVERRIDE_TYPE_INT; ov[0].val_i64=std::stoi(argv[2]);
    auto mp=llama_model_default_params(); mp.kv_overrides=ov; mp.n_gpu_layers=std::stoi(argv[3]);
    auto *m=llama_model_load_from_file(argv[1],mp); if(!m) throw std::runtime_error("model load");
    auto cp=llama_context_default_params(); cp.n_ctx=512; cp.n_batch=512; cp.n_ubatch=512; cp.n_threads=1; cp.n_threads_batch=1; cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *ctx=llama_init_from_model(m,cp); if(!ctx) throw std::runtime_error("context load");
    auto *v=llama_model_get_vocab(m); int nv=llama_vocab_n_tokens(v);
    auto argmax=[&](int idx) { auto *p=llama_get_logits_ith(ctx,idx); if(!p) throw std::runtime_error("missing logits"); return (llama_token)(std::max_element(p,p+nv)-p); };
    for(std::string line;std::getline(std::cin,line);) {
        auto row=json::parse(line); auto prompt=row.at("prompt").get<std::string>(); int limit=row.value("tokens",16); bool spec=row.value("spec",false); int width=row.value("width",3);
        std::vector<llama_token> history(512); int n=llama_tokenize(v,prompt.data(),prompt.size(),history.data(),history.size(),false,true); if(n<1 || n+limit+width>=512) throw std::runtime_error("prompt too long"); history.resize(n);
        llama_memory_clear(llama_get_memory(ctx),true); auto start=clock_type::now();
        if(llama_decode(ctx,llama_batch_get_one(history.data(),history.size()))) throw std::runtime_error("prefill");
        llama_token next=argmax(-1); double prefill=seconds(start); auto decode_start=clock_type::now();
        std::vector<llama_token> out; int proposed=0,accepted=0,calls=0,rejected=0; double verify=0,rollback=0,draft=0; std::vector<int> reach(width,0), hits(width,0);
        const auto oracle=row.value("oracle",std::vector<llama_token>{}); const int fault=row.value("fault",-1); const bool tracing=row.value("trace",false); json trace=json::array();
        while((int)out.size()<limit && !llama_vocab_is_eog(v,next)) {
            if(!spec) { if(tracing) { const auto *p=llama_get_logits_ith(ctx,-1); float second=-INFINITY; for(int i=0;i<nv;++i) if(i!=next) second=std::max(second,p[i]); trace.push_back({{"position",out.size()},{"best",next},{"best_logit",p[next]},{"second_logit",second}}); } out.push_back(next); history.push_back(next); if((int)out.size()==limit) break; auto t=clock_type::now(); if(llama_decode(ctx,llama_batch_get_one(&next,1))) throw std::runtime_error("decode"); verify+=seconds(t); ++calls; next=argmax(-1); continue; }
            auto t=clock_type::now(); auto look=history; look.push_back(next); auto cand=lookup(look,std::min(width,limit-(int)out.size()-1));
            if(!oracle.empty()) {
                if(oracle.size()<(size_t)limit) throw std::runtime_error("short oracle");
                int first=out.size()+1, end=std::min(limit,first+width);
                cand.assign(oracle.begin()+first,oracle.begin()+end);
                if(calls==0 && fault>=0 && fault<(int)cand.size()) cand[fault]=(cand[fault]+1)%nv;
            }
            draft+=seconds(t);
            if ((int)cand.size()>limit-(int)out.size()-1) cand.resize(limit-out.size()-1);
            std::vector<llama_token> block{next}; block.insert(block.end(),cand.begin(),cand.end()); int old=history.size();
            auto b=llama_batch_init(block.size(),0,1); b.n_tokens=block.size();
            for(int i=0;i<b.n_tokens;++i) { b.token[i]=block[i]; b.pos[i]=old+i; b.n_seq_id[i]=1; b.seq_id[i][0]=0; b.logits[i]=1; }
            t=clock_type::now(); int rc=llama_decode(ctx,b); verify+=seconds(t); llama_batch_free(b); ++calls; if(rc) throw std::runtime_error("verify");
            int keep=0; llama_token following=argmax(0); proposed+=cand.size();
            while(keep<(int)cand.size()) { ++reach[keep]; if(cand[keep]!=following || llama_vocab_is_eog(v,cand[keep])) { if(tracing) { const auto *p=llama_get_logits_ith(ctx,keep); trace.push_back({{"position",out.size()+1+keep},{"best",following},{"candidate",cand[keep]},{"best_logit",p[following]},{"candidate_logit",p[cand[keep]]}}); } break; } ++hits[keep]; ++keep; following=argmax(keep); }
            accepted+=keep; if(keep<(int)cand.size()) ++rejected;
            out.insert(out.end(),block.begin(),block.begin()+1+keep); history.insert(history.end(),block.begin(),block.begin()+1+keep);
            t=clock_type::now(); if(!llama_memory_seq_rm(llama_get_memory(ctx),0,old+1+keep,-1)) throw std::runtime_error("rollback unsupported"); rollback+=seconds(t); next=following;
        }
        double elapsed=seconds(decode_start); std::cout<<json({{"id",row.value("id","")},{"spec",spec},{"prompt_tokens",n},{"generated_ids",out},{"prefill_s",prefill},{"decode_s",elapsed},{"verify_s",verify},{"rollback_s",rollback},{"draft_s",draft},{"calls",calls},{"proposed",proposed},{"accepted",accepted},{"rejected_rounds",rejected},{"reach",reach},{"hits",hits},{"trace",trace}}).dump()<<std::endl;
    }
    llama_free(ctx); llama_model_free(m); llama_backend_free(); return 0;
} catch(const std::exception &e) { std::cerr<<e.what()<<std::endl; return 1; }
