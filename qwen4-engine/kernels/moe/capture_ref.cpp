#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <regex>
#include <filesystem>
#include <fstream>

struct cap_tensor {
    std::string name;
    std::string base_name;
    std::vector<int64_t> ne;
    ggml_type type;
    std::vector<uint8_t> data;
};

struct cap_state {
    std::vector<std::regex> filters;
    std::vector<cap_tensor> caps;
    int max_caps = 400;
};

static bool name_matches(cap_state & st, const char * name) {
    for (auto & re : st.filters) if (std::regex_search(name, re)) return true;
    return false;
}

static bool cap_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (cap_state *) user_data;
    if (ask) {
        const char * env = getenv("CAP_LIST");
        if (env && t->name[0] != '\0') {
            // print names containing -0
            std::string n=t->name;
            if (n.find("-0") != std::string::npos) fprintf(stderr,"[name] %s\n", t->name);
        }
        return t->name[0] != '\0' && name_matches(*st, t->name);
    }
    if ((int)st->caps.size() >= st->max_caps) return true;
    // occurrence-aware: allow up to 4 captures per name (e.g. hc_mixed-0 appears for attn AND ffn)
    int occ = 0;
    for (auto & c : st->caps) if (c.base_name == t->name) occ++;
    if (occ >= 4) return true;

    cap_tensor ct;
    ct.base_name = t->name;
    ct.name = (occ == 0) ? std::string(t->name) : (std::string(t->name) + "__" + std::to_string(occ));
    ct.type = t->type;
    ct.ne.assign(t->ne, t->ne + GGML_MAX_DIMS);
    size_t nbytes = ggml_nbytes(t);
    ct.data.resize(nbytes);
    if (ggml_backend_buffer_is_host(t->buffer) && t->data) {
        memcpy(ct.data.data(), t->data, nbytes);
    } else {
        ggml_backend_tensor_get(t, ct.data.data(), 0, nbytes);
    }
    fprintf(stderr, "[cap] %s type=%s ne=[%lld,%lld,%lld,%lld] bytes=%zu\n",
            ct.name.c_str(), ggml_type_name(ct.type),
            (long long)ct.ne[0],(long long)ct.ne[1],(long long)ct.ne[2],(long long)ct.ne[3], nbytes);
    st->caps.push_back(std::move(ct));
    return true;
}

static void write_tensor_bin(const std::string & dir, const cap_tensor & t) {
    std::string safe = t.name;
    for (auto & c : safe) if (c == '/' || c == ' ' || c == ':') c = '_';
    std::string path = dir + "/" + safe + ".bin";
    std::ofstream f(path, std::ios::binary);
    int32_t nd = GGML_MAX_DIMS;
    int32_t type = (int32_t) t.type;
    f.write((char*)&nd, 4);
    f.write((char*)&type, 4);
    for (int i=0;i<GGML_MAX_DIMS;i++){ int64_t v=t.ne[i]; f.write((char*)&v,8); }
    uint64_t nb = t.data.size();
    f.write((char*)&nb, 8);
    f.write((char*)t.data.data(), t.data.size());
    fprintf(stderr, "[wrote] %s\n", path.c_str());
}

static const char * get_arg(int argc, char**argv, const char* key, const char* defv) {
    for (int i=1;i<argc-1;i++) if (strcmp(argv[i],key)==0) return argv[i+1];
    return defv;
}
static int get_arg_i(int argc, char**argv, const char* key, int defv) {
    for (int i=1;i<argc-1;i++) if (strcmp(argv[i],key)==0) return atoi(argv[i+1]);
    return defv;
}

int main(int argc, char ** argv) {
    const char * model_path = get_arg(argc,argv,"-m",nullptr);
    const char * prompt = get_arg(argc,argv,"-p","Hello world");
    const char * out_dir = get_arg(argc,argv,"--out-dir","kernels/moe/ref");
    int ngl = get_arg_i(argc,argv,"-ngl",999);
    int nthreads = get_arg_i(argc,argv,"-t",8);
    int nctx = get_arg_i(argc,argv,"-c",512);
    int seed = get_arg_i(argc,argv,"-s",3407);
    if (!model_path) { fprintf(stderr,"usage: -m model.gguf [-p prompt] [--out-dir dir]\n"); return 1; }
    std::filesystem::create_directories(out_dir);

    cap_state st;
    const char * pats[] = {
        "^ffn_moe_logits-0$", "^ffn_moe_probs-0$", "^ffn_moe_topk-0$",
        "^ffn_moe_weights-0$", "^ffn_moe_out-0$", "^ffn_shexp-0$",
        "^ffn_shexp_gated-0$", "^ffn_out-0$",
        "^ffn_moe_gate-0$", "^ffn_moe_up-0$", "^ffn_moe_down-0$",
        "^ffn_moe_argsort-0$", "^ffn_moe_swiglu-0$",
        "^shared_expert_gate-0$", "^shared_expert_gate_sigmoid-0$",
        "^ffn_moe_weights_norm-0$", "^ffn_moe_weights_sum-0$",
        "^hc_mixed-0$"
    };
    for (auto p: pats) st.filters.emplace_back(p, std::regex::optimize);

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr,"load model failed\n"); return 2; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = nctx;
    cparams.n_batch = nctx;
    cparams.n_threads = nthreads;
    cparams.no_perf = false;
    cparams.cb_eval = cap_cb;
    cparams.cb_eval_user_data = &st;
    (void)seed; // seed is sampler-side in this llama.cpp version; prefill capture is deterministic

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr,"ctx failed\n"); return 3; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(vocab, std::string(prompt), true, true);
    fprintf(stderr, "[cap] tokens=%zu\n", tokens.size());
    llama_batch batch = llama_batch_get_one(tokens.data(), (int)tokens.size());
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 4; }

    fprintf(stderr, "[cap] captured %zu tensors\n", st.caps.size());
    for (auto & t : st.caps) write_tensor_bin(out_dir, t);
    {
        std::ofstream f(std::string(out_dir) + "/tokens.bin", std::ios::binary);
        int32_t n = (int32_t)tokens.size();
        f.write((char*)&n,4);
        f.write((char*)tokens.data(), n*sizeof(int32_t));
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
