// Dump one GGUF tensor's raw bytes (no dequant) for offline analysis.
// Used by scripts/head_cluster.py to get the LM head Q6_K weights without
// hand-rolling a GGUF parser.
//
// build:
//   g++ -O2 -I ../llama.cpp/ggml/include scripts/dump_gguf_tensor.cpp \
//       -o /tmp/dump_gguf_tensor -L ../llama.cpp/build/bin -lggml-base \
//       -Wl,-rpath,$PWD/../llama.cpp/build/bin
// run:
//   /tmp/dump_gguf_tensor MODEL.gguf SUBSTR OUT.bin OUT.meta.json
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s MODEL.gguf SUBSTR OUT.bin OUT.meta.json\n", argv[0]);
        return 2;
    }
    gguf_init_params params = {};
    params.no_alloc = true;
    gguf_context * ctx = gguf_init_from_file(argv[1], params);
    if (!ctx) {
        fprintf(stderr, "%s: failed to open GGUF\n", argv[1]);
        return 1;
    }
    if (strcmp(argv[2], "-") == 0) {  // list mode
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx); i++) {
            printf("%s ne=(%ld,%ld) type=%d size=%zu\n", gguf_get_tensor_name(ctx, i),
                   (long) gguf_get_tensor_ne(ctx, i)[0], (long) gguf_get_tensor_ne(ctx, i)[1],
                   (int) gguf_get_tensor_type(ctx, i), gguf_get_tensor_size(ctx, i));
        }
        gguf_free(ctx);
        return 0;
    }
    int64_t hit = gguf_find_tensor(ctx, argv[2]);  // exact match first
    if (hit < 0) {
        const int64_t n = gguf_get_n_tensors(ctx);
        
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx); i++) {
            if (strstr(gguf_get_tensor_name(ctx, i), argv[2]) != nullptr) {
                if (hit >= 0) {
                    fprintf(stderr, "ambiguous match, %s hits >1 tensor\n", argv[2]);
                    gguf_free(ctx);
                    return 1;
                }
                hit = i;
            }
        }
    }
    if (hit < 0) {
        fprintf(stderr, "no tensor matches %s\n", argv[2]);
        gguf_free(ctx);
        return 1;
    }
    const char * name = gguf_get_tensor_name(ctx, hit);
    const int64_t * ne = gguf_get_tensor_ne(ctx, hit);
    const int type = (int) gguf_get_tensor_type(ctx, hit);
    const size_t off = gguf_get_tensor_offset(ctx, hit);
    const size_t size = gguf_get_tensor_size(ctx, hit);

    FILE * in = fopen(argv[1], "rb");
    FILE * out = fopen(argv[3], "wb");
    if (!in || !out) {
        fprintf(stderr, "open failed\n");
        gguf_free(ctx);
        return 1;
    }
    fseek(in, (long) off, SEEK_SET);
    char * buf = (char *) malloc(size);
    if (!buf || fread(buf, 1, size, in) != size) {
        fprintf(stderr, "short read\n");
        gguf_free(ctx);
        return 1;
    }
    fwrite(buf, 1, size, out);
    free(buf);
    fclose(in);
    fclose(out);

    FILE * mj = fopen(argv[4], "w");
    if (mj) {
        fprintf(mj, "{\"name\": \"%s\", \"ne\": [%ld, %ld], \"type\": %d, \"offset\": %zu, \"size\": %zu}\n",
                gguf_get_tensor_name(ctx, hit), (long) ne[0], (long) ne[1], type, off, size);
        fclose(mj);
    }
    printf("type=%d off=%zu size=%zu\n", type, off, size);
    gguf_free(ctx);
    return 0;
}
