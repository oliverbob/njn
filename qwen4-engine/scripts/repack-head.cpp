// repack-head.cpp - surgical single-tensor requantizer for GGUF shards.
//
// Rewrites one input GGUF, converting a single tensor (default: output.weight,
// the full-vocab projection) from Q6_K to Q4_K and passing every other tensor
// through unchanged. Pass-through tensors are mmap'd, not loaded into RAM, so
// peak memory is ~the converted tensor only.
//
// Motivation: the output projection is ~17% of decode GPU time (Q6_K head,
// ~413 MB read per call at ~92% of peak bandwidth). Q4_K cuts the bytes by
// ~31% on the most bandwidth-bound kernel in the graph.
//
// usage: repack-head <input.gguf> <output.gguf> [tensor_name]
#include "ggml.h"
#include "gguf.h"
#include "ggml-quants.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

struct gguf_ctx_deleter { void operator()(gguf_context * c) const { if (c) gguf_free(c); } };
using gguf_ctx_ptr = std::unique_ptr<gguf_context, gguf_ctx_deleter>;

struct mmap_file {
    void * base = nullptr;
    size_t size = 0;
    int    fd   = -1;

    bool open(const char * path) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) { perror("open"); return false; }
        struct stat st;
        if (fstat(fd, &st) != 0) { perror("fstat"); return false; }
        size = st.st_size;
        base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { perror("mmap"); base = nullptr; return false; }
        return true;
    }
    ~mmap_file() {
        if (base) { munmap(base, size); }
        if (fd >= 0) { ::close(fd); }
    }
};

// fills a stack ggml_tensor view: type + ne + contiguous nb (loader layout), no data
static void view_init(ggml_tensor * t, ggml_type type, const int64_t * ne) {
    memset(t, 0, sizeof(*t));
    t->type = type;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        t->ne[d] = ne[d];
        if (d == 0)      { t->nb[d] = ggml_type_size(type); }
        else if (d == 1) { t->nb[d] = ggml_row_size(type, ne[0]); }
        else             { t->nb[d] = t->nb[d-1] * ne[d-1]; }
    }
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "usage: %s <input.gguf> <output.gguf> [tensor_name]\n", argv[0]);
        return 2;
    }
    const char * in_path  = argv[1];
    const char * out_path = argv[2];
    const char * target   = argc == 4 ? argv[3] : "output.weight";

    mmap_file in;
    if (!in.open(in_path)) { return 1; }

    gguf_ctx_ptr ctx_in(gguf_init_from_file(in_path, { /*no_alloc*/ true, /*ctx*/ nullptr }));
    if (!ctx_in) { fprintf(stderr, "failed to read %s\n", in_path); return 1; }

    const int64_t n_tensors = gguf_get_n_tensors(ctx_in.get());
    const int64_t tid = gguf_find_tensor(ctx_in.get(), target);
    if (tid < 0) { fprintf(stderr, "tensor '%s' not found\n", target); return 1; }

    const ggml_type type_in = gguf_get_tensor_type(ctx_in.get(), tid);
    if (type_in != GGML_TYPE_Q6_K) {
        fprintf(stderr, "only Q6_K sources are supported, got %s\n", ggml_type_name(type_in));
        return 1;
    }

    const int64_t * ne_in = gguf_get_tensor_ne(ctx_in.get(), tid);
    int n_dims = 1;
    int64_t nelements = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (ne_in[i] != 1) { n_dims = i + 1; }
        if (i < n_dims) { nelements *= ne_in[i]; }
    }
    const int64_t row = ne_in[0];
    if (row % 256 != 0) {
        fprintf(stderr, "row size %lld not a multiple of 256\n", (long long) row);
        return 1;
    }
    const char * src   = (const char *) in.base + gguf_get_tensor_offset(ctx_in.get(), tid);
    const size_t row_b6 = ggml_row_size(GGML_TYPE_Q6_K, row);
    const size_t row_b4 = ggml_row_size(GGML_TYPE_Q4_K, row);
    const int64_t n_rows = nelements / row;

    printf("target '%s': Q6_K -> Q4_K, %lld rows of %lld elements\n",
            target, (long long) n_rows, (long long) row);
    printf("bytes: %.1f MB -> %.1f MB\n",
            (size_t) n_rows * row_b6 / 1e6, (size_t) n_rows * row_b4 / 1e6);

    std::vector<float>  f32row(row);
    std::vector<char>   q4buf((size_t) n_rows * row_b4);

    for (int64_t r = 0; r < n_rows; ++r) {
        dequantize_row_q6_K((const block_q6_K *) (src + r * row_b6), f32row.data(), row);
        quantize_row_q4_K_ref(f32row.data(), (block_q4_K *) (q4buf.data() + r * row_b4), row);
        if (r % 65536 == 0 && r > 0) { printf("  row %lld / %lld\n", (long long) r, (long long) n_rows); }
    }

    gguf_ctx_ptr ctx_out(gguf_init_empty());
    if (!ctx_out) { fprintf(stderr, "gguf_init_empty failed\n"); return 1; }
    gguf_set_kv(ctx_out.get(), ctx_in.get());

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx_in.get(), i);
        ggml_tensor t;
        if (i == tid) {
            view_init(&t, GGML_TYPE_Q4_K, ne_in);
            t.data = q4buf.data();
        } else {
            view_init(&t, gguf_get_tensor_type(ctx_in.get(), i), gguf_get_tensor_ne(ctx_in.get(), i));
            t.data = (void *) ((const char *) in.base + gguf_get_tensor_offset(ctx_in.get(), i));
        }
        ggml_set_name(&t, name);
        gguf_add_tensor(ctx_out.get(), &t);
    }

    if (!gguf_write_to_file(ctx_out.get(), out_path, /*only_meta*/ false)) {
        fprintf(stderr, "write failed\n");
        return 1;
    }
    printf("wrote %s (%lld tensors)\n", out_path, (long long) n_tensors);
    return 0;
}
