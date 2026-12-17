# dense_gemm — seppia q8 GEMV port (see KERNEL.md)
# Build: make        (requires nvcc with sm_89 support)
# Test:  ./test_dense_gemm --cpu-only   (no GPU needed)
#        ./test_dense_gemm              (GPU correctness gate)
# Bench: ./bench_dense_gemm             (decode shapes; needs free GPU)

NVCC ?= nvcc
ARCH ?= sm_89
NVCCFLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo

HEADERS := seppia_q8_gemv.cuh cpu_quant.hpp

all: test_dense_gemm bench_dense_gemm

test_dense_gemm: test_dense_gemm.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ test_dense_gemm.cu

bench_dense_gemm: bench_dense_gemm.cu $(HEADERS)
	$(NVCC) $(NVCCFLAGS) -o $@ bench_dense_gemm.cu

clean:
	rm -f test_dense_gemm bench_dense_gemm

.PHONY: all clean