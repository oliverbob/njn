#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "decode_state.cuh"

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                           \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

namespace njn {

class MegaGraphRunner {
public:
    MegaGraphRunner() {
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&step_done_, cudaEventDisableTiming));
        CUDA_CHECK(cudaHostAlloc(
            reinterpret_cast<void**>(&h_state_),
            sizeof(DeviceDecodeState),
            cudaHostAllocMapped
        ));
        CUDA_CHECK(cudaHostGetDevicePointer(&d_state_, h_state_, 0));
    }

    ~MegaGraphRunner() {
        if (graph_exec_) cudaGraphExecDestroy(graph_exec_);
        if (graph_) cudaGraphDestroy(graph_);
        if (h_state_) cudaFreeHost(h_state_);
        if (step_done_) cudaEventDestroy(step_done_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    template <typename StepFn>
    void capture(StepFn&& record_step_kernels) {
        CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
        record_step_kernels(stream_, d_state_);
        CUDA_CHECK(cudaStreamEndCapture(stream_, &graph_));
        // CUDA 12+ signature: (exec, graph, flags). The pre-12 5-arg form
        // (error node + log buffer) was removed; capture errors surface via
        // cudaStreamEndCapture / cudaGraphInstantiate's return code.
        CUDA_CHECK(cudaGraphInstantiate(&graph_exec_, graph_, 0));
    }

    template <typename SuffixFn>
    int step(SuffixFn&& run_host_suffix_matcher) {
        run_host_suffix_matcher(h_state_);
        CUDA_CHECK(cudaGraphLaunch(graph_exec_, stream_));
        CUDA_CHECK(cudaEventRecord(step_done_, stream_));
        CUDA_CHECK(cudaEventSynchronize(step_done_));
        return h_state_->accepted_count;
    }

    DeviceDecodeState* host_state() noexcept { return h_state_; }
    DeviceDecodeState* device_state() noexcept { return d_state_; }

private:
    cudaStream_t stream_{nullptr};
    cudaEvent_t step_done_{nullptr};
    cudaGraph_t graph_{nullptr};
    cudaGraphExec_t graph_exec_{nullptr};
    DeviceDecodeState* h_state_{nullptr};
    DeviceDecodeState* d_state_{nullptr};
};

} // namespace njn
