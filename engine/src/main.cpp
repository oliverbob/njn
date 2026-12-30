#include <cstdio>
#include "decode_state.cuh"
#include "mega_graph.cuh"
#include "kernels/fused_hc_rmsnorm.cuh"
#include "kernels/moe_batch_w3a16.cuh"

__global__ void stub_verify_step_kernel(njn::DeviceDecodeState* state) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        state->accepted_count = state->active_k;
        state->step_counter += 1;
    }
}

int main() {
    njn::MegaGraphRunner runner;
    auto* state = runner.host_state();
    state->active_k = 6;
    state->step_counter = 0;

    runner.capture([](cudaStream_t stream, njn::DeviceDecodeState* d_state) {
        stub_verify_step_kernel<<<1, 32, 0, stream>>>(d_state);
    });

    int accepted = runner.step([](njn::DeviceDecodeState* h_state) {
        h_state->skip_neural_draft = 1;
    });

    std::printf("njn-engine sm_89 MegaGraph smoke passed: accepted=%d, step=%u\n",
                accepted, state->step_counter);
    return 0;
}
