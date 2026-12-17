// L2 cache persistence for the hot weights (Ada / Hopper / Blackwell): the GPU's L2 is split by a set-aside for
// accesses tagged cudaAccessPropertyPersisting; a stream's window marks a contiguous address range so its lines
// (the decode-hot weights: attention projections, the delta-net conv state, ... ) stay resident instead of being
// evicted by the streaming KV / MLP traffic every step. The set-aside is device-global and the window count is
// limited (sm_89: 1 window, up to the persisting L2 size), so one window covers the contiguous per-layer blocks
// allocated back-to-back at load. Off unless QE_L2PIN_MB > 0 (MB of set-aside to claim, clamped to the device
// maximum); the manual prefetch path (QE_PF_MB) is the Ampere-compatible fallback and stays untouched.
#include "l2pin.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <vector>

namespace qe::l2pin {
namespace {
int g_setaside = 0;        // bytes of persisting L2 claimed on this process's device (0: not initialised / off)
int g_window = 0;          // device's max access-policy window size in bytes (0: not initialised)
bool g_warned = false;

// Weight allocations recorded by dalloc(weight=true), in load order. Each is a separate cudaMalloc,
// so a single window cannot span them; pin_largest picks the biggest one that fits the window.
struct Tracked { void* ptr; size_t bytes; bool pinned; };
std::vector<Tracked> g_weights;

void warn(const char* msg) {
    if (!g_warned) {
        g_warned = true;
        fprintf(stderr, "[l2pin] %s (pinning disabled)\n", msg);
    }
}
}  // namespace

void init(int setaside_mb) {
    if (g_setaside) return;  // one device per process: later calls are no-ops
    if (setaside_mb <= 0) return;
    int max_bytes = 0, l2_bytes = 0, max_window = 0;
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0);
#if CUDART_VERSION >= 11000
    cudaDeviceGetAttribute(&max_bytes, cudaDevAttrMaxPersistingL2CacheSize, 0);
    cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, 0);
    if (max_bytes <= 0 || l2_bytes <= 0) {
        warn(cudaGetErrorString(cudaGetLastError()) ? cudaGetErrorString(cudaGetLastError()) : "device reports no persisting L2");
        return;
    }
    int want = std::min<long long>(static_cast<long long>(setaside_mb) << 20, max_bytes);
    want &= ~255;  // the driver rounds the set-aside to 256 B; claim what we will get
    cudaError_t e = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want);
    if (e != cudaSuccess) {
        warn(cudaGetErrorString(e));
        cudaGetLastError();  // clear
        return;
    }
    g_setaside = want;
    printf("[l2pin] persisting L2 set-aside %d MiB of %d MiB (max window %d MiB)\n", want >> 20, l2_bytes >> 20,
           max_window >> 20);
#else
    warn("built without persisting-L2 support (CUDART < 11.0)");
#endif
}

void pin(cudaStream_t stream, const void* base, size_t bytes) {
#if CUDART_VERSION >= 11000
    if (!g_setaside || !stream || !base || !bytes) return;
    int max_window = 0;
    cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, 0);
    if (max_window <= 0) return;
    size_t n = std::min(bytes, static_cast<size_t>(max_window));
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = const_cast<void*>(base);
    attr.accessPolicyWindow.num_bytes = n;
    float ratio = std::min(1.0f, static_cast<float>(g_setaside) / static_cast<float>(n));
    attr.accessPolicyWindow.hitRatio = ratio;  // below ~1.0 the set-aside would thrash: every line marks as persisting
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaError_t e = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (e != cudaSuccess) {
        warn(cudaGetErrorString(e));
        cudaGetLastError();
        return;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        printf("[l2pin] window: %zu MiB at %p, hitRatio %.2f\n", n >> 20, base, ratio);
    }
#else
    (void)stream;
    (void)base;
    (void)bytes;
#endif
}

void unpin(cudaStream_t stream) {
#if CUDART_VERSION >= 11000
    if (!stream) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    cudaGetLastError();  // best effort: a failed clear must not break teardown
#else
    (void)stream;
#endif
}

size_t window_bytes() {
#if CUDART_VERSION >= 11000
    return g_setaside ? static_cast<size_t>(g_window) : 0;
#else
    return 0;
#endif
}

void track(void* ptr, size_t bytes) {
    if (!ptr || !bytes) return;
    Tracked t{ptr, bytes, false};
    g_weights.push_back(t);
}

size_t pin_largest(cudaStream_t stream) {
    if (!g_setaside || !stream) return 0;
    const size_t win = static_cast<size_t>(g_window);
    if (!win) return 0;
    // Pick the largest unpinned allocation that fits the window; a stream carries one window.
    const Tracked* best = nullptr;
    for (const Tracked& t : g_weights) {
        if (t.pinned || t.bytes > win) continue;
        if (!best || t.bytes > best->bytes) best = &t;
    }
    if (!best) return 0;
    pin(stream, best->ptr, best->bytes);
    // Mark pinned by pointer identity (g_weights may have reallocated during load).
    for (Tracked& t : g_weights)
        if (t.ptr == best->ptr) t.pinned = true;
    return best->bytes;
}
}  // namespace qe::l2pin