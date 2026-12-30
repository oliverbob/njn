// L2 cache persistence for the decode-hot weights (see l2pin.cu). init() claims a set-aside of persisting L2
// (QE_L2PIN_MB, clamped to the device maximum); pin() marks a contiguous range on a stream so its lines stay
// resident across steps. No-ops when the device has no persisting L2 or the set-aside was not claimed, so the
// callers need no conditionals.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace qe::l2pin {

// Claim `setaside_mb` MiB of persisting L2 for this process (0: leave the default, no pinning). Idempotent.
void init(int setaside_mb);

// Mark [base, base + bytes) (clamped to the device's access-policy window) as persisting on `stream`.
void pin(cudaStream_t stream, const void* base, size_t bytes);

// Clear the stream's access-policy window (best effort; used at teardown).
void unpin(cudaStream_t stream);

// The device's max access-policy window size in bytes (0 when the device has no
// persisting L2 or init() has not claimed a set-aside).
size_t window_bytes();

// Registry of weight allocations, filled by dalloc(weight=true), so the model can pin its hot
// tensors without threading a list through the loader. track() records one allocation;
// pin_largest() attaches a persisting window on `stream` over the largest recorded allocation
// that fits the device window and that no window covers yet (a stream carries one window, so
// each call replaces the previous one). Returns the pinned byte count, 0 when nothing was
// pinned. No-ops when init() claimed no set-aside.
void track(void* ptr, size_t bytes);
size_t pin_largest(cudaStream_t stream);

}  // namespace qe::l2pin