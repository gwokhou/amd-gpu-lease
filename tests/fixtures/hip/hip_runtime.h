// SPDX-License-Identifier: Apache-2.0
// Host-only stand-in for the HIP example. Inject bad output at the device boundary.
#pragma once

#include <cmath>
#include <cstdlib>
#include <cstring>

using hipError_t = int;
enum { hipSuccess, hipMemcpyHostToDevice, hipMemcpyDeviceToHost };
struct hipDeviceProp_t {
    const char* name = "simulated";
    const char* gcnArchName = "host";
};
struct { int x; } blockIdx{}, blockDim{}, threadIdx{};

inline const char* hipGetErrorString(int) { return "simulated HIP error"; }
inline int hipGetDeviceCount(int* count) { *count = 1; return hipSuccess; }
inline int hipGetDeviceProperties(hipDeviceProp_t*, int) { return hipSuccess; }
inline int hipGetLastError() { return hipSuccess; }
inline int hipDeviceSynchronize() { return hipSuccess; }
inline int hipMalloc(float** ptr, size_t bytes) {
    *ptr = static_cast<float*>(std::malloc(bytes));
    return *ptr ? hipSuccess : -1;
}
inline int hipFree(float* ptr) { std::free(ptr); return hipSuccess; }
inline int hipMemcpy(float* dst, const float* src, size_t bytes, int kind) {
    std::memcpy(dst, src, bytes);
    if (kind == hipMemcpyDeviceToHost && std::getenv("INJECT_NAN")) {
        dst[0] = NAN;
    }
    return hipSuccess;
}

#define __global__
#define hipLaunchKernelGGL(kernel, grid, block, shared, stream, n, ...) \
    for (threadIdx.x = 0; threadIdx.x < (n); ++threadIdx.x)           \
        kernel(n, __VA_ARGS__)
