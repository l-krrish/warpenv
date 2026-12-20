// Shared helpers compiled by both nvcc (device + host) and the host C++ compiler.
// Every env's reset/step lives in a header as an HD function, so the CUDA kernel and
// the CPU loop run the exact same code. That's what makes CPU-vs-GPU tests meaningful.
#pragma once
#include <cstdint>
#include <cmath>

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

namespace warpenv {

// Counter-free per-env RNG: one uint64 of state per env, splitmix64 mixing.
// Same bit stream on CPU and GPU, so trajectories match exactly given equal seeds.
HD uint64_t splitmix64(uint64_t& s) {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Uniform float in [0, 1) using the top 24 bits (exactly representable in fp32).
HD float uniform01(uint64_t& s) {
    return static_cast<float>(splitmix64(s) >> 40) * (1.0f / 16777216.0f);
}

HD float uniform(uint64_t& s, float lo, float hi) {
    const float u = uniform01(s);
#ifdef __CUDA_ARCH__
    // Explicit round-to-nearest ops stop nvcc contracting this into an FMA, which rounds
    // once instead of twice and made GPU resets differ from CPU resets in the last bit.
    return __fadd_rn(lo, __fmul_rn(hi - lo, u));
#else
    return lo + (hi - lo) * u;  // host build uses -ffp-contract=off for the same reason
#endif
}

// Unbiased-enough integer in [0, n) via multiply-shift (Lemire), n < 2^32.
HD uint32_t randint(uint64_t& s, uint32_t n) {
    return static_cast<uint32_t>(((splitmix64(s) >> 32) * static_cast<uint64_t>(n)) >> 32);
}

HD uint64_t seed_for_env(uint64_t seed, int64_t i) {
    uint64_t s = seed ^ (0xD1B54A32D192ED03ULL * static_cast<uint64_t>(i + 1));
    splitmix64(s);
    return s;
}

}  // namespace warpenv
