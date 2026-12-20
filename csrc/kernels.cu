// CUDA kernels: one thread per environment. The launchers are called from ops.cpp
// on the current PyTorch stream, so env steps order correctly with policy kernels
// and can be captured into a CUDA graph.
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include "cartpole.cuh"
#include "snake.cuh"

namespace warpenv {

constexpr int kBlock = 256;

static inline int grid_for(int64_t E) { return static_cast<int>((E + kBlock - 1) / kBlock); }

__global__ void seed_kernel(uint64_t* rng, uint64_t seed, int64_t E) {
    int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < E) rng[i] = seed_for_env(seed, i);
}

__global__ void cartpole_reset_kernel(cartpole::Ptrs p) {
    int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < p.E) cartpole::reset_one(p, i);
}

__global__ void cartpole_step_kernel(cartpole::Ptrs p, const int64_t* __restrict__ actions,
                                     int32_t max_steps) {
    int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < p.E) cartpole::step_one(p, actions, i, max_steps);
}

__global__ void snake_reset_kernel(snake::Ptrs p, bool fused_obs) {
    int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < p.E) snake::reset_one(p, i, fused_obs);
}

__global__ void snake_step_kernel(snake::Ptrs p, const int64_t* __restrict__ actions,
                                  int32_t max_steps, int32_t hunger_limit, bool fused_obs) {
    int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < p.E) snake::step_one(p, actions, i, max_steps, hunger_limit, fused_obs);
}

__global__ void snake_obs_kernel(snake::Ptrs p) {
    const int32_t C = p.N * p.N;
    int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i < p.E * C) snake::obs_cell(p, i / C, static_cast<int32_t>(i % C));
}

void seed_cuda(uint64_t* rng, uint64_t seed, int64_t E) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    seed_kernel<<<grid_for(E), kBlock, 0, stream>>>(rng, seed, E);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cartpole_reset_cuda(const cartpole::Ptrs& p) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    cartpole_reset_kernel<<<grid_for(p.E), kBlock, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void cartpole_step_cuda(const cartpole::Ptrs& p, const int64_t* actions, int32_t max_steps) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    cartpole_step_kernel<<<grid_for(p.E), kBlock, 0, stream>>>(p, actions, max_steps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static void snake_obs_cuda(const snake::Ptrs& p, cudaStream_t stream) {
    const int64_t n = p.E * static_cast<int64_t>(p.N) * p.N;
    snake_obs_kernel<<<grid_for(n), kBlock, 0, stream>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void snake_reset_cuda(const snake::Ptrs& p, bool fused_obs) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    snake_reset_kernel<<<grid_for(p.E), kBlock, 0, stream>>>(p, fused_obs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (!fused_obs) snake_obs_cuda(p, stream);
}

void snake_step_cuda(const snake::Ptrs& p, const int64_t* actions, int32_t max_steps,
                     int32_t hunger_limit, bool fused_obs) {
    auto stream = c10::cuda::getCurrentCUDAStream();
    snake_step_kernel<<<grid_for(p.E), kBlock, 0, stream>>>(p, actions, max_steps, hunger_limit,
                                                             fused_obs);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (!fused_obs) snake_obs_cuda(p, stream);
}

}  // namespace warpenv
