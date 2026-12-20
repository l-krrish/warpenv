// Python bindings + CPU path. Each op checks its tensors, builds a Ptrs struct of raw
// pointers into PyTorch-owned memory (zero copies), and dispatches on device.
#include <torch/extension.h>

#include "cartpole.cuh"
#include "snake.cuh"

namespace warpenv {

#ifdef WARPENV_WITH_CUDA
void seed_cuda(uint64_t* rng, uint64_t seed, int64_t E);
void cartpole_reset_cuda(const cartpole::Ptrs& p);
void cartpole_step_cuda(const cartpole::Ptrs& p, const int64_t* actions, int32_t max_steps);
void snake_reset_cuda(const snake::Ptrs& p, bool fused_obs);
void snake_step_cuda(const snake::Ptrs& p, const int64_t* actions, int32_t max_steps,
                     int32_t hunger_limit, bool fused_obs);
#endif

namespace {

void check(const torch::Tensor& t, torch::ScalarType dtype, const torch::Device& dev,
           const char* name) {
    TORCH_CHECK(t.scalar_type() == dtype, name, ": expected dtype ", dtype, ", got ",
                t.scalar_type());
    TORCH_CHECK(t.device() == dev, name, ": expected device ", dev, ", got ", t.device());
    TORCH_CHECK(t.is_contiguous(), name, ": must be contiguous");
}

uint64_t* u64(torch::Tensor& t) { return reinterpret_cast<uint64_t*>(t.data_ptr<int64_t>()); }

[[noreturn]] void no_cuda() {
    TORCH_CHECK(false, "warpenv was built without CUDA; use device='cpu'");
}

cartpole::Ptrs cartpole_ptrs(torch::Tensor state, torch::Tensor steps, torch::Tensor rng,
                             torch::Tensor obs, torch::Tensor final_obs, torch::Tensor reward,
                             torch::Tensor terminated, torch::Tensor truncated) {
    const auto dev = state.device();
    const int64_t E = steps.size(0);
    check(state, torch::kFloat32, dev, "state");
    TORCH_CHECK(state.dim() == 2 && state.size(0) == 4 && state.size(1) == E, "state: [4, E]");
    check(steps, torch::kInt32, dev, "steps");
    check(rng, torch::kInt64, dev, "rng");
    check(obs, torch::kFloat32, dev, "obs");
    check(final_obs, torch::kFloat32, dev, "final_obs");
    TORCH_CHECK(obs.numel() == 4 * E && final_obs.numel() == 4 * E, "obs: [E, 4]");
    check(reward, torch::kFloat32, dev, "reward");
    check(terminated, torch::kBool, dev, "terminated");
    check(truncated, torch::kBool, dev, "truncated");
    return cartpole::Ptrs{state.data_ptr<float>(), steps.data_ptr<int32_t>(), u64(rng),
                          obs.data_ptr<float>(), final_obs.data_ptr<float>(),
                          reward.data_ptr<float>(), terminated.data_ptr<bool>(),
                          truncated.data_ptr<bool>(), E};
}

snake::Ptrs snake_ptrs(torch::Tensor grid, torch::Tensor body, torch::Tensor scalars,
                       torch::Tensor rng, torch::Tensor obs, torch::Tensor final_obs,
                       torch::Tensor reward, torch::Tensor terminated, torch::Tensor truncated) {
    const auto dev = grid.device();
    TORCH_CHECK(grid.dim() == 3 && grid.size(1) == grid.size(2), "grid: [E, N, N]");
    const int64_t E = grid.size(0);
    const int64_t N = grid.size(1);
    TORCH_CHECK(N >= 4 && N * N <= 32767, "snake: need 4 <= N and N*N fits in int16");
    check(grid, torch::kUInt8, dev, "grid");
    check(body, torch::kInt16, dev, "body");
    TORCH_CHECK(body.numel() == E * N * N, "body: [E, N*N]");
    check(scalars, torch::kInt32, dev, "scalars");
    TORCH_CHECK(scalars.dim() == 2 && scalars.size(0) == snake::NUM_SCALARS &&
                    scalars.size(1) == E,
                "scalars: [NUM_SCALARS, E]");
    check(rng, torch::kInt64, dev, "rng");
    check(obs, torch::kFloat32, dev, "obs");
    check(final_obs, torch::kFloat32, dev, "final_obs");
    TORCH_CHECK(obs.numel() == E * 3 * N * N && final_obs.numel() == E * 3 * N * N,
                "obs: [E, 3, N, N]");
    check(reward, torch::kFloat32, dev, "reward");
    check(terminated, torch::kBool, dev, "terminated");
    check(truncated, torch::kBool, dev, "truncated");
    return snake::Ptrs{grid.data_ptr<uint8_t>(), body.data_ptr<int16_t>(),
                       scalars.data_ptr<int32_t>(), u64(rng), obs.data_ptr<float>(),
                       final_obs.data_ptr<float>(), reward.data_ptr<float>(),
                       terminated.data_ptr<bool>(), truncated.data_ptr<bool>(), E,
                       static_cast<int32_t>(N)};
}

const int64_t* actions_ptr(const torch::Tensor& actions, const torch::Device& dev, int64_t E) {
    check(actions, torch::kInt64, dev, "actions");
    TORCH_CHECK(actions.numel() == E, "actions: [E]");
    return actions.data_ptr<int64_t>();
}

}  // namespace

void seed(torch::Tensor rng, int64_t seed) {
    check(rng, torch::kInt64, rng.device(), "rng");
    const int64_t E = rng.numel();
    if (rng.is_cuda()) {
#ifdef WARPENV_WITH_CUDA
        return seed_cuda(u64(rng), static_cast<uint64_t>(seed), E);
#else
        no_cuda();
#endif
    }
    uint64_t* r = u64(rng);
#pragma omp parallel for
    for (int64_t i = 0; i < E; ++i) r[i] = seed_for_env(static_cast<uint64_t>(seed), i);
}

void cartpole_reset(torch::Tensor state, torch::Tensor steps, torch::Tensor rng,
                    torch::Tensor obs, torch::Tensor final_obs, torch::Tensor reward,
                    torch::Tensor terminated, torch::Tensor truncated) {
    auto p = cartpole_ptrs(state, steps, rng, obs, final_obs, reward, terminated, truncated);
    if (state.is_cuda()) {
#ifdef WARPENV_WITH_CUDA
        return cartpole_reset_cuda(p);
#else
        no_cuda();
#endif
    }
#pragma omp parallel for
    for (int64_t i = 0; i < p.E; ++i) cartpole::reset_one(p, i);
}

void cartpole_step(torch::Tensor state, torch::Tensor steps, torch::Tensor rng,
                   torch::Tensor obs, torch::Tensor final_obs, torch::Tensor reward,
                   torch::Tensor terminated, torch::Tensor truncated, torch::Tensor actions,
                   int64_t max_steps) {
    auto p = cartpole_ptrs(state, steps, rng, obs, final_obs, reward, terminated, truncated);
    const int64_t* a = actions_ptr(actions, state.device(), p.E);
    const int32_t ms = static_cast<int32_t>(max_steps);
    if (state.is_cuda()) {
#ifdef WARPENV_WITH_CUDA
        return cartpole_step_cuda(p, a, ms);
#else
        no_cuda();
#endif
    }
#pragma omp parallel for
    for (int64_t i = 0; i < p.E; ++i) cartpole::step_one(p, a, i, ms);
}

void snake_obs_cpu(const snake::Ptrs& p) {
    const int64_t C = static_cast<int64_t>(p.N) * p.N;
#pragma omp parallel for
    for (int64_t i = 0; i < p.E * C; ++i) snake::obs_cell(p, i / C, static_cast<int32_t>(i % C));
}

void snake_reset(torch::Tensor grid, torch::Tensor body, torch::Tensor scalars,
                 torch::Tensor rng, torch::Tensor obs, torch::Tensor final_obs,
                 torch::Tensor reward, torch::Tensor terminated, torch::Tensor truncated,
                 bool fused_obs) {
    auto p = snake_ptrs(grid, body, scalars, rng, obs, final_obs, reward, terminated, truncated);
    if (grid.is_cuda()) {
#ifdef WARPENV_WITH_CUDA
        return snake_reset_cuda(p, fused_obs);
#else
        no_cuda();
#endif
    }
#pragma omp parallel for
    for (int64_t i = 0; i < p.E; ++i) snake::reset_one(p, i, fused_obs);
    if (!fused_obs) snake_obs_cpu(p);
}

void snake_step(torch::Tensor grid, torch::Tensor body, torch::Tensor scalars,
                torch::Tensor rng, torch::Tensor obs, torch::Tensor final_obs,
                torch::Tensor reward, torch::Tensor terminated, torch::Tensor truncated,
                torch::Tensor actions, int64_t max_steps, int64_t hunger_limit, bool fused_obs) {
    auto p = snake_ptrs(grid, body, scalars, rng, obs, final_obs, reward, terminated, truncated);
    const int64_t* a = actions_ptr(actions, grid.device(), p.E);
    const int32_t ms = static_cast<int32_t>(max_steps);
    const int32_t hl = static_cast<int32_t>(hunger_limit);
    if (grid.is_cuda()) {
#ifdef WARPENV_WITH_CUDA
        return snake_step_cuda(p, a, ms, hl, fused_obs);
#else
        no_cuda();
#endif
    }
#pragma omp parallel for schedule(dynamic, 256)
    for (int64_t i = 0; i < p.E; ++i) snake::step_one(p, a, i, ms, hl, fused_obs);
    if (!fused_obs) snake_obs_cpu(p);
}

bool built_with_cuda() {
#ifdef WARPENV_WITH_CUDA
    return true;
#else
    return false;
#endif
}

}  // namespace warpenv

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "warpenv: batched RL environments stepped by CUDA kernels";
    m.def("seed", &warpenv::seed);
    m.def("cartpole_reset", &warpenv::cartpole_reset);
    m.def("cartpole_step", &warpenv::cartpole_step);
    m.def("snake_reset", &warpenv::snake_reset);
    m.def("snake_step", &warpenv::snake_step);
    m.def("built_with_cuda", &warpenv::built_with_cuda);
    m.attr("SNAKE_NUM_SCALARS") = static_cast<int>(warpenv::snake::NUM_SCALARS);
}
