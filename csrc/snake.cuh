// Snake on an N x N grid. Deliberately branchy (food respawn by rejection sampling,
// variable-length body bookkeeping), so it's the warp-divergence counterpart to CartPole.
//
// Actions: 0 = straight, 1 = turn left, 2 = turn right (relative to heading).
// Reward: +1 food, -1 death, 0 otherwise. Terminated on death or filling the board;
// truncated after max_steps or `hunger_limit` steps without eating.
//
// Observation modes:
//   fused  the step kernel writes each env's whole obs row (one thread -> 3*N*N floats;
//          a warp's stores hit 32 different rows: uncoalesced)
//   split  the step kernel only updates state; a second kernel with one thread per
//          (env, cell) writes obs, so neighbouring threads store neighbouring floats
// final_obs is written by the step kernel in both modes, and only for envs that finished.
//
// Layout:
//   grid    uint8 [E, C]   1 where the body (incl. head) is, C = N*N
//   body    int16 [E, C]   ring buffer of cell ids, head at head_ptr
//   scalars int32 [S, E]   SoA rows below
//   obs, final_obs float [E, 3, N, N]  channels: body, head, food
#pragma once
#include "common.cuh"

namespace warpenv {
namespace snake {

enum Scalar : int { HEAD_PTR = 0, LENGTH, DIR, FOOD, STEPS, HUNGER, NUM_SCALARS };

// dir: 0 up, 1 right, 2 down, 3 left
HD int dr(int d) { return d == 0 ? -1 : (d == 2 ? 1 : 0); }
HD int dc(int d) { return d == 1 ? 1 : (d == 3 ? -1 : 0); }

struct Ptrs {
    uint8_t* grid;
    int16_t* body;
    int32_t* scalars;  // [NUM_SCALARS, E]
    uint64_t* rng;
    float* obs;
    float* final_obs;
    float* reward;
    bool* terminated;
    bool* truncated;
    int64_t E;
    int32_t N;
};

HD int32_t& sc(const Ptrs& p, int which, int64_t i) { return p.scalars[which * p.E + i]; }

HD void write_obs(const Ptrs& p, float* out, int64_t i) {
    const int32_t C = p.N * p.N;
    const uint8_t* g = p.grid + i * C;
    float* o = out + i * 3 * C;
    for (int32_t c = 0; c < C; ++c) {
        o[c] = static_cast<float>(g[c]);
        o[C + c] = 0.0f;
        o[2 * C + c] = 0.0f;
    }
    const int32_t head = p.body[i * C + sc(p, HEAD_PTR, i)];
    o[C + head] = 1.0f;
    const int32_t food = sc(p, FOOD, i);
    if (food >= 0) o[2 * C + food] = 1.0f;
}

// Rejection-sample a free cell; after 64 misses fall back to a linear scan from a
// random offset (only matters when the board is nearly full). Returns -1 if full.
HD int32_t spawn_food(const Ptrs& p, int64_t i, uint64_t& s) {
    const int32_t C = p.N * p.N;
    const uint8_t* g = p.grid + i * C;
    for (int k = 0; k < 64; ++k) {
        int32_t c = static_cast<int32_t>(randint(s, C));
        if (!g[c]) return c;
    }
    int32_t start = static_cast<int32_t>(randint(s, C));
    for (int32_t k = 0; k < C; ++k) {
        int32_t c = (start + k) % C;
        if (!g[c]) return c;
    }
    return -1;
}

// One cell of one env's observation (split mode). Thread i -> env i / C, cell i % C.
HD void obs_cell(const Ptrs& p, int64_t e, int32_t c) {
    const int32_t C = p.N * p.N;
    float* o = p.obs + e * 3 * C;
    const int32_t head = p.body[e * C + sc(p, HEAD_PTR, e)];
    const int32_t food = sc(p, FOOD, e);
    o[c] = static_cast<float>(p.grid[e * C + c]);
    o[C + c] = c == head ? 1.0f : 0.0f;
    o[2 * C + c] = c == food ? 1.0f : 0.0f;
}

HD void reset_one(const Ptrs& p, int64_t i, bool fused_obs = true) {
    const int32_t N = p.N, C = N * N;
    uint8_t* g = p.grid + i * C;
    int16_t* b = p.body + i * C;
    for (int32_t c = 0; c < C; ++c) g[c] = 0;
    // Length-3 snake in the middle row, heading right; tail at body[0], head at body[2].
    const int32_t r = N / 2, c0 = N / 2 - 1;
    for (int k = 0; k < 3; ++k) {
        int32_t cell = r * N + (c0 - 1 + k);
        b[k] = static_cast<int16_t>(cell);
        g[cell] = 1;
    }
    sc(p, HEAD_PTR, i) = 2;
    sc(p, LENGTH, i) = 3;
    sc(p, DIR, i) = 1;
    sc(p, STEPS, i) = 0;
    sc(p, HUNGER, i) = 0;
    uint64_t s = p.rng[i];
    sc(p, FOOD, i) = spawn_food(p, i, s);
    p.rng[i] = s;
    if (fused_obs) write_obs(p, p.obs, i);
}

HD void step_one(const Ptrs& p, const int64_t* actions, int64_t i, int32_t max_steps,
                 int32_t hunger_limit, bool fused_obs = true) {
    const int32_t N = p.N, C = N * N;
    uint8_t* g = p.grid + i * C;
    int16_t* b = p.body + i * C;

    const int64_t a = actions[i];
    int32_t d = sc(p, DIR, i);
    d = (d + (a == 1 ? 3 : (a == 2 ? 1 : 0))) & 3;
    sc(p, DIR, i) = d;

    const int32_t hp = sc(p, HEAD_PTR, i);
    const int32_t len = sc(p, LENGTH, i);
    const int32_t head = b[hp];
    const int32_t nr = head / N + dr(d);
    const int32_t nc = head % N + dc(d);
    const int32_t steps = sc(p, STEPS, i) + 1;
    int32_t hunger = sc(p, HUNGER, i) + 1;

    float reward = 0.0f;
    bool term = false;

    if (nr < 0 || nr >= N || nc < 0 || nc >= N) {
        term = true;
        reward = -1.0f;
    } else {
        const int32_t nh = nr * N + nc;
        const bool ate = (nh == sc(p, FOOD, i));
        if (!ate) {
            // Tail moves out this step, so the head may legally enter the old tail cell.
            const int32_t tail_ptr = (hp - len + 1 + C) % C;
            g[b[tail_ptr]] = 0;
        }
        if (g[nh]) {
            term = true;
            reward = -1.0f;
        } else {
            g[nh] = 1;
            const int32_t new_hp = (hp + 1) % C;
            b[new_hp] = static_cast<int16_t>(nh);
            sc(p, HEAD_PTR, i) = new_hp;
            if (ate) {
                reward = 1.0f;
                hunger = 0;
                sc(p, LENGTH, i) = len + 1;
                if (len + 1 == C) {
                    term = true;  // filled the board
                    sc(p, FOOD, i) = -1;
                } else {
                    uint64_t s = p.rng[i];
                    sc(p, FOOD, i) = spawn_food(p, i, s);
                    p.rng[i] = s;
                }
            }
        }
    }

    const bool trunc = !term && (steps >= max_steps || hunger >= hunger_limit);
    sc(p, STEPS, i) = steps;
    sc(p, HUNGER, i) = hunger;
    p.reward[i] = reward;
    p.terminated[i] = term;
    p.truncated[i] = trunc;

    // final_obs is only written (and only valid) where term || trunc: unlike CartPole the
    // obs is 3*N*N floats, so writing it every step would double the store traffic.
    // On death the grid may be mid-update (tail cleared, head not placed); that's fine
    // because terminal states are never bootstrapped.
    if (term || trunc) {
        write_obs(p, p.final_obs, i);
        reset_one(p, i, fused_obs);
    } else if (fused_obs) {
        write_obs(p, p.obs, i);
    }
}

}  // namespace snake
}  // namespace warpenv
