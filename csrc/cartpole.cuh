// CartPole-v1, matching Gymnasium's dynamics (Euler integrator, same constants,
// same termination thresholds, reward 1.0 every step including the terminal one).
//
// Layout (structure of arrays):
//   state  float [4, E]   rows: x, x_dot, theta, theta_dot  -> coalesced reads/writes
//   steps  int32 [E]      steps since last reset (for 500-step truncation)
//   rng    uint64 [E]
//   obs, final_obs float [E, 4]  (policy-friendly; each thread writes 16 contiguous bytes)
#pragma once
#include "common.cuh"

namespace warpenv {
namespace cartpole {

constexpr float kGravity = 9.8f;
constexpr float kMassCart = 1.0f;
constexpr float kMassPole = 0.1f;
constexpr float kTotalMass = kMassCart + kMassPole;
constexpr float kLength = 0.5f;  // half the pole length
constexpr float kPoleMassLength = kMassPole * kLength;
constexpr float kForceMag = 10.0f;
constexpr float kTau = 0.02f;
constexpr float kThetaThreshold = 12.0f * 2.0f * 3.14159265358979323846f / 360.0f;
constexpr float kXThreshold = 2.4f;

struct Ptrs {
    float* state;      // [4, E]
    int32_t* steps;    // [E]
    uint64_t* rng;     // [E]
    float* obs;        // [E, 4]
    float* final_obs;  // [E, 4]
    float* reward;     // [E]
    bool* terminated;  // [E]
    bool* truncated;   // [E]
    int64_t E;
};

HD void write_obs(float* out, int64_t i, float x, float xd, float th, float thd) {
    out[i * 4 + 0] = x;
    out[i * 4 + 1] = xd;
    out[i * 4 + 2] = th;
    out[i * 4 + 3] = thd;
}

HD void reset_one(const Ptrs& p, int64_t i) {
    uint64_t s = p.rng[i];
    float x = uniform(s, -0.05f, 0.05f);
    float xd = uniform(s, -0.05f, 0.05f);
    float th = uniform(s, -0.05f, 0.05f);
    float thd = uniform(s, -0.05f, 0.05f);
    p.rng[i] = s;
    const int64_t E = p.E;
    p.state[0 * E + i] = x;
    p.state[1 * E + i] = xd;
    p.state[2 * E + i] = th;
    p.state[3 * E + i] = thd;
    p.steps[i] = 0;
    write_obs(p.obs, i, x, xd, th, thd);
}

// One step with in-kernel auto-reset. On done, final_obs holds the pre-reset
// observation (needed to bootstrap V(s_T) on truncation) and obs holds the new episode.
HD void step_one(const Ptrs& p, const int64_t* actions, int64_t i, int32_t max_steps) {
    const int64_t E = p.E;
    float x = p.state[0 * E + i];
    float xd = p.state[1 * E + i];
    float th = p.state[2 * E + i];
    float thd = p.state[3 * E + i];

    const float force = actions[i] == 1 ? kForceMag : -kForceMag;
    const float c = cosf(th);
    const float s = sinf(th);
    const float temp = (force + kPoleMassLength * thd * thd * s) / kTotalMass;
    const float thacc = (kGravity * s - c * temp) /
                        (kLength * (4.0f / 3.0f - kMassPole * c * c / kTotalMass));
    const float xacc = temp - kPoleMassLength * thacc * c / kTotalMass;

    x = x + kTau * xd;
    xd = xd + kTau * xacc;
    th = th + kTau * thd;
    thd = thd + kTau * thacc;

    const int32_t t = p.steps[i] + 1;
    const bool term = x < -kXThreshold || x > kXThreshold ||
                      th < -kThetaThreshold || th > kThetaThreshold;
    const bool trunc = !term && t >= max_steps;

    p.reward[i] = 1.0f;
    p.terminated[i] = term;
    p.truncated[i] = trunc;
    write_obs(p.final_obs, i, x, xd, th, thd);

    if (term || trunc) {
        reset_one(p, i);  // writes state, steps=0, obs
    } else {
        p.state[0 * E + i] = x;
        p.state[1 * E + i] = xd;
        p.state[2 * E + i] = th;
        p.state[3 * E + i] = thd;
        p.steps[i] = t;
        write_obs(p.obs, i, x, xd, th, thd);
    }
}

}  // namespace cartpole
}  // namespace warpenv
