// Flying without GPS: a drone finds its way by the shape of the ground. A C++ port of robotnav.nav, bit for bit.
//
// The drone flies a plan on what its sensors tell it: an inertial unit that drifts, its own height, a laser altimeter
// pointing down whose readings are compared with the elevation map on board, and a camera that measures its speed over
// the ground. The estimate comes from a marginalized particle filter (each particle a guess of the horizontal
// position, with a small Kalman filter for everything that is linear once the position is known), or from one
// extended Kalman filter, the baseline. See robotnav/nav.py for the models and the reasons.
//
// Positions are in metres from the centre of cell (0, 0): x along the columns, y along the rows (cells are 1 m).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "robotnav/airspace.hpp"
#include "robotnav/map.hpp"

namespace robotnav {
namespace nav {

// robotnav.nav.NAV, name by name (crown and rock as two numbers each). tests/test_nav.py holds the two equal.
#define ROBOTNAV_NAV_PARAMS(X)                                                                                  \
    X(dt, 0.1) X(start, 0.3) X(ins_v, 0.05) X(ins_a, 0.02) X(ins_walk, 0.01) X(alt, 0.3) X(alt_tau, 60.0)       \
    X(laser, 0.1) X(spacing, 1.0) X(canopy, 0.85) X(crown_lo, 2.0) X(crown_hi, 6.0) X(rock_lo, 0.0)             \
    X(rock_hi, 1.2) X(cam, 0.15) X(cam_scale, 0.03) X(map, 0.25) X(map_len, 4.0) X(particles, 1000.0)           \
    X(map_assumed, 0.35) X(jitter, 0.02) X(outlier, 0.01) X(reach, 10.0) X(spread, 0.2) X(alarm, 1.6)           \
    X(window, 20.0) X(cap, 9.0) X(restart, 15.0) X(restart_v, 0.5) X(restart_a, 0.02) X(ok, 3.0) X(lost, 10.0) X(gate, 4.0) \
    X(gain, 1.0) X(corr, 3.0) X(corr_rate, 3.0) X(hold, 0.6) X(sink, 0.8) X(sink_min, 3.0) X(margin, 2.0)       \
    X(pad, 2.5) X(lost_start, 15.0) X(lost_cut, 30.0) X(lost_particles, 10000.0) X(circle, 15.0) X(find, 3.0)   \
    X(give_up, 120.0)

struct Params {
#define X(name, value) double name = value;
    ROBOTNAV_NAV_PARAMS(X)
#undef X
};

// What a flight carries (robotnav.nav.MODES, in that order).
struct Mode {
    const char* name;
    bool laser, camera, particles;
};
inline constexpr Mode MODES[6] = {{"inertial", false, false, false}, {"camera", false, true, false},
                                  {"laser", true, false, true},      {"all", true, true, true},
                                  {"laser-kf", true, false, false},  {"all-kf", true, true, false}};
enum End : int { FLYING = 0, LANDED = 1, TOUCHED = 2, LEFT = 3 };
enum State : int { OK = 0, DEGRADED = 1, LOST = 2 };
enum Reading : int { R_NONE = 0, R_GROUND = 1, R_CROWN = 2, R_OTHER = 3 };

struct Ground {                                      // what the laser meets, what must be cleared, what covers a cell
    int rows = 0, cols = 0;
    std::vector<double> surf, top;
    std::vector<int> cover;

    int cell(double x, double y) const;
    bool inside(double x, double y) const;
};
Ground ground_of(const Map& m);
double height_at(const std::vector<double>& grid, int rows, int cols, double x, double y);
std::vector<double> map_error(const Ground& g, std::uint64_t key, double sigma, double length);

struct Plan {                                        // x, y, height every dt, and the route's seconds
    std::vector<double> at;                          // 3 per step
    double total = 0.0;
};
Plan plan_of(const Airspace& air, const std::vector<int>& voxels, double dt);
// A copy of the airspace where a voxel is free only if every voxel of its level within `margin` metres is free and on
// the map, except within `pad` metres of the pads (flat cell indices).
Airspace wide_berth(const Airspace& air, const std::vector<int>& pads, double margin, double pad);

struct Options {
    double off_x = 0.0, off_y = 0.0;                 // how far off it is at the start, without knowing
    bool stop = true, land = true;                   // end when it touches something; land at the end of the plan
    int dots = 0;                                    // particles kept at each step, for drawing
    int early = 0;                                   // and at each step of a search (wake)
};

struct Run {
    int end = LANDED;
    double seconds = 0.0, error = 0.0;
    int steps = 0, route = 0, dots = 0;
    std::vector<double> truth, vel, est, cov;        // 3 per step
    std::vector<double> r95, ground;                 // 1 per step
    std::vector<int> state, reading, cloud;
    std::vector<double> alarms;
    std::vector<double> onboard;                     // the map it carried
    std::vector<double> dot;                         // 3 x dots per step
    // waking up lost: the step at which it had found itself (-1: never, or never lost), the route it planned then, and
    // the particles up to that step (dot has the steps after it), 3 x early per step
    int found = -1, early = 0;
    long nodes = 0;                                  // voxels that search looked at
    std::vector<int> voxels;
    std::vector<double> early_dot;
};
struct Search {                                      // what wake hands navigate
    const Airspace* air;
    int goal, level;                                 // the pad (a flat cell); the flight level it searches at
    double x, y;                                     // where it really starts
    bool stealth;
};
Run navigate(const Ground& g, const Plan& plan, std::uint64_t key, const Mode& mode, const Params& p = {},
             const Options& o = {}, const std::vector<double>* onboard = nullptr, const Search* search = nullptr);

// Waking up lost (robotnav.nav.wake): from the pad at `start` to the pad at `goal` (flat cells) by a drone that is wrong
// about where it starts, and knows only that.
int clear_level(const Airspace& air);
Run wake(const Ground& g, const Airspace& air, int start, int goal, bool stealth, std::uint64_t key, const Params& p = {}, const Options& o = {});
struct Lost {
    int start, goal;
    std::uint64_t key;
    bool stealth;
};
std::vector<Run> wake_batch(const Ground& g, const Airspace& air, const std::vector<Lost>& jobs, const Params& p, const Options& o, int threads);

struct Job {
    const Plan* plan;
    std::uint64_t key;
    int mode;
    Params p;
    Options o;
};
// The Cramer-Rao bound on a flight's position error (m, both axes together) at each step: the Kalman covariance worked
// out along the true path, with the ground's true slopes and the errors as they are simulated (p.map, not what the
// filters assume; no jitter). It counts the slope
// of the ground only: over mapped trees and rocks the crowns give the place away too, and a filter can do better than this.
std::vector<double> bound(const Ground& g, const Run& run, const Mode& mode, const Params& p = {});

std::vector<Run> batch(const Ground& g, const std::vector<Job>& jobs, int threads);

// this file's own fast copies of radar.hpp's arithmetic, for the test that they are the same
double fast_exp(double x);
void fast_gauss(std::uint64_t key, std::uint64_t start, int n, double* out);
double phi(double x);

// Flights over the first presets of a map, down to the last bit (robotnav.nav.digest_text).
std::string digest_text(const Map& m);

}  // namespace nav
}  // namespace robotnav
