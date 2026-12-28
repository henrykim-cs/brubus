// The C++ core for the browser: the same sources compiled to WebAssembly, behind a small C interface. The page (and
// cpp/wasm/test.mjs under Node) hands a map over as plain arrays, then asks for routes, the digest, Monte Carlo
// trials or the towers' radar looks. One map is loaded at a time. Numbers cross as doubles and 32-bit ints; arrays as
// offsets into the module's memory, which the caller gets from rn_alloc.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "robotnav/airspace.hpp"
#include "robotnav/digest.hpp"
#include "robotnav/limits.hpp"
#include "robotnav/nav.hpp"
#include "robotnav/planners.hpp"
#include "robotnav/radar.hpp"
#include "robotnav/sensing.hpp"

using namespace robotnav;

#define RN_EXPORT(name) extern "C" __attribute__((export_name(#name)))

namespace {

struct World {
    Map map;
    std::vector<std::pair<int, int>> towers;         // empty: the towers stand where place_towers puts them
    std::unique_ptr<Airspace> air;
    std::unique_ptr<Field> field;
    std::string text;                                // the last digest
    double time = 0.0, hazard = 0.0, risk = 0.0;     // of the last route asked for
    long searched = 0;
};
World* W = nullptr;

int give(const std::vector<int>& nodes, int* out, int cap) {   // copy a route out; its length, or -1 if it won't fit
    const int n = static_cast<int>(nodes.size());
    if (n > cap) return -1;
    if (n) std::memcpy(out, nodes.data(), static_cast<std::size_t>(n) * sizeof(int));
    return n;
}

}  // namespace

RN_EXPORT(rn_alloc) void* rn_alloc(int bytes) { return std::malloc(static_cast<std::size_t>(bytes)); }
RN_EXPORT(rn_free) void rn_free(void* p) { std::free(p); }

// A new map: its size and drive-time model, then its grids, surfaces, water and preset trips, then rn_map_done.
RN_EXPORT(rn_map_begin) void rn_map_begin(int rows, int cols, double cell, double max_grade, double uphill, double short_tie) {
    delete W;
    W = new World;
    Map& m = W->map;
    m.theme = "map";
    m.rows = rows;
    m.cols = cols;
    m.cell = cell;
    m.max_grade = max_grade;
    m.uphill = uphill;
    m.short_tie = short_tie;
}
RN_EXPORT(rn_map_theme) void rn_map_theme(const char* name, long seed) {
    W->map.theme = name;
    W->map.seed = seed;
}
RN_EXPORT(rn_map_grids) void rn_map_grids(const double* height, const int* surface, const int* obstacle) {
    const std::size_t n = static_cast<std::size_t>(W->map.size());
    W->map.height.assign(height, height + n);
    W->map.surface.assign(surface, surface + n);
    W->map.obstacle.assign(obstacle, obstacle + n);
}
RN_EXPORT(rn_map_surfaces) void rn_map_surfaces(const double* cost, int n) { W->map.surface_cost.assign(cost, cost + n); }
RN_EXPORT(rn_map_sea) void rn_map_sea(double level) { W->map.sea = level; }
RN_EXPORT(rn_map_pond) void rn_map_pond(double level, const int* cells, int n) { W->map.ponds.push_back({level, {cells, cells + n}}); }
RN_EXPORT(rn_map_preset) void rn_map_preset(int start, int goal) { W->map.presets.push_back({start, goal, ""}); }
RN_EXPORT(rn_map_towers) void rn_map_towers(const int* rc, int n) {
    W->towers.clear();
    for (int k = 0; k < n; ++k) W->towers.emplace_back(rc[2 * k], rc[2 * k + 1]);
}
RN_EXPORT(rn_map_done) int rn_map_done() {           // builds the airspace and the towers' field; how many towers
    W->air = std::make_unique<Airspace>(W->towers.empty() ? make_airspace(W->map) : make_airspace(W->map, W->towers));
    W->field = std::make_unique<Field>(make_field(W->map, *W->air));
    return static_cast<int>(W->air->towers.size());
}

// Every result on every preset trip (robotnav/digest.hpp): the text's address; rn_text_length its length.
RN_EXPORT(rn_digest) const char* rn_digest() {
    W->text = digest_text(W->map);
    return W->text.c_str();
}
RN_EXPORT(rn_text_length) int rn_text_length() { return static_cast<int>(W->text.size()); }

// The quickest drive between two cells (A*): the route's cells into `out`, its length returned (0: no route).
RN_EXPORT(rn_astar) int rn_astar(int start, int goal, int* out, int cap) {
    const SearchResult r = astar(W->map, start, goal);
    W->time = r.cost;
    W->searched = r.nodes_expanded;
    return give(r.path, out, cap);
}
// The plan that pays w seconds per unit of hazard, for the tank (air = 0: cells) or the drone (air = 1: voxels).
RN_EXPORT(rn_plan) int rn_plan(int air, int start, int goal, double w, int avoid, int* out, int cap) {
    const RiskRoute r = air ? risk_flight(*W->air, *W->field, start, goal, w) : risk_drive(W->map, *W->field, start, goal, w, avoid);
    W->time = r.time;
    W->hazard = r.hazard;
    W->risk = r.risk;
    W->searched = r.searched;
    return give(r.nodes, out, cap);
}
RN_EXPORT(rn_last_time) double rn_last_time() { return W->time; }
RN_EXPORT(rn_last_hazard) double rn_last_hazard() { return W->hazard; }
RN_EXPORT(rn_last_risk) double rn_last_risk() { return W->risk; }
RN_EXPORT(rn_last_searched) double rn_last_searched() { return static_cast<double>(W->searched); }

// Monte Carlo: `trials` runs, numbered from `first`, of a route the caller hands over (its cells or voxels). Ten
// numbers into `out`: runs, met a roadblock, no way past, detected, tracked, late, without a roadblock, of those
// detected, succeeded, and the arrivals' seconds added up.
RN_EXPORT(rn_trials) void rn_trials(int air, const int* nodes, int n, double w, int first, int trials, unsigned seed, double arrive_by, double* out) {
    const RiskRoute rt = route_from(W->map, *W->air, *W->field, air != 0, std::vector<int>(nodes, nodes + n));
    McResult r;
    for (int i = first; i < first + trials; ++i) {
        const Trial t = run_trial(W->map, *W->field, rt, w, seed, i);
        const bool late = arrive_by >= 0.0 && t.time > arrive_by + 1e-9;
        ++r.n;
        r.block += t.block; r.stuck += t.stuck; r.detected += t.detected; r.tracked += t.tracked; r.late += late;
        if (!t.block) { ++r.clean; r.clean_detected += t.detected; }
        if (!t.stuck) r.time_sum += t.time;
        if (!t.stuck && !t.detected && !late) ++r.ok;
    }
    const double v[10] = {double(r.n), double(r.block), double(r.stuck), double(r.detected), double(r.tracked), double(r.late),
                          double(r.clean), double(r.clean_detected), double(r.ok), r.time_sum};
    std::memcpy(out, v, sizeof v);
}
// A place's hazard as the field has it (a cell, or a voxel), for the caller to compare its own with.
RN_EXPORT(rn_hazard) double rn_hazard(int air, int at) { return air ? W->field->air_hazard[at] : W->field->ground_hazard[at]; }

// ---------------------------------------------------------------- the towers' radar (robotnav/radar.hpp)
namespace {
struct RadarState {
    std::vector<radar::Tower> towers;                // the loaded map's, built by rn_radar_towers
    radar::Look last;                                // the last look
    std::vector<double> dets;                        // its detections, DET_FIELDS numbers each
};
RadarState* RS = nullptr;
constexpr int DET_FIELDS = 17;
}  // namespace

// Builds each tower's radar (its clutter from the loaded map and airspace); how many towers.
RN_EXPORT(rn_radar_towers) int rn_radar_towers() {
    if (!RS) RS = new RadarState;
    RS->towers.clear();
    for (int n = 0; n < static_cast<int>(W->air->towers.size()); ++n) RS->towers.push_back(radar::tower_of(W->map, *W->air, n));
    return static_cast<int>(RS->towers.size());
}
RN_EXPORT(rn_radar_scatterers) int rn_radar_scatterers(int tower) { return static_cast<int>(RS->towers[tower].scatterers.size()); }

// One look of tower `tower` (-1: a tower in the open, with no clutter). movers: n of (dx, dy, dz, vx, vy, vz, rcs)
// from its eye (rcs <= 0: the default); the look's key as two 32-bit halves; rain (mm/h), wind (m/s); keep: also
// the maps (rn_radar_power, rn_radar_thr: [panel][beam][range bin][Doppler bin]). How many detections.
RN_EXPORT(rn_radar_look) int rn_radar_look(int tower, const double* movers, int n, unsigned key_lo, unsigned key_hi,
                                           double rain, double wind, int keep) {
    if (!RS) RS = new RadarState;
    static const radar::Tower open;
    std::vector<radar::Mover> ms;
    for (int i = 0; i < n; ++i) {
        const double* m = movers + 7 * i;
        ms.push_back({m[0], m[1], m[2], m[3], m[4], m[5], m[6]});
    }
    const std::uint64_t key = (static_cast<std::uint64_t>(key_hi) << 32) | key_lo;
    RS->last = radar::look(tower < 0 ? open : RS->towers[tower], ms, key, radar::Weather{rain, wind}, {0, 1, 2, 3}, keep != 0);
    RS->dets.clear();
    for (const radar::Detection& d : RS->last.dets)
        for (double v : {double(d.panel), double(d.rbin), double(d.dbin), double(d.beam), d.power, d.thr, d.snr, d.range,
                         d.speed, d.psa, d.pse, d.bearing, d.rho, d.elev, d.x, d.y, d.z})
            RS->dets.push_back(v);
    return static_cast<int>(RS->last.dets.size());
}
// The last look's detections: panel, range bin, Doppler bin, beam, power, threshold, snr (dB), range, speed, psa,
// pse, bearing, horizontal range, elevation, x, y, z (DET_FIELDS each).
RN_EXPORT(rn_radar_dets) const double* rn_radar_dets() { return RS->dets.data(); }
RN_EXPORT(rn_radar_hits) double rn_radar_hits() { return static_cast<double>(RS->last.hits); }
RN_EXPORT(rn_radar_power) const double* rn_radar_power() { return RS->last.power.data(); }
RN_EXPORT(rn_radar_thr) const double* rn_radar_thr() { return RS->last.thr.data(); }
RN_EXPORT(rn_radar_alpha) double rn_radar_alpha() { return radar::params().alpha; }

// The radar's digest of the loaded map (cpp/tests/radar.digest's lines for it); rn_text_length its length.
RN_EXPORT(rn_radar_digest) const char* rn_radar_digest() {
    W->text = radar::digest_text(W->map);
    return W->text.c_str();
}

// ---------------------------------------------------------------- flying without GPS (robotnav/nav.hpp)
namespace {
constexpr int NAV_FIELDS = 17;
struct NavState {
    nav::Ground ground;                              // the loaded map's, made by rn_nav_map
    nav::Run run;                                    // the last flight
    std::vector<double> table;                       // it, NAV_FIELDS numbers a step
    int keep() {                                     // a flight into the table; its steps
        const nav::Run& r = run;
        table.clear();
        for (int i = 0; i < r.steps; ++i)
            for (double v : {r.truth[3 * i], r.truth[3 * i + 1], r.truth[3 * i + 2], r.vel[3 * i], r.vel[3 * i + 1], r.vel[3 * i + 2],
                             r.est[3 * i], r.est[3 * i + 1], r.est[3 * i + 2], r.cov[3 * i], r.cov[3 * i + 1], r.cov[3 * i + 2],
                             r.r95[i], double(r.state[i]), double(r.reading[i]), r.ground[i], double(r.cloud[i])})
                table.push_back(v);
        return r.steps;
    }
};
NavState* NS_ = nullptr;
}  // namespace

RN_EXPORT(rn_nav_map) void rn_nav_map() {
    delete NS_;
    NS_ = new NavState;
    NS_->ground = nav::ground_of(W->map);
}
// One flight of a plan (n rows of x, y, height, every 0.1 s, and the route's seconds) with key (two 32-bit halves) and
// what it carries (nav::MODES' order). dots: how many particles to keep a step. How many steps; the rest from below.
RN_EXPORT(rn_nav_fly) int rn_nav_fly(const double* plan, int n, double total, unsigned key_lo, unsigned key_hi, int mode, int dots) {
    nav::Options o;
    o.dots = dots;
    const std::uint64_t key = (static_cast<std::uint64_t>(key_hi) << 32) | key_lo;
    NS_->run = nav::navigate(NS_->ground, nav::Plan{{plan, plan + 3 * n}, total}, key, nav::MODES[mode], {}, o);
    return NS_->keep();
}
// Waking up lost, from the pad at one cell to the pad at another, with the towers as the map has them. early: particles
// to keep a step until it has found itself, dots after it.
RN_EXPORT(rn_nav_wake) int rn_nav_wake(int start, int goal, int stealth, unsigned key_lo, unsigned key_hi, int early, int dots) {
    nav::Options o;
    o.early = early;
    o.dots = dots;
    if (!W->air) W->air = std::make_unique<Airspace>(W->towers.empty() ? make_airspace(W->map) : make_airspace(W->map, W->towers));
    const std::uint64_t key = (static_cast<std::uint64_t>(key_hi) << 32) | key_lo;
    NS_->run = nav::wake(NS_->ground, *W->air, start, goal, stealth != 0, key, {}, o);
    return NS_->keep();
}
RN_EXPORT(rn_nav_found) int rn_nav_found() { return NS_->run.found; }        // the step at which it knew where it was, or -1
RN_EXPORT(rn_nav_early) const double* rn_nav_early() { return NS_->run.early_dot.data(); }   // [step][particle] x, y, weight
RN_EXPORT(rn_nav_voxels) const int* rn_nav_voxels() { return NS_->run.voxels.data(); }       // the route it planned then
RN_EXPORT(rn_nav_nodes) int rn_nav_nodes() { return static_cast<int>(NS_->run.nodes); }   // voxels that search looked at
RN_EXPORT(rn_nav_voxel_count) int rn_nav_voxel_count() { return static_cast<int>(NS_->run.voxels.size()); }
// Each step: true x, y, height; velocity x, y, up; estimated x, y, height; var x, cov xy, var y; r95; state; what the
// laser's reading was taken for; the ground as measured; the cloud's number. NAV_FIELDS each.
RN_EXPORT(rn_nav_table) const double* rn_nav_table() { return NS_->table.data(); }
RN_EXPORT(rn_nav_dots) const double* rn_nav_dots() { return NS_->run.dot.data(); }   // [step][dot] x, y, weight
RN_EXPORT(rn_nav_onboard) const double* rn_nav_onboard() { return NS_->run.onboard.data(); }
RN_EXPORT(rn_nav_end) int rn_nav_end() { return NS_->run.end; }
RN_EXPORT(rn_nav_error) double rn_nav_error() { return NS_->run.error; }
RN_EXPORT(rn_nav_route) int rn_nav_route() { return NS_->run.route; }
RN_EXPORT(rn_nav_digest) const char* rn_nav_digest() {   // cpp/tests/nav.digest's lines for the loaded map
    W->text = nav::digest_text(W->map);
    return W->text.c_str();
}

// ---------------------------------------------------------------- motion limits (robotnav/limits.hpp)
namespace {
struct LimitsState {
    limits::Legs legs;                               // Bruce's, of the loaded map
    std::vector<int> route;                          // the last route: move numbers, or headings
    std::vector<double> table;                       // it, sampled every 0.1 s
    double time = 0.0, seen = 0.0, berth = 0.0, nodes = 0.0;
    int start = -1, steep = 0;
    int keep(const limits::Track& t) {
        table = t.pos;
        time = t.time;
        seen = limits::sight(*W->air, t);
        return static_cast<int>(t.t.size());
    }
    int keep(limits::Drive&& d) {
        table = limits::drive_track(d);
        time = d.time;
        steep = d.steep;
        nodes = static_cast<double>(d.nodes);
        route = std::move(d.legs);
        return static_cast<int>(table.size() / 5);
    }
};
LimitsState* LS = nullptr;
}  // namespace

RN_EXPORT(rn_limits_map) void rn_limits_map() {      // after rn_map_done
    delete LS;
    LS = new LimitsState;
    LS->legs = limits::make_legs(W->map);
}
// A flight planned within the limits: how many samples (0: no way through). The rest from below.
RN_EXPORT(rn_limits_fly) int rn_limits_fly(int start, int goal, int stealth) {
    limits::Flight f = limits::plan_flight(*W->air, start, goal, stealth != 0, limits::standard_moves());
    if (!f.found) return 0;
    const int n = LS->keep(limits::track(*W->air, f, limits::standard_moves()));
    LS->start = f.start;
    LS->berth = f.berth;
    LS->nodes = static_cast<double>(f.nodes);
    LS->route = std::move(f.moves);
    return n;
}
// Today's flight (its voxels) flown within the limits; Bruce's drive planned within his; a route of cells driven so.
RN_EXPORT(rn_limits_flown) int rn_limits_flown(const int* voxels, int n) { return LS->keep(limits::flown(*W->air, {voxels, voxels + n})); }
RN_EXPORT(rn_limits_drive) int rn_limits_drive(int start, int goal) { return LS->keep(limits::plan_drive(W->map, LS->legs, start, goal)); }
RN_EXPORT(rn_limits_driven) int rn_limits_driven(const int* cells, int n) { return LS->keep(limits::driven(W->map, LS->legs, {cells, cells + n})); }
// Each sample, every 0.1 s: x, y, height of a flight; x, y, heading (turns), speed, turning rate (turns/s) of a drive.
RN_EXPORT(rn_limits_table) const double* rn_limits_table() { return LS->table.data(); }
RN_EXPORT(rn_limits_route) const int* rn_limits_route() { return LS->route.data(); }
RN_EXPORT(rn_limits_route_length) int rn_limits_route_length() { return static_cast<int>(LS->route.size()); }
RN_EXPORT(rn_limits_start) int rn_limits_start() { return LS->start; }      // the voxel a flight starts from
RN_EXPORT(rn_limits_time) double rn_limits_time() { return LS->time; }
RN_EXPORT(rn_limits_seen) double rn_limits_seen() { return LS->seen; }      // seconds with a clear line from a tower
RN_EXPORT(rn_limits_berth) double rn_limits_berth() { return LS->berth; }
RN_EXPORT(rn_limits_steep) int rn_limits_steep() { return LS->steep; }
RN_EXPORT(rn_limits_nodes) double rn_limits_nodes() { return LS->nodes; }
// cpp/tests/limits.digest's lines for the loaded map; all: with every preset path's flights, not only two.
RN_EXPORT(rn_limits_digest) const char* rn_limits_digest(int all) {
    std::vector<int> flights = {2, 19};
    if (all) {
        flights.clear();
        for (int k = 0; k < static_cast<int>(W->map.presets.size()); ++k) flights.push_back(k);
    }
    W->text = limits::digest_text(W->map, flights);
    return W->text.c_str();
}
