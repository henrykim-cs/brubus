// Motion limits: routes the vehicles can really drive and fly, planned on a state lattice.
// A C++ port of robotnav.limits, with the same operations in the same order, so it agrees with it to the last bit.
//
// The drone's states are a cell, a flight level and a motion (hovering, or one of two speeds in one of 16 headings);
// its moves are cubics in time that keep the limits, from a table the reference works out (src/limits_moves.inc; the
// tests hold the two equal). Bruce's states are a cell and the heading he drove in on; his corners are rounded, or
// he stops and turns on the spot. Costs of the drone's search are hundredths of a second in 32-bit floats: whole
// numbers, so exact; only the estimate is rounded.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "robotnav/airspace.hpp"
#include "robotnav/map.hpp"

namespace robotnav {
namespace limits {

// The settings the core needs (robotnav.limits.LIMITS says what each one is).
#define ROBOTNAV_LIMITS(X)                                                                                        \
    X(speed, 5.0) X(slow, 2.5) X(accel, 4.0) X(climb, 3.0) X(climb_accel, 3.0) X(berth, 2.5) X(pad, 2.5)          \
    X(exposure, 10.0) X(drive, 1.0) X(drive_accel, 1.0) X(turn, 0.7853981633974483) X(half_gauge, 0.255)          \
    X(side_full, 0.6) X(side_most, 1.0) X(side_speed, 0.25)
struct Params {
#define X(field, value) double field = value;
    ROBOTNAV_LIMITS(X)
#undef X
};

extern const int HEADING_X[16], HEADING_Y[16];       // the 16 headings, as cells along x (columns) and y (rows)
double heading_length(int h);
double heading_turns(int h);                         // its angle in turns

// ---------------------------------------------------------------- the drone
struct Move {
    int from, to, dk, dx, dy, n;                     // motions, levels, cells along x and y, hundredths of a second
};
struct Under { int r, c; double h; };                // a cell a move passes over, and its least height there
struct Near { int k, r, c, w; };                     // a voxel it is nearest to, for w hundredths
struct RowMask { int r, c; std::uint64_t bits; };    // cells of one row, from column c on
struct Moves {
    std::vector<Move> rows;                          // sorted by `from`
    std::vector<std::array<double, 2>> vel;          // each motion's velocity
    std::vector<int> first;                          // rows first[m] .. first[m + 1] start from motion m
    double speed = 5.0, climb = 3.0;
    std::vector<std::vector<Under>> under;
    std::vector<std::vector<Near>> near;
    std::vector<std::vector<RowMask>> mask;          // the cells of `under`, as bits
};
Moves make_moves(std::vector<Move> rows, std::vector<std::array<double, 2>> vel, double speed, double climb);
const Moves& standard_moves();                       // the table for the default limits

// The height gained t seconds into a move of T seconds over dk levels, and how fast it climbs.
void rise(double t, double T, int dk, double a, double& h, double& v);
// The height a drone must keep over each cell (no height will do too near the map's edge).
std::vector<double> room(const Airspace& air, int start, int goal, double berth, double pad);
std::vector<float> estimate(const Airspace& air, const std::vector<double>& need, int goal, bool stealth, double speed, double exposure);

struct Flight {
    int start = -1;                                  // the voxel it starts from
    std::vector<int> moves;
    bool found = false;
    double cost = kInf, time = kInf, seen = kInf;    // seconds
    double berth = 0.0;
    long nodes = 0;
    double runtime_ms = 0.0;
    long most_queued = 0;                            // entries in the queue at its longest
};
Flight search(const Airspace& air, int start, int goal, bool stealth, double berth, const Moves& mv, const Params& p = {}, bool guided = true);
// With the widest of p.berth, 2, 1 and 0 metres that has a way through.
Flight plan_flight(const Airspace& air, int start, int goal, bool stealth, const Moves& mv, const Params& p = {});

struct Track {
    std::vector<double> t, pos;                      // seconds; x, y, height
    double time = 0.0;
};
Track track(const Airspace& air, const Flight& f, const Moves& mv, double dt = 0.1);
// Today's route as a drone within the limits would fly it: a B-spline through its voxels at the quickest speeds.
Track flown(const Airspace& air, const std::vector<int>& voxels, double dt = 0.1, const Params& p = {});
double sight(const Airspace& air, const Track& tr);  // seconds with a clear line from some tower

struct FlightJob {
    int start, goal;
    bool stealth;
};
std::vector<Flight> batch(const Airspace& air, const std::vector<FlightJob>& jobs, const Moves& mv, const Params& p, bool guided, int threads);

// ---------------------------------------------------------------- Bruce
struct Legs {                                        // [heading * cells + cell]: kInf where there is no leg
    std::vector<double> first, second, side;
};
Legs make_legs(const Map& m);
double side_factor(double s, const Params& p = {});
struct Corner { double seconds, radius, speed; };
Corner corner(int a, int b, double shorter, double v0, double v1, const Params& p = {});

struct Part { double length, cap, x, y, head, bend, v0, v1, seconds; };
struct Drive {
    bool found = false;
    int start = -1;
    std::vector<int> legs;                           // headings
    double cost = kInf, time = kInf;
    int steep = 0;
    long nodes = 0;
    double runtime_ms = 0.0;
    std::vector<Part> parts;
};
Drive plan_drive(const Map& m, const Legs& legs, int start, int goal, const Params& p = {}, bool guided = true);
Drive drive_legs(const Map& m, const Legs& legs, int start, const std::vector<int>& hs, const Params& p = {});
Drive driven(const Map& m, const Legs& legs, const std::vector<int>& path, const Params& p = {});
std::vector<double> drive_track(const Drive& d, double dt = 0.1, const Params& p = {});   // x, y, heading, speed, turning rate

// `limits-digest`: flights and drives of a map's preset paths (all of them, or the ones named), to the last bit.
std::string digest_text(const Map& m, const std::vector<int>& flights = {2, 19});

}  // namespace limits
}  // namespace robotnav
