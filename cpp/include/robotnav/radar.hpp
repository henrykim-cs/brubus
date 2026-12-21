// Towers as radars: a simulated 24 GHz FMCW radar on each watchtower, from raw echoes to a list of detections.
// A C++ port of robotnav.radar (the reference, and the place the chain is explained): the same operations in the same
// order, with the same SplitMix64 streams and the same sin, cos, log, exp and atan built from + - * / and sqrt, so a
// look gives the same echoes, maps and detections as the Python, here, in the Python module and in the browser.
//
// One look of one tower: four panels of 90 degrees, each 128 chirps of 32 samples into four azimuth beams; movers,
// static clutter, receiver noise and rain; window, range FFT, zero-speed canceller, window, Doppler FFT; CA-CFAR along
// Doppler; peak grouping; range and speed interpolation, bearing from the four columns, elevation from the two rows.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "robotnav/airspace.hpp"
#include "robotnav/map.hpp"

namespace robotnav {
namespace radar {

constexpr int NS = 32, NC = 128, RMIN = 2, NB = 3, MAXMOVERS = 64;
constexpr int GUARD = 2, TRAIN = 8, NTRAIN = 2 * TRAIN;

struct Params {                       // robotnav.radar.RADAR
    double fc = 24.125e9, bw = 200e6, tc = 200e-6, tilt_deg = 20.0;
    double alpha = 1.64214763354207;  // the CFAR's scale for pfa 2.7e-6 (robotnav.radar.cfar_alpha; tests compare)
    double snr10 = 63.0, rcs = 0.1, tree = 1.0, rock = 0.5, gamma = 0.03, gamma_water = 0.001;
    int rain_sectors = 2;
    double rain_fall = 7.0, el_span = 1.0, eye = 6.0;
};

// arithmetic that rounds the same everywhere (robotnav.radar's rlog, sincos_turns, rexp, ratan, ratan2)
double rlog(double x);
void sincos_turns(double t, double& s, double& c);
double rexp(double x);
double ratan(double x);
double ratan2(double y, double x);

// SplitMix64: mix64 is its finaliser; uniform(key, k) the k-th number of the stream keyed `key`, in [0, 1)
std::uint64_t mix64(std::uint64_t z);
double uniform(std::uint64_t key, std::uint64_t k);
std::uint64_t look_seed(std::uint64_t seed, std::uint64_t number);

struct Mover {                        // from the eye (x east, y up, z south), velocity alike; rcs <= 0: the default
    double dx, dy, dz, vx, vy, vz, rcs = 0.0;
};
struct Scatterer {                    // static clutter: where, its cross-section, its fixed phase (turns)
    double dx, dy, dz, rcs, phase;
};

struct Tower {
    double x = 0, y = 0, z = 0;
    std::vector<Scatterer> scatterers;
    std::vector<double> clr, cli;     // the clutter each panel's beams see, per sample: [panel][beam][sample]
    Tower() : clr(4 * NB * NS, 0.0), cli(4 * NB * NS, 0.0) {}
    Tower(double x, double y, double z, std::vector<Scatterer> scatterers);
};

// The static scatterers tower n of a map sees (robotnav.radar.clutter_of), and the tower made from them.
std::vector<Scatterer> clutter_of(const Map& m, const Airspace& air, int n, std::uint64_t seed = 0);
Tower tower_of(const Map& m, const Airspace& air, int n);

struct Weather {
    double rain = 0.0, wind = 0.0;    // mm/h, m/s
    double sigma = -1.0;              // the rain's spread of radial speeds (m/s); < 0: worked out (rain_spread)
};

struct Detection {
    int panel, rbin, dbin, beam;
    double power, thr, snr, range, speed, psa, pse, bearing, rho, elev, x, y, z;
};

struct Look {
    std::vector<Detection> dets;
    long hits = 0;                    // cells over their threshold (the searched ones)
    int probe = -1;                   // whether the probe cell (if asked) was over its threshold
    std::vector<double> power, thr;   // with keep: [panel index][beam][range bin][Doppler bin]
};

struct Probe {
    int panel = -1, beam = 0, rbin = 0, dbin = 0;   // beam index (0, 1, 2 for beams 0, 1, 3), Doppler bin in FFT order
};

// One look. panels: which of the four to process (in this order).
Look look(const Tower& tower, const std::vector<Mover>& movers, std::uint64_t key, const Weather& w = {},
          const std::vector<int>& panels = {0, 1, 2, 3}, bool keep = false, bool cancel = true, Probe probe = {});

struct Job {
    std::vector<Mover> movers;
    std::uint64_t key;
    Weather weather;
    std::vector<int> panels = {0, 1, 2, 3};
    bool cancel = true;
    Probe probe;
};
// Many looks of one tower on a thread pool (threads < 1: as many as the machine runs), results in job order.
std::vector<Look> batch(const Tower& tower, const std::vector<Job>& jobs, int threads = 0);

// Every tower of a map (where place_towers puts them) and a few looks of each, calm and in the Storm, down to the
// last bit: the clutter, every map's hash and every detection. cpp/tests/radar.digest keeps it; ctest compares this
// build with it, cpp/wasm/test.mjs the WebAssembly build, and tests/test_radar.py the Python reference.
std::string digest_text(const Map& m);
// the movers of a digest look (from the eye): three, 3 to 18 m out, anywhere around, up to 5 m/s
std::vector<Mover> digest_movers(std::uint64_t key);

// what the reference exposes for its study and tests
double rain_sigma(double wind);       // rain_spread(wind)["total"]
double gain();                        // peak SNR over one receiver sample's
const Params& params();
void set_params(const Params& p);     // (the calibration runs; not thread-safe while looks run)

}  // namespace radar
}  // namespace robotnav
