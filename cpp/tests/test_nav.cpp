// Unit tests for flying without GPS (ctest). The bit-for-bit comparison with the Python reference is tests/test_nav.py.
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "robotnav/nav.hpp"
#include "robotnav/radar.hpp"

using namespace robotnav;
using namespace robotnav::nav;

namespace {

int g_checks = 0, g_failures = 0;

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++g_checks;                                                                       \
        if (!(cond)) {                                                                    \
            ++g_failures;                                                                 \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                                 \
    } while (0)

Ground slope(int rows, int cols, double gx, double gy) {
    Ground g;
    g.rows = rows;
    g.cols = cols;
    g.cover.assign(static_cast<std::size_t>(rows) * cols, OPEN);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) g.surf.push_back(gx * c + gy * r);
    g.top = g.surf;
    return g;
}

Plan straight(double seconds, double h) {
    Plan p;
    p.total = seconds;
    for (int i = 0; i <= static_cast<int>(std::lround(seconds / 0.1)); ++i)
        p.at.insert(p.at.end(), {20.0 + 4.0 * (i * 0.1), 20.0 + 3.0 * (i * 0.1), h});
    return p;
}

double rms_off(const Run& r, int from) {
    double s = 0.0;
    for (int i = from; i < r.steps; ++i) s += std::pow(r.est[3 * i] - r.truth[3 * i], 2) + std::pow(r.est[3 * i + 1] - r.truth[3 * i + 1], 2);
    return s / (r.steps - from);
}

void test_arithmetic() {                             // this file's fast copies are the radar's, bit for bit
    for (int i = 0; i < 20000; ++i) {
        const double x = -690.0 * radar::uniform(3, i) * radar::uniform(4, i);
        CHECK(fast_exp(x) == radar::rexp(x));
    }
    CHECK(fast_exp(-1e9) == radar::rexp(-700.0));
    std::vector<double> z(20000);
    fast_gauss(5, 0, 20000, z.data());
    double m = 0.0, v = 0.0;
    for (int i = 0; i < 10000; ++i) {
        double s, c;
        radar::sincos_turns(radar::uniform(5, 2 * i + 1), s, c);
        const double g = std::sqrt(-2.0 * radar::rlog(1.0 - radar::uniform(5, 2 * i)));
        CHECK(z[2 * i] == g * c && z[2 * i + 1] == g * s);
    }
    for (double q : z) {
        m += q / z.size();
        v += q * q / z.size();
    }
    CHECK(std::fabs(m) < 0.03 && std::fabs(v - 1.0) < 0.04);
    for (double x : {-6.0, -2.0, -0.3, 0.0, 0.7, 1.96, 5.0}) CHECK(std::fabs(phi(x) - 0.5 * std::erfc(-x / std::sqrt(2.0))) < 1e-7);
}

void test_heights() {                                // two triangles a square, exact at the corners, flat past the edge
    Ground g = slope(4, 5, 0.0, 0.0);
    g.surf[1 * 5 + 1] = 3.0;
    CHECK(height_at(g.surf, 4, 5, 1.0, 1.0) == 3.0);
    CHECK(height_at(g.surf, 4, 5, 1.5, 1.0) == 1.5);
    CHECK(height_at(g.surf, 4, 5, 0.5, 1.5) == height_at(g.surf, 4, 5, 1.5, 0.5));
    const Ground s = slope(4, 5, 1.0, 2.0);
    CHECK(std::fabs(height_at(s.surf, 4, 5, 2.25, 1.75) - 5.75) < 1e-12);
    CHECK(height_at(s.surf, 4, 5, -9.0, 0.0) == 0.0);
}

void test_map_error() {                              // its size, how far it reaches, none on water
    Ground g = slope(200, 200, 0.0, 0.0);
    g.cover[777] = WATER;
    const std::vector<double> e = map_error(g, 9, 0.25, 4.0);
    double v = 0.0, one = 0.0, diag = 0.0;
    for (int r = 0; r < 199; ++r)
        for (int c = 0; c < 199; ++c) {
            v += e[r * 200 + c] * e[r * 200 + c];
            one += e[r * 200 + c] * e[r * 200 + c + 1];
            diag += e[r * 200 + c] * e[(r + 1) * 200 + c + 1];
        }
    CHECK(std::fabs(std::sqrt(v / (199 * 199)) - 0.25) < 0.015);
    CHECK(std::fabs(one / v - std::exp(-0.25)) < 0.02);
    CHECK(std::fabs(diag / v - std::exp(-0.5)) < 0.03);
    CHECK(e[777] == 0.0);
}

void test_particles_are_the_kalman_answer_on_a_slope() {
    const Ground g = slope(140, 160, 0.25, 0.1);
    const Plan plan = straight(20.0, 80.0);
    Params p;
    p.map = p.map_assumed = p.outlier = 0.0;
    p.alarm = 1e9;
    Options o;
    o.stop = o.land = false;
    double pf = 0.0, kf = 0.0, cp = 0.0, ck = 0.0;
    for (int k = 0; k < 40; ++k) {
        const Run a = navigate(g, plan, radar::look_seed(6, k), MODES[2], p, o), b = navigate(g, plan, radar::look_seed(6, k), MODES[4], p, o);
        pf += rms_off(a, 50);
        kf += rms_off(b, 50);
        for (int i = 50; i < a.steps; ++i) {
            cp += a.cov[3 * i] + a.cov[3 * i + 2];
            ck += b.cov[3 * i] + b.cov[3 * i + 2];
        }
    }
    CHECK(std::fabs(std::sqrt(pf / kf) - 1.0) < 0.05);
    CHECK(std::fabs(std::sqrt(cp / ck) - 1.0) < 0.05);
}

void test_same_key_same_flight() {                   // on any number of threads, and with the dots on or off
    const Ground g = slope(140, 160, 0.25, 0.1);
    const Plan plan = straight(8.0, 80.0);
    std::vector<Job> jobs;
    for (int k = 0; k < 12; ++k) jobs.push_back({&plan, radar::look_seed(8, k), k % 6, {}, {}});
    const std::vector<Run> a = batch(g, jobs, 1), b = batch(g, jobs, 4);
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        CHECK(a[i].truth == b[i].truth && a[i].est == b[i].est && a[i].r95 == b[i].r95 && a[i].error == b[i].error);
        Options o;
        o.dots = 50;
        const Run c = navigate(g, plan, jobs[i].key, MODES[jobs[i].mode], {}, o);
        CHECK(c.est == a[i].est);
        CHECK(static_cast<int>(c.dot.size()) == (MODES[jobs[i].mode].particles ? 150 * c.steps : 0));
    }
    CHECK(a[0].truth != a[6].truth);
}

void test_endings() {
    Ground g = slope(60, 60, 0.0, 0.0);
    const Plan plan = straight(6.0, 10.0);
    Run r = navigate(g, plan, 1, MODES[3]);
    CHECK(r.end == LANDED && r.error < 3.0 && std::fabs(r.truth[3 * (r.steps - 1) + 2]) < 1e-9);
    g.top.assign(g.top.size(), 0.0);
    for (int i = 0; i < 60; ++i) g.top[i * 60 + 35] = 12.0;          // a wall across the way
    r = navigate(g, plan, 1, MODES[3]);
    CHECK(r.end == TOUCHED && r.seconds > 2.0 && r.seconds < 6.0);
    Options o;
    o.off_x = 30.0;                                   // it starts beyond the edge
    r = navigate(slope(60, 60, 0.0, 0.0), plan, 1, MODES[0], {}, o);
    CHECK(r.end == LEFT && r.seconds < 0.05);
}

void test_waking_up_lost() {                         // over plain hills: it finds itself, then flies its own route home
    const int n = 96;
    Airspace air;
    air.L = 8;
    air.R = air.C = n;
    Ground g = slope(n, n, 0.0, 0.0);
    for (int i = 0; i < n * n; ++i) g.surf[i] = 3.0 + 2.0 * std::sin(0.21 * (i % n)) * std::cos(0.13 * (i / n)) + std::sin(0.05 * (i % n) + 0.31 * (i / n));
    g.top = air.top = g.surf;
    for (int k = 0; k < air.L; ++k) {
        air.alt.push_back(3.0 * (k + 1));
        for (int i = 0; i < n * n; ++i) air.free.push_back(air.alt[k] >= g.top[i] + 2.0);
    }
    air.seen.assign(air.free.size(), 0);
    CHECK(clear_level(air) == 2);
    const int start = 20 * n + 25, goal = 70 * n + 66;
    std::vector<Lost> jobs;
    for (int k = 0; k < 12; ++k) jobs.push_back({start, goal, radar::look_seed(21, k), true});
    Options o;
    o.early = 50;
    o.dots = 20;
    const std::vector<Run> a = wake_batch(g, air, jobs, {}, o, 1), b = wake_batch(g, air, jobs, {}, o, 4);
    int down = 0;
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        const Run& r = a[i];
        CHECK(r.truth == b[i].truth && r.est == b[i].est && r.voxels == b[i].voxels);
        CHECK(r.truth[0] == 25.0 && r.truth[1] == 20.0);
        CHECK(std::fabs(r.est[0] - 25.0) < 33.0 && std::fabs(r.est[1] - 20.0) < 33.0);
        if (r.found < 0) continue;
        CHECK(static_cast<int>(r.early_dot.size()) == 150 * (r.found + 1) && static_cast<int>(r.dot.size()) == 60 * (r.steps - r.found - 1));
        for (int q = r.found - 30; q <= r.found; ++q) CHECK(r.state[q] == OK);       // OK for three seconds
        CHECK(r.voxels.back() % (n * n) == goal);
        down += r.end == LANDED && r.error < 2.0;
    }
    CHECK(down >= 11);
}

}  // namespace

int main() {
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"arithmetic", test_arithmetic},
        {"heights", test_heights},
        {"the map's error", test_map_error},
        {"particles against the Kalman filter", test_particles_are_the_kalman_answer_on_a_slope},
        {"same key, same flight", test_same_key_same_flight},
        {"how a flight ends", test_endings},
        {"waking up lost", test_waking_up_lost},
    };
    for (const auto& [name, run] : tests) {
        const int before = g_failures;
        run();
        std::printf("%-42s %s\n", name, g_failures == before ? "ok" : "FAILED");
    }
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
