// Unit tests for the towers' radar (ctest). The bit-for-bit comparison with the Python reference is tests/test_radar.py.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "robotnav/radar.hpp"

using namespace robotnav;
using namespace robotnav::radar;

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

const double PI = 3.141592653589793;
const double DR = 299792458.0 / (2.0 * 200e6);
const double DV = 299792458.0 / 24.125e9 / (2.0 * 128 * 200e-6);
const double TS = std::sin(20.0 * PI / 180.0), TC = std::cos(20.0 * PI / 180.0);

// a mover r metres out on panel 0's axis (north, 20 degrees down), on a range bin, going away at `bin` speed bins
Mover on_axis(double r, int bin) {
    const double v = bin * DV;
    return {0.0, -r * TS, r * TC, 0.0, -v * TS, v * TC};
}

void test_arithmetic() {
    for (double x : {1e-300, 1e-9, 0.3, 0.7071, 1.0, 2.5, 1e6, 1e300}) CHECK(std::fabs(rlog(x) - std::log(x)) <= 2e-16 * std::fabs(std::log(x)) + 1e-300);
    for (double x : {-700.0, -20.0, -1.0, -1e-9, 0.0, 0.5, 3.0, 50.0}) CHECK(std::fabs(rexp(x) / std::exp(x) - 1.0) < 4e-16 + 2e-16 * std::fabs(x));   // k ln 2 is taken off in one step
    for (double t = -3.0; t <= 3.0; t += 0.0137) {
        double s, c;
        sincos_turns(t, s, c);
        CHECK(std::fabs(s - std::sin(2 * PI * t)) < 4e-15 && std::fabs(c - std::cos(2 * PI * t)) < 4e-15);
    }
    for (double x : {-1e6, -3.0, -1.0, -0.2, 0.0, 0.4, 1.0, 7.0}) CHECK(std::fabs(ratan(x) - std::atan(x)) < 4e-16);
    for (double y : {-2.0, 0.0, 1.5})
        for (double x : {-1.0, 0.0, 3.0}) CHECK(std::fabs(ratan2(y, x) - std::atan2(y, x)) < 8e-16);
}

void test_random_numbers() {
    // SplitMix64's first output for state 0 (the generator's published test value), and uniform's range
    CHECK(mix64(0x9E3779B97F4A7C15ULL) == 0xE220A8397B1DCDAFULL);
    double lo = 1, hi = 0, sum = 0;
    for (int k = 0; k < 100000; ++k) {
        const double u = uniform(42, k);
        lo = std::min(lo, u);
        hi = std::max(hi, u);
        sum += u;
    }
    CHECK(lo >= 0.0 && hi < 1.0 && std::fabs(sum / 100000 - 0.5) < 0.005);
    CHECK(look_seed(1, 0) != look_seed(1, 1) && look_seed(1, 0) != look_seed(2, 0));
}

void test_noise_false_alarms() {
    // noise only: about 0.1 detections a look (pfa 2.7e-6 over 45,720 cells, grouped into peaks)
    std::vector<Job> jobs(3000);
    for (int i = 0; i < 3000; ++i) jobs[i].key = look_seed(7, i);
    const auto res = batch(Tower(), jobs);
    double dets = 0, hits = 0;
    for (const auto& lk : res) {
        dets += lk.dets.size();
        hits += lk.hits;
    }
    std::printf("  noise: %.4f detections, %.3e of cells over threshold\n", dets / 3000, hits / 3000 / 45720);
    CHECK(dets / 3000 > 0.08 && dets / 3000 < 0.13);
    CHECK(hits / 3000 / 45720 > 2.3e-6 && hits / 3000 / 45720 < 3.6e-6);
}

void test_a_mover_is_measured() {
    // a mover at 5 m, between bins: found in its cell, its range and speed within half a bin, bearing straight ahead
    int found = 0;
    for (int i = 0; i < 200; ++i) {
        Mover m = on_axis(5.0 + 0.3 * DR, 20);
        const Look lk = look(Tower(), {m}, look_seed(11, i), {}, {0});
        for (const auto& d : lk.dets) {
            if (std::abs(d.rbin - 7) > 1 || d.dbin != 20) continue;
            ++found;
            CHECK(std::fabs(d.range - (5.0 + 0.3 * DR)) < 0.5 * DR);
            CHECK(std::fabs(d.speed - 20 * DV) < 0.5 * DV);
            CHECK(std::fabs(d.bearing) < 0.1);
            CHECK(d.panel == 0 && d.beam == 0);
        }
    }
    CHECK(found >= 190);
}

void test_two_movers_apart() {
    // two movers at the same range, twelve speed bins apart: two detections
    int both = 0;
    for (int i = 0; i < 100; ++i) {
        const Look lk = look(Tower(), {on_axis(6 * DR, 8), on_axis(6 * DR, 20)}, look_seed(13, i), {}, {0});
        int a = 0, b = 0;
        for (const auto& d : lk.dets) {
            a += d.rbin == 6 && d.dbin == 8;
            b += d.rbin == 6 && d.dbin == 20;
        }
        both += a == 1 && b == 1;
    }
    CHECK(both >= 90);
}

void test_canceller() {
    // a strong still reflector: the canceller removes it, and without it the zero-speed line lights up
    const Tower t(0, 0, 0, {{0.0, -2.0, 8.0, 5.0, 0.1}});
    long with = 0, without = 0;
    for (int i = 0; i < 20; ++i) {
        with += look(t, {}, look_seed(17, i), {}, {0}).dets.size();
        without += look(t, {}, look_seed(17, i), {}, {0}, false, false).dets.size();
    }
    CHECK(with <= 6);
    CHECK(without >= 20);
}

void test_same_key_same_look() {
    const std::vector<Mover> ms = {on_axis(7.0, 12), on_axis(11.0, -30)};
    const Weather storm{25.0, 11.0};
    const Look a = look(Tower(), ms, 99, storm), b = look(Tower(), ms, 99, storm);
    CHECK(a.dets.size() == b.dets.size());
    for (std::size_t i = 0; i < a.dets.size() && i < b.dets.size(); ++i)
        CHECK(a.dets[i].x == b.dets[i].x && a.dets[i].power == b.dets[i].power);
    const Look c = look(Tower(), ms, 100, storm);
    CHECK(c.dets.size() != a.dets.size() || (c.dets.size() && c.dets[0].power != a.dets[0].power));
}

void test_batch_is_look() {
    std::vector<Job> jobs(40);
    for (int i = 0; i < 40; ++i) {
        jobs[i].key = look_seed(5, i);
        jobs[i].movers = {on_axis(4.0 + 0.2 * i, i - 20)};
    }
    const auto res = batch(Tower(), jobs, 4);
    for (int i = 0; i < 40; ++i) {
        const Look one = look(Tower(), jobs[i].movers, jobs[i].key);
        CHECK(one.dets.size() == res[i].dets.size() && one.hits == res[i].hits);
        for (std::size_t q = 0; q < one.dets.size() && q < res[i].dets.size(); ++q) CHECK(one.dets[q].z == res[i].dets[q].z);
    }
}

void test_rain_spread() {
    const double s = rain_sigma(11.0);
    CHECK(s > 3.0 && s < 3.3);           // Storm's computed spread (robotnav.radar.rain_spread: 3.14 m/s)
    CHECK(rain_sigma(0.0) > 0.5);        // the fall speed across the beam's height, even without wind
}

}  // namespace

int main() {
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"arithmetic", test_arithmetic},
        {"random numbers", test_random_numbers},
        {"noise false alarms", test_noise_false_alarms},
        {"a mover is measured", test_a_mover_is_measured},
        {"two movers apart", test_two_movers_apart},
        {"zero-speed canceller", test_canceller},
        {"same key, same look", test_same_key_same_look},
        {"batch equals look", test_batch_is_look},
        {"rain spread", test_rain_spread},
    };
    for (const auto& [name, run] : tests) {
        const int before = g_failures;
        run();
        std::printf("%-42s %s\n", name, g_failures == before ? "ok" : "FAILED");
    }
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
