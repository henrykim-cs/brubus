// Unit tests for motion limits (ctest). The bit-for-bit comparison with the Python reference is tests/test_limits.py
// and cpp/tests/limits.digest.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "robotnav/limits.hpp"

using namespace robotnav;
using namespace robotnav::limits;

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

Map flat_map(int rows, int cols) {
    Map m;
    m.theme = "test";
    m.rows = rows;
    m.cols = cols;
    m.height.assign(static_cast<std::size_t>(rows) * cols, 0.0);
    m.surface.assign(m.height.size(), 0);
    m.obstacle.assign(m.height.size(), OPEN);
    m.surface_cost = {1.0};
    return m;
}

// Every move, by the millisecond: within the limits, and it ends on its cell, level and velocity.
void test_moves() {
    const Moves& mv = standard_moves();
    const Params p;
    CHECK(mv.rows.size() == 2098 && mv.vel.size() == 33);
    double acc = 0.0, over = 0.0, climb = 0.0, miss = 0.0;
    for (const limits::Move& m : mv.rows) {
        const double T = m.n / 100.0;
        const auto &v0 = mv.vel[m.from], &v1 = mv.vel[m.to];
        const double d[2] = {double(m.dx), double(m.dy)};
        double a0[2], a1[2];
        for (int q = 0; q < 2; ++q) {
            a0[q] = 6 * d[q] / (T * T) - (4 * v0[q] + 2 * v1[q]) / T;
            a1[q] = -6 * d[q] / (T * T) + (2 * v0[q] + 4 * v1[q]) / T;
            miss = std::max(miss, std::fabs(v0[q] * T + a0[q] * T * T / 2 + (a1[q] - a0[q]) * T * T / 6 - d[q]));
            miss = std::max(miss, std::fabs(v0[q] + (a0[q] + a1[q]) * T / 2 - v1[q]));
        }
        const double cap = m.from > 16 || m.to > 16 ? p.speed : p.slow;
        for (int i = 0; i <= m.n * 10; ++i) {
            const double t = i / 1000.0;
            double v[2], a[2], h, up;
            for (int q = 0; q < 2; ++q) {
                a[q] = a0[q] + (a1[q] - a0[q]) * t / T;
                v[q] = v0[q] + a0[q] * t + (a1[q] - a0[q]) * t * t / (2 * T);
            }
            rise(t, T, m.dk, mv.climb, h, up);
            acc = std::max(acc, std::sqrt(a[0] * a[0] + a[1] * a[1]));
            over = std::max(over, std::sqrt(v[0] * v[0] + v[1] * v[1]) / cap);
            climb = std::max(climb, std::fabs(up));
        }
    }
    CHECK(acc <= p.accel + 1e-6);
    CHECK(over <= 1.01 + 1e-9);
    CHECK(climb <= p.climb + 1e-9);
    CHECK(miss < 1e-9);
}

void test_symmetry() {
    using Key = std::tuple<int, int, int, int, int, int>;
    std::set<Key> all, turned, mirrored;
    auto turn = [](int m) { return m ? (m - 1) / 16 * 16 + ((m - 1) % 16 + 4) % 16 + 1 : 0; };
    auto flip = [](int m) { return m ? (m - 1) / 16 * 16 + (16 - (m - 1) % 16) % 16 + 1 : 0; };
    for (const limits::Move& m : standard_moves().rows) {
        all.insert({m.from, m.to, m.dk, m.dx, m.dy, m.n});
        turned.insert({turn(m.from), turn(m.to), m.dk, -m.dy, m.dx, m.n});
        mirrored.insert({flip(m.from), flip(m.to), -m.dk, m.dx, -m.dy, m.n});
    }
    CHECK(all == turned);
    CHECK(all == mirrored);
}

void test_flat_ground() {
    const Map m = flat_map(41, 70);
    const Airspace air = make_airspace(m, {});
    for (const int d : {10, 21, 40, 60}) {           // nothing could do better than d/5 + 1.25 s
        const limits::Flight f = search(air, m.at(6, 4), m.at(6, 4 + d), false, 2.5, standard_moves());
        CHECK(f.found && f.time >= d / 5.0 + 1.25 - 1e-9 && f.time <= d / 5.0 + 1.25 + 0.35);
    }
    const Legs legs = make_legs(m);
    for (int h = 0; h < 16; ++h) {                   // Bruce: his way's length, and a second to pull away and brake
        const Drive d = plan_drive(m, legs, m.at(20, 30), m.at(20 + 9 * HEADING_Y[h], 30 + 9 * HEADING_X[h]));
        CHECK(d.found && std::fabs(d.time - (9 * heading_length(h) + 1.0)) < 1e-9);
    }
}

// A wall higher than every level, with a narrow gap close by and a wide one further off.
void test_gaps() {
    Map m = flat_map(40, 24);
    for (int r = 0; r < 40; ++r)
        if (!(r >= 8 && r < 11) && !(r >= 25 && r < 32)) m.height[m.at(r, 12)] = 60.0;
    const Airspace air = make_airspace(m, {});
    for (const double berth : {2.5, 0.0}) {
        const limits::Flight f = search(air, m.at(9, 4), m.at(9, 20), false, berth, standard_moves());
        CHECK(f.found);
        const Track t = track(air, f, standard_moves(), 0.01);
        double off = 1e9, y = 0.0;
        for (std::size_t i = 0; i < t.t.size(); ++i)
            if (std::fabs(t.pos[3 * i] - 12) < off) off = std::fabs(t.pos[3 * i] - 12), y = t.pos[3 * i + 1];
        CHECK(berth > 0.0 ? y >= 25 && y <= 31 : y >= 8 && y <= 10);
    }
    // the wall without a gap: no way, and it says so
    for (int r = 0; r < 40; ++r) m.height[m.at(r, 12)] = 60.0;
    const Airspace shut = make_airspace(m, {});
    const limits::Flight f = plan_flight(shut, m.at(9, 4), m.at(9, 20), true, standard_moves());
    CHECK(!f.found && f.moves.empty() && f.berth == 0.0);
    CHECK(track(shut, f, standard_moves()).pos.empty());
}

// On rough ground with towers: the estimates cost neither vehicle its best route, and threads change nothing.
void test_estimates_and_threads() {
    Map m = flat_map(30, 30);
    for (int r = 0; r < 30; ++r)
        for (int c = 0; c < 30; ++c) m.height[m.at(r, c)] = ((r * 7 + c * 3) % 11) * 0.15 + (r > 12 && r < 17 && c > 6 && c < 25 ? 7.0 : 0.0);
    const Airspace air = make_airspace(m, {{8, 15}, {21, 9}});
    std::vector<FlightJob> jobs;
    for (const int c : {4, 12, 22})
        for (const bool stealth : {true, false}) jobs.push_back({m.at(4, c), m.at(25, 26 - c), stealth});
    Params p;
    p.berth = 1.0;
    const std::vector<limits::Flight> one = batch(air, jobs, standard_moves(), p, true, 1), many = batch(air, jobs, standard_moves(), p, true, 4),
                                      all = batch(air, jobs, standard_moves(), p, false, 4);
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        CHECK(one[i].found && one[i].moves == many[i].moves && one[i].cost == many[i].cost && one[i].nodes == many[i].nodes);
        CHECK(one[i].cost == all[i].cost && one[i].nodes < all[i].nodes);
    }
    const Legs legs = make_legs(m);
    const Drive a = plan_drive(m, legs, m.at(3, 3), m.at(26, 25)), b = plan_drive(m, legs, m.at(3, 3), m.at(26, 25), {}, false);
    CHECK(a.found && a.cost == b.cost && a.nodes < b.nodes);
}

}  // namespace

int main() {
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"every move by the millisecond", test_moves},
        {"the moves turned and mirrored", test_symmetry},
        {"over flat ground", test_flat_ground},
        {"the wide gap, the narrow one, and none", test_gaps},
        {"the estimates, and threads", test_estimates_and_threads},
    };
    for (const auto& [name, run] : tests) {
        const int before = g_failures;
        run();
        std::printf("%-42s %s\n", name, g_failures == before ? "ok" : "FAILED");
    }
    std::printf("%d checks, %d failed\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
