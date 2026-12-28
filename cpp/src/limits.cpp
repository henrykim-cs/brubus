#include "robotnav/limits.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <tuple>

#include "robotnav/planners.hpp"
#include "robotnav/radar.hpp"
#include "robotnav/thread_pool.hpp"

namespace robotnav {
namespace limits {

const int HEADING_X[16] = {1, 2, 1, 1, 0, -1, -1, -2, -1, -2, -1, -1, 0, 1, 1, 2};
const int HEADING_Y[16] = {0, 1, 1, 2, 1, 2, 1, 1, 0, -1, -1, -2, -1, -2, -1, -1};

namespace {
constexpr double A_HALF = 0.07379180882521663;       // atan(1/2) in turns
constexpr double TWO_PI = 6.283185307179586;
constexpr double SHRINK = 0.97;                      // the estimate's lengths
constexpr int STEP = 2;                              // a move is checked every two hundredths of a second
constexpr float INF = std::numeric_limits<float>::infinity();

struct Angles {
    double len[16], turns[16], turn[16][16], half_tan[16][16];
    Angles() {
        const double in[4] = {0.0, A_HALF, 0.125, 0.25 - A_HALF};
        for (int h = 0; h < 16; ++h) {
            len[h] = std::sqrt(static_cast<double>(HEADING_X[h] * HEADING_X[h] + HEADING_Y[h] * HEADING_Y[h]));
            turns[h] = (h / 4) / 4.0 + in[h % 4];
        }
        for (int a = 0; a < 16; ++a)
            for (int b = 0; b < 16; ++b) {
                const double d = turns[b] - turns[a];
                turn[a][b] = d <= -0.5 ? d + 1.0 : d > 0.5 ? d - 1.0 : d;
                const int cross = HEADING_X[a] * HEADING_Y[b] - HEADING_Y[a] * HEADING_X[b];
                const int dot = HEADING_X[a] * HEADING_X[b] + HEADING_Y[a] * HEADING_Y[b];
                half_tan[a][b] = cross ? std::abs(cross) / (len[a] * len[b] + dot) : dot > 0 ? 0.0 : kInf;
            }
    }
};
const Angles& angles() {
    static const Angles a;
    return a;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// The accelerations at both ends of the cubic: ax0, ay0, ax1, ay1.
std::array<double, 4> ends_accel(double dx, double dy, const std::array<double, 2>& v0, const std::array<double, 2>& v1, double T) {
    return {6.0 * dx / (T * T) - (4.0 * v0[0] + 2.0 * v1[0]) / T, 6.0 * dy / (T * T) - (4.0 * v0[1] + 2.0 * v1[1]) / T,
            -6.0 * dx / (T * T) + (2.0 * v0[0] + 4.0 * v1[0]) / T, -6.0 * dy / (T * T) + (2.0 * v0[1] + 4.0 * v1[1]) / T};
}
int cell_of(double x) { return static_cast<int>(std::floor(x)); }

const short MOVE_TABLE[][6] = {
#include "limits_moves.inc"
};
}  // namespace

double heading_length(int h) { return angles().len[h]; }
double heading_turns(int h) { return angles().turns[h]; }

// ---------------------------------------------------------------- the drone's moves
void rise(double t, double T, int dk, double a, double& h, double& v) {
    h = v = 0.0;
    if (!dk) return;
    const double d = AIR.dz;
    const double top = (a * T - std::sqrt(std::max(a * a * T * T - 4.0 * a * d, 0.0))) / 2.0;
    const double ta = top / a, left = T - t;
    h = dk * (t < ta ? 0.5 * a * t * t : left < ta ? d - 0.5 * a * left * left : 0.5 * a * ta * ta + top * (t - ta));
    v = dk * (t < ta ? a * t : left < ta ? a * left : top);
}

Moves make_moves(std::vector<Move> rows, std::vector<std::array<double, 2>> vel, double speed, double climb) {
    Moves mv;
    mv.rows = std::move(rows);
    mv.vel = std::move(vel);
    mv.speed = speed;
    mv.climb = climb;
    mv.first.assign(mv.vel.size() + 1, 0);
    for (const Move& m : mv.rows) ++mv.first[static_cast<std::size_t>(m.from) + 1];
    for (std::size_t m = 1; m < mv.first.size(); ++m) mv.first[m] += mv.first[m - 1];
    for (const Move& m : mv.rows) {
        const double T = m.n / 100.0;
        const auto &v0 = mv.vel[m.from], &v1 = mv.vel[m.to];
        const auto [ax0, ay0, ax1, ay1] = ends_accel(m.dx, m.dy, v0, v1, T);
        std::map<std::pair<int, int>, double> low;
        std::map<std::tuple<int, int, int>, int> close;
        int was = 0;
        for (int i = std::min(STEP, m.n);; i = std::min(i + STEP, m.n)) {
            const double t = i / 100.0;
            double x = v0[0] * t + ax0 * t * t / 2.0 + (ax1 - ax0) * t * t * t / (6.0 * T);
            double y = v0[1] * t + ay0 * t * t / 2.0 + (ay1 - ay0) * t * t * t / (6.0 * T);
            double h, up;
            rise(t, T, m.dk, mv.climb, h, up);
            if (i == m.n) {
                x = m.dx;
                y = m.dy;
                h = m.dk * AIR.dz;
            }
            // a point on the line between two cells is over both
            const int c0 = cell_of(x + 0.5 - 1e-9), c1 = cell_of(x + 0.5 + 1e-9), r0 = cell_of(y + 0.5 - 1e-9), r1 = cell_of(y + 0.5 + 1e-9);
            for (int r = r0; r <= r1; ++r)
                for (int c = c0; c <= c1; ++c) {
                    const auto at = low.try_emplace({r, c}, h).first;
                    at->second = std::min(at->second, h);
                }
            close[{2.0 * std::fabs(h) >= AIR.dz ? m.dk : 0, r1, c1}] += i - was;
            was = i;
            if (i == m.n) break;
        }
        std::vector<Under> u;
        std::vector<RowMask> bits;
        for (const auto& [at, h] : low) {
            u.push_back({at.first, at.second, h});
            if (bits.empty() || bits.back().r != at.first) bits.push_back({at.first, at.second, 0});
            bits.back().bits |= std::uint64_t{1} << (at.second - bits.back().c);
        }
        std::vector<Near> w;
        for (const auto& [at, n] : close) w.push_back({std::get<0>(at), std::get<1>(at), std::get<2>(at), n});
        mv.under.push_back(std::move(u));
        mv.near.push_back(std::move(w));
        mv.mask.push_back(std::move(bits));
    }
    return mv;
}

const Moves& standard_moves() {
    static const Moves mv = [] {
        const Params p;
        std::vector<Move> rows;
        for (const auto& q : MOVE_TABLE) rows.push_back({q[0], q[1], q[2], q[3], q[4], q[5]});
        std::vector<std::array<double, 2>> vel{{0.0, 0.0}};
        for (const double s : {p.slow, p.speed})
            for (int h = 0; h < 16; ++h) vel.push_back({s * HEADING_X[h] / heading_length(h), s * HEADING_Y[h] / heading_length(h)});
        return make_moves(std::move(rows), std::move(vel), p.speed, p.climb_accel);
    }();
    return mv;
}

// ---------------------------------------------------------------- the drone's search
std::vector<double> room(const Airspace& air, int start, int goal, double berth, double pad) {
    const int R = air.R, C = air.C, m = static_cast<int>(std::floor(berth));
    std::vector<double> need(static_cast<std::size_t>(R) * C), out;
    for (std::size_t i = 0; i < need.size(); ++i) need[i] = air.top[i] + AIR.clear;
    out = need;
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            bool at_pad = false;
            for (const int q : {start, goal}) {
                const int dr = r - q / C, dc = c - q % C;
                at_pad = at_pad || dr * dr + dc * dc <= pad * pad;
            }
            if (at_pad) continue;
            double& o = out[r * C + c];
            for (int dr = -m; dr <= m; ++dr)
                for (int dc = -m; dc <= m; ++dc) {
                    if (!(dr * dr + dc * dc <= berth * berth)) continue;
                    const int a = r + dr, b = c + dc;
                    o = std::max(o, a < 0 || b < 0 || a >= R || b >= C ? kInf : need[a * C + b]);
                }
        }
    return out;
}

std::vector<float> estimate(const Airspace& air, const std::vector<double>& need, int goal, bool stealth, double speed, double exposure) {
    const int L = air.L, R = air.R, C = air.C, RC = R * C;
    struct Step { int dk, dr, dc, du; float w, dear; };
    std::vector<Step> steps;
    for (int dk = -1; dk <= 1; ++dk)
        for (int dr = -2; dr <= 2; ++dr)
            for (int dc = -2; dc <= 2; ++dc) {
                const int far = std::max(std::abs(dr), std::abs(dc));
                if (!(dk || dr || dc) || !(far < 2 || std::abs(dr) + std::abs(dc) == 3)) continue;
                const double w = SHRINK * 100.0 * std::sqrt(static_cast<double>(dr * dr + dc * dc)) / speed;
                steps.push_back({dk, dr, dc, dk * RC + dr * C + dc, static_cast<float>(w), static_cast<float>(w * (1.0 + exposure))});
            }
    std::vector<float> h(static_cast<std::size_t>(L) * RC, INF);
    std::vector<char> free(h.size());
    for (int v = 0; v < L * RC; ++v) free[v] = air.alt[v / RC] >= need[v % RC];
    using Item = std::pair<float, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
    h[goal] = 0.0f;
    heap.push({0.0f, goal});
    while (!heap.empty()) {
        const auto [d, v] = heap.top();
        heap.pop();
        if (d > h[v]) continue;
        const int k = v / RC, r = (v % RC) / C, c = v % C;
        for (const Step& s : steps) {
            if (k + s.dk < 0 || k + s.dk >= L || r + s.dr < 0 || r + s.dr >= R || c + s.dc < 0 || c + s.dc >= C) continue;
            const int u = v + s.du;
            if (!free[u]) continue;
            const float n = d + (stealth && air.seen[u] && air.seen[v] ? s.dear : s.w);   // (rounded before it is compared)
            if (n < h[u]) {
                h[u] = n;
                heap.push({n, u});
            }
        }
    }
    return h;
}

namespace {
struct Entry {
    float f;
    int v;
};

// The queue: the least f first and, of equals, the one queued first. Entries wait in buckets a hundredth of a second
// wide, in the order they came; only the bucket being emptied is kept in order, as a heap. The space of an emptied
// bucket is used again, so the queue stays as small as what is waiting in it.
class Queue {
public:
    void push(float f, int v) {
        ++size_;
        most_ = std::max(most_, size_);
        const int b = static_cast<int>(f);
        if (b <= now_) {
            heap_.push_back({f, tie_++, v});
            std::push_heap(heap_.begin(), heap_.end(), later);
            return;
        }
        if (b >= static_cast<int>(tail_.size())) tail_.resize(static_cast<std::size_t>(b) + 1000, -1), head_.resize(tail_.size(), -1);
        int t = tail_[b];
        if (t < 0 || block(t).n == SLOTS) {
            const int fresh = take();
            if (t < 0) head_[b] = fresh; else block(t).next = fresh;
            tail_[b] = t = fresh;
        }
        Block& q = block(t);
        q.at[q.n++] = {f, v};
    }
    template <class Done>
    bool pop(int& v, const Done& done) {             // entries whose state is already done are dropped on the way
        while (heap_.empty()) {
            if (++now_ >= static_cast<int>(head_.size())) return false;
            tie_ = 0;
            for (int b = head_[now_]; b >= 0;) {
                Block& q = block(b);
                for (int i = 0; i < q.n; ++i)
                    if (!done(q.at[i].v)) heap_.push_back({q.at[i].f, tie_++, q.at[i].v}); else --size_;
                const int next = q.next;
                q.next = spare_;
                spare_ = b;
                b = next;
            }
            head_[now_] = tail_[now_] = -1;
            std::make_heap(heap_.begin(), heap_.end(), later);
        }
        std::pop_heap(heap_.begin(), heap_.end(), later);
        v = heap_.back().v;
        heap_.pop_back();
        --size_;
        return true;
    }
    long most() const { return most_; }

private:
    static constexpr int SLOTS = 63, PAGE = 256;
    struct Block { int n, next; Entry at[SLOTS]; };
    struct Item { float f; unsigned tie; int v; };
    static bool later(const Item& a, const Item& b) { return a.f > b.f || (a.f == b.f && a.tie > b.tie); }
    Block& block(int i) { return pages_[i / PAGE][i % PAGE]; }
    int take() {
        int b = spare_;
        if (b >= 0) spare_ = block(b).next;
        else {
            if (used_ % PAGE == 0) pages_.emplace_back(new Block[PAGE]);
            b = used_++;
        }
        block(b).n = 0;
        block(b).next = -1;
        return b;
    }
    std::vector<std::unique_ptr<Block[]>> pages_;
    std::vector<int> head_, tail_;
    std::vector<Item> heap_;
    unsigned tie_ = 0;
    int now_ = 0, spare_ = -1, used_ = 0;
    long size_ = 0, most_ = 0;
};

// Bits of a map row by row with room all round, so a move's cells are tested a row at a time.
struct Bits {
    static constexpr int EDGE = 16;                  // more than any move reaches
    int wide = 0;
    std::vector<unsigned char> b;
    void shape(int R, int C) {
        wide = (C + 2 * EDGE + 7) / 8 + 8;
        b.assign(static_cast<std::size_t>(wide) * (R + 2 * EDGE), 0);
    }
    void set(int r, int c) { b[static_cast<std::size_t>(wide) * (r + EDGE) + ((c + EDGE) >> 3)] |= static_cast<unsigned char>(1u << ((c + EDGE) & 7)); }
    std::uint64_t from(int r, int c) const {         // the cells of row r from column c on (at least 57 of them)
        const unsigned char* q = b.data() + static_cast<std::size_t>(wide) * (r + EDGE) + ((c + EDGE) >> 3);
        std::uint64_t x = 0;
        for (int k = 7; k >= 0; --k) x = (x << 8) | q[k];   // (compilers make one load of it)
        return x >> ((c + EDGE) & 7);
    }
};
bool all_in(const Bits& b, const std::vector<RowMask>& m, int r, int c) {
    for (const RowMask& q : m)
        if ((b.from(r + q.r, c + q.c) & q.bits) != q.bits) return false;
    return true;
}
bool any_in(const Bits& b, const std::vector<RowMask>& m, int r, int c) {
    for (const RowMask& q : m)
        if (b.from(r + q.r, c + q.c) & q.bits) return true;
    return false;
}
}  // namespace

Flight search(const Airspace& air, int start, int goal, bool stealth, double berth, const Moves& mv, const Params& p, bool guided) {
    const auto t0 = std::chrono::steady_clock::now();
    const int L = air.L, R = air.R, C = air.C, RC = R * C, M = static_cast<int>(mv.vel.size());
    const std::vector<double> need = room(air, start, goal, berth, p.pad);
    const int s = air.voxel(start), g = air.voxel(goal);
    const std::vector<float> h = guided ? estimate(air, need, g, stealth, mv.speed, p.exposure)
                                        : std::vector<float>(static_cast<std::size_t>(L) * RC, 0.0f);
    const int pay = stealth ? static_cast<int>(p.exposure) : 0;
    // over: the cells a level clears with something to spare; just: with nothing taken off; seen: of either level near a move
    std::vector<Bits> over(L), just(L), seen(L);
    for (int k = 0; k < L; ++k) {
        over[k].shape(R, C);
        just[k].shape(R, C);
        seen[k].shape(R, C);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) {
                const int i = r * C + c;
                if (air.alt[k] >= need[i] + 1e-6) over[k].set(r, c);
                if (air.alt[k] >= need[i]) just[k].set(r, c);
                if (air.seen[k * RC + i]) seen[k].set(r, c);
            }
    }
    const std::size_t N = static_cast<std::size_t>(L) * RC * M;
    std::vector<float> gs(N, INF);
    std::vector<std::uint16_t> came(N, 0);
    std::vector<bool> done(N, false);
    const int s0 = s * M, g0 = g * M;
    Queue queue;
    Flight out;
    out.start = s;
    out.berth = berth;
    gs[s0] = 0.0f;
    queue.push(h[s] < INF ? h[s] : 0.0f, s0);       // (no way at all: only the start is looked at)
    int v;
    while (queue.pop(v, [&](int q) { return done[q]; })) {
        if (done[v]) continue;
        done[v] = true;
        ++out.nodes;
        if (v == g0) break;
        const int vox = v / M, m = v % M, k = vox / RC, r = (vox % RC) / C, c = vox % C;
        const float here = gs[v];
        for (int i = mv.first[m]; i < mv.first[m + 1]; ++i) {
            const Move& q = mv.rows[i];
            const int k1 = k + q.dk, r1 = r + q.dy, c1 = c + q.dx;
            if (k1 < 0 || k1 >= L || r1 < 0 || r1 >= R || c1 < 0 || c1 >= C) continue;
            const int to = (k1 * R + r1) * C + c1, u = to * M + q.to;
            if (!(here + static_cast<float>(q.n) < gs[u]) || !(h[to] < INF)) continue;   // (no use, even out of sight)
            if (!q.dk) {
                if (!all_in(just[k], mv.mask[i], r, c)) continue;
            } else if (!all_in(over[std::min(k, k1)], mv.mask[i], r, c)) {   // clear of its lower level: nothing to look at
                bool ok = true;
                for (const Under& w : mv.under[i]) {
                    const int a = r + w.r, b = c + w.c;
                    if (a < 0 || b < 0 || a >= R || b >= C || !(air.alt[k] + w.h >= need[a * C + b])) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;
            }
            int cost = q.n;
            if (pay && (any_in(seen[k], mv.mask[i], r, c) || (q.dk && any_in(seen[k1], mv.mask[i], r, c)))) {
                int hot = 0;
                for (const Near& w : mv.near[i])
                    if (air.seen[((k + w.k) * R + r + w.r) * C + c + w.c]) hot += w.w;
                cost += pay * hot;
            }
            const float ng = here + static_cast<float>(cost);
            if (!(ng < gs[u])) continue;
            gs[u] = ng;
            came[u] = static_cast<std::uint16_t>(i);
            done[u] = false;
            queue.push(ng + h[to], u);
        }
    }
    out.most_queued = queue.most();
    out.found = done[g0];
    if (out.found) {
        int secs = 0, hot = 0;
        for (int at = g0; at != s0;) {
            const int i = came[at];
            const Move& q = mv.rows[i];
            const int from = at / M - (q.dk * R + q.dy) * C - q.dx;
            out.moves.push_back(i);
            secs += q.n;
            for (const Near& w : mv.near[i])
                if (air.seen[from + (w.k * R + w.r) * C + w.c]) hot += w.w;
            at = from * M + q.from;
        }
        std::reverse(out.moves.begin(), out.moves.end());
        out.cost = static_cast<double>(gs[g0]) / 100.0;
        out.time = secs / 100.0;
        out.seen = hot / 100.0;
    }
    out.runtime_ms = ms_since(t0);
    return out;
}

Flight plan_flight(const Airspace& air, int start, int goal, bool stealth, const Moves& mv, const Params& p) {
    Flight f = search(air, start, goal, stealth, p.berth, mv, p);
    for (const double b : {2.5, 2.0, 1.0, 0.0})
        if (!f.found && b < p.berth) f = search(air, start, goal, stealth, b, mv, p);
    return f;
}

std::vector<Flight> batch(const Airspace& air, const std::vector<FlightJob>& jobs, const Moves& mv, const Params& p, bool guided, int threads) {
    std::vector<Flight> out(jobs.size());
    ThreadPool pool(threads < 1 ? ThreadPool::hardware() : threads);
    for (std::size_t i = 0; i < jobs.size(); ++i)
        pool.run([&, i] {
            const FlightJob& j = jobs[i];
            out[i] = guided ? plan_flight(air, j.start, j.goal, j.stealth, mv, p) : search(air, j.start, j.goal, j.stealth, p.berth, mv, p, false);
        });
    pool.wait();
    return out;
}

namespace {
std::vector<double> clock_of(double total, double dt) {  // every dt seconds, and the end
    std::vector<double> t(static_cast<std::size_t>(static_cast<int>(std::ceil(total / dt - 1e-9)) + 1));
    for (std::size_t i = 0; i < t.size(); ++i) t[i] = std::min(static_cast<double>(i) * dt, total);
    return t;
}
}  // namespace

Track track(const Airspace& air, const Flight& f, const Moves& mv, double dt) {
    Track out;
    if (f.moves.empty()) return out;
    const int RC = air.R * air.C;
    int total = 0;
    for (const int i : f.moves) total += mv.rows[i].n;
    out.time = total / 100.0;
    out.t = clock_of(out.time, dt);
    double x0 = (f.start % RC) % air.C, y0 = (f.start % RC) / air.C, k0 = 0.0;
    std::size_t j = 0;
    int from = 0;
    for (const double tt : out.t) {
        while (j + 1 < f.moves.size() && (from + mv.rows[f.moves[j]].n) / 100.0 <= tt) {
            const Move& q = mv.rows[f.moves[j++]];
            from += q.n;
            x0 += q.dx;
            y0 += q.dy;
            k0 += q.dk;
        }
        const Move& q = mv.rows[f.moves[j]];
        const double t = tt - from / 100.0, T = q.n / 100.0;
        const auto &v0 = mv.vel[q.from], &v1 = mv.vel[q.to];
        const auto [ax0, ay0, ax1, ay1] = ends_accel(q.dx, q.dy, v0, v1, T);
        double h, up;
        rise(t, T, q.dk, mv.climb, h, up);
        out.pos.push_back(x0 + v0[0] * t + ax0 * t * t / 2.0 + (ax1 - ax0) * t * t * t / (6.0 * T));
        out.pos.push_back(y0 + v0[1] * t + ay0 * t * t / 2.0 + (ay1 - ay0) * t * t * t / (6.0 * T));
        out.pos.push_back(air.alt[f.start / RC] + k0 * AIR.dz + h);
    }
    return out;
}

// ---------------------------------------------------------------- today's flight, flown within the limits
Track flown(const Airspace& air, const std::vector<int>& voxels, double dt, const Params& p) {
    constexpr int PER = 16;
    const int RC = air.R * air.C;
    std::vector<std::array<double, 3>> P;
    for (const int v : voxels) P.push_back({static_cast<double>((v % RC) % air.C), static_cast<double>((v % RC) / air.C), air.alt[v / RC]});
    P.insert(P.begin(), 2, std::array<double, 3>(P.front()));
    P.insert(P.end(), 2, std::array<double, 3>(P.back()));
    const std::size_t spans = P.size() - 3, n = spans * PER + 1;
    std::vector<std::array<double, 3>> pos(n), d1(n, {0.0, 0.0, 0.0}), d2(n, {0.0, 0.0, 0.0}), tan(n);
    pos[n - 1] = P.back();
    for (int j = 0; j < PER; ++j) {
        const double u = static_cast<double>(j) / PER, w = 1.0 - u;
        const double b0[4] = {w * w * w / 6.0, (3.0 * u * u * u - 6.0 * u * u + 4.0) / 6.0, (-3.0 * u * u * u + 3.0 * u * u + 3.0 * u + 1.0) / 6.0, u * u * u / 6.0};
        const double b1[4] = {-(w * w) / 2.0, (3.0 * u * u - 4.0 * u) / 2.0, (-3.0 * u * u + 2.0 * u + 1.0) / 2.0, u * u / 2.0};
        const double b2[4] = {w, 3.0 * u - 2.0, -3.0 * u + 1.0, u};
        for (std::size_t i = 0; i < spans; ++i)
            for (int q = 0; q < 3; ++q) {
                auto sum = [&](const double* b) { return P[i][q] * b[0] + P[i + 1][q] * b[1] + P[i + 2][q] * b[2] + P[i + 3][q] * b[3]; };
                pos[i * PER + j][q] = sum(b0);
                d1[i * PER + j][q] = sum(b1);
                d2[i * PER + j][q] = sum(b2);
            }
    }
    auto size = [](double x, double y, double z) { return std::sqrt(x * x + y * y + z * z); };
    std::vector<double> v(n), bend(n), ds(n - 1);
    for (std::size_t i = 0; i < n; ++i) {
        if (i + 1 < n) ds[i] = size(pos[i + 1][0] - pos[i][0], pos[i + 1][1] - pos[i][1], pos[i + 1][2] - pos[i][2]);
        const auto &a = d1[i], &b = d2[i];
        const double len = size(a[0], a[1], a[2]);
        const bool still = len < 1e-9;
        for (int q = 0; q < 3; ++q) tan[i][q] = still ? 0.0 : a[q] / len;
        bend[i] = still ? 0.0 : size(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]) / (len * len * len);
        const double flat = std::sqrt(tan[i][0] * tan[i][0] + tan[i][1] * tan[i][1]), up = std::fabs(tan[i][2]);
        v[i] = std::min(std::min(flat > 0.0 ? p.speed / flat : kInf, up > 0.0 ? p.climb / up : kInf), bend[i] > 0.0 ? std::sqrt(p.accel / bend[i]) : kInf);
    }
    v[0] = v[n - 1] = 0.0;
    auto reach = [&](std::size_t a, std::size_t b, std::size_t i) {   // the speed at b, from a's, with what the turn leaves
        const double pull = v[a] * v[a] * bend[a];
        v[b] = std::min(v[b], std::sqrt(v[a] * v[a] + 2.0 * std::sqrt(std::max(0.0, p.accel * p.accel - pull * pull)) * ds[i]));
    };
    for (std::size_t i = 0; i + 1 < n; ++i) reach(i, i + 1, i);
    for (std::size_t i = n - 1; i-- > 0;) reach(i + 1, i, i);
    std::vector<double> ts(n, 0.0);
    for (std::size_t i = 0; i + 1 < n; ++i) ts[i + 1] = ts[i] + (ds[i] > 0.0 ? 2.0 * ds[i] / std::max(v[i] + v[i + 1], 1e-9) : 0.0);
    Track out;
    out.time = ts[n - 1];
    out.t = clock_of(out.time, dt);
    for (const double t : out.t) {
        const std::size_t j = std::min(static_cast<std::size_t>(std::upper_bound(ts.begin(), ts.end(), t) - ts.begin()), n - 1) - 1;
        const double f = (t - ts[j]) / (ts[j + 1] > ts[j] ? ts[j + 1] - ts[j] : 1.0);
        for (int q = 0; q < 3; ++q) out.pos.push_back(pos[j][q] + f * (pos[j + 1][q] - pos[j][q]));
    }
    return out;
}

double sight(const Airspace& air, const Track& tr) {
    const int n = static_cast<int>(tr.t.size());
    int seen = 0;
    for (int i = 1; i < n; ++i) {
        const double x = tr.pos[3 * i], y = tr.pos[3 * i + 1], h = tr.pos[3 * i + 2];
        for (std::size_t w = 0; w < air.towers.size(); ++w) {
            const auto [r0, c0] = air.towers[w];
            const double E = air.eyes[w], dr = y - r0, dc = x - c0, dy = h - E;
            if (dr * dr + dc * dc + dy * dy > AIR.sight * AIR.sight) continue;
            const double far = std::max(std::fabs(dr), std::fabs(dc));
            bool hidden = false;
            for (int j = 1; j < far && !hidden; ++j) {
                const double f = j / std::max(far, 1e-9);
                const int r = std::clamp(cell_of(r0 + f * dr + 0.5), 0, air.R - 1), c = std::clamp(cell_of(c0 + f * dc + 0.5), 0, air.C - 1);
                hidden = air.top[r * air.C + c] > E + f * dy;
            }
            if (!hidden) {
                ++seen;
                break;
            }
        }
    }
    return seen * tr.time / std::max(1, n - 1);
}

// ---------------------------------------------------------------- Bruce
Legs make_legs(const Map& m) {
    const int R = m.rows, C = m.cols, N = m.size();
    Legs out;
    out.first.assign(static_cast<std::size_t>(16) * N, kInf);
    out.second = out.side = out.first;
    const std::vector<double>& H = m.height;
    auto cost = [&](int i) { return m.surface_cost[m.surface[i]]; };
    auto half = [&](double run, double z0, double z1, double surf) {
        const double up = z1 - z0, grade = up / run;
        if (!(std::fabs(grade) <= m.max_grade)) return kInf;
        return std::sqrt(run * run + up * up) * surf * (1.0 + m.uphill * std::max(grade, 0.0));
    };
    auto clip = [&](int r, int c) { return std::clamp(r, 0, R - 1) * C + std::clamp(c, 0, C - 1); };
    auto across = [&](int r, int c, int dr, int dc) {    // the slope across a straight leg at one of its cells
        const int a = clip(r + dc, c + dr), b = clip(r - dc, c - dr);
        return std::fabs(H[a] - H[b]) / std::max(std::abs(a / C - b / C) + std::abs(a % C - b % C), 1);
    };
    for (int h = 0; h < 16; ++h) {
        const int dx = HEADING_X[h], dy = HEADING_Y[h], sx = (dx > 0) - (dx < 0), sy = (dy > 0) - (dy < 0);
        const double len = heading_length(h);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) {
                const int i = r * C + c;
                if (!m.inside(r + dy, c + dx) || m.blocked(i)) continue;
                const int to = (r + dy) * C + c + dx;
                if (m.blocked(to)) continue;
                double a, b, side;
                if (len > 2.0) {                     // a knight's leg: between p (straight on) and q (the diagonal)
                    const int pc = (r + (std::abs(dy) == 2 ? sy : 0)) * C + c + (std::abs(dx) == 2 ? sx : 0), qc = (r + sy) * C + c + sx;
                    if (m.blocked(pc) || m.blocked(qc)) continue;
                    const double mid = (H[pc] + H[qc]) / 2.0, surf = (cost(pc) + cost(qc)) / 2.0, run = len / 2.0;
                    a = half(run, H[i], mid, surf);
                    b = half(run, mid, H[to], cost(to));
                    const double gx = ((H[to] - H[i]) + (H[pc] - H[qc])) / 2.0, gy = H[qc] - H[pc];
                    side = std::fabs(2.0 * gy - gx) / len;
                } else {
                    if (dx && dy) {
                        const int pc = (r + dy) * C + c, qc = i + dx;
                        if (m.blocked(pc) || m.blocked(qc)) continue;
                        side = std::fabs(H[pc] - H[qc]) / len;
                    } else {
                        side = std::max(across(r, c, dy, dx), across(r + dy, c + dx, dy, dx));
                    }
                    a = b = half(len, H[i], H[to], cost(to)) / 2.0;
                }
                if (a == kInf || b == kInf) continue;
                const std::size_t at = static_cast<std::size_t>(h) * N + i;
                out.first[at] = a;
                out.second[at] = b;
                out.side[at] = side;
            }
    }
    return out;
}

double side_factor(double s, const Params& p) {
    const double cut = (1.0 - p.side_speed) * (s - p.side_full) / (p.side_most - p.side_full);
    return s <= p.side_full ? 1.0 : s <= p.side_most ? 1.0 - cut : p.side_speed;
}

Corner corner(int a, int b, double shorter, double v0, double v1, const Params& p) {
    if (a == b) return {0.0, 0.0, 0.0};
    const Angles& g = angles();
    const double angle = std::fabs(g.turn[a][b]) * TWO_PI;
    const double stop = angle / p.turn + (v0 + v1) / (2.0 * p.drive_accel), ht = g.half_tan[a][b];
    if (ht == kInf) return {stop, 0.0, 0.0};
    const double half = shorter / 2.0, rad = half / ht;
    const double v = std::min(std::min(v0, v1) / (1.0 + p.half_gauge / rad), p.turn * rad);
    const double arc = rad * angle / v - (half / v0 + half / v1);
    return arc <= stop ? Corner{arc, rad, v} : Corner{stop, 0.0, 0.0};
}

Drive plan_drive(const Map& m, const Legs& legs, int start, int goal, const Params& p, bool guided) {
    const auto t0 = std::chrono::steady_clock::now();
    const int C = m.cols, N = m.size(), gr = goal / C, gc = goal % C;
    std::vector<double> A(legs.first.size()), B(legs.first.size());
    for (std::size_t i = 0; i < A.size(); ++i) {
        const double f = side_factor(legs.side[i], p);
        A[i] = legs.first[i] / f;
        B[i] = legs.second[i] / f;
    }
    auto est = [&](int cell) {
        const int dr = cell / C - gr, dc = cell % C - gc;
        return guided ? std::sqrt(static_cast<double>(dr * dr + dc * dc)) / p.drive : 0.0;
    };
    struct Item { double f; long tie; int v; };
    auto later = [](const Item& a, const Item& b) { return a.f > b.f || (a.f == b.f && a.tie > b.tie); };
    std::priority_queue<Item, std::vector<Item>, decltype(later)> heap(later);
    std::vector<double> gs(static_cast<std::size_t>(N) * 17, kInf);
    std::vector<int> came(gs.size(), -1);
    std::vector<char> done(gs.size(), 0);
    const int s = start * 17 + 16;                   // 16: no heading yet
    long tie = 1;
    int end = -1;
    Drive out;
    gs[s] = 0.0;
    heap.push({est(start), 0, s});
    while (!heap.empty()) {
        const int v = heap.top().v;
        heap.pop();
        if (done[v]) continue;
        done[v] = 1;
        ++out.nodes;
        const int cell = v / 17, h0 = v % 17;
        if (cell == goal) {
            end = v;
            break;
        }
        double v0 = 0.0, l0 = 0.0;
        if (h0 < 16) {                               // the end of the leg he came in on: its second half's speed
            l0 = heading_length(h0);
            v0 = l0 / 2.0 / B[static_cast<std::size_t>(h0) * N + cell - HEADING_Y[h0] * C - HEADING_X[h0]];
        }
        for (int h = 0; h < 16; ++h) {
            const std::size_t at = static_cast<std::size_t>(h) * N + cell;
            if (A[at] == kInf) continue;
            const int to = cell + HEADING_Y[h] * C + HEADING_X[h];
            if (!(legs.side[at] <= p.side_most) && h0 != 16 && to != goal) continue;
            double step = A[at] + B[at];
            if (h0 < 16) step += corner(h0, h, std::min(l0, heading_length(h)), v0, heading_length(h) / 2.0 / A[at], p).seconds;
            const double ng = gs[v] + step;
            const int u = to * 17 + h;
            if (!(ng < gs[u])) continue;
            gs[u] = ng;
            came[u] = v;
            done[u] = 0;
            heap.push({ng + est(to), tie++, u});
        }
    }
    if (end >= 0) {
        std::vector<int> hs;
        for (int v = end; v != s; v = came[v]) hs.push_back(v % 17);
        std::reverse(hs.begin(), hs.end());
        const long nodes = out.nodes;
        out = drive_legs(m, legs, start, hs, p);
        out.nodes = nodes;
        out.cost = gs[end];
    }
    out.start = start;
    out.runtime_ms = ms_since(t0);
    return out;
}

Drive driven(const Map& m, const Legs& legs, const std::vector<int>& path, const Params& p) {
    std::vector<int> hs;
    const int C = m.cols;
    for (std::size_t i = 1; i < path.size(); ++i) {
        const int dy = path[i] / C - path[i - 1] / C, dx = path[i] % C - path[i - 1] % C;
        for (int h = 0; h < 16; h += 2)
            if (HEADING_X[h] == dx && HEADING_Y[h] == dy) hs.push_back(h);
    }
    return drive_legs(m, legs, path.front(), hs, p);
}

Drive drive_legs(const Map& m, const Legs& legs, int start, const std::vector<int>& hs, const Params& p) {
    const Angles& g = angles();
    const int C = m.cols, N = m.size(), n_legs = static_cast<int>(hs.size());
    const double a = p.drive_accel;
    struct Info { int h, r, c; double va, vb; };
    std::vector<Info> info;
    Drive out;
    out.found = true;
    out.start = start;
    out.legs = hs;
    int cell = start;
    for (const int h : hs) {
        const std::size_t at = static_cast<std::size_t>(h) * N + cell;
        const double s = legs.side[at], f = side_factor(s, p), half = g.len[h] / 2.0;
        info.push_back({h, cell / C, cell % C, half / (legs.first[at] / f), half / (legs.second[at] / f)});
        out.steep += s > p.side_most;
        cell += HEADING_Y[h] * C + HEADING_X[h];
    }
    std::vector<Part>& parts = out.parts;
    double cut = 0.0;                                // how much of this leg the corner behind it used
    for (int i = 0; i < n_legs; ++i) {
        const Info& q = info[i];
        const double len = g.len[q.h], ux = HEADING_X[q.h] / len, uy = HEADING_Y[q.h] / len, half = len / 2.0;
        const bool turns = i + 1 < n_legs && info[i + 1].h != q.h;
        double rad = 0.0, next = 0.0, v = 0.0;
        if (turns) {
            const double shorter = std::min(len, g.len[info[i + 1].h]);
            const Corner k = corner(q.h, info[i + 1].h, shorter, q.vb, info[i + 1].va, p);
            rad = k.radius;
            v = k.speed;
            next = rad > 0.0 ? shorter / 2.0 : 0.0;
        }
        if (half - cut > 1e-12) parts.push_back({half - cut, q.va, q.c + ux * cut, q.r + uy * cut, g.turns[q.h], 0.0, 0.0, 0.0, 0.0});
        if (half - next > 1e-12) parts.push_back({half - next, q.vb, q.c + ux * half, q.r + uy * half, g.turns[q.h], 0.0, 0.0, 0.0, 0.0});
        if (turns) {
            const double turn = g.turn[q.h][info[i + 1].h];
            parts.push_back({rad * std::fabs(turn) * TWO_PI, rad > 0.0 ? v : 0.0, q.c + ux * (2.0 * half - next), q.r + uy * (2.0 * half - next),
                             g.turns[q.h], turn, 0.0, 0.0, 0.0});
        }
        cut = next;
    }
    const std::size_t n = parts.size();
    std::vector<double> node(n + 1, 0.0);
    for (std::size_t i = 1; i < n; ++i) node[i] = std::min(parts[i - 1].cap, parts[i].cap);
    for (std::size_t i = 0; i < n; ++i) node[i + 1] = std::min(node[i + 1], std::sqrt(node[i] * node[i] + 2.0 * a * parts[i].length));
    for (std::size_t i = n; i-- > 0;) node[i] = std::min(node[i], std::sqrt(node[i + 1] * node[i + 1] + 2.0 * a * parts[i].length));
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        Part& q = parts[i];
        const double v0 = node[i], v1 = node[i + 1];
        q.v0 = v0;
        q.v1 = v1;
        if (q.length != 0.0) {
            const double top = std::max(std::max(v0, v1), std::min(q.cap, std::sqrt((v0 * v0 + v1 * v1) / 2.0 + a * q.length)));
            q.seconds = (top - v0) / a + (top - v1) / a + std::max(0.0, q.length - (2.0 * top * top - v0 * v0 - v1 * v1) / (2.0 * a)) / top;
        } else {
            q.seconds = std::fabs(q.bend) * TWO_PI / p.turn;
        }
        total += q.seconds;
    }
    out.time = total;
    return out;
}

std::vector<double> drive_track(const Drive& d, double dt, const Params& p) {
    std::vector<double> out, ends;
    if (d.parts.empty()) return out;
    const double a = p.drive_accel;
    double sum = 0.0;
    for (const Part& q : d.parts) ends.push_back(sum += q.seconds);
    for (const double tt : clock_of(d.time, dt)) {
        const std::size_t j = std::min(static_cast<std::size_t>(std::upper_bound(ends.begin(), ends.end(), tt) - ends.begin()), ends.size() - 1);
        const Part& q = d.parts[j];
        const double t = std::min(std::max(tt - (ends[j] - q.seconds), 0.0), q.seconds);
        if (q.length == 0.0) {
            out.insert(out.end(), {q.x, q.y, q.head + q.bend * t / q.seconds, 0.0, q.bend / q.seconds});
            continue;
        }
        const double top = std::max(std::max(q.v0, q.v1), std::min(q.cap, std::sqrt((q.v0 * q.v0 + q.v1 * q.v1) / 2.0 + a * q.length)));
        const double up = (top - q.v0) / a, down = (top - q.v1) / a;
        double s, v;
        if (t < up) {
            s = q.v0 * t + a * t * t / 2.0;
            v = q.v0 + a * t;
        } else if (q.seconds - t < down) {
            const double w = q.seconds - t;
            s = q.length - q.v1 * w - a * w * w / 2.0;
            v = q.v1 + a * w;
        } else {
            s = q.v0 * up + a * up * up / 2.0 + top * (t - up);
            v = top;
        }
        double sn, cs;
        radar::sincos_turns(q.head, sn, cs);
        if (q.bend != 0.0) {
            const double rad = q.length / (std::fabs(q.bend) * TWO_PI), sg = q.bend > 0.0 ? 1.0 : -1.0;
            double sp, cp;
            radar::sincos_turns(std::fabs(q.bend) * s / q.length, sp, cp);
            const double along = rad * sp, off = sg * rad * (1.0 - cp);
            out.insert(out.end(), {q.x + cs * along - sn * off, q.y + sn * along + cs * off, q.head + q.bend * s / q.length, v, q.bend * v / q.length});
        } else {
            out.insert(out.end(), {q.x + cs * s, q.y + sn * s, q.head, v, 0.0});
        }
    }
    return out;
}

// ---------------------------------------------------------------- the digest
namespace {
std::string hash(const std::vector<double>& v) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const double q : v) {
        std::uint64_t b;
        std::memcpy(&b, &q, 8);
        for (int k = 0; k < 8; ++k) {
            h ^= (b >> (8 * k)) & 0xff;
            h *= 0x100000001b3ULL;
        }
    }
    char buf[24];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
    return buf;
}
std::string hash(const std::vector<int>& v) { return hash(std::vector<double>(v.begin(), v.end())); }
std::string bits(double x) {
    std::uint64_t b;
    std::memcpy(&b, &x, 8);
    char buf[24];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(b));
    return buf;
}
}  // namespace

std::string digest_text(const Map& m, const std::vector<int>& flights) {
    const Airspace air = make_airspace(m);
    const Legs legs = make_legs(m);
    const Moves& mv = standard_moves();
    std::string out = "limits " + m.theme + " legs " + hash(legs.first) + " " + hash(legs.second) + " " + hash(legs.side) + "\n";
    for (std::size_t k = 0; k < m.presets.size(); ++k) {
        const int s = m.presets[k].start, g = m.presets[k].goal;
        const std::string path = "limits " + m.theme + " path " + std::to_string(k + 1);
        const Drive d = plan_drive(m, legs, s, g), o = driven(m, legs, astar(m, s, g).path);
        out += path + " drive legs " + std::to_string(d.legs.size()) + " " + hash(d.legs) + " cost " + bits(d.cost) + " time " + bits(d.time) +
               " nodes " + std::to_string(d.nodes) + " track " + hash(drive_track(d)) + "\n";
        out += path + " driven steep " + std::to_string(o.steep) + " time " + bits(o.time) + " track " + hash(drive_track(o)) + "\n";
        for (const bool stealth : {true, false}) {
            const Track w = flown(air, fly(air, s, g, stealth).voxels);
            const std::string name = path + (stealth ? " stealth" : " direct");
            out += name + " flown time " + bits(w.time) + " sight " + bits(sight(air, w)) + " track " + hash(w.pos) + "\n";
            if (std::find(flights.begin(), flights.end(), static_cast<int>(k)) == flights.end()) continue;
            const Flight f = plan_flight(air, s, g, stealth, mv);
            const Track t = track(air, f, mv);
            out += name + " moves " + std::to_string(f.moves.size()) + " " + hash(f.moves) + " berth " + bits(f.berth) + " cost " + bits(f.cost) +
                   " time " + bits(f.time) + " seen " + bits(f.seen) + " nodes " + std::to_string(f.nodes) + " sight " + bits(sight(air, t)) +
                   " track " + hash(t.pos) + "\n";
        }
    }
    return out;
}

}  // namespace limits
}  // namespace robotnav
