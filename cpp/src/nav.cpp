// Flying without GPS, in C++: robotnav/nav.py operation for operation (see the header and that file). Every sum runs
// in the reference's order and nothing is fused (-ffp-contract=off), so a flight is the reference's to the last bit.
// The loops over the particles are written plainly, without branches or library calls, so the compiler can run
// several at once; sums can't be split that way, so several of them share one loop instead.
#include "robotnav/nav.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>

#include "robotnav/radar.hpp"
#include "robotnav/thread_pool.hpp"

namespace robotnav {
namespace nav {

namespace {

using radar::look_seed;
using radar::rexp;
using radar::sincos_turns;
using radar::uniform;

constexpr double LN2 = 0.6931471805599453;
constexpr double SQRT_HALF = 0.7071067811865476;
constexpr double HALF_PI = 1.5707963267948966;
constexpr double SQRT_2PI = 2.5066282746310002;
constexpr double TWO_PI = 6.283185307179586;
constexpr std::uint64_t GOLDEN = 0x9E3779B97F4A7C15ULL;
enum Stream { S_START, S_INS, S_WALK, S_ALT, S_LASER, S_CROWN, S_CAM, S_SCALE, S_MAP, S_MOVE, S_PICK, S_SPREAD, S_RESTART, STREAMS };
enum Linear { VX, VY, AX, AY, HE, ME, SC };          // the linear states each particle carries

// the series' coefficients, exactly as radar.cpp's (cpp/tests/test_nav.cpp holds the two equal)
constexpr double LOG_C[] = {0x1.af286bca1af28p-5, 0x1.e1e1e1e1e1e1ep-5, 0x1.1111111111111p-4, 0x1.3b13b13b13b14p-4, 0x1.745d1745d1746p-4, 0x1.c71c71c71c71cp-4, 0x1.2492492492492p-3, 0x1.999999999999ap-3, 0x1.5555555555555p-2, 1.0};
constexpr double SIN_C[] = {0x1.952c77030ad4ap-49, -0x1.ae7f3e733b81fp-41, 0x1.6124613a86d09p-33, -0x1.ae64567f544e4p-26, 0x1.71de3a556c734p-19, -0x1.a01a01a01a01ap-13, 0x1.1111111111111p-7, -0x1.5555555555555p-3, 1.0};
constexpr double COS_C[] = {-0x1.6827863b97d97p-53, 0x1.ae7f3e733b81fp-45, -0x1.93974a8c07c9dp-37, 0x1.1eed8eff8d898p-29, -0x1.27e4fb7789f5cp-22, 0x1.a01a01a01a01ap-16, -0x1.6c16c16c16c17p-10, 0x1.5555555555555p-5, -0x1.0000000000000p-1, 1.0};
constexpr double EXP_C[] = {0x1.e542ba4020225p-62, 0x1.2f49b46814157p-57, 0x1.6827863b97d97p-53, 0x1.952c77030ad4ap-49, 0x1.ae7f3e733b81fp-45, 0x1.ae7f3e733b81fp-41, 0x1.93974a8c07c9dp-37, 0x1.6124613a86d09p-33, 0x1.1eed8eff8d898p-29, 0x1.ae64567f544e4p-26, 0x1.27e4fb7789f5cp-22, 0x1.71de3a556c734p-19, 0x1.a01a01a01a01ap-16, 0x1.a01a01a01a01ap-13, 0x1.6c16c16c16c17p-10, 0x1.1111111111111p-7, 0x1.5555555555555p-5, 0x1.5555555555555p-3, 0x1.0000000000000p-1, 1.0, 1.0};
constexpr double PHI_C[] = {1.330274429, -1.821255978, 1.781477937, -0.356563782, 0.319381530};

// radar.rexp for x <= 700, staying at exp(-700) below that: 2^k is put together from its bits.
inline double vexp(double x) {
    x = x < -700.0 ? -700.0 : x;
    const double k = std::floor(x / LN2 + 0.5);
    const double r = x - k * LN2;
    double p = EXP_C[0];
    for (int i = 1; i < 21; ++i) p = p * r + EXP_C[i];
    const std::uint64_t bits = static_cast<std::uint64_t>(static_cast<std::int64_t>(k) + 1023) << 52;
    double two;
    std::memcpy(&two, &bits, 8);
    return p * two;
}

inline double unit_log(double x) {                   // ln x, x a positive normal number
    std::uint64_t bits;
    std::memcpy(&bits, &x, 8);
    std::int64_t e = static_cast<std::int64_t>((bits >> 52) & 0x7ff) - 1022;
    const std::uint64_t mb = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FE0000000000000ULL;
    double m;
    std::memcpy(&m, &mb, 8);
    const bool small = m < SQRT_HALF;
    m = small ? m * 2.0 : m;
    e = small ? e - 1 : e;
    const double s = (m - 1.0) / (m + 1.0);
    const double z = s * s;
    double p = LOG_C[0];
    for (int i = 1; i < 10; ++i) p = p * z + LOG_C[i];
    return static_cast<double>(e) * LN2 + (2.0 * s) * p;
}

inline void sincos(double t, double& sn, double& cs) {
    const double q = std::floor(t * 4.0 + 0.5);
    const double x = (t * 4.0 - q) * HALF_PI;
    const double z = x * x;
    double ps = SIN_C[0];
    for (int i = 1; i < 9; ++i) ps = ps * z + SIN_C[i];
    double pc = COS_C[0];
    for (int i = 1; i < 10; ++i) pc = pc * z + COS_C[i];
    const double s = x * ps;
    const std::int64_t k = static_cast<std::int64_t>(q) & 3;
    const double a = (k & 1) ? pc : s, b = (k & 1) ? s : pc;
    sn = (k & 2) ? -a : a;
    cs = ((k + 1) & 2) ? -b : b;
}

inline double uniform_at(std::uint64_t key, std::uint64_t k) {
    std::uint64_t z = key + (k + 1) * GOLDEN;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// Pairs of normals from uniforms number start, start + 1, ... of a stream: pair i into a[i], b[i].
void gauss_pairs(std::uint64_t key, std::uint64_t start, int pairs, double* a, double* b) {
    constexpr int B = 256;
    double u1[B], u2[B];
    for (int s = 0; s < pairs; s += B) {
        const int n = std::min(B, pairs - s);
        for (int i = 0; i < n; ++i) {
            const std::uint64_t at = start + 2 * static_cast<std::uint64_t>(s + i);
            u1[i] = uniform_at(key, at);
            u2[i] = uniform_at(key, at + 1);
        }
        for (int i = 0; i < n; ++i) u1[i] = std::sqrt(-2.0 * unit_log(1.0 - u1[i]));
        for (int i = 0; i < n; ++i) {
            double sn, cs;
            sincos(u2[i], sn, cs);
            a[s + i] = u1[i] * cs;
            b[s + i] = u1[i] * sn;
        }
    }
}

std::vector<double> gauss(std::uint64_t key, std::uint64_t start, int n) {   // n even: a pair's two numbers in turn
    std::vector<double> a(n / 2), b(n / 2), out(n);
    gauss_pairs(key, start, n / 2, a.data(), b.data());
    for (int i = 0; i < n / 2; ++i) {
        out[2 * i] = a[i];
        out[2 * i + 1] = b[i];
    }
    return out;
}

inline double clip(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }

inline double height_in(const double* g, int R, int C, double x, double y) {
    const double c = clip(x, 0.0, C - 1.0001), r = clip(y, 0.0, R - 1.0001);
    const double c0 = std::floor(c), r0 = std::floor(r);
    const double fc = c - c0, fr = r - r0;
    const int i = static_cast<int>(r0) * C + static_cast<int>(c0);
    const double a = g[i], d = g[i + 1], b = g[i + C], e = g[i + C + 1];
    return fc + fr <= 1.0 ? (a + (d - a) * fc) + (b - a) * fr : (e + (b - e) * (1.0 - fc)) + (d - e) * (1.0 - fr);
}

// ---------------------------------------------------------------- the linear part both filters share
template <int N>
struct Cov {                                         // a small covariance
    double v[N][N] = {};
    double* operator[](int i) { return v[i]; }
    const double* operator[](int i) const { return v[i]; }
    void down(const double* PH, double S) {          // after a scalar measurement: P - PH PH' / S
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) v[i][j] = v[i][j] - (PH[i] * PH[j]) / S;
    }
};

template <int N>
void linear_cov(Cov<N>& P, int o, const Params& p) {
    const double d[7] = {p.ins_v, p.ins_v, p.ins_a, p.ins_a, p.alt, p.map_assumed, p.cam_scale};
    for (int i = 0; i < 7; ++i) P[o + i][o + i] = d[i] * d[i];
}

template <int N>
double time_update(Cov<N>& P, int o, const Params& p, double rho) {
    const double dt = p.dt, fade = rexp(-dt / p.alt_tau);
    for (int k = 0; k < 2; ++k) {
        const int v = o + VX + k, a = o + AX + k;
        for (int j = 0; j < N; ++j) P[v][j] = P[v][j] + dt * P[a][j];
        for (int i = 0; i < N; ++i) P[i][v] = P[i][v] + dt * P[i][a];
    }
    const int at[2] = {o + HE, o + ME};
    const double g2[2] = {fade, rho}, sd2[2] = {p.alt, p.map_assumed};
    for (int k = 0; k < 2; ++k) {
        const int s = at[k];
        const double g = g2[k], sd = sd2[k];
        for (int j = 0; j < N; ++j) P[s][j] = g * P[s][j];
        for (int i = 0; i < N; ++i) P[i][s] = g * P[i][s];
        P[s][s] = P[s][s] + (sd * sd) * (1.0 - g * g);
    }
    const double q = p.ins_walk * p.ins_walk * dt;
    P[o + VX][o + VX] = P[o + VX][o + VX] + q;
    P[o + VY][o + VY] = P[o + VY][o + VY] + q;
    return fade;
}

double ellipse_r95(double a, double b, double c) {
    const double m = 0.5 * (a + c), d = 0.5 * (a - c);
    const double q = std::sqrt(d * d + b * b);
    const double l1 = m + q, l2 = std::max(m - q, 1e-12 * (m + q));
    if (!(l1 > 0.0)) return 0.0;
    constexpr int K = 16;
    double g[K];
    for (int k = 0; k < K; ++k) {
        double s, co;
        sincos((k + 0.5) / (4 * K), s, co);
        g[k] = l1 * (co * co) + l2 * (s * s);
    }
    double lo = 0.0, hi = 4.0 * std::sqrt(l1);
    for (int i = 0; i < 40; ++i) {
        const double r = 0.5 * (lo + hi);
        double e[K], out = 0.0;
        for (int k = 0; k < K; ++k) e[k] = vexp(-0.5 * (r * r) / g[k]);
        for (int k = 0; k < K; ++k) out += e[k];
        if (out / K > 0.05) lo = r;
        else hi = r;
    }
    return 0.5 * (lo + hi);
}

// ---------------------------------------------------------------- the filters
struct Filter {                                      // what the flight reads
    const Ground& g;
    const std::vector<double>& map;
    const Params& p;
    double mx = 0.0, my = 0.0, cxx = 0.0, cxy = 0.0, cyy = 0.0, r95 = 0.0;
    double mean[7] = {};
    bool alarmed = false;
    int picks = 0, restarts = 0;
    bool lost = false;                               // it has never known where it is: its first guess, moved along by
    double home_x = 0.0, home_y = 0.0;               // the inertial unit
    virtual void thin(int, std::uint64_t) {}
    Filter(const Ground& g_, const std::vector<double>& map_, const Params& p_) : g(g_), map(map_), p(p_) {}
    virtual ~Filter() = default;
    virtual void camera(double vx, double vy, double zx, double zy) = 0;
    virtual void move(int step, double vx, double vy) = 0;
    virtual int laser(double own, double z) = 0;
    virtual bool check() = 0;
    virtual void settle() = 0;
    virtual void dots(int, std::vector<double>&) const {}
};

class ParticleFilter final : public Filter {
public:
    ParticleFilter(const Ground& g_, const std::vector<double>& map_, const Params& p_, std::uint64_t key, double x0, double y0, double sigma)
        : Filter(g_, map_, p_), n(static_cast<int>(p_.particles)), x(n), y(n), w(n, 1.0 / n), z1(n), z2(n), like(n), pred(n), t1(n), t2(n) {
        k_move = look_seed(key, S_MOVE);
        k_pick = look_seed(key, S_PICK);
        k_spread = look_seed(key, S_SPREAD);
        k_restart = look_seed(key, S_RESTART);
        for (auto& l : lin) l.assign(n, 0.0);
        q.resize(n);
        from.resize(n);
        kind.resize(n);
        gauss_pairs(k_restart, 0, n, z1.data(), z2.data());
        for (int i = 0; i < n; ++i) {
            x[i] = x0 + sigma * z1[i];
            y[i] = y0 + sigma * z2[i];
        }
        linear_cov(P, 0, p);
        average();
    }

    void camera(double vx, double vy, double zx, double zy) override {
        const double vs[2] = {vx, vy}, zs[2] = {zx, zy};
        for (int a = 0; a < 2; ++a) {
            const double v = vs[a], z = zs[a], k = 1.0 + mean[SC], u = v - mean[VX + a];
            const int s = VX + a;
            double PH[7];
            for (int i = 0; i < 7; ++i) PH[i] = u * P[i][SC] - k * P[i][s];
            const double S = (u * PH[SC] - k * PH[s]) + p.cam * p.cam;
            const double *bv = lin[s].data(), *sc = lin[SC].data();
            double *nu = t1.data(), *lk = like.data();
            for (int i = 0; i < n; ++i) nu[i] = z - (v - bv[i]) * (1.0 + sc[i]);
            for (int i = 0; i < n; ++i) lk[i] = vexp(-0.5 * (nu[i] * nu[i]) / S);
            weigh();
            take(PH, S);
        }
    }

    void move(int step, double vx, double vy) override {
        const double dt = p.dt;
        const double mvx = (vx - mean[VX]) * dt, mvy = (vy - mean[VY]) * dt;
        if (lost) {
            home_x = home_x + mvx;
            home_y = home_y + mvy;
        }
        gauss_pairs(k_move, 2 * static_cast<std::uint64_t>(n) * step, n, z1.data(), z2.data());
        for (int a = 0; a < 2; ++a) {
            const int s = VX + a;
            const double v = a ? vy : vx;
            double PH[7];
            for (int i = 0; i < 7; ++i) PH[i] = -dt * P[i][s];
            const double S = -dt * PH[s] + p.jitter * p.jitter, sd = std::sqrt(S);
            const double *gs = a ? z2.data() : z1.data(), *bv = lin[s].data();
            double *at = a ? y.data() : x.data(), *nu = t1.data();
            for (int i = 0; i < n; ++i) {
                nu[i] = sd * gs[i];
                at[i] = at[i] + ((v - bv[i]) * dt + nu[i]);
            }
            take(PH, S);
        }
        const double rho = rexp(-(std::fabs(mvx) + std::fabs(mvy)) / p.map_len);
        const double fade = time_update(P, 0, p, rho);
        double *vX = lin[VX].data(), *vY = lin[VY].data(), *h = lin[HE].data(), *m = lin[ME].data();
        const double *aX = lin[AX].data(), *aY = lin[AY].data();
        for (int i = 0; i < n; ++i) {
            vX[i] = vX[i] + dt * aX[i];
            vY[i] = vY[i] + dt * aY[i];
            h[i] = fade * h[i];
            m[i] = rho * m[i];
        }
    }

    int laser(double own, double z) override {
        double PH[7];
        for (int i = 0; i < 7; ++i) PH[i] = P[i][ME] - P[i][HE];
        const double S = (PH[ME] - PH[HE]) + p.laser * p.laser, sd = std::sqrt(S);
        const double *he = lin[HE].data(), *me = lin[ME].data();
        double *nu = t1.data(), *gnd = t2.data(), *pr = pred.data();
        for (int i = 0; i < n; ++i) pr[i] = ((own - he[i]) - height_in(map.data(), g.rows, g.cols, x[i], y[i])) + me[i];
        for (int i = 0; i < n; ++i) nu[i] = z - pr[i];
        double m = 0.0, spread = 0.0;
        for (int i = 0; i < n; ++i) m += w[i] * pr[i];
        for (int i = 0; i < n; ++i) {
            const double d = pr[i] - m;
            spread += w[i] * (d * d);
        }
        const double surprise = (z - m) * (z - m) / (spread + S);
        const double keep = 1.0 - p.outlier, wild = p.outlier / (2.0 * p.reach), peak = sd * SQRT_2PI;
        for (int i = 0; i < n; ++i) gnd[i] = vexp(-0.5 * (nu[i] * nu[i]) / S) / peak;
        for (int i = 0; i < n; ++i) {
            const int c = g.cover[g.cell(x[i], y[i])];
            double crown = 0.0, gd = gnd[i];
            if (c == TREE || c == ROCK) {
                const double a = c == TREE ? p.crown_lo : p.rock_lo, b = c == TREE ? p.crown_hi : p.rock_hi;
                crown = p.canopy * ((phi((-nu[i] - a) / sd) - phi((-nu[i] - b) / sd)) / (b - a));
                gd = (1.0 - p.canopy) * gd;
            }
            gd = keep * gd;
            crown = keep * crown;
            like[i] = (gd + crown) + wild;
            if (lost && !g.inside(x[i], y[i])) like[i] = 0.0;    // (its pad is on the map, and the search stays over it)
            kind[i] = gd > crown + wild ? R_GROUND : crown > wild ? R_CROWN : R_OTHER;
        }
        weigh();
        double share = 0.0, crowns = 0.0;
        for (int i = 0; i < n; ++i) {
            share += kind[i] == R_GROUND ? w[i] : 0.0;
            crowns += kind[i] == R_CROWN ? w[i] : 0.0;
        }
        // The Kalman part takes the reading for the particles that put it down to the ground, and the shared
        // covariance takes it when most of the weight does: an approximation (see the reference).
        for (int j = 0; j < 7; ++j) {
            const double k = PH[j] / S;
            double* l = lin[j].data();
            for (int i = 0; i < n; ++i) l[i] = kind[i] == R_GROUND ? l[i] + k * nu[i] : l[i];
        }
        if (share > 0.5) P.down(PH, S);
        if (crowns <= 0.5) {
            sur.push_back(std::min(surprise, p.cap));
            if (sur.size() > static_cast<std::size_t>(p.window)) sur.erase(sur.begin());
        }
        return share > 0.5 ? R_GROUND : crowns > 0.5 ? R_CROWN : R_OTHER;
    }

    bool check() override {
        if (sur.size() < static_cast<std::size_t>(p.window)) return false;
        double s = 0.0;
        for (double v : sur) s += v;
        if (!(s / p.window > p.alarm)) return false;
        average();
        ++restarts;
        gauss_pairs(k_restart, 2 * static_cast<std::uint64_t>(n) * restarts, n, z1.data(), z2.data());
        // round where it thought it was; a drone that has never known starts again from its first guess
        const double x0 = lost ? home_x : mx, y0 = lost ? home_y : my, sd = lost ? p.lost_start : p.restart;
        for (int i = 0; i < n; ++i) {
            x[i] = x0 + sd * z1[i];
            y[i] = y0 + sd * z2[i];
        }
        std::fill(w.begin(), w.end(), 1.0 / n);
        for (int j = 0; j < 7; ++j) std::fill(lin[j].begin(), lin[j].end(), j == ME ? 0.0 : mean[j]);
        for (int j = 0; j < 7; ++j) P[ME][j] = P[j][ME] = 0.0;
        P[ME][ME] = p.map_assumed * p.map_assumed;
        const double wide[4] = {p.restart_v, p.restart_v, p.restart_a, p.restart_a};
        for (int s = 0; s < 4; ++s) P[s][s] = P[s][s] + wide[s] * wide[s];
        sur.clear();
        alarmed = true;
        return true;
    }

    void settle() override {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += w[i] * w[i];
        average();
        if (1.0 / s < 0.5 * n) {
            resample(n);
            average();
        }
        radius();
        if (alarmed && r95 < p.ok) alarmed = false;
    }

    void thin(int m, std::uint64_t key) override {   // go on with m particles, and random numbers of their own
        resample(m);
        average();
        k_move = look_seed(key, S_MOVE + 13);
        k_pick = look_seed(key, S_PICK + 13);
        k_spread = look_seed(key, S_SPREAD + 13);
        k_restart = look_seed(key, S_RESTART + 13);
    }

    void dots(int count, std::vector<double>& out) const override {
        const int every = n / count;
        for (int k = 0; k < count; ++k) {
            const int i = k * every;
            out.push_back(x[i]);
            out.push_back(y[i]);
            out.push_back(w[i] * n);
        }
    }

private:
    int n;
    std::vector<double> x, y, w;
    std::array<std::vector<double>, 7> lin;
    Cov<7> P;
    std::vector<double> sur;
    std::uint64_t k_move, k_pick, k_spread, k_restart;
    std::vector<double> z1, z2, like, pred, t1, t2;  // scratch
    std::vector<std::int64_t> q;
    std::vector<int> from;
    std::vector<int> kind;

    void take(const double* PH, double S) {          // the Kalman part of every particle: gain x innovation (in t1)
        const double* nu = t1.data();
        for (int j = 0; j < 7; ++j) {
            const double k = PH[j] / S;
            double* l = lin[j].data();
            for (int i = 0; i < n; ++i) l[i] = l[i] + k * nu[i];
        }
        P.down(PH, S);
    }

    void weigh() {
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
            w[i] = w[i] * like[i];
            s += w[i];
        }
        if (s > 1e-290)
            for (int i = 0; i < n; ++i) w[i] = w[i] / s;
        else
            std::fill(w.begin(), w.end(), 1.0 / n);
    }

    void average() {
        double sx = 0.0, sy = 0.0;
        for (int i = 0; i < n; ++i) {
            sx += w[i] * x[i];
            sy += w[i] * y[i];
        }
        mx = sx;
        my = sy;
        double a = 0.0, b = 0.0, c = 0.0, m0 = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0, m4 = 0.0, m5 = 0.0, m6 = 0.0;
        for (int i = 0; i < n; ++i) {
            const double dx = x[i] - sx, dy = y[i] - sy, wi = w[i];
            a += wi * (dx * dx);
            b += wi * (dx * dy);
            c += wi * (dy * dy);
            m0 += wi * lin[0][i];
            m1 += wi * lin[1][i];
            m2 += wi * lin[2][i];
            m3 += wi * lin[3][i];
            m4 += wi * lin[4][i];
            m5 += wi * lin[5][i];
            m6 += wi * lin[6][i];
        }
        cxx = a;
        cxy = b;
        cyy = c;
        const double m[7] = {m0, m1, m2, m3, m4, m5, m6};
        std::copy(m, m + 7, mean);
    }

    // The smallest radius that holds 95% of the weight. The weights are counted in whole numbers, so they can be added
    // in any order: buckets by distance find the neighbourhood, and only that one bucket is sorted.
    void radius() {
        double most = 0.0;
        std::int64_t all = 0;
        for (int i = 0; i < n; ++i) {
            const double dx = x[i] - mx, dy = y[i] - my;
            t1[i] = dx * dx + dy * dy;
            most = std::max(most, t1[i]);
            q[i] = static_cast<std::int64_t>(std::floor(w[i] * 1099511627776.0));
            all += q[i];
        }
        const std::int64_t need = (all * 95 + 99) / 100;
        constexpr int B = 512;
        std::int64_t bucket[B] = {};
        const double scale = most > 0.0 ? (B - 1) / most : 0.0;
        for (int i = 0; i < n; ++i) {
            from[i] = static_cast<int>(t1[i] * scale);
            bucket[from[i]] += q[i];
        }
        std::int64_t sum = 0;
        int k = 0;
        while (k < B - 1 && sum + bucket[k] < need) sum += bucket[k++];
        ring.clear();
        for (int i = 0; i < n; ++i)
            if (from[i] == k) ring.emplace_back(t1[i], q[i]);
        std::sort(ring.begin(), ring.end());
        double d2 = most;
        for (const auto& [d, c] : ring) {
            sum += c;
            if (sum >= need) {
                d2 = d;
                break;
            }
        }
        r95 = std::sqrt(d2);
    }
    std::vector<std::pair<double, std::int64_t>> ring;

    void resample(int m) {                           // m particles from the n there are
        const double h = p.spread, u = uniform(k_pick, picks);
        double last = 0.0;
        for (int i = 0; i < n; ++i) {
            last += w[i];
            t2[i] = last;                            // the running sum
        }
        // the regression of each linear state on the position, from the cloud before the draw
        const double a = cxx + 1e-12, b = cxy, d = cyy + 1e-12, det = a * d - b * b;
        double G[7][2];
        for (int j = 0; j < 7; ++j) {
            const double* l = lin[j].data();
            double sx = 0.0, sy = 0.0;
            for (int i = 0; i < n; ++i) {
                const double dl = w[i] * (l[i] - mean[j]);
                sx += dl * (x[i] - mx);
                sy += dl * (y[i] - my);
            }
            G[j][0] = (sx * d - sy * b) / det;
            G[j][1] = (sy * a - sx * b) / det;
        }
        const double l11 = std::sqrt(a), l21 = b / l11, l22 = std::sqrt(std::max(d - l21 * l21, 0.0));
        gauss_pairs(k_spread, 2 * static_cast<std::uint64_t>(n) * picks, m, z1.data(), z2.data());
        const double k = std::sqrt(1.0 - h * h) - 1.0, step = last / m;
        for (int j = 0, i = 0; j < m; ++j) {
            const double pos = (j + u) * step;
            while (i < n - 1 && t2[i] <= pos) ++i;
            from[j] = i;
        }
        for (int j = 0; j < m; ++j) {                // how far each copy moves, then where from
            const double dx = x[from[j]] - mx, dy = y[from[j]] - my;
            t1[j] = k * dx + h * (l11 * z1[j]);
            pred[j] = k * dy + h * (l21 * z1[j] + l22 * z2[j]);
        }
        for (int j = 0; j < m; ++j) like[j] = x[from[j]] + t1[j];
        x.swap(like);
        for (int j = 0; j < m; ++j) like[j] = y[from[j]] + pred[j];
        y.swap(like);
        for (int s = 0; s < 7; ++s) {
            const double* l = lin[s].data();
            for (int j = 0; j < m; ++j) like[j] = (l[from[j]] + G[s][0] * t1[j]) + G[s][1] * pred[j];
            lin[s].swap(like);
        }
        n = m;                                       // (the arrays keep their size: every loop runs to n)
        std::fill(w.begin(), w.end(), 1.0 / n);
        ++picks;
    }
};

struct Plane {
    double h, gx, gy, miss;
};
Plane plane(const std::vector<double>& grid, int R, int C, double x, double y, double sx, double sy) {
    sx = std::min(std::max(sx, 0.5), 8.0);
    sy = std::min(std::max(sy, 0.5), 8.0);
    double h[25], u[25], v[25], m = 0.0, a = 0.0, b = 0.0, miss = 0.0;
    for (int i = 0; i < 25; ++i) {
        u[i] = (i % 5 - 2) * 0.5;
        v[i] = (i / 5 - 2) * 0.5;
        h[i] = height_in(grid.data(), R, C, x + sx * u[i], y + sy * v[i]);
        m += h[i];
        a += h[i] * u[i];
        b += h[i] * v[i];
    }
    m = m / 25.0;
    a = a / 12.5;
    b = b / 12.5;
    for (int i = 0; i < 25; ++i) {
        const double e = h[i] - ((m + a * u[i]) + b * v[i]);
        miss += e * e;
    }
    return {m, a / sx, b / sy, miss / 25.0};
}

class KalmanFilter final : public Filter {           // the baseline: x, y, then the same seven linear states
public:
    KalmanFilter(const Ground& g_, const std::vector<double>& map_, const Params& p_, double x0, double y0, double sigma)
        : Filter(g_, map_, p_) {
        s[0] = x0;
        s[1] = y0;
        P[0][0] = P[1][1] = sigma * sigma;
        linear_cov(P, 2, p);
        settle();
    }
    void camera(double vx, double vy, double zx, double zy) override {
        const double vs[2] = {vx, vy}, zs[2] = {zx, zy};
        for (int a = 0; a < 2; ++a) {
            const int c = 2 + VX + a;
            const double v = vs[a], k = 1.0 + mean[SC], u = v - mean[VX + a];
            double PH[9];
            for (int i = 0; i < 9; ++i) PH[i] = u * P[i][2 + SC] - k * P[i][c];
            const double S = (u * PH[2 + SC] - k * PH[c]) + p.cam * p.cam;
            take(PH, S, zs[a] - (v - s[c]) * (1.0 + s[2 + SC]));
        }
    }
    void move(int, double vx, double vy) override {
        const double dt = p.dt, mvx = (vx - mean[VX]) * dt, mvy = (vy - mean[VY]) * dt;
        for (int a = 0; a < 2; ++a) {
            const int v = 2 + VX + a;
            s[a] = s[a] + ((a ? vy : vx) - s[v]) * dt;
            for (int j = 0; j < 9; ++j) P[a][j] = P[a][j] - dt * P[v][j];
            for (int i = 0; i < 9; ++i) P[i][a] = P[i][a] - dt * P[i][v];
            P[a][a] = P[a][a] + p.jitter * p.jitter;
        }
        const double rho = rexp(-(std::fabs(mvx) + std::fabs(mvy)) / p.map_len);
        const double fade = time_update(P, 2, p, rho);
        s[2 + VX] = s[2 + VX] + dt * s[2 + AX];
        s[2 + VY] = s[2 + VY] + dt * s[2 + AY];
        s[2 + HE] = fade * s[2 + HE];
        s[2 + ME] = rho * s[2 + ME];
    }
    int laser(double own, double z) override {
        const Plane f = plane(map, g.rows, g.cols, s[0], s[1], std::sqrt(P[0][0]), std::sqrt(P[1][1]));
        double PH[9];
        for (int i = 0; i < 9; ++i) PH[i] = ((P[i][2 + ME] - P[i][2 + HE]) - f.gx * P[i][0]) - f.gy * P[i][1];
        const double S = (((PH[2 + ME] - PH[2 + HE]) - f.gx * PH[0]) - f.gy * PH[1]) + (p.laser * p.laser + f.miss);
        const double nu = z - (((own - s[2 + HE]) - f.h) + s[2 + ME]);
        if (nu * nu > p.gate * p.gate * S) return R_OTHER;
        take(PH, S, nu);
        return R_GROUND;
    }
    bool check() override { return false; }
    void settle() override {
        mx = s[0];
        my = s[1];
        cxx = P[0][0];
        cxy = P[0][1];
        cyy = P[1][1];
        std::copy(s + 2, s + 9, mean);
        r95 = ellipse_r95(cxx, cxy, cyy);
    }

private:
    double s[9] = {};
    Cov<9> P;
    void take(const double* PH, double S, double nu) {
        for (int j = 0; j < 9; ++j) s[j] = s[j] + (PH[j] / S) * nu;
        P.down(PH, S);
    }
};

void limit(double& ax, double& ay, double most) {
    const double n = std::sqrt(ax * ax + ay * ay);
    if (n <= most) return;
    ax = ax * (most / n);
    ay = ay * (most / n);
}

}  // namespace

double fast_exp(double x) { return vexp(x); }
void fast_gauss(std::uint64_t key, std::uint64_t start, int n, double* out) {
    const std::vector<double> v = gauss(key, start, n);
    std::copy(v.begin(), v.end(), out);
}
double phi(double x) {
    const double a = std::fabs(x), t = 1.0 / (1.0 + 0.2316419 * a);
    double p = PHI_C[0];
    for (int i = 1; i < 5; ++i) p = p * t + PHI_C[i];
    const double q = vexp(-0.5 * (a * a)) / SQRT_2PI * (p * t);
    return x >= 0 ? 1.0 - q : q;
}

// ---------------------------------------------------------------- the ground, plans, the wider berth
int Ground::cell(double x, double y) const {
    const int c = static_cast<int>(clip(std::floor(x + 0.5), 0.0, cols - 1));
    const int r = static_cast<int>(clip(std::floor(y + 0.5), 0.0, rows - 1));
    return r * cols + c;
}
bool Ground::inside(double x, double y) const { return x >= -0.5 && x < cols - 0.5 && y >= -0.5 && y < rows - 0.5; }

Ground ground_of(const Map& m) {
    Ground g;
    g.rows = m.rows;
    g.cols = m.cols;
    const std::vector<double> wl = m.water_levels();
    g.surf.resize(m.size());
    for (int i = 0; i < m.size(); ++i) g.surf[i] = std::isnan(wl[i]) ? m.height[i] : std::max(m.height[i], wl[i]);
    g.top = ground_top(m);
    g.cover = m.obstacle;
    return g;
}

double height_at(const std::vector<double>& grid, int rows, int cols, double x, double y) {
    return height_in(grid.data(), rows, cols, x, y);
}

std::vector<double> map_error(const Ground& g, std::uint64_t key, double sigma, double length) {
    const int R = g.rows, C = g.cols, n = R * C + (R * C) % 2;
    std::vector<double> e = gauss(key, 0, n);
    e.resize(static_cast<std::size_t>(R) * C);
    const double a = rexp(-1.0 / length), b = std::sqrt(1.0 - a * a);
    for (int r = 0; r < R; ++r)
        for (int c = 1; c < C; ++c) e[r * C + c] = a * e[r * C + c - 1] + b * e[r * C + c];
    for (int r = 1; r < R; ++r)
        for (int c = 0; c < C; ++c) e[r * C + c] = a * e[(r - 1) * C + c] + b * e[r * C + c];
    for (int i = 0; i < R * C; ++i) e[i] = g.cover[i] == WATER ? 0.0 : sigma * e[i];
    return e;
}

Plan plan_of(const Airspace& air, const std::vector<int>& voxels, double dt) {
    const int R = air.R, C = air.C;
    struct P3 { int c, r, k; };
    std::vector<P3> pts;
    for (int v : voxels) pts.push_back({v % C, v % (R * C) / C, v / (R * C)});
    std::vector<double> ts{0.0};
    for (std::size_t i = 1; i < pts.size(); ++i)
        ts.push_back(ts.back() + move_time(pts[i].r - pts[i - 1].r, pts[i].c - pts[i - 1].c, pts[i].k - pts[i - 1].k));
    Plan out;
    out.total = ts.back();
    const int n = static_cast<int>(std::ceil(out.total / dt));
    std::size_t j = 0;
    for (int i = 0; i <= n; ++i) {
        const double t = i * dt;
        if (t >= out.total || pts.size() == 1) {
            const P3& q = pts.back();
            out.at.insert(out.at.end(), {double(q.c), double(q.r), air.alt[q.k]});
            continue;
        }
        while (ts[j + 1] <= t) ++j;
        const double g = (t - ts[j]) / (ts[j + 1] - ts[j]);
        const P3 &a = pts[j], &b = pts[j + 1];
        const double a0 = air.alt[a.k], a1 = air.alt[b.k];
        out.at.insert(out.at.end(), {a.c + g * (b.c - a.c), a.r + g * (b.r - a.r), a0 + g * (a1 - a0)});
    }
    return out;
}

Airspace wide_berth(const Airspace& air, const std::vector<int>& pads, double margin, double pad) {
    Airspace out = air;
    const int L = air.L, R = air.R, C = air.C, m = static_cast<int>(std::floor(margin));
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            bool at_pad = false;
            for (int q : pads) {
                const int dr = r - q / C, dc = c - q % C;
                at_pad = at_pad || dr * dr + dc * dc <= pad * pad;
            }
            if (at_pad) continue;
            for (int k = 0; k < L; ++k) {
                char ok = 1;
                for (int dr = -m; dr <= m && ok; ++dr)
                    for (int dc = -m; dc <= m && ok; ++dc) {
                        if (dr * dr + dc * dc > margin * margin) continue;
                        const int rr = r + dr, cc = c + dc;
                        if (rr < 0 || rr >= R || cc < 0 || cc >= C || !air.free[(k * R + rr) * C + cc]) ok = 0;
                    }
                out.free[(k * R + r) * C + c] = ok;
            }
        }
    return out;
}

// ---------------------------------------------------------------- waking up lost: what it flies
int clear_level(const Airspace& air) {
    const int N = air.R * air.C;
    for (int k = 0; k < air.L; ++k)
        if (std::all_of(air.free.begin() + k * N, air.free.begin() + (k + 1) * N, [](char f) { return f != 0; })) return k;
    return air.L - 1;                                // (none does: the highest there is)
}

namespace {

Plan search_plan(const Airspace& air, int low, int high, double bx, double by, const Params& p) {
    const double dt = p.dt, mx = (air.C - 1) / 2.0, my = (air.R - 1) / 2.0, rad = p.circle;
    const double z0 = air.alt[low], z1 = air.alt[high], rise = (high - low) * move_time(0, 0, 1);
    const double dx = bx - mx, dy = by - my, far = std::sqrt(dx * dx + dy * dy);
    const double ux = far > 1e-9 ? dx / far : 1.0, uy = far > 1e-9 ? dy / far : 0.0;
    const double way = std::fabs(far - rad), side = rad > far ? 1.0 : -1.0;
    Plan out;
    const int n = static_cast<int>(std::ceil(p.give_up / dt));
    out.total = n * dt;
    for (int i = 0; i <= n; ++i) {
        const double t = i * dt;
        if (t < rise) {
            out.at.insert(out.at.end(), {bx, by, z0 + (z1 - z0) * (t / rise)});
            continue;
        }
        const double s = (t - rise) * AIR.speed;
        if (s < way) {
            const double q = far + side * s;
            out.at.insert(out.at.end(), {mx + q * ux, my + q * uy, z1});
            continue;
        }
        const double turn = (s - way) / (TWO_PI * rad);
        double sn, cs;
        sincos_turns(turn - std::floor(turn), sn, cs);
        out.at.insert(out.at.end(), {mx + rad * (ux * cs - uy * sn), my + rad * (uy * cs + ux * sn), z1});
    }
    return out;
}

// The planner starts from the lowest free voxel over a cell, so it is lent an airspace where the ones below the
// drone's level are taken.
Plan route_from(const Airspace& air, int level, double x, double y, int goal, bool stealth, const Params& p, Run& run) {
    const int m = static_cast<int>(std::floor(p.margin));
    const int r = static_cast<int>(clip(std::floor(y + 0.5), m, air.R - 1 - m)), c = static_cast<int>(clip(std::floor(x + 0.5), m, air.C - 1 - m));
    for (int berth = 1; berth >= 0; --berth) {
        Airspace lent = berth ? wide_berth(air, {goal}, p.margin, p.pad) : air;
        for (int k = 0; k < level; ++k) lent.free[(k * air.R + r) * air.C + c] = 0;
        const Flight f = fly(lent, r * air.C + c, goal, stealth);
        run.voxels = f.voxels;
        run.nodes = f.nodes;
        if (f.found) break;
    }
    return plan_of(air, run.voxels, p.dt);
}

}  // namespace

// ---------------------------------------------------------------- a flight
Run navigate(const Ground& g, const Plan& plan, std::uint64_t key, const Mode& mode, const Params& p, const Options& o,
             const std::vector<double>* onboard, const Search* search) {
    const double dt = p.dt;
    std::uint64_t k_[STREAMS];
    for (int j = 0; j < STREAMS; ++j) k_[j] = look_seed(key, j);
    const double *at = nullptr, *pad = nullptr;
    const double* surf = g.surf.data();
    auto surface = [&](double x, double y) { return height_in(surf, g.rows, g.cols, x, y); };
    int n_plan = 0, i0 = 0, n = 0, quiet = 0;
    double total = 0.0, down = 0.0, drop = 0.0;
    auto leg = [&](const Plan& q, int from) {        // a plan flown from step `from`: its pad, the landing, the last step
        at = q.at.data();
        n_plan = static_cast<int>(q.at.size() / 3);
        pad = at + 3 * (n_plan - 1);
        total = q.total;
        down = std::max(p.sink_min, (pad[2] - surface(pad[0], pad[1])) / p.sink);
        drop = total + p.hold;
        i0 = from;
        n = i0 + static_cast<int>(std::ceil((o.land ? drop + down : total) / dt));
    };
    leg(plan, 0);
    bool searching = search != nullptr;
    if (searching) {
        drop = std::numeric_limits<double>::infinity();
        n = n_plan - 1;
    }
    Plan route;                                      // the one it makes when it has found itself
    Run run;
    if (onboard) run.onboard = *onboard;
    else {
        run.onboard = map_error(g, k_[S_MAP], p.map, p.map_len);
        for (std::size_t i = 0; i < run.onboard.size(); ++i) run.onboard[i] = surf[i] + run.onboard[i];
    }
    const std::vector<double> g0 = gauss(k_[S_START], 0, 2), gi = gauss(k_[S_INS], 0, 4);
    std::vector<double> walk, wander, zl, zc;
    auto draws = [&] {                               // the errors step by step (a longer flight draws the same and then more)
        walk = gauss(k_[S_WALK], 0, 2 * n);
        wander = gauss(k_[S_ALT], 0, 2 * (n + 1));
        zl = gauss(k_[S_LASER], 0, 2 * (n + 1));
        zc = gauss(k_[S_CAM], 0, 2 * n);
    };
    draws();
    const double walk_sd = p.ins_walk * std::sqrt(dt), fade = rexp(-dt / p.alt_tau);
    const double scale = p.cam_scale * gauss(k_[S_SCALE], 0, 2)[0];
    double bx = p.ins_v * gi[0], by = p.ins_v * gi[1];
    const double ax = p.ins_a * gi[2], ay = p.ins_a * gi[3];
    double eh = p.alt * wander[0];

    double x = at[0] - (p.start * g0[0] + o.off_x), y = at[1] - (p.start * g0[1] + o.off_y), h = at[2] - eh;
    std::unique_ptr<Filter> flt;
    Params many = p;
    many.particles = p.lost_particles;
    if (searching) {
        x = search->x;
        y = search->y;
        flt = std::make_unique<ParticleFilter>(g, run.onboard, many, key, at[0], at[1], p.lost_start);
        flt->lost = true;
        flt->home_x = at[0];
        flt->home_y = at[1];
        run.early = o.early;
    } else if (mode.particles) flt = std::make_unique<ParticleFilter>(g, run.onboard, p, key, at[0], at[1], p.start);
    else flt = std::make_unique<KalmanFilter>(g, run.onboard, p, at[0], at[1], p.start);
    flt->settle();
    run.dots = mode.particles ? o.dots : 0;
    double cx = 0.0, cy = 0.0, cz = 0.0, flown = 0.0, measured = 0.0, h_drop = h;
    int reading = R_NONE, end = LANDED;
    for (int i = 0;; ++i) {
        const double own = h + eh, eh_hat = flt->mean[HE];
        run.truth.insert(run.truth.end(), {x, y, h});
        run.est.insert(run.est.end(), {flt->mx, flt->my, own - eh_hat});
        run.cov.insert(run.cov.end(), {flt->cxx, flt->cxy, flt->cyy});
        run.r95.push_back(flt->r95);
        const int state = flt->alarmed || flt->r95 > p.lost ? LOST : flt->r95 > p.ok ? DEGRADED : OK;
        run.state.push_back(state);
        run.reading.push_back(reading);
        run.ground.push_back(measured);
        run.cloud.push_back(flt->picks + flt->restarts);
        if (searching && run.early) flt->dots(run.early, run.early_dot);
        else if (!searching && run.dots) flt->dots(run.dots, run.dot);
        ++run.steps;
        if (searching) {
            quiet = state == OK ? quiet + 1 : 0;
            // it has found itself: a route from here, and fewer particles
            if (quiet > static_cast<int>(std::lround(p.find / dt))) {
                searching = false;
                run.found = i;
                route = route_from(*search->air, search->level, flt->mx, flt->my, search->goal, search->stealth, p, run);
                leg(route, i);
                draws();
                flt->lost = false;
                flt->thin(static_cast<int>(p.particles), key);
            }
        }
        const double t = (i - i0) * dt;
        if (o.stop) {
            if (!g.inside(x, y)) end = LEFT;
            else if (i * dt >= 2.0 && t < drop && h < g.top[g.cell(x, y)]) end = TOUCHED;
        }
        if (i == n || end != LANDED) {
            run.vel.insert(run.vel.end(), {0.0, 0.0, 0.0});
            if (searching && end == LANDED) end = FLYING;   // (it never found itself, and is still up there)
            break;
        }
        // the autopilot: the plan's velocity, and its estimate steered onto the plan
        const double *a = at + 3 * std::min(i - i0, n_plan - 1), *b = at + 3 * std::min(i - i0 + 1, n_plan - 1);
        double wx = p.gain * (a[0] - flt->mx), wy = p.gain * (a[1] - flt->my);
        limit(wx, wy, p.corr);
        if (searching && state == LOST) wx = wy = 0.0;   // (no use steering by a guess: it flies the pattern from where it is)
        double dx = wx - cx, dy = wy - cy;
        limit(dx, dy, p.corr_rate * dt);
        cx = cx + dx;
        cy = cy + dy;
        const double vx = (b[0] - a[0]) / dt + cx, vy = (b[1] - a[1]) / dt + cy;
        const double wz = std::min(std::max(p.gain * (a[2] - (own - eh_hat)), -p.corr), p.corr);
        cz = cz + std::min(std::max(wz - cz, -p.corr_rate * dt), p.corr_rate * dt);
        double vz = (b[2] - a[2]) / dt + cz;
        // the inertial unit and the camera feel the velocity it really flies
        const double ix = vx + bx, iy = vy + by;
        if (mode.camera && g.cover[g.cell(x, y)] != WATER)
            flt->camera(ix, iy, vx * (1.0 + scale) + p.cam * zc[2 * i], vy * (1.0 + scale) + p.cam * zc[2 * i + 1]);
        flt->move(i, ix, iy);
        x = x + vx * dt;
        y = y + vy * dt;
        if (o.land && !searching && t + dt > drop) {               // coming down, onto the ground that is really there
            if (t <= drop) h_drop = h;
            const double q = std::min((t + dt - drop) / down, 1.0);
            double h1 = surface(x, y);
            h1 = h_drop + (h1 - h_drop) * (q * q * (3.0 - 2.0 * q));
            vz = (h1 - h) / dt;
            h = h1;
        } else h = h + vz * dt;
        run.vel.insert(run.vel.end(), {vx, vy, vz});
        bx = (bx + ax * dt) + walk[2 * i] * walk_sd;
        by = (by + ay * dt) + walk[2 * i + 1] * walk_sd;
        eh = fade * eh + p.alt * std::sqrt(1.0 - fade * fade) * wander[2 * (i + 1)];
        // the laser: one reading per metre flown along the route
        reading = R_NONE;
        flown = flown + std::sqrt(vx * vx + vy * vy) * dt;
        if (!searching && t + dt > total) flown = 0.0;
        if (flown >= p.spacing) {
            flown = flown - p.spacing;
            if (mode.laser) {
                const int c = g.cover[g.cell(x, y)];
                double shorter = 0.0;
                if ((c == TREE || c == ROCK) && uniform(k_[S_CROWN], 2 * i) < p.canopy) {
                    const double lo = c == TREE ? p.crown_lo : p.rock_lo, hi = c == TREE ? p.crown_hi : p.rock_hi;
                    shorter = lo + (hi - lo) * uniform(k_[S_CROWN], 2 * i + 1);
                }
                const double z = ((h - surface(x, y)) - shorter) + p.laser * zl[2 * i];
                reading = flt->laser(h + eh, z);
                measured = (h + eh) - z;
                if (flt->check()) run.alarms.push_back(i * dt + dt);
            }
        }
        flt->settle();
    }
    run.end = end;
    run.seconds = (run.steps - 1) * dt;
    run.error = std::sqrt((x - pad[0]) * (x - pad[0]) + (y - pad[1]) * (y - pad[1]));
    run.route = std::min(i0 + n_plan - 1, run.steps - 1);
    return run;
}

Run wake(const Ground& g, const Airspace& air, int start, int goal, bool stealth, std::uint64_t key, const Params& p, const Options& o) {
    double ex = 0.0, ey = 0.0;                       // drawn again until both are under the cut
    for (int j = 0;; ++j) {
        const std::vector<double> z = gauss(look_seed(key, S_START), 2 * j, 2);
        ex = p.lost_start * z[0];
        ey = p.lost_start * z[1];
        if (std::fabs(ex) <= p.lost_cut && std::fabs(ey) <= p.lost_cut) break;
    }
    const int low = air.voxel(start) / (air.R * air.C), high = std::max(low, clear_level(air));
    const double x = start % air.C, y = start / air.C;
    const Search s{&air, goal, high, x, y, stealth};
    return navigate(g, search_plan(air, low, high, x + ex, y + ey, p), key, MODES[3], p, o, nullptr, &s);
}

std::vector<double> bound(const Ground& g, const Run& run, const Mode& mode, const Params& given) {
    Params p = given;
    p.map_assumed = p.map;                           // the errors as they are
    const double dt = p.dt;
    Cov<9> P;
    P[0][0] = P[1][1] = p.start * p.start;
    linear_cov(P, 2, p);
    std::vector<double> out;
    auto take = [&](const double* H, double R) {     // one scalar measurement with row H and noise R
        double PH[9], S = R;
        for (int i = 0; i < 9; ++i) {
            PH[i] = 0.0;
            for (int j = 0; j < 9; ++j) PH[i] += P[i][j] * H[j];
        }
        for (int i = 0; i < 9; ++i) S += H[i] * PH[i];
        P.down(PH, S);
    };
    for (int i = 0; i < run.steps; ++i) {
        const double *at = &run.truth[3 * i], *v = &run.vel[3 * i];
        if (run.reading[i] != R_NONE) {              // every reading counts as if it had met the ground
            const double e = 0.5;
            double H[9] = {};
            H[0] = -(height_at(g.surf, g.rows, g.cols, at[0] + e, at[1]) - height_at(g.surf, g.rows, g.cols, at[0] - e, at[1])) / (2.0 * e);
            H[1] = -(height_at(g.surf, g.rows, g.cols, at[0], at[1] + e) - height_at(g.surf, g.rows, g.cols, at[0], at[1] - e)) / (2.0 * e);
            H[2 + HE] = -1.0;
            H[2 + ME] = g.cover[g.cell(at[0], at[1])] == WATER ? 0.0 : 1.0;      // (the map has no error on water)
            take(H, p.laser * p.laser);
        }
        out.push_back(std::sqrt(P[0][0] + P[1][1]));
        if (mode.camera && g.cover[g.cell(at[0], at[1])] != WATER)
            for (int a = 0; a < 2; ++a) {
                double H[9] = {};
                H[2 + VX + a] = -1.0;
                H[2 + SC] = v[a];
                take(H, p.cam * p.cam);
            }
        for (int a = 0; a < 2; ++a) {
            for (int j = 0; j < 9; ++j) P[a][j] = P[a][j] - dt * P[2 + a][j];
            for (int j = 0; j < 9; ++j) P[j][a] = P[j][a] - dt * P[j][2 + a];
        }
        time_update(P, 2, p, rexp(-(std::fabs(v[0]) + std::fabs(v[1])) * dt / p.map_len));
    }
    return out;
}

std::vector<Run> batch(const Ground& g, const std::vector<Job>& jobs, int threads) {
    std::vector<Run> out(jobs.size());
    ThreadPool pool(threads < 1 ? ThreadPool::hardware() : threads);
    for (std::size_t i = 0; i < jobs.size(); ++i)
        pool.run([&, i] {
            const Job& j = jobs[i];
            out[i] = navigate(g, *j.plan, j.key, MODES[j.mode], j.p, j.o);
        });
    pool.wait();
    return out;
}

std::vector<Run> wake_batch(const Ground& g, const Airspace& air, const std::vector<Lost>& jobs, const Params& p, const Options& o, int threads) {
    std::vector<Run> out(jobs.size());
    ThreadPool pool(threads < 1 ? ThreadPool::hardware() : threads);
    for (std::size_t i = 0; i < jobs.size(); ++i)
        pool.run([&, i] { out[i] = wake(g, air, jobs[i].start, jobs[i].goal, jobs[i].stealth, jobs[i].key, p, o); });
    pool.wait();
    return out;
}

// ---------------------------------------------------------------- the digest
namespace {

struct Fnv {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    void add(double v) {
        std::uint64_t b;
        std::memcpy(&b, &v, 8);
        for (int k = 0; k < 8; ++k) {
            h ^= (b >> (8 * k)) & 0xff;
            h *= 0x100000001b3ULL;
        }
    }
    template <class T>
    Fnv& all(const std::vector<T>& v) {
        for (const T& q : v) add(static_cast<double>(q));
        return *this;
    }
};

}  // namespace

std::string digest_text(const Map& m) {
    const Airspace air = make_airspace(m);
    const Ground g = ground_of(m);
    const Params p;
    std::string out;
    char line[512];
    for (int k : {2, 19}) {
        const Preset& pr = m.presets[k];
        const Flight f = fly(wide_berth(air, {pr.start, pr.goal}, p.margin, p.pad), pr.start, pr.goal, true);
        const Plan plan = plan_of(air, f.voxels, p.dt);
        std::snprintf(line, sizeof line, "nav %s path %d voxels %zu %016llx plan %016llx\n", m.theme.c_str(), k + 1, f.voxels.size(),
                      static_cast<unsigned long long>(Fnv().all(f.voxels).h), static_cast<unsigned long long>(Fnv().all(plan.at).h));
        out += line;
        for (int q = 0; q < 7; ++q) {                // the six modes, then all sensors 10 m off (so the alarm goes)
            Options o;
            o.dots = 30;
            if (q == 6) {
                o.off_x = 6.0;
                o.off_y = -8.0;
                o.stop = false;
            }
            const int mode = q == 6 ? 3 : q;
            const Run r = navigate(g, plan, look_seed(static_cast<std::uint64_t>(m.seed), k), MODES[mode], p, o);
            Fnv h;
            h.all(r.truth).all(r.vel).all(r.est).all(r.cov).all(r.r95).all(r.state).all(r.reading).all(r.ground).all(r.cloud);
            h.all(r.alarms).all(r.onboard).all(r.dot);
            std::uint64_t e;
            std::memcpy(&e, &r.error, 8);
            std::snprintf(line, sizeof line, "nav %s path %d %s%s end %d steps %d alarms %zu clouds %d error %016llx run %016llx\n",
                          m.theme.c_str(), k + 1, MODES[mode].name, q == 6 ? " off" : "", r.end, r.steps, r.alarms.size(),
                          r.cloud.back(), static_cast<unsigned long long>(e), static_cast<unsigned long long>(h.h));
            out += line;
        }
        // and waking up lost
        Options o;
        o.dots = 30;
        o.early = 200;
        const Run r = wake(g, air, pr.start, pr.goal, true, look_seed(static_cast<std::uint64_t>(m.seed), k), p, o);
        Fnv h;
        h.all(r.truth).all(r.vel).all(r.est).all(r.cov).all(r.r95).all(r.state).all(r.reading).all(r.ground).all(r.cloud);
        h.all(r.alarms).all(r.onboard).all(r.early_dot).all(r.dot);
        std::uint64_t e;
        std::memcpy(&e, &r.error, 8);
        std::snprintf(line, sizeof line, "nav %s path %d lost end %d steps %d found %d voxels %zu %016llx error %016llx run %016llx\n", m.theme.c_str(),
                      k + 1, r.end, r.steps, r.found, r.voxels.size(), static_cast<unsigned long long>(Fnv().all(r.voxels).h),
                      static_cast<unsigned long long>(e), static_cast<unsigned long long>(h.h));
        out += line;
    }
    return out;
}

}  // namespace nav
}  // namespace robotnav
