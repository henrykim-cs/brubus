// Towers as radars, in C++: robotnav/radar.py's chain operation for operation (see the header and that file).
// Every sum runs in the same order as the reference and nothing is fused (-ffp-contract=off), so the results are the
// reference's to the last bit wherever the reference's own arithmetic is +, -, *, / and sqrt; NumPy's FFT is never
// used there, only this FFT, which the reference spells out in the same butterfly order.
#include "robotnav/radar.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "robotnav/thread_pool.hpp"

namespace robotnav {
namespace radar {

namespace {

constexpr double C0 = 299792458.0;
constexpr double PI = 3.141592653589793;
constexpr double HALF_PI = 1.5707963267948966;
constexpr double LN2 = 0.6931471805599453;
constexpr double SQRT_HALF = 0.7071067811865476;
constexpr std::uint64_t GOLDEN = 0x9E3779B97F4A7C15ULL;
constexpr int AT_MOVERS = 0;
constexpr int AT_NOISE = 2 * MAXMOVERS;
constexpr int PER_PANEL_NOISE = 2 * NB * NC * NS;
constexpr int AT_RAIN = AT_NOISE + 4 * PER_PANEL_NOISE;
constexpr int PER_DET = 10;
constexpr int BEAM_ID[NB] = {0, 1, 3};
constexpr double PANEL[4][4] = {{0, 1, 1, 0}, {1, 0, 0, -1}, {0, -1, -1, 0}, {-1, 0, 0, 1}};   // bx, bz, rx, rz
constexpr int TRAIN_OFF[NTRAIN] = {-10, -9, -8, -7, -6, -5, -4, -3, 3, 4, 5, 6, 7, 8, 9, 10};
constexpr double WIND_DIR[2] = {0.8645071866841927, 0.5026204573745306};   // dynamics.js's direction, normalised

// the series' coefficients, exactly as the reference's (1/19 ... 1 for log; Taylor terms, highest first)
constexpr double LOG_C[] = {0x1.af286bca1af28p-5, 0x1.e1e1e1e1e1e1ep-5, 0x1.1111111111111p-4, 0x1.3b13b13b13b14p-4, 0x1.745d1745d1746p-4, 0x1.c71c71c71c71cp-4, 0x1.2492492492492p-3, 0x1.999999999999ap-3, 0x1.5555555555555p-2, 1.0};
constexpr double SIN_C[] = {0x1.952c77030ad4ap-49, -0x1.ae7f3e733b81fp-41, 0x1.6124613a86d09p-33, -0x1.ae64567f544e4p-26, 0x1.71de3a556c734p-19, -0x1.a01a01a01a01ap-13, 0x1.1111111111111p-7, -0x1.5555555555555p-3, 1.0};
constexpr double COS_C[] = {-0x1.6827863b97d97p-53, 0x1.ae7f3e733b81fp-45, -0x1.93974a8c07c9dp-37, 0x1.1eed8eff8d898p-29, -0x1.27e4fb7789f5cp-22, 0x1.a01a01a01a01ap-16, -0x1.6c16c16c16c17p-10, 0x1.5555555555555p-5, -0x1.0000000000000p-1, 1.0};
constexpr double ATAN_C[] = {-0x1.642c8590b2164p-5, 0x1.8618618618618p-5, -0x1.af286bca1af28p-5, 0x1.e1e1e1e1e1e1ep-5, -0x1.1111111111111p-4, 0x1.3b13b13b13b14p-4, -0x1.745d1745d1746p-4, 0x1.c71c71c71c71cp-4, -0x1.2492492492492p-3, 0x1.999999999999ap-3, -0x1.5555555555555p-2, 1.0};
constexpr double EXP_C[] = {0x1.e542ba4020225p-62, 0x1.2f49b46814157p-57, 0x1.6827863b97d97p-53, 0x1.952c77030ad4ap-49, 0x1.ae7f3e733b81fp-45, 0x1.ae7f3e733b81fp-41, 0x1.93974a8c07c9dp-37, 0x1.6124613a86d09p-33, 0x1.1eed8eff8d898p-29, 0x1.ae64567f544e4p-26, 0x1.27e4fb7789f5cp-22, 0x1.71de3a556c734p-19, 0x1.a01a01a01a01ap-16, 0x1.a01a01a01a01ap-13, 0x1.6c16c16c16c17p-10, 0x1.1111111111111p-7, 0x1.5555555555555p-5, 0x1.5555555555555p-3, 0x1.0000000000000p-1, 1.0, 1.0};

inline void cmul(double ar, double ai, double br, double bi, double& r, double& i) {
    r = ar * br - ai * bi;
    i = ar * bi + ai * br;
}

// the constants that follow from the parameters
struct Derived {
    Params p;
    double lam, dr, dv, rspan, vspan, tilt_s, tilt_c, gain, sum_ws2;
    double ws[NS], wc[NC];
    double tw32r[32], tw32i[32], tw128r[128], tw128i[128];
    int br32[32], br128[128];
    double dvar[NC];
};

Derived make_derived(const Params& p);
Derived& D() {
    static Derived d = make_derived(Params{});
    return d;
}

// The hot paths, written without branches or library calls so the compiler can run several at once; the arithmetic
// is exactly the reference's.
inline double log_tail(double m, int e) {
    const double s = (m - 1.0) / (m + 1.0);
    const double z = s * s;
    double p = LOG_C[0];
    for (int i = 1; i < 10; ++i) p = p * z + LOG_C[i];
    return e * LN2 + (2.0 * s) * p;
}

inline double rlog_normal(double x) {                // x a positive normal number: frexp by its bits
    std::uint64_t bits;
    std::memcpy(&bits, &x, 8);
    int e = static_cast<int>((bits >> 52) & 0x7ff) - 1022;
    const std::uint64_t mb = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FE0000000000000ULL;
    double m;
    std::memcpy(&m, &mb, 8);
    const bool small = m < SQRT_HALF;
    m = small ? m * 2.0 : m;
    e = small ? e - 1 : e;
    return log_tail(m, e);
}

inline void sincos_fast(double t, double& sn, double& cs) {
    const double q = std::floor(t * 4.0 + 0.5);
    const double x = (t * 4.0 - q) * HALF_PI;
    const double z = x * x;
    double ps = SIN_C[0];
    for (int i = 1; i < 9; ++i) ps = ps * z + SIN_C[i];
    double pc = COS_C[0];
    for (int i = 1; i < 10; ++i) pc = pc * z + COS_C[i];
    const double s = x * ps, co = pc;
    const long long k = static_cast<long long>(q) & 3;    // q mod 4 (q is a whole number; two's complement)
    const double a = (k & 1) ? co : s, b = (k & 1) ? s : co;
    sn = (k & 2) ? -a : a;
    cs = ((k + 1) & 2) ? -b : b;
}

}  // namespace

// ---------------------------------------------------------------- arithmetic
double rlog(double x) {
    if (!(x >= 2.2250738585072014e-308) || x > 1.7976931348623157e308) {   // subnormal, zero or not finite
        int e;
        double m = std::frexp(x, &e);
        if (m < SQRT_HALF) {
            m = m * 2.0;
            e = e - 1;
        }
        return log_tail(m, e);
    }
    return rlog_normal(x);
}

void sincos_turns(double t, double& sn, double& cs) {
    sincos_fast(t, sn, cs);
}

double rexp(double x) {
    const double k = std::floor(x / LN2 + 0.5);
    const double r = x - k * LN2;
    double p = EXP_C[0];
    for (int i = 1; i < 21; ++i) p = p * r + EXP_C[i];
    return std::ldexp(p, static_cast<int>(k));
}

double ratan(double x) {
    const bool neg = x < 0;
    if (neg) x = -x;
    const bool inv = x > 1.0;
    if (inv) x = 1.0 / x;
    x = x / (1.0 + std::sqrt(1.0 + x * x));
    x = x / (1.0 + std::sqrt(1.0 + x * x));
    const double z = x * x;
    double p = ATAN_C[0];
    for (int i = 1; i < 12; ++i) p = p * z + ATAN_C[i];
    double a = 4.0 * (x * p);
    if (inv) a = HALF_PI - a;
    return neg ? -a : a;
}

double ratan2(double y, double x) {
    if (x > 0) return ratan(y / x);
    if (x < 0) return y >= 0 ? ratan(y / x) + PI : ratan(y / x) - PI;
    return y > 0 ? HALF_PI : (y < 0 ? -HALF_PI : 0.0);
}

// ---------------------------------------------------------------- random numbers
std::uint64_t mix64(std::uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double uniform(std::uint64_t key, std::uint64_t k) {
    return static_cast<double>(mix64(key + (k + 1) * GOLDEN) >> 11) * (1.0 / 9007199254740992.0);
}

std::uint64_t look_seed(std::uint64_t seed, std::uint64_t number) { return mix64(mix64(seed) + (number + 1) * GOLDEN); }

namespace {

// a complex standard normal from uniforms at and at + 1 of a stream (Box-Muller): (re, im)
inline void gauss(std::uint64_t key, std::uint64_t at, double& re, double& im) {
    const double u1 = uniform(key, at), u2 = uniform(key, at + 1);
    const double g = std::sqrt(-2.0 * rlog_normal(1.0 - u1));    // 1 - u1 is at least 2^-53: normal
    double s, c;
    sincos_fast(u2, s, c);
    re = g * c;
    im = g * s;
}

// n of them from position `at`, each times `scale`
void gauss_block(std::uint64_t key, std::uint64_t at, int n, double scale, double* re, double* im) {
    constexpr int B = 256;
    double u1[B], u2[B];
    for (int s0 = 0; s0 < n; s0 += B) {
        const int m = std::min(B, n - s0);
        const std::uint64_t base = at + 2 * static_cast<std::uint64_t>(s0) + 1;
        for (int i = 0; i < m; ++i) {
            const std::uint64_t k = base + 2 * static_cast<std::uint64_t>(i);
            u1[i] = static_cast<double>(mix64(key + k * GOLDEN) >> 11) * (1.0 / 9007199254740992.0);
            u2[i] = static_cast<double>(mix64(key + (k + 1) * GOLDEN) >> 11) * (1.0 / 9007199254740992.0);
        }
        for (int i = 0; i < m; ++i) {
            const double g = std::sqrt(-2.0 * rlog_normal(1.0 - u1[i]));
            double sn, cs;
            sincos_fast(u2[i], sn, cs);
            re[s0 + i] = g * cs * scale;
            im[s0 + i] = g * sn * scale;
        }
    }
}

// ---------------------------------------------------------------- FFT (iterative radix 2, decimation in time)
// The same FFT on m rows at once: element k of row r at [k * m + r] (each butterfly as fft's, the rows side by side)
void fft_rows(double* re, double* im, int n, int m, const int* br, const double* twr, const double* twi) {
    for (int k = 0; k < n; ++k) {
        const int q = br[k];
        if (k < q) {
            std::swap_ranges(re + k * m, re + (k + 1) * m, re + q * m);
            std::swap_ranges(im + k * m, im + (k + 1) * m, im + q * m);
        }
    }
    for (int mm = 2; mm <= n; mm *= 2) {
        const int h = mm / 2, step = n / mm;
        for (int b = 0; b < n; b += mm)
            for (int j = 0; j < h; ++j) {
                const double wr = twr[j * step], wi = twi[j * step];
                double* ur = re + (b + j) * m;
                double* ui = im + (b + j) * m;
                double* vr = re + (b + h + j) * m;
                double* vi = im + (b + h + j) * m;
                for (int r = 0; r < m; ++r) {
                    const double tr = wr * vr[r] - wi * vi[r];
                    const double ti = wr * vi[r] + wi * vr[r];
                    const double a = ur[r], c = ui[r];
                    ur[r] = a + tr;
                    ui[r] = c + ti;
                    vr[r] = a - tr;
                    vi[r] = c - ti;
                }
            }
    }
}

void bitrev(int n, int* out) {
    int bits = 0;
    while ((1 << bits) < n) ++bits;
    for (int i = 0; i < n; ++i) {
        int r = 0;
        for (int b = 0; b < bits; ++b)
            if (i & (1 << b)) r |= 1 << (bits - 1 - b);
        out[i] = r;
    }
}

double seqsum(const double* a, int n) {
    double t = 0.0;
    for (int i = 0; i < n; ++i) t += a[i];
    return t;
}

Derived make_derived(const Params& p) {
    Derived d;
    d.p = p;
    d.lam = C0 / p.fc;
    d.dr = C0 / (2.0 * p.bw);
    d.dv = d.lam / (2.0 * NC * p.tc);
    d.rspan = NS * d.dr;
    d.vspan = NC * d.dv;
    sincos_turns(p.tilt_deg / 360.0, d.tilt_s, d.tilt_c);
    for (int j = 0; j < 32; ++j) {
        double s, c;
        sincos_turns(static_cast<double>(j) / 32, s, c);
        d.tw32r[j] = c;
        d.tw32i[j] = -s;
    }
    for (int j = 0; j < 128; ++j) {
        double s, c;
        sincos_turns(static_cast<double>(j) / 128, s, c);
        d.tw128r[j] = c;
        d.tw128i[j] = -s;
    }
    bitrev(32, d.br32);
    bitrev(128, d.br128);
    for (int i = 0; i < NS; ++i) d.ws[i] = 0.5 - 0.5 * d.tw32r[i];
    for (int i = 0; i < NC; ++i) d.wc[i] = 0.5 - 0.5 * d.tw128r[i];
    double ws2[NS], wc2[NC];
    for (int i = 0; i < NS; ++i) ws2[i] = d.ws[i] * d.ws[i];
    for (int i = 0; i < NC; ++i) wc2[i] = d.wc[i] * d.wc[i];
    const double sws = seqsum(d.ws, NS), swc = seqsum(d.wc, NC), swc2 = seqsum(wc2, NC);
    d.sum_ws2 = seqsum(ws2, NS);
    d.gain = 8.0 * (sws * sws) * (swc * swc) / (d.sum_ws2 * swc2);
    for (int k = 0; k < NC; ++k) {
        double a = 0.0, b = 0.0;
        for (int c = 0; c < NC; ++c) {
            const int j = (c * k) % NC;
            a += d.wc[c] * d.tw128r[j];
            b += d.wc[c] * d.tw128i[j];
        }
        d.dvar[k] = swc2 - (a * a + b * b) / NC;
    }
    return d;
}

double chan_power(const Derived& d, double r, double rcs) {
    const double q = 10.0 / r;
    const double q2 = q * q;
    return d.p.snr10 / d.gain * (q2 * q2) * ((rcs > 0 ? rcs : d.p.rcs) / d.p.rcs);
}

int panel_of(double dx, double dz) {
    for (int p = 0; p < 4; ++p) {
        const double along = dx * PANEL[p][0] + dz * PANEL[p][1], across = dx * PANEL[p][2] + dz * PANEL[p][3];
        if (across < along && across >= -along) return p;
    }
    return -1;
}

// the four (or the searched three) azimuth beams' weights for a plane wave of phase steps u across and w up
void beam_weights(double ur, double ui, double wr, double wi, double out[4][2]) {
    const double er = 1.0 + wr, ei = wi;
    for (int b = 0; b < 4; ++b) {
        double qr, qi;
        switch (b) {
            case 0: qr = ur; qi = ui; break;
            case 1: qr = ui; qi = -ur; break;
            case 2: qr = -ur; qi = -ui; break;
            default: qr = -ui; qi = ur;
        }
        double ar = 0.0, ai = 0.0, pr = 1.0, pi = 0.0;
        for (int m = 0; m < 4; ++m) {
            ar = ar + pr;
            ai = ai + pi;
            if (m < 3) cmul(pr, pi, qr, qi, pr, pi);
        }
        cmul(er, ei, ar, ai, out[b][0], out[b][1]);
    }
}

void phasors(double cr, double ci, int n, double* re, double* im) {
    double pr = 1.0, pi = 0.0;
    for (int k = 0; k < n; ++k) {
        re[k] = pr;
        im[k] = pi;
        cmul(pr, pi, cr, ci, pr, pi);
    }
}

struct Seen {
    int p;
    double r, v, psa, pse;
};

bool scatterer(const Derived& d, double dx, double dy, double dz, double vx, double vy, double vz, Seen& s) {
    const double r = std::sqrt(dx * dx + dy * dy + dz * dz);
    const int p = panel_of(dx, dz);
    if (p < 0 || r <= 0) return false;
    const double bx = PANEL[p][0], bz = PANEL[p][1], rx = PANEL[p][2], rz = PANEL[p][3];
    s.p = p;
    s.r = r;
    s.v = (dx * vx + dy * vy + dz * vz) / r;
    s.psa = 0.5 * ((dx * rx + dz * rz) / r);
    s.pse = 0.5 * (((dx * bx + dz * bz) * d.tilt_s + dy * d.tilt_c) / r);
    return true;
}

void turn(double t, double& c, double& s) { sincos_turns(t, s, c); }   // (cos, sin) of a phase in turns

struct Term {
    int p;
    double r, v, psa, pse, Ar, Ai, ar, ai, br, bi, ur, ui, wr, wi;
};

std::vector<Term> mover_terms(const Derived& d, const std::vector<Mover>& movers, std::uint64_t key) {
    if (static_cast<int>(movers.size()) > MAXMOVERS) {
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
        throw std::invalid_argument("at most 64 movers a look");
#else
        std::abort();                                 // (the WebAssembly build has no exceptions)
#endif
    }
    std::vector<Term> terms;
    for (std::size_t i = 0; i < movers.size(); ++i) {
        const Mover& m = movers[i];
        Seen s;
        double gr, gi;
        gauss(key, AT_MOVERS + 2 * i, gr, gi);
        if (!scatterer(d, m.dx, m.dy, m.dz, m.vx, m.vy, m.vz, s)) continue;
        Term t;
        t.p = s.p;
        t.r = s.r;
        t.v = s.v;
        t.psa = s.psa;
        t.pse = s.pse;
        const double amp = std::sqrt(chan_power(d, s.r, m.rcs) * 0.5);
        t.Ar = amp * gr;
        t.Ai = amp * gi;
        turn(s.r / d.rspan, t.ar, t.ai);
        turn(s.v / d.vspan, t.br, t.bi);
        turn(s.psa, t.ur, t.ui);
        turn(s.pse, t.wr, t.wi);
        terms.push_back(t);
    }
    return terms;
}

double rain_k(const Derived& d, double rate) {
    if (rate <= 0) return 0.0;
    const double z = 200.0 * rexp(1.6 * rlog(rate)) * 1e-18;
    const double lam2 = d.lam * d.lam;
    const double eta = (PI * PI * PI * PI * PI) * 0.93 * z / (lam2 * lam2);
    const double omega = HALF_PI / d.p.rain_sectors * d.p.el_span;
    return chan_power(d, 1.0, eta * d.dr * omega);
}

void rain_shape(const Derived& d, double vbar, double sigma, double* sq) {
    double sp[NC];
    for (int k = 0; k < NC; ++k) {
        const double v = (k >= NC / 2 ? k - NC : k) * d.dv;
        double t = 0.0;
        for (int m = -2; m <= 2; ++m) {
            const double q = (v - vbar + m * d.vspan) / sigma;
            t += rexp(-0.5 * (q * q));
        }
        sp[k] = t;
    }
    const double tot = seqsum(sp, NC);
    for (int k = 0; k < NC; ++k) sq[k] = std::sqrt(sp[k] / tot);
}

double interp(double mm, double m0, double mp) {
    const double den = mm - 2.0 * m0 + mp;
    if (!(den < 0)) return 0.0;
    const double dd = 0.5 * (mm - mp) / den;
    return dd < -0.5 ? -0.5 : (dd > 0.5 ? 0.5 : dd);
}

inline int signed_bin(int k) { return k >= NC / 2 ? k - NC : k; }

// a mover's value in range bin r and Doppler bin k after the windows, FFTs and canceller
void response(const Derived& d, const Term& m, int r, int k, double& outr, double& outi) {
    double qr, qi;
    cmul(m.ar, m.ai, d.tw32r[r % NS], d.tw32i[r % NS], qr, qi);
    double rr = 0.0, ri = 0.0, pr = 1.0, pi = 0.0;
    for (int s = 0; s < NS; ++s) {
        rr = rr + d.ws[s] * pr;
        ri = ri + d.ws[s] * pi;
        cmul(pr, pi, qr, qi, pr, pi);
    }
    double mr = 0.0, mi = 0.0;
    pr = 1.0;
    pi = 0.0;
    for (int c = 0; c < NC; ++c) {
        mr = mr + pr;
        mi = mi + pi;
        cmul(pr, pi, m.br, m.bi, pr, pi);
    }
    mr = mr / NC;
    mi = mi / NC;
    const int kk = ((k % NC) + NC) % NC;
    const double tr = d.tw128r[kk], ti = d.tw128i[kk];
    cmul(m.br, m.bi, tr, ti, qr, qi);
    double dr = 0.0, di = 0.0, er = 1.0, ei = 0.0;
    pr = 1.0;
    pi = 0.0;
    for (int c = 0; c < NC; ++c) {
        double a, b;
        cmul(mr, mi, er, ei, a, b);
        dr = dr + d.wc[c] * (pr - a);
        di = di + d.wc[c] * (pi - b);
        cmul(pr, pi, qr, qi, pr, pi);
        cmul(er, ei, tr, ti, er, ei);
    }
    double a, b;
    cmul(m.Ar, m.Ai, rr, ri, a, b);
    cmul(a, b, dr, di, outr, outi);
}

}  // namespace

const Params& params() { return D().p; }
void set_params(const Params& p) { D() = make_derived(p); }
double gain() { return D().gain; }

double rain_sigma(double wind) {
    const Derived& d = D();
    const double r = 10.0;
    const double th_az = 0.886 * 2.0 / 4.0, th_el = 0.886 * 2.0 / 2.0;
    const double s_az = th_az / 2.3548, s_el = th_el / 2.3548;
    const double se = d.tilt_s, ce = d.tilt_c, vf = d.p.rain_fall;
    const double across = wind * ce * s_az * SQRT_HALF;
    const double up = s_el * std::sqrt((vf * ce) * (vf * ce) + 0.5 * (wind * se) * (wind * se));
    const double h = d.p.eye;
    const double shear = wind / (7.0 * h) * (r * s_el * ce) * SQRT_HALF;
    const double hft = std::max(h / 0.3048, 10.0);
    const double base = 0.177 + 0.000823 * hft;
    const double sig_u = 0.1 * wind * rexp(-0.4 * rlog(base));
    const double lu = hft / rexp(1.2 * rlog(base)) * 0.3048;
    const double gusts = sig_u * std::sqrt(1.0 - rexp(-(r * th_az) / lu));
    return std::sqrt(across * across + up * up + shear * shear + gusts * gusts);
}

// ---------------------------------------------------------------- a tower and its clutter
Tower::Tower(double x_, double y_, double z_, std::vector<Scatterer> sc)
    : x(x_), y(y_), z(z_), scatterers(std::move(sc)), clr(4 * NB * NS, 0.0), cli(4 * NB * NS, 0.0) {
    const Derived& d = D();
    for (const Scatterer& q : scatterers) {
        Seen s;
        if (!scatterer(d, q.dx, q.dy, q.dz, 0.0, 0.0, 0.0, s)) continue;
        const double amp = std::sqrt(chan_power(d, s.r, q.rcs));
        double sn, cs;
        sincos_turns(q.phase, sn, cs);
        const double Ar = amp * cs, Ai = amp * sn;
        double ur, ui, wr, wi, ar, ai;
        turn(s.psa, ur, ui);
        turn(s.pse, wr, wi);
        turn(s.r / d.rspan, ar, ai);
        double asr[NS], asi[NS];
        phasors(ar, ai, NS, asr, asi);
        double bw[4][2];
        beam_weights(ur, ui, wr, wi, bw);
        for (int j = 0; j < NB; ++j) {
            double cr, ci;
            cmul(Ar, Ai, bw[BEAM_ID[j]][0], bw[BEAM_ID[j]][1], cr, ci);
            for (int n = 0; n < NS; ++n) {
                double tr, ti;
                cmul(cr, ci, asr[n], asi[n], tr, ti);
                clr[(s.p * NB + j) * NS + n] += tr;
                cli[(s.p * NB + j) * NS + n] += ti;
            }
        }
    }
}

std::vector<Scatterer> clutter_of(const Map& t, const Airspace& air, int n, std::uint64_t seed) {
    const Derived& d = D();
    const std::vector<double> top = ground_top(t);
    const int tr = air.towers[n].first, tc = air.towers[n].second;
    const double E = air.eyes[n];
    const std::uint64_t key = look_seed(seed, 1000 + static_cast<std::uint64_t>(n));
    const int reach = static_cast<int>(AIR.sight);
    std::vector<Scatterer> out;
    for (int r = std::max(0, tr - reach); r < std::min(t.rows, tr + reach + 1); ++r)
        for (int c = std::max(0, tc - reach); c < std::min(t.cols, tc + reach + 1); ++c) {
            if (r == tr && c == tc) continue;
            const int ob = t.obstacle[t.at(r, c)];
            const double extra = ob == TREE ? AIR.tree : (ob == ROCK ? AIR.rock : 0.0);
            const double base = top[t.at(r, c)] - extra;
            const double a = base + extra / 2;
            const int dr = r - tr, dc = c - tc;
            const double dy = a - E;
            const double d2 = static_cast<double>(dr * dr + dc * dc) + dy * dy;
            if (d2 > AIR.sight * AIR.sight) continue;
            const int steps = std::max(std::abs(dr), std::abs(dc));
            bool clear = true;
            for (int j = 1; j < steps; ++j) {
                const double fr = static_cast<double>(j) / steps;
                const int rr = static_cast<int>(std::floor(tr + fr * dr + 0.5));
                const int cc = static_cast<int>(std::floor(tc + fr * dc + 0.5));
                if (top[t.at(rr, cc)] > E + fr * (a - E)) {
                    clear = false;
                    break;
                }
            }
            if (!clear) continue;
            double rcs;
            if (ob == TREE) rcs = d.p.tree;
            else if (ob == ROCK) rcs = d.p.rock;
            else {
                const double g = ob == WATER ? d.p.gamma_water : d.p.gamma;
                rcs = g * std::max((E - a) / std::sqrt(d2), 0.01);
            }
            out.push_back({static_cast<double>(dc), dy, static_cast<double>(dr), rcs,
                           uniform(key, static_cast<std::uint64_t>(r) * t.cols + c)});
        }
    return out;
}

Tower tower_of(const Map& m, const Airspace& air, int n) {
    return Tower(static_cast<double>(air.towers[n].second), air.eyes[n], static_cast<double>(air.towers[n].first),
                 clutter_of(m, air, n));
}

// ---------------------------------------------------------------- one look
Look look(const Tower& tower, const std::vector<Mover>& movers, std::uint64_t key, const Weather& w,
          const std::vector<int>& panels, bool keep, bool cancel, Probe probe) {
    const Derived& d = D();
    const int P = static_cast<int>(panels.size());
    const std::vector<Term> terms = mover_terms(d, movers, key);
    const int J = d.p.rain_sectors;
    const int per_panel_rain = 2 * (NS - RMIN) * J * NC;
    const std::uint64_t at_dets = AT_RAIN + 4 * static_cast<std::uint64_t>(per_panel_rain);

    // The data are laid out so that each FFT runs across many rows at once (the same butterflies, row by row, as the
    // reference's): [panel][beam][sample][chirp] for the range FFT, [panel][beam][chirp][range bin] for the Doppler.
    const int PLANE = NC * NS;
    std::vector<double> yr(static_cast<std::size_t>(P) * NB * PLANE), yi(yr.size());
    {
        std::vector<double> gr(static_cast<std::size_t>(NB) * PLANE), gi(gr.size());
        for (int j = 0; j < P; ++j) {
            const int p = panels[j];
            gauss_block(key, AT_NOISE + static_cast<std::uint64_t>(p) * PER_PANEL_NOISE, NB * PLANE, 2.0, gr.data(), gi.data());
            for (int b = 0; b < NB; ++b) {
                double* R = &yr[(static_cast<std::size_t>(j) * NB + b) * PLANE];
                double* I = &yi[(static_cast<std::size_t>(j) * NB + b) * PLANE];
                const double* clr = &tower.clr[(p * NB + b) * NS];
                const double* cli = &tower.cli[(p * NB + b) * NS];
                for (int c = 0; c < NC; ++c)
                    for (int s = 0; s < NS; ++s) {
                        R[s * NC + c] = gr[(b * NC + c) * NS + s] + clr[s];
                        I[s * NC + c] = gi[(b * NC + c) * NS + s] + cli[s];
                    }
            }
        }
    }
    for (const Term& m : terms) {
        const auto it = std::find(panels.begin(), panels.end(), m.p);
        if (it == panels.end()) continue;
        const int j = static_cast<int>(it - panels.begin());
        double asr[NS], asi[NS], bcr[NC], bci[NC];
        phasors(m.ar, m.ai, NS, asr, asi);
        phasors(m.br, m.bi, NC, bcr, bci);
        double bw[4][2];
        beam_weights(m.ur, m.ui, m.wr, m.wi, bw);
        for (int b = 0; b < NB; ++b) {
            double Ar, Ai;
            cmul(m.Ar, m.Ai, bw[BEAM_ID[b]][0], bw[BEAM_ID[b]][1], Ar, Ai);
            double* R = &yr[(static_cast<std::size_t>(j) * NB + b) * PLANE];
            double* I = &yi[(static_cast<std::size_t>(j) * NB + b) * PLANE];
            double qr[NC], qi[NC];
            for (int c = 0; c < NC; ++c) cmul(Ar, Ai, bcr[c], bci[c], qr[c], qi[c]);
            for (int s = 0; s < NS; ++s)
                for (int c = 0; c < NC; ++c) {
                    double tr, ti;
                    cmul(qr[c], qi[c], asr[s], asi[s], tr, ti);
                    R[s * NC + c] += tr;
                    I[s * NC + c] += ti;
                }
        }
    }
    for (int pb = 0; pb < P * NB; ++pb) {
        double* R = &yr[static_cast<std::size_t>(pb) * PLANE];
        double* I = &yi[static_cast<std::size_t>(pb) * PLANE];
        for (int s = 0; s < NS; ++s)
            for (int c = 0; c < NC; ++c) {
                R[s * NC + c] = R[s * NC + c] * d.ws[s];
                I[s * NC + c] = I[s * NC + c] * d.ws[s];
            }
        fft_rows(R, I, NS, NC, d.br32, d.tw32r, d.tw32i);
    }

    // rain, added after the range FFT
    const double kr = rain_k(d, w.rain);
    if (kr > 0) {
        const double sigma = w.sigma < 0 ? rain_sigma(w.wind) : w.sigma;
        const int rows = (NS - RMIN) * J;
        std::vector<double> gr(static_cast<std::size_t>(rows) * NC), gi(gr.size()), tr_(gr.size()), ti_(gr.size());
        for (int j = 0; j < P; ++j) {
            const int p = panels[j];
            const double bx = PANEL[p][0], bz = PANEL[p][1], rx = PANEL[p][2], rz = PANEL[p][3];
            const std::uint64_t at = AT_RAIN + static_cast<std::uint64_t>(p) * per_panel_rain;
            gauss_block(key, at, static_cast<int>(gr.size()), SQRT_HALF, gr.data(), gi.data());
            std::vector<std::array<double, 8>> beams(J);
            for (int sj = 0; sj < J; ++sj) {
                const double th = -0.125 + (sj + 0.5) / (4 * J);
                double sn, cs;
                sincos_turns(th, sn, cs);
                const double dhx = sn * rx + cs * bx, dhz = sn * rz + cs * bz;
                const double vbar = w.wind * d.tilt_c * (WIND_DIR[0] * dhx + WIND_DIR[1] * dhz) + d.p.rain_fall * d.tilt_s;
                double sq[NC];
                rain_shape(d, vbar, sigma, sq);
                for (int rb = 0; rb < NS - RMIN; ++rb)
                    for (int k = 0; k < NC; ++k) {
                        gr[(rb * J + sj) * NC + k] *= sq[k];
                        gi[(rb * J + sj) * NC + k] *= sq[k];
                    }
                double ur, ui;
                turn(0.5 * sn, ur, ui);
                double bw[4][2];
                beam_weights(ur, ui, 1.0, 0.0, bw);
                for (int b = 0; b < NB; ++b) {
                    beams[sj][2 * b] = bw[BEAM_ID[b]][0];
                    beams[sj][2 * b + 1] = bw[BEAM_ID[b]][1];
                }
            }
            // back to the chirps, z(c) = sum_k x_k e^{+2 pi i c k / N}, as conj(FFT(conj x)): all the rows at once
            for (int row = 0; row < rows; ++row)
                for (int k = 0; k < NC; ++k) {
                    tr_[k * rows + row] = gr[row * NC + k];
                    ti_[k * rows + row] = -gi[row * NC + k];
                }
            fft_rows(tr_.data(), ti_.data(), NC, rows, d.br128, d.tw128r, d.tw128i);
            for (int rb = RMIN; rb < NS; ++rb) {
                const double amp = std::sqrt(kr / ((rb * d.dr) * (rb * d.dr)));
                const int lo = (rb - 1) % NS, hi = (rb + 1) % NS;
                for (int sj = 0; sj < J; ++sj) {
                    const int row = (rb - RMIN) * J + sj;
                    for (int b = 0; b < NB; ++b) {
                        const double cr = beams[sj][2 * b] * amp, ci = beams[sj][2 * b + 1] * amp;
                        double* R = &yr[(static_cast<std::size_t>(j) * NB + b) * PLANE];
                        double* I = &yi[(static_cast<std::size_t>(j) * NB + b) * PLANE];
                        for (int c = 0; c < NC; ++c) {
                            double tr, ti;
                            cmul(cr, ci, tr_[c * rows + row], -ti_[c * rows + row], tr, ti);
                            R[lo * NC + c] += tr * -8.0;
                            I[lo * NC + c] += ti * -8.0;
                            R[rb * NC + c] += tr * 16.0;
                            I[rb * NC + c] += ti * 16.0;
                            R[hi * NC + c] += tr * -8.0;
                            I[hi * NC + c] += ti * -8.0;
                        }
                    }
                }
            }
        }
    }

    // to [chirp][range bin]; the canceller, the Doppler window and FFT, into [panel][beam][Doppler bin][range bin]
    std::vector<double> zr(yr.size()), zi(yr.size()), pw(yr.size());
    for (int pb = 0; pb < P * NB; ++pb) {
        const double* R = &yr[static_cast<std::size_t>(pb) * PLANE];
        const double* I = &yi[static_cast<std::size_t>(pb) * PLANE];
        double* Zr = &zr[static_cast<std::size_t>(pb) * PLANE];
        double* Zi = &zi[static_cast<std::size_t>(pb) * PLANE];
        for (int s = 0; s < NS; ++s)
            for (int c = 0; c < NC; ++c) {
                Zr[c * NS + s] = R[s * NC + c];
                Zi[c * NS + s] = I[s * NC + c];
            }
        if (cancel) {
            double mr[NS], mi[NS];
            for (int s = 0; s < NS; ++s) {
                mr[s] = Zr[s];
                mi[s] = Zi[s];
            }
            for (int c = 1; c < NC; ++c)
                for (int s = 0; s < NS; ++s) {
                    mr[s] += Zr[c * NS + s];
                    mi[s] += Zi[c * NS + s];
                }
            for (int s = 0; s < NS; ++s) {
                mr[s] = mr[s] / NC;
                mi[s] = mi[s] / NC;
            }
            for (int c = 0; c < NC; ++c)
                for (int s = 0; s < NS; ++s) {
                    Zr[c * NS + s] = Zr[c * NS + s] - mr[s];
                    Zi[c * NS + s] = Zi[c * NS + s] - mi[s];
                }
        }
        for (int c = 0; c < NC; ++c)
            for (int s = 0; s < NS; ++s) {
                Zr[c * NS + s] = Zr[c * NS + s] * d.wc[c];
                Zi[c * NS + s] = Zi[c * NS + s] * d.wc[c];
            }
        fft_rows(Zr, Zi, NC, NS, d.br128, d.tw128r, d.tw128i);
        double* W = &pw[static_cast<std::size_t>(pb) * PLANE];
        for (int q = 0; q < PLANE; ++q) W[q] = Zr[q] * Zr[q] + Zi[q] * Zi[q];
    }
    // CFAR along Doppler: each cell's training cells added in the reference's order
    const double alpha = d.p.alpha;
    std::vector<double> S(pw.size());
    std::vector<char> over(pw.size());
    for (int pb = 0; pb < P * NB; ++pb) {
        const double* W = &pw[static_cast<std::size_t>(pb) * PLANE];
        double* T = &S[static_cast<std::size_t>(pb) * PLANE];
        char* O = &over[static_cast<std::size_t>(pb) * PLANE];
        for (int k = 0; k < NC; ++k) {
            double t[NS];
            for (int r = 0; r < NS; ++r) t[r] = 0.0;
            for (int q = 0; q < NTRAIN; ++q) {
                const double* Wq = &W[((k + TRAIN_OFF[q] + NC) % NC) * NS];
                for (int r = 0; r < NS; ++r) t[r] = t[r] + Wq[r];
            }
            for (int r = 0; r < NS; ++r) {
                T[k * NS + r] = t[r];
                O[k * NS + r] = r >= RMIN && k != 0 && W[k * NS + r] > alpha * t[r];
            }
        }
    }
    auto at = [&](int j, int b, int r, int k) { return ((static_cast<std::size_t>(j) * NB + b) * NC + k) * NS + r; };
    auto hit = [&](int j, int b, int r, int k) { return over[at(j, b, r, k)] != 0; };

    Look out;
    for (char h : over) out.hits += h;
    if (probe.panel >= 0) {
        const auto it = std::find(panels.begin(), panels.end(), probe.panel);
        out.probe = it == panels.end() ? 0 : hit(static_cast<int>(it - panels.begin()), probe.beam, probe.rbin, probe.dbin);
    }

    // peaks of the cells over threshold (in any beam), over their eight neighbours
    std::vector<double> big(static_cast<std::size_t>(P) * NS * NC);
    std::vector<int> best(big.size());
    for (int j = 0; j < P; ++j)
        for (int r = 0; r < NS; ++r)
            for (int k = 0; k < NC; ++k) {
                int bb = 0;
                double m = pw[at(j, 0, r, k)];
                for (int b = 1; b < NB; ++b)
                    if (pw[at(j, b, r, k)] > m) {
                        m = pw[at(j, b, r, k)];
                        bb = b;
                    }
                big[(static_cast<std::size_t>(j) * NS + r) * NC + k] = m;
                best[(static_cast<std::size_t>(j) * NS + r) * NC + k] = bb;
            }
    auto BIG = [&](int j, int r, int k) { return big[(static_cast<std::size_t>(j) * NS + r) * NC + k]; };
    for (int j = 0; j < P; ++j) {
        const int p = panels[j];
        for (int r = RMIN; r < NS; ++r)
            for (int ki = -NC / 2; ki < NC / 2; ++ki) {
                const int k = (ki + NC) % NC;
                if (!(hit(j, 0, r, k) || hit(j, 1, r, k) || hit(j, 2, r, k))) continue;
                const int ks = signed_bin(k);
                const double me = BIG(j, r, k);
                bool peak = true;
                for (int dr = -1; dr <= 1 && peak; ++dr)
                    for (int dk = -1; dk <= 1; ++dk) {
                        if (!(dr || dk)) continue;
                        const int r2 = r + dr, k2 = (k + dk + NC) % NC;
                        if (r2 < RMIN || r2 >= NS || k2 == 0) continue;
                        const double o = BIG(j, r2, k2);
                        const int ks2 = signed_bin(k2);
                        if (o > me || (o == me && (r2 < r || (r2 == r && ks2 < ks)))) {
                            peak = false;
                            break;
                        }
                    }
                if (!peak) continue;

                // measure it
                const int bj = best[(static_cast<std::size_t>(j) * NS + r) * NC + k];
                auto mag = [&](int rr, int kk) { return std::sqrt(pw[at(j, bj, ((rr % NS) + NS) % NS, ((kk % NC) + NC) % NC)]); };
                const double dr = interp(mag(r - 1, k), mag(r, k), mag(r + 1, k));
                const double dk = interp(mag(r, k - 1), mag(r, k), mag(r, k + 1));
                const double rng = (r + dr) * d.dr;
                const double vel = (ks + dk) * d.dv;
                const double G = d.sum_ws2 * d.dvar[k];
                const double Sx = S[at(j, bj, r, k)];
                const double L = Sx / NTRAIN;
                const double infl = std::max(1.0, L / (8.0 * G));
                const std::uint64_t base = at_dets + static_cast<std::uint64_t>(PER_DET) * out.dets.size();
                double gr[5], gi[5];
                for (int q = 0; q < 5; ++q) gauss(key, base + 2 * q, gr[q], gi[q]);
                double b2r = std::sqrt(8.0 * G * infl) * SQRT_HALF * gr[0];
                double b2i = std::sqrt(8.0 * G * infl) * SQRT_HALF * gi[0];
                const double sd = std::sqrt(2.0 * G * infl) * SQRT_HALF;
                double dch[4][2];
                for (int m = 0; m < 4; ++m) {
                    dch[m][0] = sd * gr[1 + m];
                    dch[m][1] = sd * gi[1 + m];
                }
                for (const Term& m_ : terms) {
                    if (m_.p != p) continue;
                    double rsr, rsi;
                    response(d, m_, r, k, rsr, rsi);
                    double bw[4][2];
                    beam_weights(m_.ur, m_.ui, m_.wr, m_.wi, bw);
                    double a_, b_;
                    cmul(rsr, rsi, bw[2][0], bw[2][1], a_, b_);
                    b2r = b2r + a_;
                    b2i = b2i + b_;
                    double qr, qi;
                    cmul(rsr, rsi, 1.0 - m_.wr, -m_.wi, qr, qi);
                    for (int m = 0; m < 4; ++m) {
                        dch[m][0] += qr;
                        dch[m][1] += qi;
                        cmul(qr, qi, m_.ur, m_.ui, qr, qi);
                    }
                }
                const double Y[4][2] = {{zr[at(j, 0, r, k)], zi[at(j, 0, r, k)]},
                                        {zr[at(j, 1, r, k)], zi[at(j, 1, r, k)]},
                                        {b2r, b2i},
                                        {zr[at(j, 2, r, k)], zi[at(j, 2, r, k)]}};
                double ch[4][2];
                for (int m = 0; m < 4; ++m) {
                    double ar = 0.0, ai = 0.0;
                    for (int b = 0; b < 4; ++b) {
                        const double y0 = Y[b][0], y1 = Y[b][1];
                        double r2, i2;
                        switch ((m * b) % 4) {
                            case 0: r2 = y0; i2 = y1; break;
                            case 1: r2 = -y1; i2 = y0; break;
                            case 2: r2 = -y0; i2 = -y1; break;
                            default: r2 = y1; i2 = -y0;
                        }
                        ar = ar + r2;
                        ai = ai + i2;
                    }
                    ch[m][0] = ar / 4.0;
                    ch[m][1] = ai / 4.0;
                }
                double mags[32];
                for (int q = 0; q < 32; ++q) {
                    double ar = 0.0, ai = 0.0;
                    for (int m = 0; m < 4; ++m) {
                        const int t_ = (m * q) % 32;
                        double a_, b_;
                        cmul(ch[m][0], ch[m][1], d.tw32r[t_], d.tw32i[t_], a_, b_);
                        ar = ar + a_;
                        ai = ai + b_;
                    }
                    mags[q] = std::sqrt(ar * ar + ai * ai);
                }
                int qb = 0;
                for (int q = 1; q < 32; ++q)
                    if (mags[q] > mags[qb]) qb = q;
                double psa = (qb + interp(mags[(qb + 31) % 32], mags[qb], mags[(qb + 1) % 32])) / 32.0;
                if (psa >= 0.5) psa -= 1.0;
                double ur, ui;
                turn(psa, ur, ui);
                double sr = 0.0, si = 0.0, xr = 0.0, xi = 0.0, pr = 1.0, pi = 0.0;
                for (int m = 0; m < 4; ++m) {
                    double a_, b_;
                    cmul(ch[m][0], ch[m][1], pr, -pi, a_, b_);
                    sr = sr + a_;
                    si = si + b_;
                    cmul(dch[m][0], dch[m][1], pr, -pi, a_, b_);
                    xr = xr + a_;
                    xi = xi + b_;
                    cmul(pr, pi, ur, ui, pr, pi);
                }
                const double den = sr * sr + si * si;
                const double tt = den > 0 ? -((xi * sr - xr * si) / den) : 0.0;
                const double pse = ratan(tt) / PI;
                const double da = 2.0 * psa, de = 2.0 * pse;
                const double dn2 = 1.0 - da * da - de * de;
                const double dn = dn2 > 0 ? std::sqrt(dn2) : 0.0;
                const double bx = PANEL[p][0], bz = PANEL[p][1], rx = PANEL[p][2], rz = PANEL[p][3];
                const double fwd = de * d.tilt_s + dn * d.tilt_c;
                const double dx = da * rx + fwd * bx, dz = da * rz + fwd * bz;
                const double dy = de * d.tilt_c - dn * d.tilt_s;
                const double h = std::sqrt(dx * dx + dz * dz);
                const double pwr = pw[at(j, bj, r, k)];
                Detection det;
                det.panel = p;
                det.rbin = r;
                det.dbin = ks;
                det.beam = BEAM_ID[bj];
                det.power = pwr;
                det.thr = alpha * Sx;
                det.snr = 10.0 * rlog(pwr / L) / rlog(10.0);
                det.range = rng;
                det.speed = vel;
                det.psa = psa;
                det.pse = pse;
                det.bearing = ratan2(dx, dz);
                det.rho = rng * h;
                det.elev = ratan2(dy, h);
                det.x = tower.x + rng * dx;
                det.y = tower.y + rng * dy;
                det.z = tower.z + rng * dz;
                out.dets.push_back(det);
            }
    }
    if (keep) {                                      // as the reference keeps them: [panel][beam][range bin][Doppler bin]
        out.power.resize(pw.size());
        out.thr.resize(S.size());
        for (int j = 0; j < P; ++j)
            for (int b = 0; b < NB; ++b)
                for (int r = 0; r < NS; ++r)
                    for (int k = 0; k < NC; ++k) {
                        const std::size_t o = ((static_cast<std::size_t>(j) * NB + b) * NS + r) * NC + k;
                        out.power[o] = pw[at(j, b, r, k)];
                        out.thr[o] = alpha * S[at(j, b, r, k)];
                    }
    }
    return out;
}

std::vector<Look> batch(const Tower& tower, const std::vector<Job>& jobs, int threads) {
    std::vector<Look> out(jobs.size());
    D();                                              // the constants, before any thread wants them
    auto one = [&](std::size_t i) {
        const Job& jb = jobs[i];
        out[i] = look(tower, jb.movers, jb.key, jb.weather, jb.panels, false, jb.cancel, jb.probe);
    };
#ifdef ROBOTNAV_NO_THREADS
    (void)threads;
    for (std::size_t i = 0; i < jobs.size(); ++i) one(i);
#else
    ThreadPool pool(threads < 1 ? ThreadPool::hardware() : threads);
    const std::size_t chunk = 16;
    for (std::size_t s = 0; s < jobs.size(); s += chunk)
        pool.run([&, s] {
            for (std::size_t i = s; i < std::min(jobs.size(), s + chunk); ++i) one(i);
        });
    pool.wait();
#endif
    return out;
}

// ---------------------------------------------------------------- the digest
namespace {

std::uint64_t bits_of(double v) {
    std::uint64_t b;
    std::memcpy(&b, &v, 8);
    return b;
}

std::uint64_t fnv(const std::vector<double>& a, const std::vector<double>& b) {
    std::uint64_t h = 0xcbf29ce484222325ULL;
    for (const auto* v : {&a, &b})
        for (double x : *v) {
            const std::uint64_t q = bits_of(x);
            for (int k = 0; k < 8; ++k) {
                h ^= (q >> (8 * k)) & 0xff;
                h *= 0x100000001b3ULL;
            }
        }
    return h;
}

}  // namespace

std::vector<Mover> digest_movers(std::uint64_t key) {
    const std::uint64_t k = key ^ 0x5A5A5A5AULL;
    std::vector<Mover> ms;
    for (int i = 0; i < 3; ++i) {
        const double h = 3.0 + 15.0 * uniform(k, 5 * i);
        double sn, cs;
        sincos_turns(uniform(k, 5 * i + 1), sn, cs);
        ms.push_back({h * sn, -(1.0 + 4.0 * uniform(k, 5 * i + 2)), h * cs, 5.0 * (2.0 * uniform(k, 5 * i + 3) - 1.0), 0.0,
                      5.0 * (2.0 * uniform(k, 5 * i + 4) - 1.0)});
    }
    return ms;
}

std::string digest_text(const Map& m) {
    const Airspace air = make_airspace(m, place_towers(m));
    std::string out;
    char line[512];
    for (int n = 0; n < static_cast<int>(air.towers.size()); ++n) {
        const Tower tw = tower_of(m, air, n);
        std::snprintf(line, sizeof line, "radar %s tower %d scatterers %zu clutter %016llx\n", m.theme.c_str(), n,
                      tw.scatterers.size(), static_cast<unsigned long long>(fnv(tw.clr, tw.cli)));
        out += line;
        for (int i = 0; i < 4; ++i) {
            const std::uint64_t key = look_seed(static_cast<std::uint64_t>(m.seed) * 100 + n, i);
            const bool storm = i >= 2;
            const Look lk = look(tw, digest_movers(key), key, storm ? Weather{25.0, 11.0} : Weather{}, {0, 1, 2, 3}, true);
            std::snprintf(line, sizeof line, "radar %s tower %d look %d %s hits %ld map %016llx dets %zu\n", m.theme.c_str(), n, i,
                          storm ? "storm" : "calm", lk.hits, static_cast<unsigned long long>(fnv(lk.power, lk.thr)), lk.dets.size());
            out += line;
            for (const Detection& d : lk.dets) {
                std::snprintf(line, sizeof line, "  det %d %d %d %d", d.panel, d.rbin, d.dbin, d.beam);
                out += line;
                for (double v : {d.power, d.thr, d.snr, d.range, d.speed, d.psa, d.pse, d.bearing, d.rho, d.elev, d.x, d.y, d.z}) {
                    std::snprintf(line, sizeof line, " %016llx", static_cast<unsigned long long>(bits_of(v)));
                    out += line;
                }
                out += "\n";
            }
        }
    }
    return out;
}

}  // namespace radar
}  // namespace robotnav
