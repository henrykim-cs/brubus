"""Towers as radars: a simulated FMCW radar on each watchtower, from raw echoes to a list of detections.

robotnav/sensing.py gives a tower's look as a formula: a mover in clear view is detected with Pd = Pfa^(1/(1+SNR)).
This module replaces that, for the operator console's towers, with the thing the formula describes: a small 24 GHz
radar whose echoes are simulated sample by sample and processed the way such radars process them.

The chain, for one look of one tower:

  1. Echoes. Four panels of 90 degrees cover the full circle. Each has one transmitter and eight receivers, four
     across and two high, half a wavelength apart, tilted 20 degrees down. A look is 128 chirps of 32 complex samples.
     Every mover in clear view (the towers' existing line of sight) adds a sum of complex exponentials: its range sets
     the beat frequency (the phase step from sample to sample), its radial speed the phase step from chirp to chirp,
     and its direction the phase steps across the receivers. Its amplitude comes from the radar equation (power going
     as 1/R^4) with one Swerling 1 draw per look. The phasors are stepped by recursion, not sin/cos per sample. Ground
     and trees add static echoes at zero speed, worked out once per tower from the map. Receiver noise is complex
     Gaussian. In a storm, rain adds volume echoes spread in speed around the wind's radial component.
  2. Beams. The receivers are combined into four azimuth beams (a 4-point FFT across, the two rows summed). The
     combination is unitary on white noise, so the noise is drawn straight in beam space: the same statistics as
     drawing it per receiver and combining, for less work. Beam 2 points along the array (outside the panel) and the
     rows' difference is needed only for a detection's elevation; both are worked out at the detected cells only,
     with their own noise drawn there (it is independent of the noise in the other beams).
  3. Processing. A Hann window and the range FFT; a zero-speed canceller (the mean over the chirps is removed, which
     takes out static echoes exactly); a Hann window and the Doppler FFT; then cell-averaging CFAR along the Doppler
     axis (which wraps round), with 2 guard and 8 training cells on each side; then peak grouping (a detection is a local maximum among its eight
     range-Doppler neighbours); then interpolation in range and speed, bearing from a zero-padded FFT across the four
     columns, elevation from the phase between the two rows, and the position.

A mover with no radial speed (a drone hovering, or one flying straight across the beam) falls in the zero-speed
bin, which is not searched, and the canceller removes most of anything slower than about one speed bin.
`validate` measures that minimum detectable speed. (Speeds beyond +-15.5 m/s would alias, but nothing on the map
moves that fast: the drones cruise at 5 m/s.)

Every number is reproducible everywhere: all randomness comes from SplitMix64, a 64-bit counter-based generator
(mulberry32's design with 64 bits; mulberry32's 2^32 draws are fewer than one study uses, so its looks would
overlap), each look keyed by a hash of the study's seed and the look's number; Gaussians come from a Box-Muller
written here, and every sin, cos, log, exp and atan here is built from + - * / and sqrt, which IEEE 754
rounds the same way on every machine (the C library's own functions differ in the last bit from one system to
another). The C++ core (cpp/src/radar.cpp) does the same operations in the same order, so it gives the same echoes,
the same maps and the same detections as this reference; tests/test_radar.py holds them to it.

The SNR is scaled so that a look detects a mover half the time at 10 m (sensing.py's r50), and the CFAR so that the
noise alone gives about 0.1 detections a look per tower (the tracker's setting). See `validate`.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

# ---------------------------------------------------------------- the radar
C0 = 299792458.0
RADAR = dict(fc=24.125e9,        # carrier (Hz): the 24 GHz band used by car and robot radars
             bw=200e6,           # sweep (Hz): 0.75 m range bins, so 32 samples reach the towers' 24 m
             ns=32,              # complex samples a chirp
             nc=128,             # chirps a look
             tc=200e-6,          # chirp repetition interval (s): +-15.5 m/s unambiguous, 0.243 m/s speed bins
             tilt_deg=20.0,      # the panels look this far down
             rmin=2,             # the first range bin searched (1.5 m); nearer, the beams aren't formed
             guard=2, train=8,   # CFAR guard and training cells on each side of the cell under test (along Doppler;
                                 # along range, rain's 1/R^2 rise near the tower sets off false alarms)
             pfa=2.7e-6,         # the CFAR's false-alarm probability per cell (chosen for 0.1 detections a look)
             snr10=63.0,         # mean peak SNR (linear) at 10 m, on a bin and on a beam's axis (calibrated)
             rcs=0.1,            # every mover's radar cross-section (m^2); the formula treats them alike, so does this
             tree=1.0, rock=0.5,  # static clutter: a tree's and a rock's cross-section (m^2)
             gamma=0.03,         # ground: sigma0 = gamma sin(grazing) (the constant-gamma model; one value for land)
             gamma_water=0.001,
             rain_sectors=2,     # rain is modelled in this many directions per panel
             rain_sigma=None,    # the rain's spread of radial speeds (m/s, a standard deviation); None: `rain_spread`
                                 # works it out from the beam, the drops' fall speed and the wind and its gusts
             rain_fall=7.0,      # its fall speed (m/s; drops of about 2.5 mm, as in heavy rain)
             el_span=1.0,        # the elevation the rain fills, as the beams see it (rad)
             eye=6.0)            # the towers' eyes stand this high over the ground (m), for the wind there
NS, NC = RADAR["ns"], RADAR["nc"]
LAM = C0 / RADAR["fc"]
DR = C0 / (2.0 * RADAR["bw"])              # range bin (m)
DV = LAM / (2.0 * NC * RADAR["tc"])        # speed bin (m/s)
RSPAN = NS * DR                            # the range the samples cover (m)
VSPAN = NC * DV                            # the speeds the chirps cover (m/s)
RMIN = RADAR["rmin"]
BEAMS = (0, 1, 3)                          # the azimuth beams searched: 0, +30 and -30 degrees off the panel's axis
MAXMOVERS = 64
WEATHER = dict(calm=(0.0, 0.0), breeze=(0.0, 3.0), windy=(0.0, 7.0), storm=(25.0, 11.0))   # rain (mm/h), wind (m/s)
WIND_DIR = (0.86 / math.hypot(0.86, 0.5), 0.5 / math.hypot(0.86, 0.5))                   # dynamics.js's, (x, z)

# where each part of a look takes its random numbers from (positions in the look's SplitMix64 stream)
AT_MOVERS = 0
AT_NOISE = 2 * MAXMOVERS
PER_PANEL_NOISE = 2 * 3 * NC * NS
AT_RAIN = AT_NOISE + 4 * PER_PANEL_NOISE
PER_PANEL_RAIN = 2 * (NS - RMIN) * RADAR["rain_sectors"] * NC
AT_DETS = AT_RAIN + 4 * PER_PANEL_RAIN
PER_DET = 10

# ---------------------------------------------------------------- arithmetic that rounds the same everywhere
PI = 3.141592653589793
HALF_PI = 1.5707963267948966
LN2 = 0.6931471805599453
SQRT_HALF = 0.7071067811865476
_LOGC = tuple(1.0 / k for k in range(19, 0, -2))                         # 1/19, 1/17, ..., 1/3, 1
_SINC = tuple((-1.0) ** k / math.factorial(2 * k + 1) for k in range(8, -1, -1))
_COSC = tuple((-1.0) ** k / math.factorial(2 * k) for k in range(9, -1, -1))
_ATC = tuple((-1.0) ** k / (2 * k + 1) for k in range(11, -1, -1))
_EXPC = tuple(1.0 / math.factorial(k) for k in range(20, -1, -1))


def rlog(x):
    """ln x for x > 0 (floats or arrays): x = m 2^e with m in [sqrt(1/2), sqrt(2)), then the atanh series in m."""
    m, e = np.frexp(x)
    small = m < SQRT_HALF
    m = np.where(small, m * 2.0, m)
    e = np.where(small, e - 1, e)
    s = (m - 1.0) / (m + 1.0)
    z = s * s
    p = _LOGC[0]
    for c in _LOGC[1:]:
        p = p * z + c
    return e * LN2 + (2.0 * s) * p


def sincos_turns(t):
    """(sin, cos) of 2 pi t (floats or arrays), t in turns: reduced to [-1/8, 1/8] turn exactly, then Taylor series."""
    q = np.floor(t * 4.0 + 0.5)
    x = (t * 4.0 - q) * HALF_PI
    z = x * x
    ps = _SINC[0]
    for c in _SINC[1:]:
        ps = ps * z + c
    pc = _COSC[0]
    for c in _COSC[1:]:
        pc = pc * z + c
    s, co = x * ps, pc
    k = np.mod(q, 4.0)
    sn = np.where(k == 0, s, np.where(k == 1, co, np.where(k == 2, -s, -co)))
    cs = np.where(k == 0, co, np.where(k == 1, -s, np.where(k == 2, -co, s)))
    return sn, cs


def rexp(x: float) -> float:
    k = math.floor(x / LN2 + 0.5)
    r = x - k * LN2
    p = _EXPC[0]
    for c in _EXPC[1:]:
        p = p * r + c
    return math.ldexp(p, k)


def ratan(x: float) -> float:
    neg = x < 0
    x = -x if neg else x
    inv = x > 1.0
    if inv:
        x = 1.0 / x
    x = x / (1.0 + math.sqrt(1.0 + x * x))
    x = x / (1.0 + math.sqrt(1.0 + x * x))
    z = x * x
    p = _ATC[0]
    for c in _ATC[1:]:
        p = p * z + c
    a = 4.0 * (x * p)
    if inv:
        a = HALF_PI - a
    return -a if neg else a


def ratan2(y: float, x: float) -> float:
    if x > 0:
        return ratan(y / x)
    if x < 0:
        return ratan(y / x) + PI if y >= 0 else ratan(y / x) - PI
    return HALF_PI if y > 0 else (-HALF_PI if y < 0 else 0.0)


def f(x) -> float:
    return float(x)


# ---------------------------------------------------------------- random numbers
M64 = 0xFFFFFFFFFFFFFFFF
GOLDEN = 0x9E3779B97F4A7C15


def mix64(z: int) -> int:
    """SplitMix64's finaliser on a 64-bit integer."""
    z &= M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def splitmix64(key: int):
    """A scalar SplitMix64 stream keyed `key`: uniform numbers in [0, 1) (the top 53 bits of each output)."""
    state = key & M64

    def rng() -> float:
        nonlocal state
        state = (state + GOLDEN) & M64
        return (mix64(state) >> 11) * (1.0 / 9007199254740992.0)
    return rng


def uniforms(key: int, start: int, n: int) -> np.ndarray:
    """Numbers start .. start+n-1 of splitmix64(key), all at once: the k-th output is mix64(key + (k+1) GOLDEN), a
    function of k alone (64-bit integers wrap, as in C++)."""
    k = np.arange(start + 1, start + n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = np.uint64(key & M64) + k * np.uint64(GOLDEN)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * (1.0 / 9007199254740992.0)


def gauss_pairs(u: np.ndarray):
    """Box-Muller: pairs of uniforms (u1, u2, u1, u2, ...) to pairs of independent standard normals (re, im)."""
    u1, u2 = u[0::2], u[1::2]
    g = np.sqrt(-2.0 * rlog(1.0 - u1))
    s, c = sincos_turns(u2)
    return g * c, g * s


def look_seed(seed: int, number: int) -> int:
    """The key of look `number` of a study seeded `seed`: output `number` of a SplitMix64 stream keyed by a hash of
    the seed. Two looks' streams are 2^64 apart on average, so no two looks share draws."""
    return mix64(mix64(seed) + (number + 1) * GOLDEN)


# ---------------------------------------------------------------- the FFT (radix 2, the same order as the C++)
def _bitrev(n: int) -> np.ndarray:
    bits = n.bit_length() - 1
    return np.array([int(format(i, f"0{bits}b")[::-1], 2) for i in range(n)])


def twiddles(n: int):
    """exp(-2 pi i j / n) for j < n: (re, im)."""
    s, c = sincos_turns(np.arange(n) / n)
    return c, -s


_TW = {n: twiddles(n) for n in (4, 32, 128)}
_BR = {n: _bitrev(n) for n in (32, 128)}


def fft(re: np.ndarray, im: np.ndarray):
    """The DFT along the last axis: iterative radix-2 decimation in time, each butterfly u +- w v."""
    n = re.shape[-1]
    re, im = re[..., _BR[n]].copy(), im[..., _BR[n]].copy()
    twr, twi = _TW[n]
    lead = re.shape[:-1]
    m = 2
    while m <= n:
        h = m // 2
        wr, wi = twr[0:n:n // m][:h], twi[0:n:n // m][:h]
        R, I = re.reshape(*lead, n // m, m), im.reshape(*lead, n // m, m)
        vr, vi = R[..., h:], I[..., h:]
        tr = wr * vr - wi * vi
        ti = wr * vi + wi * vr
        ur, ui = R[..., :h].copy(), I[..., :h].copy()
        R[..., :h], I[..., :h] = ur + tr, ui + ti
        R[..., h:], I[..., h:] = ur - tr, ui - ti
        m *= 2
    return re, im


def hann(n: int) -> np.ndarray:
    return 0.5 - 0.5 * sincos_turns(np.arange(n) / n)[1]


WS, WC = hann(NS), hann(NC)
WSL, WCL = [float(v) for v in WS], [float(v) for v in WC]


def _sum(a) -> float:
    t = 0.0
    for v in a:
        t += float(v)
    return t


SUM_WS, SUM_WS2 = _sum(WS), _sum(WS * WS)
SUM_WC, SUM_WC2 = _sum(WC), _sum(WC * WC)
GAIN = 8.0 * (SUM_WS * SUM_WS) * (SUM_WC * SUM_WC) / (SUM_WS2 * SUM_WC2)   # peak SNR over a channel sample's SNR


def doppler_var(k: int) -> float:
    """A Doppler bin's noise variance after the canceller, over a sample's: sum w^2 - |W(k)|^2 / N."""
    kk = k % NC
    twr, twi = _TW[128]
    a = b = 0.0
    for c in range(NC):
        j = (c * kk) % NC
        a += WCL[c] * float(twr[j])
        b += WCL[c] * float(twi[j])
    return SUM_WC2 - (a * a + b * b) / NC


# ---------------------------------------------------------------- the CFAR's scale
# The training cells sit side by side, and the Doppler window makes neighbouring cells' noise correlated: with a Hann
# window the correlation is -2/3 one bin apart, 1/6 two apart and nothing further. So the textbook CA-CFAR formula,
# which takes N independent cells, is optimistic. The exact figure: with Gaussian noise of covariance C in the
# training cells, the sum S of their powers has E[exp(-a S)] = 1 / det(I + a C), and an exponential cell under test
# exceeds a S with probability Pfa = 1 / det(I + a C). The two groups of 8 are more than two bins apart, so
# det(I + a C) = det(I + a C8)^2, with C8 the 8x8 band matrix [1/6, -2/3, 1, -2/3, 1/6]. Its determinant is a
# polynomial in a; Fractions give its coefficients exactly.
def _det_poly(n: int):
    rho = {0: Fraction(1), 1: Fraction(-2, 3), 2: Fraction(1, 6)}

    def mul(p, q):
        out = [Fraction(0)] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                out[i + j] += a * b
        return out

    def add(p, q):
        n = max(len(p), len(q))
        return [(p[i] if i < len(p) else 0) + (q[i] if i < len(q) else 0) for i in range(n)]

    # Gaussian elimination on polynomial entries would need fractions of polynomials; the Leibniz-free way here is to
    # expand det(I + a C) = sum over subsets S of a^|S| det(C_S) (principal minors), exact with Fractions.
    import itertools
    coef = [Fraction(0)] * (n + 1)
    for k in range(n + 1):
        for S in itertools.combinations(range(n), k):
            M = [[rho.get(abs(i - j), Fraction(0)) for j in S] for i in S]
            coef[k] += _fdet(M)
    return [float(c) for c in coef]


def _fdet(M):
    M = [row[:] for row in M]
    n, d = len(M), Fraction(1)
    for i in range(n):
        p = next((r for r in range(i, n) if M[r][i] != 0), None)
        if p is None:
            return Fraction(0)
        if p != i:
            M[i], M[p] = M[p], M[i]
            d = -d
        d *= M[i][i]
        for r in range(i + 1, n):
            fct = M[r][i] / M[i][i]
            for c in range(i, n):
                M[r][c] -= fct * M[i][c]
    return d


DET8 = _det_poly(RADAR["train"])


def det8(a: float) -> float:
    p = 0.0
    for c in reversed(DET8):
        p = p * a + c
    return p


def cfar_pfa(alpha: float) -> float:
    """The exact false-alarm probability of the CFAR with scale alpha (threshold = alpha x the training cells' sum)."""
    d = det8(alpha)
    return 1.0 / (d * d)


def cfar_pd(alpha: float, snr: float) -> float:
    """The CFAR's detection probability for a Swerling 1 mover of mean SNR `snr` on a bin."""
    d = det8(alpha / (1.0 + snr))
    return 1.0 / (d * d)


def cfar_alpha(pfa: float) -> float:
    """The scale that gives `pfa`, by bisection (60 halvings, the same in every language)."""
    lo, hi = 0.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if cfar_pfa(mid) > pfa:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


ALPHA = cfar_alpha(RADAR["pfa"])
NTRAIN = 2 * RADAR["train"]
TRAIN = tuple(list(range(-RADAR["guard"] - RADAR["train"], -RADAR["guard"])) +
              list(range(RADAR["guard"] + 1, RADAR["guard"] + RADAR["train"] + 1)))
TILT_S, TILT_C = (float(v) for v in sincos_turns(RADAR["tilt_deg"] / 360.0))
PANEL = ((0.0, 1.0, 1.0, 0.0), (1.0, 0.0, 0.0, -1.0), (0.0, -1.0, -1.0, 0.0), (-1.0, 0.0, 0.0, 1.0))  # bx, bz, rx, rz
CELLS = 4 * len(BEAMS) * (NS - RMIN) * (NC - 1)      # cells a look searches


def textbook_alpha(pfa: float, n: int = NTRAIN) -> float:
    return rexp(-rlog(pfa) / n) - 1.0


def ideal_snr(pfa: float, pd: float = 0.5) -> float:
    """The SNR at which a fixed threshold (known noise) detects a Swerling 1 mover with probability pd."""
    return f(rlog(pfa)) / f(rlog(pd)) - 1.0


def cfar_snr(alpha: float, pd: float = 0.5) -> float:
    lo, hi = 0.0, 1e4
    for _ in range(80):
        mid = (lo + hi) / 2
        if cfar_pd(alpha, mid) < pd:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def chan_power(r: float, rcs: float = None) -> float:
    """A mover's mean echo power in one receiver sample, over the noise's, at range r (the radar equation)."""
    q = 10.0 / r
    q2 = q * q
    return RADAR["snr10"] / GAIN * (q2 * q2) * ((RADAR["rcs"] if rcs is None else rcs) / RADAR["rcs"])


# ---------------------------------------------------------------- geometry
def cmul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


def panel_of(dx: float, dz: float) -> int:
    """The panel whose 90 degrees hold horizontal direction (dx, dz); -1 straight above or below."""
    for p, (bx, bz, rx, rz) in enumerate(PANEL):
        along, across = dx * bx + dz * bz, dx * rx + dz * rz
        if across < along and across >= -along:
            return p
    return -1


def beam_weights(ur: float, ui: float, wr: float, wi: float, beams=(0, 1, 2, 3)):
    """What a plane wave with phase steps u across and w up gives in each azimuth beam (rows summed): (1 + w) sum_m
    (u e^{-i pi b / 2})^m."""
    out = []
    er, ei = 1.0 + wr, wi
    for b in beams:
        qr, qi = ((ur, ui), (ui, -ur), (-ur, -ui), (-ui, ur))[b]
        ar = ai = 0.0
        pr, pi = 1.0, 0.0
        for m in range(4):
            ar, ai = ar + pr, ai + pi
            if m < 3:
                pr, pi = cmul(pr, pi, qr, qi)
        out.append(cmul(er, ei, ar, ai))
    return out


def phasors(cr: float, ci: float, n: int):
    """1, c, c^2, ..., c^(n-1) by recursion: (re, im) arrays."""
    re, im = np.empty(n), np.empty(n)
    pr, pi = 1.0, 0.0
    for k in range(n):
        re[k], im[k] = pr, pi
        pr, pi = cmul(pr, pi, cr, ci)
    return re, im


def scatterer(dx: float, dy: float, dz: float, vx=0.0, vy=0.0, vz=0.0):
    """A point seen from the eye: (panel, range, radial speed, phase step across, phase step up), steps in turns."""
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    p = panel_of(dx, dz)
    if p < 0 or r <= 0:
        return None
    bx, bz, rx, rz = PANEL[p]
    v = (dx * vx + dy * vy + dz * vz) / r
    psa = 0.5 * ((dx * rx + dz * rz) / r)
    pse = 0.5 * (((dx * bx + dz * bz) * TILT_S + dy * TILT_C) / r)
    return p, r, v, psa, pse


# ---------------------------------------------------------------- a tower and its clutter
class Tower:
    """A tower's radar: where its eye is and the static echoes its map gives each panel (beams 0, +1, -1)."""

    def __init__(self, x: float, y: float, z: float, scatterers=()):
        self.x, self.y, self.z = x, y, z
        self.scatterers = list(scatterers)      # (dx, dy, dz, rcs, phase in turns)
        self.cl = np.zeros((4, 3, NS)), np.zeros((4, 3, NS))
        for dx, dy, dz, rcs, ph in self.scatterers:
            s = scatterer(dx, dy, dz)
            if s is None:
                continue
            p, r, _, psa, pse = s
            amp = math.sqrt(chan_power(r, rcs))
            sn, cs = sincos_turns(ph)
            Ar, Ai = amp * f(cs), amp * f(sn)
            ur, ui = (f(v) for v in sincos_turns(psa)[::-1])
            wr, wi = (f(v) for v in sincos_turns(pse)[::-1])
            ar_, ai_ = (f(v) for v in sincos_turns(r / RSPAN)[::-1])
            asr, asi = phasors(ar_, ai_, NS)
            for j, (br, bi) in enumerate(beam_weights(ur, ui, wr, wi, BEAMS)):
                cr, ci = cmul(Ar, Ai, br, bi)
                tr, ti = cmul(cr, ci, asr, asi)
                self.cl[0][p, j] += tr
                self.cl[1][p, j] += ti


def clutter_of(t, air, n: int, seed: int = 0):
    """The static scatterers tower n of a map sees: every ground cell, tree and rock within reach and in clear view,
    in row-major order, with a random but fixed phase each. (dx, dy, dz, rcs, phase)."""
    from .airspace import AIR, ground_top
    from .terrain import ROCK, TREE, WATER
    top = ground_top(t)
    tr, tc = air.towers[n]
    E = float(air.eyes[n])
    rng = uniforms(look_seed(seed, 1000 + n), 0, t.rows * t.cols)
    reach = int(AIR["sight"])
    out = []
    for r in range(max(0, tr - reach), min(t.rows, tr + reach + 1)):
        for c in range(max(0, tc - reach), min(t.cols, tc + reach + 1)):
            if r == tr and c == tc:
                continue
            ob = int(t.obstacle[r, c])
            extra = AIR["tree"] if ob == TREE else (AIR["rock"] if ob == ROCK else 0.0)
            base = float(top[r, c]) - extra
            a = base + extra / 2
            dr, dc, dy = r - tr, c - tc, a - E
            d2 = (dr * dr + dc * dc) + dy * dy
            if d2 > AIR["sight"] * AIR["sight"]:
                continue
            steps = max(abs(dr), abs(dc))
            clear = True
            for j in range(1, steps):
                fr = j / steps
                if top[math.floor(tr + fr * dr + 0.5), math.floor(tc + fr * dc + 0.5)] > E + fr * (a - E):
                    clear = False
                    break
            if not clear:
                continue
            if ob == TREE:
                rcs = RADAR["tree"]
            elif ob == ROCK:
                rcs = RADAR["rock"]
            else:
                g = RADAR["gamma_water"] if ob == WATER else RADAR["gamma"]
                rcs = g * max((E - a) / math.sqrt(d2), 0.01)
            out.append((float(dc), dy, float(dr), rcs, float(rng[r * t.cols + c])))
    return out


def tower_of(t, air, n: int) -> Tower:
    tr, tc = air.towers[n]
    return Tower(float(tc), float(air.eyes[n]), float(tr), clutter_of(t, air, n))


# ---------------------------------------------------------------- one look
def _mover_terms(movers, seed):
    """Each mover's panel, geometry and Swerling 1 amplitude this look."""
    if len(movers) > MAXMOVERS:
        raise ValueError(f"at most {MAXMOVERS} movers a look")
    terms = []
    if not movers:
        return terms
    gr, gi = gauss_pairs(uniforms(seed, AT_MOVERS, 2 * len(movers)))
    for i, m in enumerate(movers):
        dx, dy, dz, vx, vy, vz = m[:6]
        rcs = m[6] if len(m) > 6 else None
        s = scatterer(dx, dy, dz, vx, vy, vz)
        if s is None:
            continue
        p, r, v, psa, pse = s
        amp = math.sqrt(chan_power(r, rcs) * 0.5)
        terms.append(dict(i=i, p=p, r=r, v=v, psa=psa, pse=pse, A=(amp * f(gr[i]), amp * f(gi[i])),
                          a=tuple(f(x) for x in sincos_turns(r / RSPAN)[::-1]),
                          b=tuple(f(x) for x in sincos_turns(v / VSPAN)[::-1]),
                          u=tuple(f(x) for x in sincos_turns(psa)[::-1]),
                          w=tuple(f(x) for x in sincos_turns(pse)[::-1])))
    return terms


def rain_params(weather):
    """Per-sample rain power at range r is k / r^2, with k from Marshall-Palmer: (k, wind, rain rate)."""
    rate, wind = WEATHER[weather] if isinstance(weather, str) else (weather or (0.0, 0.0))
    if rate <= 0:
        return 0.0, wind, rate
    z = 200.0 * rexp(1.6 * f(rlog(rate))) * 1e-18                   # Z = 200 R^1.6 mm^6/m^3, in m^6/m^3
    lam2 = LAM * LAM
    eta = (PI * PI * PI * PI * PI) * 0.93 * z / (lam2 * lam2)        # m^2 per m^3
    omega = HALF_PI / RADAR["rain_sectors"] * RADAR["el_span"]
    return chan_power(1.0, eta * DR * omega) , wind, rate             # chan_power(1, s) = power of s at 1 m


def rain_spread(wind: float, r: float = 10.0) -> dict:
    """The spread of radial speeds (standard deviations, m/s) a beam sees in rain at r metres, worked out from the
    beam's shape, the drops' fall speed and the wind (dynamics.js's model: a power-law mean, exponent 1/7, and
    Dryden turbulence). The beam is taken as Gaussian with the array's 3 dB widths (0.886 lambda / aperture: 25
    degrees across from four columns, 51 degrees up from two rows), on the panel's axis, 20 degrees down. Parts:
      across: the wind's radial part changes across the beam's width (rms over the wind's directions);
      up:     the fall speed's radial part (and the wind's) changes over the beam's height;
      shear:  the wind is faster higher up, and the beam spans some height;
      gusts:  Dryden turbulence at scales smaller than the beam's width (the share of its variance there)."""
    th_az = 0.886 * 2.0 / 4.0
    th_el = 0.886 * 2.0 / 2.0
    s_az, s_el = th_az / 2.3548, th_el / 2.3548
    se, ce = TILT_S, TILT_C                                  # the beam's axis is 20 degrees down
    vf = RADAR["rain_fall"]
    across = wind * ce * s_az * SQRT_HALF
    up = s_el * math.sqrt((vf * ce) * (vf * ce) + 0.5 * (wind * se) * (wind * se))
    h = RADAR["eye"]
    shear = wind / (7.0 * h) * (r * s_el * ce) * SQRT_HALF
    hft = max(h / 0.3048, 10.0)
    base = 0.177 + 0.000823 * hft
    sig_u = 0.1 * wind * rexp(-0.4 * f(rlog(base)))
    lu = hft / rexp(1.2 * f(rlog(base))) * 0.3048
    gusts = sig_u * math.sqrt(1.0 - rexp(-(r * th_az) / lu))
    total = math.sqrt(across * across + up * up + shear * shear + gusts * gusts)
    return dict(across=across, up=up, shear=shear, gusts=gusts, total=total)


def rain_shape(vbar: float, sigma: float) -> np.ndarray:
    """The square root of the rain's Doppler spectrum over the 128 speed bins (FFT order): a Gaussian of mean vbar and
    standard deviation sigma m/s, wrapped round the +-15.5 m/s the chirps cover, its power adding up to one."""
    sp = []
    for k in range(NC):
        v = (k - NC if k >= NC // 2 else k) * DV
        t = 0.0
        for m in (-2, -1, 0, 1, 2):
            q = (v - vbar + m * VSPAN) / sigma
            t += rexp(-0.5 * (q * q))
        sp.append(t)
    tot = _sum(sp)
    return np.array([math.sqrt(x / tot) for x in sp])


def look(tower: Tower, movers, seed: int, weather=None, panels=(0, 1, 2, 3), keep=False, cancel=True) -> dict:
    """One look: `movers` are (dx, dy, dz, vx, vy, vz[, rcs]) from the eye, those in clear view. Returns
    dict(dets=[...]) and, with keep, the maps. Each detection: panel, range bin, Doppler bin, beam, power, threshold,
    snr (dB), range (m), speed (m/s, positive going away), bearing (rad, from +z toward +x), horizontal range,
    elevation (rad), x, y, z."""
    panels = tuple(panels)
    P = len(panels)
    terms = _mover_terms(movers, seed)
    # receiver noise, in beam space: CN(0, 8) per sample (8 receivers' worth)
    dre, dim = np.empty((P, 3, NC, NS)), np.empty((P, 3, NC, NS))
    for j, p in enumerate(panels):
        gr, gi = gauss_pairs(uniforms(seed, AT_NOISE + p * PER_PANEL_NOISE, PER_PANEL_NOISE))
        dre[j] = (gr * 2.0).reshape(3, NC, NS)
        dim[j] = (gi * 2.0).reshape(3, NC, NS)
    # static clutter, the same in every chirp
    for j, p in enumerate(panels):
        dre[j] += tower.cl[0][p][:, None, :]
        dim[j] += tower.cl[1][p][:, None, :]
    # the movers
    for m in terms:
        if m["p"] not in panels:
            continue
        j = panels.index(m["p"])
        asr, asi = phasors(*m["a"], NS)
        bcr, bci = phasors(*m["b"], NC)
        for bj, (br, bi) in enumerate(beam_weights(*m["u"], *m["w"], BEAMS)):
            Ar, Ai = cmul(*m["A"], br, bi)
            qr, qi = cmul(Ar, Ai, bcr, bci)
            tr, ti = cmul(qr[:, None], qi[:, None], asr[None, :], asi[None, :])
            dre[j, bj] += tr
            dim[j, bj] += ti
    # range window and FFT
    yr, yi = fft(dre * WS, dim * WS)                      # (P, 3, NC, NS): chirp, range bin
    # rain: bin-centred volume echoes, added after the range FFT (where a bin-centred tone is just the window's
    # response: N/2 in its bin, -N/4 in each neighbour, exactly). Over the chirps, each is white noise shaped in the
    # Doppler domain to a Gaussian spectrum and taken back with the FFT (as weather-radar signals are simulated)
    kr, wind, rate = rain_params(weather)
    if kr > 0:
        J = RADAR["rain_sectors"]
        sigma = rain_spread(wind)["total"] if RADAR["rain_sigma"] is None else RADAR["rain_sigma"]
        for j, p in enumerate(panels):
            bx, bz, rx, rz = PANEL[p]
            gr, gi = gauss_pairs(uniforms(seed, AT_RAIN + p * PER_PANEL_RAIN, PER_PANEL_RAIN))
            gr = (gr * SQRT_HALF).reshape(NS - RMIN, J, NC)
            gi = (gi * SQRT_HALF).reshape(NS - RMIN, J, NC)
            beams = []
            for sj in range(J):                              # each direction's spectrum, and its beams' weights
                th = -0.125 + (sj + 0.5) / (4 * J)
                sn, cs = (f(v) for v in sincos_turns(th))
                dhx, dhz = sn * rx + cs * bx, sn * rz + cs * bz
                vbar = wind * TILT_C * (WIND_DIR[0] * dhx + WIND_DIR[1] * dhz) + RADAR["rain_fall"] * TILT_S
                sq = rain_shape(vbar, sigma)
                gr[:, sj, :] *= sq
                gi[:, sj, :] *= sq
                ur, ui = (f(v) for v in sincos_turns(0.5 * sn)[::-1])
                beams.append(beam_weights(ur, ui, 1.0, 0.0, BEAMS))
            ar, ai = fft(gr, -gi)                            # back to the chirps: z(c) = sum_k x_k e^{+2 pi i c k / N}
            zr_all, zi_all = ar, -ai
            for rb in range(RMIN, NS):
                amp = math.sqrt(kr / ((rb * DR) * (rb * DR)))
                for sj in range(J):
                    zr, zi = zr_all[rb - RMIN, sj], zi_all[rb - RMIN, sj]
                    for bj, (br, bi) in enumerate(beams[sj]):
                        cr, ci = br * amp, bi * amp
                        tr, ti = cmul(cr, ci, zr, zi)
                        yr[j, bj, :, (rb - 1) % NS] += tr * -8.0
                        yi[j, bj, :, (rb - 1) % NS] += ti * -8.0
                        yr[j, bj, :, rb] += tr * 16.0
                        yi[j, bj, :, rb] += ti * 16.0
                        yr[j, bj, :, (rb + 1) % NS] += tr * -8.0
                        yi[j, bj, :, (rb + 1) % NS] += ti * -8.0
    # zero-speed canceller: take away the mean over the chirps
    if cancel:
        mr, mi = yr[:, :, 0, :].copy(), yi[:, :, 0, :].copy()
        for c in range(1, NC):
            mr += yr[:, :, c, :]
            mi += yi[:, :, c, :]
        yr = yr - (mr / NC)[:, :, None, :]
        yi = yi - (mi / NC)[:, :, None, :]
    # Doppler window and FFT
    yr, yi = np.swapaxes(yr, 2, 3) * WC, np.swapaxes(yi, 2, 3) * WC     # (P, 3, NS, NC)
    zr, zi = fft(yr, yi)
    pw = zr * zr + zi * zi
    # CFAR along Doppler (which wraps round), training cells added in a fixed order
    S = np.zeros_like(pw)
    for d in TRAIN:
        S = S + np.roll(pw, -d, axis=3)
    thr = ALPHA * S
    return _detect(tower, panels, terms, seed, zr, zi, pw, S, thr, keep)


def _signed(k: int) -> int:
    return k - NC if k >= NC // 2 else k


def _detect(tower, panels, terms, seed, zr, zi, pw, S, thr, keep):
    hit = pw > thr                                           # (P, 3, NS, NC)
    hit[:, :, :RMIN, :] = False
    hit[:, :, :, 0] = False
    anyhit = hit.any(axis=1)
    big = pw.max(axis=1)                                     # (P, NS, NC)
    best = pw.argmax(axis=1)                                 # first of the largest
    order = [k % NC for k in range(-NC // 2, NC // 2)]       # Doppler bins from -64 to 63
    dets = []
    for j, p in enumerate(panels):
        for r in range(RMIN, NS):
            for k in order:
                if not anyhit[j, r, k]:
                    continue
                ks, me = _signed(k), big[j, r, k]
                peak = True
                for dr in (-1, 0, 1):
                    for dk in (-1, 0, 1):
                        if not (dr or dk):
                            continue
                        r2, k2 = r + dr, (k + dk) % NC
                        if r2 < RMIN or r2 >= NS or k2 == 0:
                            continue
                        o = big[j, r2, k2]
                        if o > me or (o == me and (r2, _signed(k2)) < (r, ks)):
                            peak = False
                            break
                    if not peak:
                        break
                if peak:
                    dets.append(_measure(tower, p, j, r, k, int(best[j, r, k]), zr, zi, pw, S, terms, seed, len(dets)))
    out = dict(dets=dets)
    if keep:
        out.update(power=pw, thr=thr, hit=hit, panels=panels)
    return out


def _interp(mm, m0, mp) -> float:
    den = mm - 2.0 * m0 + mp
    if not den < 0:
        return 0.0
    d = 0.5 * (mm - mp) / den
    return -0.5 if d < -0.5 else (0.5 if d > 0.5 else d)


def _measure(tower, p, j, r, k, bj, zr, zi, pw, S, terms, seed, nd):
    mag = lambda rr, kk: math.sqrt(float(pw[j, bj, rr % NS, kk % NC]))
    dr = _interp(mag(r - 1, k), mag(r, k), mag(r + 1, k))
    dk = _interp(mag(r, k - 1), mag(r, k), mag(r, k + 1))
    ks = _signed(k)
    rng_ = (r + dr) * DR
    vel = (ks + dk) * DV
    # the cell in every beam: 0, 1 and 3 from the maps; 2 and the rows' difference worked out here
    G = SUM_WS2 * doppler_var(k)
    L = float(S[j, bj, r, k]) / NTRAIN
    infl = max(1.0, L / (8.0 * G))
    u = uniforms(seed, AT_DETS + PER_DET * nd, PER_DET)
    gr, gi = gauss_pairs(u)
    b2r, b2i = math.sqrt(8.0 * G * infl) * SQRT_HALF * f(gr[0]), math.sqrt(8.0 * G * infl) * SQRT_HALF * f(gi[0])
    sd = math.sqrt(2.0 * G * infl) * SQRT_HALF
    dch = [[sd * f(gr[1 + m]), sd * f(gi[1 + m])] for m in range(4)]
    tw32, tw128 = _TW[32], _TW[128]
    for m_ in terms:
        if m_["p"] != p:
            continue
        resp = response(m_, r, k)
        (_, _, (c2r, c2i), _) = beam_weights(*m_["u"], *m_["w"])
        a_, b_ = cmul(resp[0], resp[1], c2r, c2i)
        b2r, b2i = b2r + a_, b2i + b_
        er, ei = 1.0 - m_["w"][0], -m_["w"][1]
        qr, qi = cmul(resp[0], resp[1], er, ei)
        for m in range(4):
            dch[m][0] += qr
            dch[m][1] += qi
            qr, qi = cmul(qr, qi, *m_["u"])
    Y = [(f(zr[j, 0, r, k]), f(zi[j, 0, r, k])), (f(zr[j, 1, r, k]), f(zi[j, 1, r, k])), (b2r, b2i),
         (f(zr[j, 2, r, k]), f(zi[j, 2, r, k]))]
    ch = []
    for m in range(4):                                       # inverse 4-point DFT: the four columns, rows summed
        ar = ai = 0.0
        for b in range(4):
            yr_, yi_ = Y[b]
            rot = (m * b) % 4                                # times e^{+i pi m b / 2}
            yr2, yi2 = ((yr_, yi_), (-yi_, yr_), (-yr_, -yi_), (yi_, -yr_))[rot]
            ar, ai = ar + yr2, ai + yi2
        ch.append((ar / 4.0, ai / 4.0))
    # bearing: a 32-point FFT across the columns (zero-padded), peak and interpolation
    mags = []
    for q in range(32):
        ar = ai = 0.0
        for m in range(4):
            t_ = (m * q) % 32
            a_, b_ = cmul(ch[m][0], ch[m][1], f(tw32[0][t_]), f(tw32[1][t_]))
            ar, ai = ar + a_, ai + b_
        mags.append(math.sqrt(ar * ar + ai * ai))
    qb = 0
    for q in range(1, 32):
        if mags[q] > mags[qb]:
            qb = q
    psa = (qb + _interp(mags[(qb - 1) % 32], mags[qb], mags[(qb + 1) % 32])) / 32.0
    if psa >= 0.5:
        psa -= 1.0
    # elevation: the rows' difference over their sum, both steered to that bearing
    ur, ui = (f(v) for v in sincos_turns(psa)[::-1])
    sr_ = si_ = xr_ = xi_ = 0.0
    pr, pi = 1.0, 0.0
    for m in range(4):
        a_, b_ = cmul(ch[m][0], ch[m][1], pr, -pi)
        sr_, si_ = sr_ + a_, si_ + b_
        a_, b_ = cmul(dch[m][0], dch[m][1], pr, -pi)
        xr_, xi_ = xr_ + a_, xi_ + b_
        pr, pi = cmul(pr, pi, ur, ui)
    den = sr_ * sr_ + si_ * si_
    tt = -((xi_ * sr_ - xr_ * si_) / den) if den > 0 else 0.0
    pse = ratan(tt) / PI
    da, de = 2.0 * psa, 2.0 * pse
    dn2 = 1.0 - da * da - de * de
    dn = math.sqrt(dn2) if dn2 > 0 else 0.0
    bx, bz, rx, rz = PANEL[p]
    fwd = de * TILT_S + dn * TILT_C
    dx, dz = da * rx + fwd * bx, da * rz + fwd * bz
    dy = de * TILT_C - dn * TILT_S
    h = math.sqrt(dx * dx + dz * dz)
    pwr = float(pw[j, bj, r, k])
    return dict(panel=p, rbin=r, dbin=_signed(k), beam=BEAMS[bj], power=pwr, thr=float(ALPHA * S[j, bj, r, k]),
                snr=10.0 * f(rlog(pwr / L)) / f(rlog(10.0)), range=rng_, speed=vel, psa=psa, pse=pse,
                bearing=ratan2(dx, dz), rho=rng_ * h, elev=ratan2(dy, h),
                x=tower.x + rng_ * dx, y=tower.y + rng_ * dy, z=tower.z + rng_ * dz)


def response(m, r: int, k: int):
    """A mover's value in range bin r and Doppler bin k after the windows, FFTs and canceller (its amplitude times
    the two windowed sums), worked out directly: (re, im)."""
    twr32, twi32 = _TW[32]
    twr, twi = _TW[128]
    qr, qi = cmul(*m["a"], f(twr32[r % NS]), f(twi32[r % NS]))
    rr = ri = 0.0
    pr, pi = 1.0, 0.0
    for s in range(NS):
        rr, ri = rr + WSL[s] * pr, ri + WSL[s] * pi
        pr, pi = cmul(pr, pi, qr, qi)
    # mean of the chirp phasors, then sum_c wc (b^c - mean) e^{-2 pi i c k / N}
    br, bi = m["b"]
    mr = mi = 0.0
    pr, pi = 1.0, 0.0
    for c in range(NC):
        mr, mi = mr + pr, mi + pi
        pr, pi = cmul(pr, pi, br, bi)
    mr, mi = mr / NC, mi / NC
    kk = k % NC
    tr_, ti_ = f(twr[kk]), f(twi[kk])
    qr, qi = cmul(br, bi, tr_, ti_)
    dr_ = di_ = 0.0
    pr, pi = 1.0, 0.0                                       # (b e^{-i..})^c
    er, ei = 1.0, 0.0                                       # e^{-i..c}
    for c in range(NC):
        a_, b_ = cmul(mr, mi, er, ei)
        dr_, di_ = dr_ + WCL[c] * (pr - a_), di_ + WCL[c] * (pi - b_)
        pr, pi = cmul(pr, pi, qr, qi)
        er, ei = cmul(er, ei, tr_, ti_)
    a_, b_ = cmul(*m["A"], rr, ri)
    return cmul(a_, b_, dr_, di_)


# ---------------------------------------------------------------- the Monte Carlo study
def _rand(key: int):
    return splitmix64(key)


def mover_at(r: float, rng=None, grid_bin=None, speed=None, az=None, el=None):
    """A mover r metres from the eye, in panel 0. On a grid (grid_bin = its Doppler bin): on the axis of beam 0 and
    of the rows, on a range bin and a speed bin. Otherwise: azimuth anywhere in the panel, elevation 0 to 45 degrees
    down, radial speed 1 to 5 m/s either way, all drawn from rng (or as given)."""
    if grid_bin is not None:
        v = grid_bin * DV
        sx, cy = TILT_S, TILT_C
        return (0.0, -r * sx, r * cy, 0.0, -v * sx, v * cy)
    a = (rng() - 0.5) * 0.25 if az is None else az                   # turns
    e = -rng() * 0.125 if el is None else el
    v = ((1.0 + 4.0 * rng()) * (1 if rng() < 0.5 else -1)) if speed is None else speed
    sa, ca = (f(x) for x in sincos_turns(a))
    se, ce = (f(x) for x in sincos_turns(e))
    d = (sa * ce, se, ca * ce)
    return (r * d[0], r * d[1], r * d[2], v * d[0], v * d[1], v * d[2])


def found(dets, m, panel=0, bins=1) -> bool:
    """Whether a look's detections hold mover m (within `bins` range and Doppler bins, in its panel)."""
    s = scatterer(*m[:6])
    rb, vb = s[1] / DR, s[2] / DV
    for d in dets:
        if d["panel"] != s[0]:
            continue
        dv = (d["dbin"] - vb + NC / 2) % NC - NC / 2
        if abs(d["rbin"] - rb) <= bins + 0.5 and abs(dv) <= bins + 0.5:
            return True
    return False


_OPEN = None


def _open_tower():
    global _OPEN
    if _OPEN is None:
        _OPEN = Tower(0.0, 0.0, 0.0)
    return _OPEN


def _task(job):
    """One batch of looks for the study (run in a worker process)."""
    kind, args, seeds, snr10 = job
    RADAR["snr10"] = snr10
    RADAR["rain_sigma"] = args.get("rain_sigma")
    tw = _open_tower() if args.get("tower") is None else _TOWERS[args["tower"]]
    out = []
    for sd in seeds:
        rng = _rand(mix64(sd ^ 0x5A5A5A5A))
        if kind == "rho":
            out.extend(d["rho"] for d in look(tw, [], sd)["dets"])
        elif kind == "noise":
            res = look(tw, [], sd, weather=args.get("weather"), keep=True, cancel=args.get("cancel", True))
            h = res["hit"][:, :, RMIN:, 1:].sum()
            out.append((len(res["dets"]), int(h)))
        elif kind == "pd":
            if args.get("grid"):
                m = mover_at(args["rb"] * DR, grid_bin=args["grid"])
                res = look(tw, [m], sd, weather=args.get("weather"), panels=(0,), keep=True)
                out.append((found(res["dets"], m), bool(res["hit"][0, 0, args["rb"], args["grid"]])))
                continue
            else:
                m = mover_at(args["r"], rng, speed=args.get("speed"), az=args.get("az"), el=args.get("el"))
            res = look(tw, [m], sd, weather=args.get("weather"), panels=(0,))
            out.append(found(res["dets"], m))
        elif kind == "acc":
            m = mover_at(args["r"] + rng() * DR, rng)
            res = look(tw, [m], sd, panels=(0,))
            s = scatterer(*m[:6])
            near = [d for d in res["dets"] if abs(d["range"] - s[1]) < 2 * DR]
            if not near:
                out.append(None)
                continue
            d = max(near, key=lambda q: q["power"])
            el = ratan2(m[1], math.hypot(m[0], m[2]))
            db = (d["bearing"] - ratan2(m[0], m[2]) + PI) % (2 * PI) - PI
            out.append((d["range"] - s[1], d["speed"] - s[2], d["psa"] - s[3], d["elev"] - el, db,
                        d["rho"] - math.hypot(m[0], m[2]), s[1], d["snr"]))
        elif kind == "two":
            r0, sep, axis = args["r"], args["sep"], args["axis"]
            k0 = 8
            m1 = mover_at(r0, grid_bin=k0)
            m2 = mover_at(r0 + (sep * DR if axis == "range" else 0.0), grid_bin=k0 + (sep if axis == "speed" else 0))
            res = look(tw, [m1, m2], sd, panels=(0,))
            near = [d for d in res["dets"] if abs(d["range"] - r0) < 4 * DR]
            out.append(len(near))
    return out


_TOWERS: dict = {}


# Which code runs the study's looks: "cpp" (the C++ core on its thread pool, the same looks to the last bit, much
# faster), "python" (this module, on worker processes), or "auto" (C++ if it is built).
ENGINE = "auto"
_CPP_TOWERS: dict = {}


def _engine():
    if ENGINE == "python":
        return None
    try:
        from .cpp import core
        return core().radar
    except ImportError:
        if ENGINE == "cpp":
            raise
        return None


def _cpp_tower(rc, tw):
    """The C++ twin of a Tower (its clutter worked out again there, from the same scatterers)."""
    key = id(tw)
    if key not in _CPP_TOWERS or _CPP_TOWERS[key][0] is not tw:
        _CPP_TOWERS[key] = (tw, rc.Tower(tw.x, tw.y, tw.z, [tuple(float(v) for v in q) for q in tw.scatterers]))
    return _CPP_TOWERS[key][1]


def _task_cpp(rc, kind, args, seeds, snr10):
    """_task's looks, run by the C++ core on all cores: the same movers, the same looks, the same results."""
    rc.set_snr10(snr10)
    tw = _cpp_tower(rc, _open_tower() if args.get("tower") is None else _TOWERS[args["tower"]])
    rate, wind = WEATHER[args["weather"]] if args.get("weather") else (0.0, 0.0)
    sigma = -1.0 if args.get("rain_sigma") is None else float(args["rain_sigma"])
    rngs = [_rand(mix64(sd ^ 0x5A5A5A5A)) for sd in seeds]

    def run(movers, panels=(0, 1, 2, 3), probe=(-1, 0, 0, 0), cancel=True, weather=True):
        return rc.batch(tw, movers, list(seeds), rate if weather else 0.0, wind if weather else 0.0, sigma,
                        list(panels), cancel, list(probe))

    if kind == "rho":
        return [d["rho"] for dets, _, _ in run([[]], weather=False) for d in dets]
    if kind == "noise":
        return [(len(dets), int(h)) for dets, h, _ in run([[]], cancel=args.get("cancel", True))]
    if kind == "pd":
        if args.get("grid"):
            m = mover_at(args["rb"] * DR, grid_bin=args["grid"])
            return [(found(dets, m), bool(p)) for dets, _, p in run([[m]], (0,), (0, 0, args["rb"], args["grid"]))]
        ms = [mover_at(args["r"], g, speed=args.get("speed"), az=args.get("az"), el=args.get("el")) for g in rngs]
        return [found(dets, m) for (dets, _, _), m in zip(run([[m] for m in ms], (0,)), ms)]
    if kind == "acc":
        ms = [mover_at(args["r"] + g() * DR, g) for g in rngs]
        out = []
        for (dets, _, _), m in zip(run([[m] for m in ms], (0,), weather=False), ms):
            s = scatterer(*m[:6])
            near = [d for d in dets if abs(d["range"] - s[1]) < 2 * DR]
            if not near:
                out.append(None)
                continue
            d = max(near, key=lambda q: q["power"])
            el = ratan2(m[1], math.hypot(m[0], m[2]))
            db = (d["bearing"] - ratan2(m[0], m[2]) + PI) % (2 * PI) - PI
            out.append((d["range"] - s[1], d["speed"] - s[2], d["psa"] - s[3], d["elev"] - el, db,
                        d["rho"] - math.hypot(m[0], m[2]), s[1], d["snr"]))
        return out
    if kind == "two":
        r0, sep, axis = args["r"], args["sep"], args["axis"]
        m1 = mover_at(r0, grid_bin=8)
        m2 = mover_at(r0 + (sep * DR if axis == "range" else 0.0), grid_bin=8 + (sep if axis == "speed" else 0))
        return [len([d for d in dets if abs(d["range"] - r0) < 4 * DR]) for dets, _, _ in
                run([[m1, m2]], (0,), weather=False)]
    raise ValueError(kind)


def look_with_engine(tower: Tower, movers, key: int, weather=None) -> dict:
    """look(tower, movers, key, weather), its detections only, run by ENGINE's code."""
    rc = _engine()
    if rc is None:
        return look(tower, movers, key, weather)
    rc.set_snr10(RADAR["snr10"])
    rate, wind = WEATHER[weather] if isinstance(weather, str) else (weather or (0.0, 0.0))
    sigma = -1.0 if RADAR["rain_sigma"] is None else float(RADAR["rain_sigma"])
    return rc.look(_cpp_tower(rc, tower), [list(m) for m in movers], key, rate, wind, sigma)


def page_settings() -> dict:
    """What the page's radar needs (robotnav/radar.js and the console): the bins, the CFAR's scale, each weather's
    rain and wind, the tracker's settings for radar detections (the errors measured on the validation missions, and
    where the false alarms fall), and the card's figures the tower panel quotes."""
    import json
    from pathlib import Path
    from . import tracking as TK
    card = json.loads((Path(__file__).parent / "assets" / "radar.card.json").read_text())
    v, tr = card["validation"], card["tracking"]
    return dict(dr=DR, dv=DV, vmax=VSPAN / 2, ns=NS, nc=NC, rmin=RMIN, alpha=ALPHA, fc=RADAR["fc"], bw=RADAR["bw"],
                tc=RADAR["tc"], noise=8.0 * SUM_WS2 * SUM_WC2, weather={k: list(w) for k, w in WEATHER.items()},
                sr=tr["sr"], sb=tr["sb"], **TK.RADAR_FA, min_speed=v["min_speed"],
                pd10={k: v["random"][k][[q["r"] for q in v["random"][k]].index(10.0)]["pd"][0] for k in v["random"]},
                false_per_look=v["noise"]["per_look"])


def run_looks(kind, args, n, seed, snr10=None, pool=None, chunk=50):
    seeds = [look_seed(seed, k) for k in range(n)]
    snr10 = RADAR["snr10"] if snr10 is None else snr10
    rc = _engine()
    if rc is not None:
        return _task_cpp(rc, kind, args, seeds, snr10)
    jobs = [(kind, args, seeds[i:i + chunk], snr10) for i in range(0, n, chunk)]
    res = pool.map(_task, jobs) if pool else [_task(j) for j in jobs]
    return [x for r in res for x in r]


def _pd(hits):
    from .sensing import wilson
    k, n = sum(1 for h in hits if h), len(hits)
    lo, hi = wilson(k, n)
    return k / n, lo, hi


def calibrate(pool, looks=3000, seed=11):
    """The SNR at 10 m (on a bin and a beam's axis) at which a look detects a mover at 10 m half the time, with the
    geometry drawn as in `mover_at`. Common random numbers make Pd rise with the SNR, so bisection works."""
    lo, hi = 10.0, 200.0
    for _ in range(12):
        mid = math.sqrt(lo * hi)
        p = _pd(run_looks("pd", dict(r=10.0), looks, seed, snr10=mid, pool=pool))[0]
        lo, hi = (mid, hi) if p < 0.5 else (lo, mid)
    return math.sqrt(lo * hi)


def validate(progress=print, workers=None, looks=8000) -> dict:
    """The study in the README: false alarms, detection against range (on the grid against the CFAR's theory, and
    with the geometry drawn at random), accuracy, resolution, the minimum detectable speed, clutter and the weather."""
    import multiprocessing as mp
    import os
    import time
    from .sensing import wilson
    t0 = time.time()
    workers = workers or os.cpu_count()
    out = dict(params=dict(RADAR), dr=DR, dv=DV, vmax=VSPAN / 2, cells=CELLS, alpha=ALPHA,
               textbook_alpha=textbook_alpha(RADAR["pfa"]))
    out["ideal_snr50_db"] = 10 * math.log10(ideal_snr(RADAR["pfa"]))
    out["cfar_snr50_db"] = 10 * math.log10(cfar_snr(ALPHA))
    out["textbook_snr50_db"] = 10 * math.log10(cfar_snr_textbook(RADAR["pfa"]))
    pb = pfa_by_bin()
    out["pfa_cell_predicted"] = float(pb[1:].mean())
    with mp.get_context("fork").Pool(workers) as pool:
        nl = run_looks("noise", {}, 4 * looks, 1, pool=pool)
        dets, hits = sum(a for a, _ in nl), sum(b for _, b in nl)
        out["noise"] = dict(looks=len(nl), dets=dets, per_look=dets / len(nl), per_look_ci=_poisson_ci(dets, len(nl)),
                            cell_hits=hits, cells=CELLS * len(nl), pfa_cell=hits / (CELLS * len(nl)),
                            pfa_cell_ci=wilson(hits, CELLS * len(nl)))
        progress(f"noise: {dets / len(nl):.3f} detections a look, per-cell {hits / (CELLS * len(nl)):.2e} "
                 f"(design {RADAR['pfa']:.1e}), {time.time() - t0:.0f} s")
        grid = []
        for rb in range(4, NS, 2):
            res = run_looks("pd", dict(rb=rb, grid=20), looks, 100 + rb, pool=pool)
            snr = RADAR["snr10"] * (10.0 / (rb * DR)) ** 4
            grid.append(dict(r=rb * DR, snr=snr, pd=_pd([a for _, a in res]), cell=_pd([b for _, b in res]),
                             theory=cfar_pd(ALPHA, snr),
                             ideal=math.exp(math.log(RADAR["pfa"]) / (1 + snr))))
        out["grid"] = grid
        out["exact_loss_db"] = out["cfar_snr50_db"] - out["ideal_snr50_db"]
        out["snr_fit_db"] = 10 * math.log10(snr_scale([dict(q, pd=q["cell"]) for q in grid], looks))
        out["grouping_gain_db"] = 10 * math.log10(snr_scale(grid, looks)) - out["snr_fit_db"]
        out["measured_loss_db"] = out["exact_loss_db"] - out["snr_fit_db"]
        out["textbook_loss_db"] = out["textbook_snr50_db"] - out["ideal_snr50_db"]
        out["equivalent_cells"] = equivalent_cells(out["exact_loss_db"])
        progress(f"Pd on the grid, {time.time() - t0:.0f} s")
        rnd = {}
        for wx in ("calm", "breeze", "windy", "storm"):         # each of the page's weathers (the same looks in each)
            rows = []
            for r in (3, 5, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22):
                rows.append(dict(r=float(r), pd=_pd(run_looks("pd", dict(r=float(r), weather=wx), looks, 200 + r,
                                                              pool=pool))))
            rnd[wx] = rows
            progress(f"Pd at random, {wx}, {time.time() - t0:.0f} s")
        out["random"] = rnd
        sn = run_looks("noise", dict(weather="storm"), looks, 3, pool=pool)
        out["storm_noise"] = dict(looks=len(sn), per_look=sum(a for a, _ in sn) / len(sn),
                                  per_look_ci=_poisson_ci(sum(a for a, _ in sn), len(sn)))
        acc = [a for a in run_looks("acc", dict(r=5.0), looks, 7, pool=pool) if a]
        A = np.array(acc)
        names = ("range", "speed", "psa", "elev", "bearing", "rho")
        out["accuracy"] = dict(n=len(acc), of=looks, snr_median=float(np.median(A[:, 7])),
                               **{k: dict(bias=float(A[:, i].mean()), rms=float(np.sqrt((A[:, i] ** 2).mean())),
                                          p95=float(np.quantile(np.abs(A[:, i]), 0.95)))
                                  for i, k in enumerate(names)})
        progress(f"accuracy, {time.time() - t0:.0f} s")
        res = {}
        for axis in ("range", "speed"):
            for sep in ((1, 2, 3) if axis == "range" else (1, 2, 3, 6, 12)):
                n2 = run_looks("two", dict(r=6 * DR + 0.0, sep=sep, axis=axis), looks, 9 + sep, pool=pool)
                res[f"{axis}_{sep}"] = sum(1 for x in n2 if x >= 2) / len(n2)
        out["resolution"] = res
        slow = []
        for v in np.arange(0.0, 1.01, 0.05):
            slow.append(dict(v=float(v), pd=_pd(run_looks("pd", dict(r=8.0, speed=float(v), az=0.0, el=-0.02),
                                                           looks, 300 + int(v * 100), pool=pool))))
        out["slow"] = slow
        clear = slow[-1]["pd"][0]
        out["min_speed"] = next((b["v"] for b in slow if b["pd"][0] >= clear / 2), None)
        progress(f"resolution and the minimum detectable speed, {time.time() - t0:.0f} s")
        rho = np.array(run_looks("rho", {}, 20 * looks, 77, pool=pool))
        out["fa_span"] = dict(n=len(rho), span=float(2 * rho.mean()), se=float(2 * rho.std() / math.sqrt(len(rho))),
                              inside_near=float((rho < 1.5).mean()))
        out["rain_spread"] = rain_spread(WEATHER["storm"][1])
        sens = {}
        for sg in (0.85, 1.0, None):
            q = run_looks("noise", dict(weather="storm", rain_sigma=sg), 2 * looks, 4, pool=pool)
            sens["computed" if sg is None else str(sg)] = dict(per_look=sum(a for a, _ in q) / len(q),
                                                                ci=_poisson_ci(sum(a for a, _ in q), len(q)))
        out["rain_sensitivity"] = sens
        progress(f"false alarms' spread and the rain's, {time.time() - t0:.0f} s")
    out["clutter"] = clutter_study(looks, workers)
    progress(f"clutter, {time.time() - t0:.0f} s")
    out["seconds"] = time.time() - t0
    return out


def pfa_by_bin() -> np.ndarray:
    """The CFAR's exact false-alarm probability in each Doppler bin (noise only). Next to the zero-speed bin the
    canceller lowers the noise in bins 0 and +-1, so the cells whose training takes them in run a little hot.
    (Eigenvalues by NumPy: this is for the report, not part of the chain.)"""
    c = np.arange(NC)
    F = np.exp(-2j * np.pi * np.outer(c, c) / NC)
    Pm = np.eye(NC) - np.ones((NC, NC)) / NC
    A = F @ np.diag(WC) @ Pm
    C = A @ A.conj().T                                       # covariance of the Doppler cells, per unit noise
    out = np.zeros(NC)
    for k in range(1, NC):
        T = [(k + d) % NC for d in TRAIN]
        lam = np.linalg.eigvalsh(C[np.ix_(T, T)] / C[k, k].real)
        out[k] = 1.0 / np.prod(1.0 + ALPHA * lam)
    return out


def equivalent_cells(loss_db: float) -> float:
    """How many independent training cells the textbook formula needs to lose `loss_db` at Pd 0.5."""
    lo, hi = 2.0, 64.0
    for _ in range(60):
        n = (lo + hi) / 2
        a = rexp(-rlog(RADAR["pfa"]) / n) - 1.0
        s = a / (0.5 ** (-1.0 / n) - 1.0) - 1.0
        if 10 * math.log10(s / ideal_snr(RADAR["pfa"])) > loss_db:
            lo = n
        else:
            hi = n
    return (lo + hi) / 2


def snr_scale(grid, looks: int) -> float:
    """The factor g on the SNR that best fits the simulated Pd on the grid to the CA-CFAR theory (binomial maximum
    likelihood over g in 0.5 .. 2): g > 1 means the simulation detects as if it had more SNR than designed."""
    best, bg = -math.inf, 1.0
    for i in range(-300, 301):
        g = 10 ** (i / 1000)
        ll = 0.0
        for q in grid:
            pr = min(max(cfar_pd(ALPHA, q["snr"] * g), 1e-12), 1 - 1e-12)
            k = q["pd"][0] * looks
            ll += k * math.log(pr) + (looks - k) * math.log(1 - pr)
        if ll > best:
            best, bg = ll, g
    return bg


def cfar_snr_textbook(pfa: float, pd: float = 0.5) -> float:
    a, n = textbook_alpha(pfa), NTRAIN
    return a / (pd ** (-1.0 / n) - 1.0) - 1.0


def _poisson_ci(k: int, n: int):
    """95% interval for a Poisson rate from k events in n looks (the normal approximation on sqrt)."""
    lo = max(0.0, math.sqrt(k) - 0.98) ** 2
    hi = (math.sqrt(k + 1) + 0.98) ** 2
    return lo / n, hi / n


def clutter_study(looks, workers):
    """A tower on the grassland map, its ground and trees in view: noise-only looks with the canceller and without."""
    import multiprocessing as mp
    from .airspace import make_airspace
    from .terrain import solvable_map
    t = solvable_map("grassland", seed=3)
    air = make_airspace(t)
    tw = Tower(0.0, 0.0, 0.0, clutter_of(t, air, 0))
    _TOWERS[0] = tw
    q = [s for s in tw.scatterers]
    with mp.get_context("fork").Pool(workers) as pool:
        on = run_looks("noise", dict(tower=0), looks, 21, pool=pool)
        off = run_looks("noise", dict(tower=0, cancel=False), looks, 22, pool=pool)
    cnr = []
    for dx, dy, dz, rcs, _ in q:
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        cnr.append(chan_power(r, rcs) * GAIN)
    return dict(scatterers=len(q), trees=sum(1 for s in q if s[3] == RADAR["tree"]),
                strongest_db=10 * math.log10(max(cnr)), total_db=10 * math.log10(sum(cnr)),
                with_canceller=sum(a for a, _ in on) / len(on), with_ci=_poisson_ci(sum(a for a, _ in on), len(on)),
                without=sum(a for a, _ in off) / len(off), looks=len(on))


# ---------------------------------------------------------------- pictures
BG, PANEL_BG, INK, DIM, BLUE, AMBER, RED, GREEN = ("#0b0e12", "#11151a", "#e7ecef", "#8f9aa4", "#5cc2ff", "#e0a83a",
                                                  "#ff6b6b", "#7bd88f")


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    inter = [q for q in font_manager.findSystemFonts() if "Inter" in q.rsplit("/", 1)[-1]]
    for q in inter:
        font_manager.fontManager.addfont(q)
    plt.rcParams.update({"font.family": ["Inter"] if inter else ["DejaVu Sans"], "text.color": INK, "axes.labelcolor": DIM,
                         "xtick.color": DIM, "ytick.color": DIM, "axes.edgecolor": "#2a323b"})
    return plt


def _ax(ax, title):
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, color=INK, fontsize=12, loc="left")
    ax.grid(color="#222a33", lw=0.6)


def _err(rows):
    return [[max(0.0, q["pd"][0] - q["pd"][1]) for q in rows], [max(0.0, q["pd"][2] - q["pd"][0]) for q in rows]]


def plot_validation(v: dict, path) -> None:
    from .sensing import SENSE, pd_at
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=130, facecolor=BG, gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axes[0]
    _ax(ax, "Detection against range: one look")
    rr = np.linspace(2.0, 24.0, 300)
    snr = RADAR["snr10"] * (10.0 / rr) ** 4
    pfa = RADAR["pfa"]
    ax.plot(rr, np.exp(np.log(pfa) / (1 + snr)), color=DIM, ls="--", lw=1.3,
            label=f"Pfa^(1/(1+SNR)) at the CFAR's Pfa {pfa:.1e} (known noise)")
    ax.plot(rr, [cfar_pd(ALPHA, s) for s in snr], color=BLUE, lw=1.8, label="CA-CFAR theory (16 correlated cells)")
    g = v["grid"]
    gc = [dict(q, pd=q["cell"]) for q in g]
    ax.errorbar([q["r"] for q in gc], [q["pd"][0] for q in gc], yerr=_err(gc), fmt="o", color=BLUE, ms=4.5, capsize=2,
                label="simulated: the mover's own cell crosses the threshold (on a bin and a beam's axis)")
    for wx, col in (("calm", AMBER), ("storm", RED)):
        q = v["random"][wx]
        ax.errorbar([x["r"] for x in q], [x["pd"][0] for x in q],
                    yerr=_err(q),
                    fmt="s", color=col, ms=4.5, capsize=2,
                    label=f"simulated, geometry at random{' (Storm: rain)' if wx == 'storm' else ''}")
    ax.plot(rr, [pd_at(x) for x in rr], color=GREEN, lw=1.2, ls=":",
            label=f"sensing.py's formula (Pfa {SENSE['pfa']:.0e}, half at {SENSE['r50']:.0f} m)")
    ax.axhline(0.5, color="#33404c", lw=0.8)
    ax.axvline(10.0, color="#33404c", lw=0.8)
    ax.set_xlabel("range from the eye (m)")
    ax.set_ylabel("probability of detection, one look")
    ax.set_xlim(2, 24)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=8.5, facecolor=PANEL_BG, edgecolor="#2a323b", labelcolor=INK, loc="upper right")
    ax = axes[1]
    _ax(ax, "The zero-speed notch: detection against radial speed")
    ax.text(0.98, 0.04, f"unambiguous to +-{VSPAN / 2:.1f} m/s", color=DIM, fontsize=9, ha="right",
            transform=ax.transAxes)
    b = v["slow"]
    ax.errorbar([q["v"] for q in b], [q["pd"][0] for q in b],
                yerr=_err(b),
                fmt="o-", color=AMBER, ms=4, capsize=2, lw=1)
    for k in (0.5, 1.5):
        ax.axvline(k * DV, color="#33404c", lw=0.8, ls="--")
    if v.get("min_speed") is not None:
        ax.axvline(v["min_speed"], color=RED, lw=1)
        ax.text(v["min_speed"] + 0.02, 0.12, f"minimum detectable speed {v['min_speed']:.2f} m/s", color=RED,
                fontsize=9)
    ax.set_xlabel(f"radial speed (m/s; a speed bin is {DV:.3f} m/s)")
    ax.set_ylabel("probability of detection at 8 m")
    ax.set_ylim(-0.02, 1.02)
    n = v["noise"]
    fig.text(0.01, 0.01, f"{n['looks']} noise-only looks: {n['per_look']:.3f} false alarms a look "
             f"(95%: {n['per_look_ci'][0]:.3f}-{n['per_look_ci'][1]:.3f}); per cell {n['pfa_cell']:.2e} against "
             f"{v['pfa_cell_predicted']:.2e} predicted.   CFAR loss at Pd 0.5: {v['measured_loss_db']:.2f} dB simulated, "
             f"{v['exact_loss_db']:.2f} dB exact theory (textbook, 16 independent cells: {v['textbook_loss_db']:.2f} dB).",
             color=DIM, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def show_scene():
    """The look `show` draws: tower 1 of the grassland map, its clutter, and three movers in front of it."""
    from .airspace import make_airspace
    from .terrain import solvable_map
    t = solvable_map("grassland", seed=3)
    air = make_airspace(t)
    tw = tower_of(t, air, 0)
    movers = [mover_at(6.0, az=0.03, el=-0.08, speed=1.0), mover_at(9.0, az=-0.06, el=-0.04, speed=-4.2),
              mover_at(12.0, az=0.08, el=-0.02, speed=3.1)]
    return tw, movers


def plot_map(path, seed=18) -> list:
    plt = _style()
    tw, movers = show_scene()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=130, facecolor=BG)
    out = []
    for ax, wx in zip(axes, ("calm", "storm")):
        res = look(tw, movers, seed, weather=wx, panels=(0,), keep=True)
        pw = res["power"][0].max(axis=0)                         # (range, doppler): the strongest beam
        noise = 8.0 * SUM_WS2 * SUM_WC2
        img = 10 * np.log10(np.maximum(np.fft.fftshift(pw, axes=1), 1e-3) / noise)
        _ax(ax, f"One look, panel 1, {'Calm' if wx == 'calm' else 'Storm (rain 25 mm/h, wind 11 m/s)'}")
        ext = (-NC / 2 * DV - DV / 2, (NC / 2 - 1) * DV + DV / 2, -DR / 2, (NS - 0.5) * DR)
        im = ax.imshow(img, origin="lower", aspect="auto", extent=ext, cmap="magma", vmin=-5, vmax=30)
        ax.axhspan(-DR / 2, (RMIN - 0.5) * DR, color=BG, alpha=0.6)
        ax.axvspan(-DV / 2, DV / 2, color="#5cc2ff", alpha=0.25)
        ax.text(0.15, 22.3, "zero-speed notch", color=BLUE, fontsize=8.5)
        for d in res["dets"]:
            ax.scatter([d["speed"]], [d["range"]], s=150, facecolors="none", edgecolors=GREEN, lw=1.6)
        for m in movers:
            s = scatterer(*m[:6])
            ax.scatter([s[2]], [s[1]], marker="+", s=50, color=INK, lw=1)
        ax.set_xlabel("radial speed (m/s, + going away)")
        ax.set_ylabel("range (m)")
        out.append(res["dets"])
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01)
        cb.set_label("power over the noise (dB)", color=DIM)
    fig.text(0.01, 0.01, "Green circles: CFAR detections.  White crosses: where the three movers really are.  "
             "Ground and trees are in the echoes too; the canceller takes them out at zero speed.",
             color=DIM, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- the tracker on radar detections
_RTOWERS: dict = {}


def radar_towers(towers) -> list:
    """Each tower of a map (a tracking.Towers) as a radar, its clutter included; made once per map."""
    key = id(towers)
    if key not in _RTOWERS:
        _RTOWERS[key] = [tower_of(towers.t, towers.air, n) for n in range(len(towers.cells))]
    return _RTOWERS[key]


def mover_state(m, t: float):
    """A mover at time t: (x, z, height, vx, vz, vh, row, col, a) with the position and velocity between its route's
    nodes and, as tracking.where gives them, the next node's cell and height (what its line of sight is worked out
    on). None before it leaves or after it arrives."""
    nodes = m["nodes"]
    if t < nodes[0][0] or t >= nodes[-1][0]:
        return None
    lo, hi = 0, len(nodes) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if nodes[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    (t0, r0, c0, a0), (t1, r1, c1, a1) = nodes[lo], nodes[hi]
    dt = t1 - t0
    fr = (t - t0) / dt if dt > 0 else 0.0
    vx, vz, vh = ((c1 - c0) / dt, (r1 - r0) / dt, (a1 - a0) / dt) if dt > 0 else (0.0, 0.0, 0.0)
    return c0 + fr * (c1 - c0), r0 + fr * (r1 - r0), a0 + fr * (a1 - a0), vx, vz, vh, r1, c1, a1


def radar_detections(towers, movers, seed: int, weather=None):
    """The towers' looks over a mission with the radar: [(tower, time, dets, srcs)] as tracking.detections gives
    them (dets as (horizontal range, bearing), srcs the mover each came from or -1), on the same schedule, and the
    errors of the detections that came from a mover: [(range error, bearing error)]."""
    from .sensing import SENSE
    rts = radar_towers(towers)
    T = len(towers.cells)
    end = max(m["nodes"][-1][0] for m in movers) + 4.0
    looks, errs, k = [], [], 0
    while True:
        n = k % T
        tl = SENSE["look"] * (n + 1) / T + (k // T) * SENSE["look"]
        if tl > end:
            break
        rt = rts[n]
        rel, who = [], []
        for v, m in enumerate(movers):
            st = mover_state(m, tl)
            if st is None or towers.pd(n, st[6], st[7], st[8]) <= 0:
                continue
            x, z, h, vx, vz, vh = st[:6]
            rel.append((x - rt.x, h - rt.y, z - rt.z, vx, vh, vz))
            who.append(v)
        res = look_with_engine(rt, rel, look_seed(seed * 104729 + 3, k), weather)
        dets, srcs = [], []
        truth = [scatterer(*q) for q in rel]
        for d in res["dets"]:
            best, bd = -1, math.inf
            for q, s in zip(who, truth):
                if s is None or s[0] != d["panel"]:
                    continue
                er, ev = (d["range"] - s[1]) / DR, ((d["speed"] - s[2]) / DV + NC / 2) % NC - NC / 2
                dd = er * er + ev * ev
                if abs(er) <= 2 and abs(ev) <= 2 and dd < bd:
                    best, bd = q, dd
            dets.append((d["rho"], d["bearing"]))
            srcs.append(best)
            if best >= 0:
                q = rel[who.index(best)]
                eb = (d["bearing"] - ratan2(q[0], q[2]) + PI) % (2 * PI) - PI
                errs.append((d["rho"] - math.hypot(q[0], q[2]), eb))
        looks.append((n, tl, dets, srcs))
        k += 1
    return looks, errs


_STUDY: list = []


def run_truth(towers, movers, looks, sr, sb, **settings) -> list:
    """The tracker on one mission's looks, scored each second with GOSPA against where the vehicles really are (those
    in clear view of a tower that second) rather than against the oracle's tracks: the oracle is built from each
    sensor's own detections, so a sensor that sees less gets an easier oracle. Per second: tracking.gospa's tuple."""
    from . import tracking as TK
    trk = TK.Tracker(**settings)
    secs = []
    for n, tl, dets, _ in looks:
        tx, tz = towers.xz[n]
        trk.look(n, tl, [TK.measure(tx, tz, rho, beta, sr, sb) for rho, beta in dets], tx, tz)
        if n == len(towers.cells) - 1:
            truth = []
            for m in movers:
                w = TK.where(m, tl)
                if w is not None and any(towers.pd(k, w[2], w[3], w[4]) > 0 for k in range(len(towers.cells))):
                    truth.append((w[0], w[1]))
            g2, loc, miss, false, pairs = TK.gospa(truth, [(x, z) for _, x, z in trk.confirmed(tl)])
            secs.append((g2, loc, miss, false, len(pairs), len(truth)))
    return secs


def truth_summary(secs_lists) -> dict:
    secs = [q for r in secs_lists for q in r]
    n = max(len(secs), 1)
    return dict(gospa=sum(math.sqrt(q[0]) for q in secs) / n, missed=sum(q[2] for q in secs) / n,
                false=sum(q[3] for q in secs) / n, truth=sum(q[5] for q in secs) / n)


def _mission_task(job):
    i, plans = job
    from . import tracking as TK
    theme, tw, m, seed = _STUDY[i]
    cache, out, stats = {}, {}, {}
    for name, (src, weather, sr, sb, st) in plans.items():
        if src == "formula":
            looks = TK.detections(tw, m, seed, TK.DESIGN_CLUTTER)
        else:
            if weather not in cache:
                cache[weather] = radar_detections(tw, m, seed, weather)
                rl, errs = cache[weather]
                stats[weather or "calm"] = dict(errs=errs, dets=sum(len(d) for _, _, d, _ in rl),
                                                false=sum(1 for _, _, _, q in rl for x in q if x < 0), looks=len(rl))
            looks = cache[weather][0]
        out[name] = (TK.run(tw, m, looks, sr=sr, sb=sb, **st), run_truth(tw, m, looks, sr, sb, **st))
    return out, stats


def _rows(res, names):
    from . import tracking as TK
    out = {}
    for name in names:
        o = TK.summarize([r[0][name][0] for r in res])
        t = truth_summary([r[0][name][1] for r in res])
        out[name] = dict(o, truth_gospa=t["gospa"], truth_missed=t["missed"], truth_false=t["false"],
                         truth_count=t["truth"])
    return out


def bootstrap(res, name, base, draws=2000, seed=5) -> dict:
    """A paired bootstrap over the missions: resample them with replacement, score `name` and `base` on the same
    resample, and give the 95% interval of each difference (name - base)."""
    from . import tracking as TK
    rng = splitmix64(mix64(seed))
    n = len(res)
    keys = ("gospa", "false_tracks_per_min", "right", "truth_gospa")
    diffs = {k: [] for k in keys}
    for _ in range(draws):
        pick = [res[math.floor(rng() * n)] for _ in range(n)]
        a = TK.summarize([r[0][name][0] for r in pick])
        b = TK.summarize([r[0][base][0] for r in pick])
        ta = truth_summary([r[0][name][1] for r in pick])["gospa"]
        tb = truth_summary([r[0][base][1] for r in pick])["gospa"]
        for k in keys[:3]:
            diffs[k].append(a[k] - b[k])
        diffs["truth_gospa"].append(ta - tb)
    out = {}
    for k, v in diffs.items():
        v = sorted(v)
        out[k] = (v[int(0.025 * draws)], v[int(0.975 * draws) - 1])
    return out


def _looks_stats(res, weather):
    st = [r[1][weather] for r in res if weather in r[1]]
    errs = [e for q in st for e in q["errs"]]
    E = np.array(errs)
    looks = sum(q["looks"] for q in st)
    return dict(looks=looks, dets=sum(q["dets"] for q in st) / looks, false=sum(q["false"] for q in st) / looks,
                rho_rms=float(np.sqrt((E[:, 0] ** 2).mean())), bearing_rms=float(np.sqrt((E[:, 1] ** 2).mean())),
                rho_bias=float(E[:, 0].mean()), n=len(errs))


def track_study(progress=print, workers=None) -> dict:
    """The tracker study (robotnav.tracking: the same missions, settings and GOSPA) with detections from the radar
    instead of the formula. On the validation missions: the radar's range and bearing errors are measured (the tracker
    is then told them, a setting), and the radar's false-alarm density (tracking.RADAR_FA, measured on noise-only
    looks) is checked. Then the test missions are scored once: the formula; the radar with the formula's errors; with
    its own; with its own and its false alarms' density; and in the storm. Each row also gets GOSPA against the
    vehicles themselves, and a paired bootstrap of its difference from the formula's row."""
    import json
    import multiprocessing as mp
    import os
    import time
    from pathlib import Path
    from . import tracking as TK
    t0 = time.time()
    workers = workers or os.cpu_count()
    card = json.loads((Path(__file__).parent / "assets" / "tracking.card.json").read_text())
    chosen = card["chosen"]
    fa = dict(chosen, **TK.RADAR_FA)
    out = dict(chosen=chosen, radar_fa=TK.RADAR_FA)

    def run(which, plans):
        _STUDY[:] = TK.missions_for(which)
        for _, tw, _, _ in _STUDY:
            radar_towers(tw)
        with mp.get_context("fork").Pool(workers) as pool:
            res = pool.map(_mission_task, [(i, plans) for i in range(len(_STUDY))], chunksize=1)
        progress(f"{which}: {len(_STUDY)} missions, {time.time() - t0:.0f} s")
        return res

    res = run("validation", {"formula": ("formula", None, TK.SR, TK.SB, chosen),
                             "radar_formula_noise": ("radar", None, TK.SR, TK.SB, chosen)})
    lk = _looks_stats(res, "calm")
    out["sr"], out["sb"] = round(lk["rho_rms"], 2), round(lk["bearing_rms"], 3)
    res2 = run("validation", {"radar": ("radar", None, out["sr"], out["sb"], chosen),
                              "radar_fa": ("radar", None, out["sr"], out["sb"], fa)})
    out["validation"] = dict(_rows(res, ("formula", "radar_formula_noise")), **_rows(res2, ("radar", "radar_fa")),
                             radar_looks=lk)
    plans = {"formula": ("formula", None, TK.SR, TK.SB, chosen),
             "radar_formula_noise": ("radar", None, TK.SR, TK.SB, chosen),
             "radar": ("radar", None, out["sr"], out["sb"], chosen),
             "radar_fa": ("radar", None, out["sr"], out["sb"], fa),
             "radar_storm": ("radar", "storm", out["sr"], out["sb"], chosen),
             "radar_fa_storm": ("radar", "storm", out["sr"], out["sb"], fa)}
    res = run("test", plans)
    test = _rows(res, plans)
    test["radar_looks"] = _looks_stats(res, "calm")
    test["storm_looks"] = _looks_stats(res, "storm")
    out["test"] = test
    out["bootstrap"] = {name: bootstrap(res, name, "formula") for name in plans if name != "formula"}
    out["bootstrap"]["radar_storm-radar"] = bootstrap(res, "radar_storm", "radar")
    out["bootstrap"]["radar_fa-radar"] = bootstrap(res, "radar_fa", "radar")
    out["seconds"] = time.time() - t0
    return out


def _breakdown_task(i):
    from . import tracking as TK
    theme, tw, m, seed = _STUDY[i]
    rl, _ = radar_detections(tw, m, seed)
    trk = TK.Tracker(**_BD_SETTINGS[0])
    votes, born = {}, {}
    dup_looks, dup_dets, looks_with_vehicle = 0, [], 0
    for n, tl, dets, srcs in rl:
        tx, tz = tw.xz[n]
        before = set(trk.confirmed_ids)
        got = trk.look(n, tl, [TK.measure(tx, tz, r, b, *_BD_SETTINGS[1]) for r, b in dets], tx, tz)
        for tid, v in zip(got, srcs):
            vt = votes.setdefault(tid, {})
            vt[v] = vt.get(v, 0) + 1
        mine = [v for v in srcs if v >= 0]
        if mine:
            looks_with_vehicle += 1
        if len(mine) != len(set(mine)):
            dup_looks += 1
            for v in set(mine):
                ds = [d for d, s in zip(dets, srcs) if s == v]
                if len(ds) > 1:
                    dup_dets.append((min(d[0] for d in ds), max(d[0] for d in ds) - min(d[0] for d in ds)))
        for tid in set(trk.confirmed_ids) - before:
            k = next(q for q in trk.tracks if q["id"] == tid)
            near = math.inf
            for mv in m:
                w = TK.where(mv, tl, parked=True)
                xy = (w[0], w[1]) if w is not None else (float(mv["nodes"][0][2]), float(mv["nodes"][0][1]))
                near = min(near, math.hypot(k["x"][0] - xy[0], k["x"][1] - xy[1]))
            born[tid] = (math.hypot(k["x"][0] - tx, k["x"][1] - tz), near)
    out = []
    for tid, (dt, dv) in born.items():
        vt = votes[tid]
        owner = max(sorted(vt), key=vt.get)
        if owner >= 0:
            continue
        noise = vt.get(-1, 0)
        total = sum(vt.values())
        kind = "noise only" if noise == total else "mixed"
        out.append((kind, dt, dv, noise, total))
    return out, dup_looks, len(rl), looks_with_vehicle, dup_dets


_BD_SETTINGS: list = []


def false_track_breakdown(sr: float, sb: float, workers=None) -> dict:
    """What built the radar's false tracks on the test missions (the tracker told the radar's errors and its false
    alarms' density): their detections (all noise, or noise and a vehicle's), where they were confirmed (distance
    from the tower, from the nearest vehicle), and how often one vehicle gave two detections in one look."""
    import json
    import multiprocessing as mp
    import os
    from pathlib import Path
    from . import tracking as TK
    card = json.loads((Path(__file__).parent / "assets" / "tracking.card.json").read_text())
    _BD_SETTINGS[:] = [dict(card["chosen"], **TK.RADAR_FA), (sr, sb)]
    _STUDY[:] = TK.missions_for("test")
    for _, tw, _, _ in _STUDY:
        radar_towers(tw)
    with mp.get_context("fork").Pool(workers or os.cpu_count()) as pool:
        res = pool.map(_breakdown_task, range(len(_STUDY)), chunksize=1)
    tracks = [t for r in res for t in r[0]]
    bins_t = ((0, 3), (3, 6), (6, 12), (12, 99))
    bins_v = ((0, 2), (2, 5), (5, 10), (10, 999))
    dups = [d for r in res for d in r[4]]
    return dict(false_tracks=len(tracks),
                by_kind={k: sum(1 for t in tracks if t[0] == k) for k in ("noise only", "mixed")},
                by_tower={f"{a}-{b} m": sum(1 for t in tracks if a <= t[1] < b) for a, b in bins_t},
                by_vehicle={f"{a}-{b} m": sum(1 for t in tracks if a <= t[2] < b) for a, b in bins_v},
                mixed_by_vehicle={f"{a}-{b} m": sum(1 for t in tracks if t[0] == "mixed" and a <= t[2] < b)
                                  for a, b in bins_v},
                looks=sum(r[2] for r in res), looks_with_vehicle=sum(r[3] for r in res),
                looks_two_from_one=sum(r[1] for r in res),
                two_from_one_range=[float(np.median([d[0] for d in dups])) if dups else None,
                                    float(np.median([d[1] for d in dups])) if dups else None])


# ---------------------------------------------------------------- the digest (cpp/tests/radar.digest)
def digest_movers(key: int):
    """The movers of a digest look, as the C++ draws them (radar::digest_movers)."""
    k = key ^ 0x5A5A5A5A
    u = uniforms(k, 0, 15)
    out = []
    for i in range(3):
        h = 3.0 + 15.0 * f(u[5 * i])
        sn, cs = (f(v) for v in sincos_turns(u[5 * i + 1]))
        out.append((h * sn, -(1.0 + 4.0 * f(u[5 * i + 2])), h * cs, 5.0 * (2.0 * f(u[5 * i + 3]) - 1.0), 0.0,
                    5.0 * (2.0 * f(u[5 * i + 4]) - 1.0)))
    return out


def _bits(v: float) -> str:
    import struct
    return struct.pack(">d", float(v)).hex()


def _fnv(*arrays) -> str:
    h = 0xcbf29ce484222325
    for a in arrays:
        for b in np.ascontiguousarray(a, dtype="<f8").tobytes():
            h = ((h ^ b) * 0x100000001b3) & M64
    return f"{h:016x}"


def digest_text(t, theme: str, seed: int) -> str:
    """robotnav radar-digest on one map, from the reference: the same towers, looks and lines, to the last bit."""
    from .airspace import make_airspace
    air = make_airspace(t)
    out = []
    for n in range(len(air.towers)):
        tw = tower_of(t, air, n)
        out.append(f"radar {theme} tower {n} scatterers {len(tw.scatterers)} clutter {_fnv(*tw.cl)}")
        for i in range(4):
            key = look_seed(seed * 100 + n, i)
            storm = i >= 2
            res = look(tw, digest_movers(key), key, weather="storm" if storm else None, keep=True)
            hits = int(res["hit"][:, :, RMIN:, 1:].sum())
            out.append(f"radar {theme} tower {n} look {i} {'storm' if storm else 'calm'} hits {hits} "
                       f"map {_fnv(res['power'], res['thr'])} dets {len(res['dets'])}")
            for d in res["dets"]:
                out.append(f"  det {d['panel']} {d['rbin']} {d['dbin']} {d['beam']} " + " ".join(
                    _bits(d[k]) for k in ("power", "thr", "snr", "range", "speed", "psa", "pse", "bearing", "rho",
                                          "elev", "x", "y", "z")))
    return "\n".join(out) + "\n"
