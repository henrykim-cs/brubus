"""Flying without GPS: a drone finds its way by the shape of the ground (terrain-referenced navigation).

GPS drops out as the drone leaves the pad. Its inertial unit alone drifts: a small error in speed and a small tilt
grow into many metres. A laser altimeter pointing down gives the height of the drone over the ground; its own height
less that is the height of the ground below, and along a flight those heights fit the elevation map it carries in only
one place. A downward camera measures its speed over the ground, which carries it across flat ground.

The simulation (steps of `dt`): the drone flies the velocity its autopilot asks for; the sensors measure that with the
errors in NAV, each drawn from its own stream of the flight's key and by time step, so switching a sensor on or off
does not change what the others draw. The autopilot steers its *estimate* onto the plan, so the true path is the plan
less the estimate's error.

Two filters estimate the position:

  ParticleFilter  a marginalized (Rao-Blackwellized) particle filter. Each particle is a guess of the horizontal
                  position. Given the position, everything else is linear with Gaussian errors, so each particle
                  carries a small Kalman filter for it: the inertial unit's velocity error (2) and acceleration error
                  (2), the error of its own height, the map's error under the beam and the camera's scale error. The
                  covariance does not depend on the particle, so it is stored once.
  KalmanFilter    the baseline: one extended Kalman filter with the same states, which sees the ground as a plane
                  fitted round its estimate. Without the laser the problem has no map in it and this is all it takes,
                  so the two settings without the laser use it.

Positions are in metres from the centre of cell (0, 0): x along the columns, y along the rows (cells are 1 m).

The arithmetic is chosen so that the C++ port (cpp/src/nav.cpp) and WebAssembly give the same bits: the elementary
functions are radar.py's, sums run in order (np.cumsum, never np.sum, which adds in pairs), and no matrix products go
through a library.

Methods: Bergman, Ljung and Gustafsson, "Terrain navigation using Bayesian statistics" (IEEE Control Systems Magazine,
1999); Schon, Gustafsson and Nordlund, "Marginalized particle filters for mixed linear/nonlinear state-space models"
(IEEE Transactions on Signal Processing, 2005); the resampled copies are spread with the shrinkage of Liu and West
(2001).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .airspace import AIR, Airspace, fly, ground_top, move_time, water_levels
from .radar import _EXPC, LN2, f, gauss_pairs, look_seed, rexp, sincos_turns, splitmix64, uniforms
from .terrain import ROCK, TREE, WATER, Terrain

NAV = dict(
    dt=0.1,                        # one step (s)
    # the sensors' errors (one standard deviation unless it says otherwise)
    start=0.3,                     # where the drone thinks it starts (m, each axis)
    ins_v=0.05, ins_a=0.02,        # inertial unit: velocity error at the start (m/s), constant acceleration error (m/s^2)
    ins_walk=0.01,                 # and a random walk of the velocity error (m/s per sqrt(s))
    alt=0.3, alt_tau=60.0,         # its own height: a wandering error (m) and how long it wanders (s)
    laser=0.1, spacing=1.0,        # laser altimeter: noise (m), one reading per this many metres flown
    canopy=0.85,                   # over a tree or rock cell the beam meets the crown (or the rock) this often
    crown=(2.0, 6.0), rock=(0.0, 1.2),   # and reads this much short (m, evenly spread)
    cam=0.15, cam_scale=0.03,      # camera: noise of the speed over the ground (m/s, each axis), scale error
    map=0.25, map_len=4.0,         # the map on board: its error (m), and the distance over which it changes (m)
    # the filters
    particles=1000,
    map_assumed=0.35,              # the size of the map's error the filters assume (m)
    jitter=0.02,                   # noise added to every step of a particle (m)
    outlier=0.01, reach=10.0,      # a reading is anything within `reach` metres with this probability
    spread=0.2,                    # Liu and West's h: how far resampled copies are spread
    alarm=1.6, window=20,          # the alarm: the mean squared surprise of this many readings
    cap=9.0,                       # each counted as this at most, so that no single reading can raise it (a treetop
                                   # met a little off the cloud's trees would)
    restart=15.0,                  # after it, the cloud starts again this wide (m)
    restart_v=0.5, restart_a=0.02,  # with its velocity and acceleration errors this much less certain
    ok=3.0, lost=10.0,             # r95 under `ok` metres: OK; over `lost`: LOST; between: DEGRADED
    gate=4.0,                      # the Kalman baseline throws out readings beyond this many standard deviations
    # the autopilot
    gain=1.0, corr=3.0, corr_rate=3.0,   # correction per metre off (1/s), at most (m/s), and how fast it changes (m/s^2)
    hold=0.6, sink=0.8, sink_min=3.0,    # the landing: a hover (s), then down at this speed (m/s) for at least this long
    margin=2, pad=2.5,             # the wider berth (m), and how near the pads it does not apply (m)
    # waking up lost (wake)
    lost_start=15.0, lost_cut=30.0,      # how wrong its idea of where it starts is (m, each axis), and at most (m)
    lost_particles=10000, circle=15.0,   # the particles while it searches; the circle it flies round the map's middle (m)
    find=3.0, give_up=120.0,             # found when OK for this long (s); it stops searching after so long (s)
)
DRONE_W = 3.6                      # the drone's width over its rotors (m)

# what a flight carries: (name, laser, camera, filter)
MODES = {
    "inertial": dict(laser=False, camera=False, pf=False),
    "camera": dict(laser=False, camera=True, pf=False),
    "laser": dict(laser=True, camera=False, pf=True),
    "all": dict(laser=True, camera=True, pf=True),
    "laser-kf": dict(laser=True, camera=False, pf=False),
    "all-kf": dict(laser=True, camera=True, pf=False),
}
MODE_NAMES = {"inertial": "Inertial only", "camera": "Inertial + camera", "laser": "Inertial + laser and map",
              "all": "All sensors", "laser-kf": "Kalman: laser and map", "all-kf": "Kalman: all sensors"}

# the streams of a flight: each error draws from its own
S_START, S_INS, S_WALK, S_ALT, S_LASER, S_CROWN, S_CAM, S_SCALE, S_MAP, S_MOVE, S_PICK, S_SPREAD, S_RESTART = range(13)
# the linear states each particle carries
VX, VY, AX, AY, HE, ME, SC = range(7)
OK, DEGRADED, LOST = 0, 1, 2
STATES = ("OK", "DEGRADED", "LOST")
FLYING, LANDED, TOUCHED, LEFT = 0, 1, 2, 3
ENDS = ("flying", "landed", "touched", "left")
R_NONE, R_GROUND, R_CROWN, R_OTHER = 0, 1, 2, 3     # what a step's laser reading was taken for (none this step)


# ---------------------------------------------------------------- arithmetic that rounds the same everywhere
def csum(a) -> float:
    """The sum of an array, first to last (np.sum adds in pairs, which other languages would have to copy)."""
    return float(np.cumsum(a)[-1])


def vexp(x):
    """radar.rexp for arrays, the same bits; below -700 it stays at exp(-700)."""
    x = np.maximum(x, -700.0)
    k = np.floor(x / LN2 + 0.5)
    r = x - k * LN2
    p = np.full(np.shape(x), _EXPC[0])
    for c in _EXPC[1:]:
        p = p * r + c
    return np.ldexp(p, k.astype(np.int64))


_PHI = (1.330274429, -1.821255978, 1.781477937, -0.356563782, 0.319381530)
SQRT_2PI = 2.5066282746310002
TWO_PI = 6.283185307179586


def phi(x):
    """The normal distribution function (Abramowitz and Stegun 26.2.17, good to 1e-7)."""
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.2316419 * a)
    p = _PHI[0]
    for c in _PHI[1:]:
        p = p * t + c
    q = vexp(-0.5 * (a * a)) / SQRT_2PI * (p * t)
    return np.where(x >= 0, 1.0 - q, q)


def gauss(key: int, start: int, n: int) -> np.ndarray:
    """Normals number start .. start+n-1 of a stream (start and n even): cos and sin of each Box-Muller pair in turn."""
    re, im = gauss_pairs(uniforms(key, start, n))
    out = np.empty(n)
    out[0::2], out[1::2] = re, im
    return out


# ---------------------------------------------------------------- the ground
@dataclass
class Ground:
    """What the laser meets, what the drone must clear, and what covers each cell."""
    rows: int
    cols: int
    surf: np.ndarray               # height of the ground or the water (m), rows x cols
    top: np.ndarray                # with the trees and rocks standing on it (airspace.ground_top)
    cover: np.ndarray              # terrain's obstacle codes: 0 open, ROCK, TREE, WATER

    def cell(self, x, y):
        c = np.clip(np.floor(x + 0.5), 0, self.cols - 1).astype(np.int64)
        r = np.clip(np.floor(y + 0.5), 0, self.rows - 1).astype(np.int64)
        return r * self.cols + c

    def inside(self, x, y):
        return (x >= -0.5) & (x < self.cols - 0.5) & (y >= -0.5) & (y < self.rows - 0.5)


def ground_of(t: Terrain) -> Ground:
    wl = water_levels(t)
    surf = np.where(np.isnan(wl), t.height, np.maximum(t.height, np.nan_to_num(wl, nan=-np.inf)))
    return Ground(t.rows, t.cols, np.asarray(surf, float), np.asarray(ground_top(t), float), np.asarray(t.obstacle))


def height_at(grid: np.ndarray, x, y):
    """A grid's height at points (arrays): each cell square is two triangles, split as the page draws them."""
    R, C = grid.shape
    g = grid.ravel()
    c = np.clip(x, 0.0, C - 1.0001)
    r = np.clip(y, 0.0, R - 1.0001)
    c0, r0 = np.floor(c), np.floor(r)
    fc, fr = c - c0, r - r0
    i = (r0 * C + c0).astype(np.int64)
    a, d, b, e = g[i], g[i + 1], g[i + C], g[i + C + 1]
    return np.where(fc + fr <= 1.0, (a + (d - a) * fc) + (b - a) * fr,
                    (e + (b - e) * (1.0 - fc)) + (d - e) * (1.0 - fr))


def height1(grid, x: float, y: float) -> float:
    return float(height_at(grid, np.float64(x), np.float64(y)))


def map_error(ground: Ground, key: int, sigma: float, length: float) -> np.ndarray:
    """The error of the map on board: correlation exp(-(|dx| + |dy|) / length), by an AR(1) pass along the rows and
    one along the columns of white noise. The sea and the ponds are flat and known, so there is none on water."""
    R, C = ground.rows, ground.cols
    n = R * C + (R * C) % 2
    e = gauss(key, 0, n)[:R * C].reshape(R, C)
    a = rexp(-1.0 / length)
    b = math.sqrt(1.0 - a * a)
    for c in range(1, C):
        e[:, c] = a * e[:, c - 1] + b * e[:, c]
    for r in range(1, R):
        e[r] = a * e[r - 1] + b * e[r]
    return np.where(ground.cover == WATER, 0.0, sigma * e)


# ---------------------------------------------------------------- plans
def plan_of(air: Airspace, voxels, dt: float = NAV["dt"]):
    """A route as the core takes it: (x, y, height) every dt, straight between the voxel centres at the planner's move
    times. Returns (plan (n + 1, 3), the route's seconds)."""
    L, R, C = air.free.shape
    pts, ts = [], [0.0]
    for v in voxels:
        k, rem = divmod(int(v), R * C)
        r, c = divmod(rem, C)
        pts.append((c, r, k))
    for (c0, r0, k0), (c1, r1, k1) in zip(pts, pts[1:]):
        ts.append(ts[-1] + move_time(r1 - r0, c1 - c0, k1 - k0))
    total = ts[-1]
    out, j = [], 0
    for i in range(int(math.ceil(total / dt)) + 1):
        t = i * dt
        if t >= total or len(pts) == 1:
            c, r, k = pts[-1]
            out.append((float(c), float(r), air.alt[k]))
            continue
        while ts[j + 1] <= t:
            j += 1
        g = (t - ts[j]) / (ts[j + 1] - ts[j])
        (c0, r0, k0), (c1, r1, k1) = pts[j], pts[j + 1]
        a0, a1 = air.alt[k0], air.alt[k1]
        out.append((c0 + g * (c1 - c0), r0 + g * (r1 - r0), a0 + g * (a1 - a0)))
    return np.array(out, float), total


def wide_berth(air: Airspace, pads, margin: float, pad: float = NAV["pad"]) -> Airspace:
    """A copy of the airspace where a voxel is free only if every voxel of its level within `margin` metres is free
    and on the map. Within `pad` metres of the pads the airspace is as it was, so the drone can take off and land."""
    L, R, C = air.free.shape
    m = int(math.floor(margin))
    free = np.array(air.free, bool)
    blocked = np.ones((L, R + 2 * m, C + 2 * m), bool)
    blocked[:, m:m + R, m:m + C] = ~free
    near = np.zeros((L, R, C), bool)
    for dr in range(-m, m + 1):
        for dc in range(-m, m + 1):
            if dr * dr + dc * dc <= margin * margin:
                near |= blocked[:, m + dr:m + dr + R, m + dc:m + dc + C]
    rr, cc = np.mgrid[0:R, 0:C]
    at_pad = np.zeros((R, C), bool)
    for r, c in pads:
        at_pad |= (rr - r) * (rr - r) + (cc - c) * (cc - c) <= pad * pad
    return replace(air, free=np.where(at_pad[None], free, ~near))


def trips(ground: Ground, air: Airspace, key: int, margin: float, n: int = 0, seconds: float = 0.0,
          shortest: float = 45.0, engine=None) -> list:
    """Random flights between open cells at least `shortest` metres apart, each planned with the wider berth: `n` of
    them on their own, or, given `seconds`, as many as fill that time, each starting where the last one ended.
    Returns [((start, goal), the plan's voxels, the route's seconds)]."""
    berth, find = (wide_berth, fly) if engine is None else (engine.wide_berth, engine.fly)   # (robotnav.cpp: faster)
    rng = splitmix64(key)
    open_ = np.flatnonzero(ground.cover.ravel() == 0)
    cell = lambda: divmod(int(open_[int(rng() * len(open_))]), ground.cols)
    out, a, total = [], cell(), 0.0
    while (total < seconds) if seconds else (len(out) < n):
        b = cell()
        if math.dist(a, b) < shortest:
            if not (seconds and out):                 # (a patrol's first cell may have nothing that far from it; from
                a = cell()                            # any later one there is at least the way back)
            continue
        fl = find(berth(air, [a, b], margin) if margin else air, a, b)
        if not fl.found:
            if not (seconds and out):
                a = cell()
            continue
        out.append(((a, b), fl.voxels, fl.time))
        total += fl.time
        a = b if seconds else cell()
    return out


def patrol(ground: Ground, air: Airspace, key: int, margin: float, seconds: float = 600.0, engine=None):
    """Trips flown one after the other without landing, as one plan of `seconds`."""
    legs = trips(ground, air, key, margin, seconds=seconds, engine=engine)
    vox = list(legs[0][1])
    for _, v, _ in legs[1:]:
        vox += v[1:]
    plan, _ = plan_of(air, vox)
    n = int(round(seconds / NAV["dt"]))
    return plan[:n + 1], seconds


# ---------------------------------------------------------------- the linear part both filters share
def linear_cov(p) -> np.ndarray:
    """The covariance of the linear states at the start."""
    d = (p["ins_v"], p["ins_v"], p["ins_a"], p["ins_a"], p["alt"], p["map_assumed"], p["cam_scale"])
    P = np.zeros((7, 7))
    for i, s in enumerate(d):
        P[i, i] = s * s
    return P


def _time_update(P, o, p, rho):
    """The linear states' covariance over one step; `o` is where they start in P. In order: the velocity error grows
    by the acceleration error, the height error and the map's error under the beam forget a little."""
    dt = p["dt"]
    fade = rexp(-dt / p["alt_tau"])
    for v, a in ((o + VX, o + AX), (o + VY, o + AY)):
        P[v] = P[v] + dt * P[a]
        P[:, v] = P[:, v] + dt * P[:, a]
    for s, g, sd in ((o + HE, fade, p["alt"]), (o + ME, rho, p["map_assumed"])):
        P[s] = g * P[s]
        P[:, s] = g * P[:, s]
        P[s, s] = P[s, s] + (sd * sd) * (1.0 - g * g)
    q = p["ins_walk"] * p["ins_walk"] * dt
    P[o + VX, o + VX] = P[o + VX, o + VX] + q
    P[o + VY, o + VY] = P[o + VY, o + VY] + q
    return fade


def _down(P, PH, S):
    """The covariance after a scalar measurement: P - PH PH' / S (symmetric to the last bit)."""
    return P - (PH[:, None] * PH[None, :]) / S


def ellipse_r95(a: float, b: float, c: float) -> float:
    """The radius round the mean that holds 95% of a 2-D normal with covariance [[a, b], [b, c]]: the share outside a
    circle is a mean over directions, and bisection finds the radius."""
    m, d = 0.5 * (a + c), 0.5 * (a - c)
    q = math.sqrt(d * d + b * b)
    l1, l2 = m + q, max(m - q, 1e-12 * (m + q))
    if not l1 > 0.0:
        return 0.0
    k = 16
    s, co = sincos_turns((np.arange(k) + 0.5) / (4 * k))
    # with the axes scaled by the standard deviations, direction u has share 1/k and leaves the circle at r / |L u|
    g = l1 * (co * co) + l2 * (s * s)
    lo, hi = 0.0, 4.0 * math.sqrt(l1)
    for _ in range(40):
        r = 0.5 * (lo + hi)
        out = csum(vexp(-0.5 * (r * r) / g)) / k
        if out > 0.05:
            lo = r
        else:
            hi = r
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- the particle filter
class ParticleFilter:
    def __init__(self, ground, onboard, p, key, x0, y0, sigma):
        self.g, self.map, self.p = ground, onboard, p
        n = self.n = int(p["particles"])
        self.k_move, self.k_pick = look_seed(key, S_MOVE), look_seed(key, S_PICK)
        self.k_spread, self.k_restart = look_seed(key, S_SPREAD), look_seed(key, S_RESTART)
        self.picks = self.restarts = 0
        z = gauss(self.k_restart, 0, 2 * n)
        self.x, self.y = x0 + sigma * z[0::2], y0 + sigma * z[1::2]
        self.w = np.full(n, 1.0 / n)
        self.lin = np.zeros((7, n))
        self.P = linear_cov(p)
        self.sur = []                                 # the last readings' squared surprises
        self.alarmed = False
        self.home = None                              # while lost: its first guess, moved along by the inertial unit
        self._mean()

    # each step: camera, move, laser, then the answer
    def camera(self, vx, vy, zx, zy):
        """The speed over the ground on each axis: (inertial velocity - its error) x (1 + the scale error)."""
        p = self.p
        for v, z, s in ((vx, zx, VX), (vy, zy, VY)):
            k = 1.0 + self.mean[SC]
            u = v - self.mean[s]                      # the corrected velocity: the scale error multiplies this one
            PH = u * self.P[:, SC] - k * self.P[:, s]
            S = (u * PH[SC] - k * PH[s]) + p["cam"] * p["cam"]
            nu = z - (v - self.lin[s]) * (1.0 + self.lin[SC])
            self._weigh(vexp(-0.5 * (nu * nu) / S))
            for j in range(7):
                self.lin[j] = self.lin[j] + (PH[j] / S) * nu
            self.P = _down(self.P, PH, S)

    def move(self, step, vx, vy):
        """Move every particle by (inertial velocity - its velocity error) dt, drawn with what is not known about that
        error and a little noise. The drawn step is itself evidence about the velocity error (the second update)."""
        p, dt = self.p, self.p["dt"]
        mx = (vx - self.mean[VX]) * dt
        my = (vy - self.mean[VY]) * dt
        if self.home is not None:
            self.home = (self.home[0] + mx, self.home[1] + my)
        z = gauss(self.k_move, 2 * self.n * step, 2 * self.n)
        for v, s, g in ((vx, VX, z[0::2]), (vy, VY, z[1::2])):
            PH = -dt * self.P[:, s]
            S = -dt * PH[s] + p["jitter"] * p["jitter"]
            nu = math.sqrt(S) * g
            d = (v - self.lin[s]) * dt + nu
            if s == VX:
                self.x = self.x + d
            else:
                self.y = self.y + d
            for j in range(7):
                self.lin[j] = self.lin[j] + (PH[j] / S) * nu
            self.P = _down(self.P, PH, S)
        rho = rexp(-(abs(mx) + abs(my)) / p["map_len"])
        fade = _time_update(self.P, 0, p, rho)
        self.lin[VX] = self.lin[VX] + dt * self.lin[AX]
        self.lin[VY] = self.lin[VY] + dt * self.lin[AY]
        self.lin[HE] = fade * self.lin[HE]
        self.lin[ME] = rho * self.lin[ME]

    def laser(self, own, z) -> int:
        """One reading: weigh the particles by how well it fits the map under each. Returns what it was taken for."""
        p, P = self.p, self.P
        PH = P[:, ME] - P[:, HE]
        S = (PH[ME] - PH[HE]) + p["laser"] * p["laser"]
        sd = math.sqrt(S)
        pred = ((own - self.lin[HE]) - height_at(self.map, self.x, self.y)) + self.lin[ME]
        nu = z - pred
        cover = self.g.cover.ravel()[self.g.cell(self.x, self.y)]    # (off the map, the ground goes on as at its edge)
        # how surprising it is, against what the whole cloud predicted
        m = csum(self.w * pred)
        d = pred - m
        surprise = (z - m) * (z - m) / (csum(self.w * (d * d)) + S)
        keep, wild = 1.0 - p["outlier"], p["outlier"] / (2.0 * p["reach"])
        gnd = vexp(-0.5 * (nu * nu) / S) / (sd * SQRT_2PI)
        crown = np.zeros(self.n)
        for kind, (a, b) in ((TREE, p["crown"]), (ROCK, p["rock"])):
            on = cover == kind
            c = (phi((-nu - a) / sd) - phi((-nu - b) / sd)) / (b - a)
            crown = np.where(on, p["canopy"] * c, crown)
            gnd = np.where(on, (1.0 - p["canopy"]) * gnd, gnd)
        gnd, crown = keep * gnd, keep * crown
        like = (gnd + crown) + wild
        if self.home is not None:                     # (its pad is on the map, and the search stays over it)
            like = np.where(self.g.inside(self.x, self.y), like, 0.0)
        self._weigh(like)
        to_gnd = gnd > crown + wild
        to_crown = ~to_gnd & (crown > wild)
        share = csum(np.where(to_gnd, self.w, 0.0))
        crowns = csum(np.where(to_crown, self.w, 0.0))
        # The Kalman part takes the reading for the particles that put it down to the ground. The covariance is shared,
        # so it can only take it for all or none: it does when most of the weight says ground. That is an
        # approximation: the few particles on the other side then have a covariance that is a little off.
        for j in range(7):
            self.lin[j] = np.where(to_gnd, self.lin[j] + (PH[j] / S) * nu, self.lin[j])
        if share > 0.5:
            self.P = _down(P, PH, S)
        if crowns <= 0.5:
            self.sur.append(min(surprise, p["cap"]))
            if len(self.sur) > p["window"]:
                self.sur.pop(0)
        return R_GROUND if share > 0.5 else R_CROWN if crowns > 0.5 else R_OTHER

    def check(self) -> bool:
        """The alarm: the last readings surprised the cloud more than they should have, so the position is wrong,
        whatever the cloud's own spread says. Start again from a wide cloud."""
        p = self.p
        if len(self.sur) < p["window"] or not csum(np.array(self.sur)) / p["window"] > p["alarm"]:
            return False
        self._mean()
        self.restarts += 1
        z = gauss(self.k_restart, 2 * self.n * self.restarts, 2 * self.n)
        # round where it thought it was; a drone that has never known starts again from its first guess
        (x0, y0), sd = ((self.mx, self.my), p["restart"]) if self.home is None else (self.home, p["lost_start"])
        self.x = x0 + sd * z[0::2]
        self.y = y0 + sd * z[1::2]
        self.w = np.full(self.n, 1.0 / self.n)
        for j in range(7):
            self.lin[j] = np.full(self.n, self.mean[j])
        self.lin[ME] = np.zeros(self.n)
        self.P[ME] = 0.0
        self.P[:, ME] = 0.0
        self.P[ME, ME] = p["map_assumed"] * p["map_assumed"]
        for s, sd in ((VX, p["restart_v"]), (VY, p["restart_v"]), (AX, p["restart_a"]), (AY, p["restart_a"])):
            self.P[s, s] = self.P[s, s] + sd * sd
        self.sur = []
        self.alarmed = True
        return True

    def settle(self):
        """The end of a step: resample if the weight sits on too few particles, then the answer."""
        ess = 1.0 / csum(self.w * self.w)
        self._mean()
        if ess < 0.5 * self.n:
            self._resample()
            self._mean()
        dx, dy = self.x - self.mx, self.y - self.my
        d2 = dx * dx + dy * dy
        # the smallest radius that holds 95% of the weight; whole numbers, so the order they are added in is no matter
        q = np.floor(self.w * 1099511627776.0).astype(np.int64)
        order = np.argsort(d2, kind="stable")
        c = np.cumsum(q[order])
        need = (int(c[-1]) * 95 + 99) // 100
        self.r95 = math.sqrt(float(d2[order[int(np.searchsorted(c, need))]]))
        if self.alarmed and self.r95 < self.p["ok"]:
            self.alarmed = False

    def _weigh(self, like):
        w = self.w * like
        s = csum(w)
        self.w = w / s if s > 1e-290 else np.full(self.n, 1.0 / self.n)

    def _mean(self):
        w = self.w
        self.mx, self.my = csum(w * self.x), csum(w * self.y)
        dx, dy = self.x - self.mx, self.y - self.my
        self.cxx, self.cxy, self.cyy = csum(w * (dx * dx)), csum(w * (dx * dy)), csum(w * (dy * dy))
        self.mean = [csum(w * self.lin[j]) for j in range(7)]

    def thin(self, n, key):
        """Go on with n particles: a resampling that draws fewer, then random numbers of their own."""
        self._resample(n)
        self._mean()
        self.k_move, self.k_pick = look_seed(key, S_MOVE + 13), look_seed(key, S_PICK + 13)
        self.k_spread, self.k_restart = look_seed(key, S_SPREAD + 13), look_seed(key, S_RESTART + 13)

    def _resample(self, m=None):
        """Systematic resampling, then Liu and West's shrinkage: every copy moves a little toward the mean and is
        spread by h times the cloud's own spread, which keeps the cloud's mean and covariance. The linear states move
        with the position along their regression on it, so what the two say about each other is kept as well.
        m: how many to draw (as many as there are)."""
        old, h = self.n, self.p["spread"]
        n = old if m is None else m
        u = f(uniforms(self.k_pick, self.picks, 1)[0])
        c = np.cumsum(self.w)
        pos = (np.arange(n) + u) * (float(c[-1]) / n)
        i = np.minimum(np.searchsorted(c, pos, side="right"), old - 1)
        # the regression of each linear state on the position, from the cloud before the draw
        dx, dy = self.x - self.mx, self.y - self.my
        a, b, d = self.cxx + 1e-12, self.cxy, self.cyy + 1e-12
        det = a * d - b * b
        G = []
        for j in range(7):
            dl = self.w * (self.lin[j] - self.mean[j])
            sx, sy = csum(dl * dx), csum(dl * dy)
            G.append(((sx * d - sy * b) / det, (sy * a - sx * b) / det))
        l11 = math.sqrt(a)
        l21 = b / l11
        l22 = math.sqrt(max(d - l21 * l21, 0.0))
        z = gauss(self.k_spread, 2 * old * self.picks, 2 * n)
        z1, z2 = z[0::2], z[1::2]
        k = math.sqrt(1.0 - h * h) - 1.0
        mx, my = k * dx[i] + h * (l11 * z1), k * dy[i] + h * (l21 * z1 + l22 * z2)
        self.x, self.y = self.x[i] + mx, self.y[i] + my
        self.lin = np.stack([(self.lin[j][i] + G[j][0] * mx) + G[j][1] * my for j in range(7)])
        self.w = np.full(n, 1.0 / n)
        self.n = n
        self.picks += 1


# ---------------------------------------------------------------- the Kalman baseline
class KalmanFilter:
    """One extended Kalman filter: x, y, then the same seven linear states."""

    def __init__(self, ground, onboard, p, key, x0, y0, sigma):
        self.g, self.map, self.p = ground, onboard, p
        self.s = [x0, y0] + [0.0] * 7
        self.P = np.zeros((9, 9))
        self.P[0, 0] = self.P[1, 1] = sigma * sigma
        self.P[2:, 2:] = linear_cov(p)
        self.alarmed = False
        self.picks = self.restarts = 0
        self.settle()

    def _take(self, PH, S, nu):
        for j in range(9):
            self.s[j] = self.s[j] + (float(PH[j]) / S) * nu
        self.P = _down(self.P, PH, S)

    def camera(self, vx, vy, zx, zy):
        mean = self.mean
        for v, z, s in ((vx, zx, VX), (vy, zy, VY)):
            k, u = 1.0 + mean[SC], v - mean[s]
            PH = u * self.P[:, 2 + SC] - k * self.P[:, 2 + s]
            S = float(u * PH[2 + SC] - k * PH[2 + s]) + self.p["cam"] * self.p["cam"]
            self._take(PH, S, z - (v - self.s[2 + s]) * (1.0 + self.s[2 + SC]))

    def move(self, step, vx, vy):
        p, dt, s, P = self.p, self.p["dt"], self.s, self.P
        mx, my = (vx - self.mean[VX]) * dt, (vy - self.mean[VY]) * dt
        for a, v, u in ((0, 2 + VX, vx), (1, 2 + VY, vy)):
            s[a] = s[a] + (u - s[v]) * dt
            P[a] = P[a] - dt * P[v]
            P[:, a] = P[:, a] - dt * P[:, v]
            P[a, a] = P[a, a] + p["jitter"] * p["jitter"]
        rho = rexp(-(abs(mx) + abs(my)) / p["map_len"])
        fade = _time_update(P, 2, p, rho)
        s[2 + VX] = s[2 + VX] + dt * s[2 + AX]
        s[2 + VY] = s[2 + VY] + dt * s[2 + AY]
        s[2 + HE] = fade * s[2 + HE]
        s[2 + ME] = rho * s[2 + ME]

    def laser(self, own, z) -> int:
        p, P, s = self.p, self.P, self.s
        h, gx, gy, miss = plane(self.map, s[0], s[1], math.sqrt(P[0, 0]), math.sqrt(P[1, 1]))
        PH = ((P[:, 2 + ME] - P[:, 2 + HE]) - gx * P[:, 0]) - gy * P[:, 1]
        S = float(((PH[2 + ME] - PH[2 + HE]) - gx * PH[0]) - gy * PH[1]) + (p["laser"] * p["laser"] + miss)
        nu = z - (((own - s[2 + HE]) - h) + s[2 + ME])
        if nu * nu > p["gate"] * p["gate"] * S:
            return R_OTHER
        self._take(PH, S, nu)
        return R_GROUND

    def check(self) -> bool:
        return False

    def settle(self):
        self.mx, self.my = self.s[0], self.s[1]
        self.cxx, self.cxy, self.cyy = float(self.P[0, 0]), float(self.P[0, 1]), float(self.P[1, 1])
        self.mean = self.s[2:]
        self.r95 = ellipse_r95(self.cxx, self.cxy, self.cyy)


def plane(grid, x, y, sx, sy):
    """The plane through a map round a point, by least squares over 5 x 5 points within one standard deviation (0.5 to
    8 m): its height there, its slopes, and the mean square it misses by."""
    sx, sy = min(max(sx, 0.5), 8.0), min(max(sy, 0.5), 8.0)
    u = (np.arange(25) % 5 - 2) * 0.5
    v = (np.arange(25) // 5 - 2) * 0.5
    h = height_at(grid, x + sx * u, y + sy * v)
    m = csum(h) / 25.0
    a, b = csum(h * u) / 12.5, csum(h * v) / 12.5     # (the points' squares add up to 12.5 on each axis)
    e = h - ((m + a * u) + b * v)
    return m, a / sx, b / sy, csum(e * e) / 25.0


# ---------------------------------------------------------------- a flight
@dataclass
class Run:
    """One flight without GPS. The arrays have a row per time step, the first at the route's t = 0."""
    end: str                       # "landed", "touched" (something) or "left" (the map)
    seconds: float                 # when it ended
    error: float                   # how far from the pad it ended (m)
    true: np.ndarray               # (n, 3) x, y, height: where the drone really is
    vel: np.ndarray                # (n, 3) and how fast it goes from there
    est: np.ndarray                # (n, 3) where it thinks it is
    cov: np.ndarray                # (n, 3) var x, cov xy, var y
    r95: np.ndarray                # (n,) the radius round the estimate it is 95% sure of
    state: np.ndarray              # (n,) OK, DEGRADED or LOST
    reading: np.ndarray            # (n,) what the step's laser reading was taken for (R_NONE: no reading)
    ground: np.ndarray             # (n,) the height of the ground as measured (its own height less the reading)
    alarms: list                   # seconds at which the alarm went
    onboard: np.ndarray            # the map it carried
    route: int                     # steps of the route itself (the hover and the descent come after)
    dots: np.ndarray               # (n, dots, 3) some of the particles, to draw: x, y, weight over the average weight
    cloud: np.ndarray              # (n,) goes up when the particles are drawn anew (the dots are then other ones)
    bound: np.ndarray | None = None   # (n,) the least error (m) the sensors allow (nav.hpp's bound), if asked for
    # waking up lost (wake): the step at which it had found itself (-1: never, or never lost), the route it planned then,
    # and the particles up to that step (dots has the steps after it)
    found: int = -1
    voxels: list | None = None
    early: np.ndarray | None = None

    @property
    def off(self) -> np.ndarray:
        """How far off the estimate is at each step (m, horizontally)."""
        d = self.est - self.true
        return np.sqrt(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1])


def _limit(ax, ay, most):
    n = math.sqrt(ax * ax + ay * ay)
    return (ax, ay) if n <= most else (ax * (most / n), ay * (most / n))


def navigate(ground: Ground, plan: np.ndarray, total: float, key: int, mode: str = "all", start_off=(0.0, 0.0),
             stop: bool = True, land: bool = True, onboard=None, dots: int = 0, search=None, **settings) -> Run:
    """Fly a plan without GPS. plan: (x, y, height) every dt up to `total` seconds, then the landing (unless land is
    False). start_off: metres the drone is off at the start without knowing. stop=False flies on through whatever it
    touches (for tests of the filter alone). dots: how many of the particles to keep at each step, for drawing.
    settings: NAV's, by name. search: wake's; the plan is then the search's, and the route's comes when it is found."""
    p = {**NAV, **settings}
    m = MODES[mode]
    dt = p["dt"]
    k_ = [look_seed(key, j) for j in range(13)]

    def leg(plan, total, i0):                         # a plan flown from step i0: its length, its pad, the landing, the last step
        pad = plan[-1]
        down = max(p["sink_min"], (f(pad[2]) - height1(ground.surf, pad[0], pad[1])) / p["sink"])
        drop = total + p["hold"]                      # when the descent starts
        return len(plan), pad, down, drop, i0 + int(math.ceil(((drop + down) if land else total) / dt))

    i0, searching, quiet, found, voxels = 0, search is not None, 0, -1, None
    n_plan, pad, down, drop, n = leg(plan, total, 0)
    if searching:
        drop, n = math.inf, len(plan) - 1
    if onboard is None:
        onboard = ground.surf + map_error(ground, k_[S_MAP], p["map"], p["map_len"])
    # what each error draws, step by step (a longer flight draws the same and then more)
    def draws(n):
        return (gauss(k_[S_WALK], 0, 2 * n) * (p["ins_walk"] * math.sqrt(dt)), gauss(k_[S_ALT], 0, 2 * (n + 1))[0::2],
                gauss(k_[S_LASER], 0, 2 * (n + 1))[0::2], uniforms(k_[S_CROWN], 0, 2 * (n + 1)), gauss(k_[S_CAM], 0, 2 * n))
    g0, gi = gauss(k_[S_START], 0, 2), gauss(k_[S_INS], 0, 4)
    walk, wander, zl, uc, zc = draws(n)
    fade = rexp(-dt / p["alt_tau"])
    scale = p["cam_scale"] * f(gauss(k_[S_SCALE], 0, 2)[0])
    bx, by, ax, ay = p["ins_v"] * f(gi[0]), p["ins_v"] * f(gi[1]), p["ins_a"] * f(gi[2]), p["ins_a"] * f(gi[3])
    eh = p["alt"] * f(wander[0])

    # it believes it is on the pad; it is a little off
    x, y = f(plan[0, 0]) - (p["start"] * f(g0[0]) + start_off[0]), f(plan[0, 1]) - (p["start"] * f(g0[1]) + start_off[1])
    h = f(plan[0, 2]) - eh
    if searching:
        x, y = search["at"]
        flt = ParticleFilter(ground, onboard, {**p, "particles": p["lost_particles"]}, key, f(plan[0, 0]), f(plan[0, 1]), p["lost_start"])
        flt.home = (f(plan[0, 0]), f(plan[0, 1]))
    else:
        flt = (ParticleFilter if m["pf"] else KalmanFilter)(ground, onboard, p, key, f(plan[0, 0]), f(plan[0, 1]), p["start"])
    flt.settle()
    cx = cy = cz = 0.0                                # the autopilot's correction
    T, V, E, CV, R95, ST, RD, GR = [], [], [], [], [], [], [], []
    alarms, DT, CL = [], [], []
    if not m["pf"]:
        dots = 0
    early, few = [], dots
    if searching:
        dots = search["dots"]
    flown, end, reading, measured = 0.0, "landed", R_NONE, 0.0
    h_drop = h
    i = -1
    while True:
        i += 1
        own = h + eh
        eh_hat = flt.mean[HE]
        r95 = flt.r95
        st = LOST if (flt.alarmed or r95 > p["lost"]) else DEGRADED if r95 > p["ok"] else OK
        T.append((x, y, h)); E.append((flt.mx, flt.my, own - eh_hat)); CV.append((flt.cxx, flt.cxy, flt.cyy))
        R95.append(r95); ST.append(st); RD.append(reading); GR.append(measured)
        CL.append(flt.picks + flt.restarts)
        if dots:
            every = flt.n // dots
            q = slice(0, dots * every, every)
            (early if searching else DT).append(np.stack([flt.x[q], flt.y[q], flt.w[q] * flt.n], axis=1))
        if searching:
            quiet = quiet + 1 if st == OK else 0
            if quiet > int(round(p["find"] / dt)):    # it has found itself: a route from here, and fewer particles
                searching, found, i0, dots = False, i, i, few
                plan, total, voxels = search["route"](flt.mx, flt.my)
                n_plan, pad, down, drop, n = leg(plan, total, i0)
                walk, wander, zl, uc, zc = draws(n)
                flt.home = None
                flt.thin(int(p["particles"]), key)
        t = (i - i0) * dt
        if stop:
            if not ground.inside(x, y):
                end = "left"
            elif i * dt >= 2.0 and t < drop and h < f(ground.top.ravel()[int(ground.cell(x, y))]):
                end = "touched"
        if i == n or end != "landed":
            V.append((0.0, 0.0, 0.0))
            if searching and end == "landed":
                end = "flying"                        # (it never found itself, and is still up there)
            break
        # the autopilot: the plan's velocity, and its estimate steered onto the plan
        a, b = plan[min(i - i0, n_plan - 1)], plan[min(i - i0 + 1, n_plan - 1)]
        wx, wy = _limit(p["gain"] * (f(a[0]) - flt.mx), p["gain"] * (f(a[1]) - flt.my), p["corr"])
        if searching and st == LOST:                  # (no use steering by a guess: it flies the pattern from where it is)
            wx = wy = 0.0
        dx, dy = _limit(wx - cx, wy - cy, p["corr_rate"] * dt)
        cx, cy = cx + dx, cy + dy
        vx, vy = (f(b[0]) - f(a[0])) / dt + cx, (f(b[1]) - f(a[1])) / dt + cy
        wz = min(max(p["gain"] * (f(a[2]) - (own - eh_hat)), -p["corr"]), p["corr"])
        cz = cz + min(max(wz - cz, -p["corr_rate"] * dt), p["corr_rate"] * dt)
        vz = (f(b[2]) - f(a[2])) / dt + cz
        # the inertial unit and the camera feel the velocity it really flies
        ix, iy = vx + bx, vy + by
        if m["camera"] and int(ground.cover.ravel()[int(ground.cell(x, y))]) != WATER:
            flt.camera(ix, iy, vx * (1.0 + scale) + p["cam"] * f(zc[2 * i]), vy * (1.0 + scale) + p["cam"] * f(zc[2 * i + 1]))
        flt.move(i, ix, iy)
        x, y = x + vx * dt, y + vy * dt
        if land and not searching and t + dt > drop:                    # coming down, onto the ground that is really there
            if t <= drop:
                h_drop = h
            q = min((t + dt - drop) / down, 1.0)
            h1 = height1(ground.surf, x, y)
            h1 = h_drop + (h1 - h_drop) * (q * q * (3.0 - 2.0 * q))
            vz, h = (h1 - h) / dt, h1
        else:
            h = h + vz * dt
        V.append((vx, vy, vz))
        bx, by = (bx + ax * dt) + f(walk[2 * i]), (by + ay * dt) + f(walk[2 * i + 1])
        eh = fade * eh + p["alt"] * math.sqrt(1.0 - fade * fade) * f(wander[i + 1])
        # the laser: one reading per metre flown along the route
        reading = R_NONE
        flown = flown + math.sqrt(vx * vx + vy * vy) * dt
        if not searching and t + dt > total:
            flown = 0.0
        if flown >= p["spacing"]:
            flown = flown - p["spacing"]
            if m["laser"]:
                kind = int(ground.cover.ravel()[int(ground.cell(x, y))])
                short = 0.0
                if kind in (TREE, ROCK) and f(uc[2 * i]) < p["canopy"]:
                    lo, hi = p["crown"] if kind == TREE else p["rock"]
                    short = lo + (hi - lo) * f(uc[2 * i + 1])
                z = ((h - height1(ground.surf, x, y)) - short) + p["laser"] * f(zl[i])
                reading = flt.laser(h + eh, z)
                measured = (h + eh) - z
                if flt.check():
                    alarms.append(i * dt + dt)
        flt.settle()
    err = math.sqrt((x - f(pad[0])) * (x - f(pad[0])) + (y - f(pad[1])) * (y - f(pad[1])))
    return Run(end, (len(T) - 1) * dt, err, np.array(T), np.array(V), np.array(E), np.array(CV), np.array(R95),
               np.array(ST), np.array(RD), np.array(GR), alarms, onboard, min(i0 + n_plan - 1, len(T) - 1),
               np.array(DT).reshape(len(DT) if dots else len(T), few if m["pf"] else 0, 3), np.array(CL), found=found, voxels=voxels,
               early=np.array(early).reshape(len(early), search["dots"], 3) if search else None)


# ---------------------------------------------------------------- waking up lost
def clear_level(air: Airspace) -> int:
    """The lowest flight level that clears everything on the map."""
    for k in range(len(air.alt)):
        if np.asarray(air.free[k]).all():
            return k
    return len(air.alt) - 1                           # (none does: the highest there is)


def search_plan(air: Airspace, low: int, high: int, bx: float, by: float, p) -> np.ndarray:
    """What it flies to find itself, from where it believes it is (bx, by): up from level `low` to `high`, straight
    toward the map's middle until `circle` metres from it, then round it, for `give_up` seconds in all."""
    L, R, C = air.free.shape
    dt, mx, my, rad = p["dt"], (C - 1) / 2.0, (R - 1) / 2.0, p["circle"]
    z0, z1 = float(air.alt[low]), float(air.alt[high])
    rise = (high - low) * move_time(0, 0, 1)
    dx, dy = bx - mx, by - my
    far = math.sqrt(dx * dx + dy * dy)
    ux, uy = (dx / far, dy / far) if far > 1e-9 else (1.0, 0.0)
    way = abs(far - rad)
    side = 1.0 if rad > far else -1.0
    out = []
    for i in range(int(math.ceil(p["give_up"] / dt)) + 1):
        t = i * dt
        if t < rise:
            out.append((bx, by, z0 + (z1 - z0) * (t / rise)))
            continue
        s = (t - rise) * AIR["speed"]
        if s < way:
            q = far + side * s
            out.append((mx + q * ux, my + q * uy, z1))
            continue
        turn = (s - way) / (TWO_PI * rad)
        sn, cs = (f(v) for v in sincos_turns(turn - math.floor(turn)))
        out.append((mx + rad * (ux * cs - uy * sn), my + rad * (uy * cs + ux * sn), z1))
    return np.array(out, float)


def route_from(air: Airspace, level: int, x: float, y: float, goal, stealth: bool, p):
    """The route from the air over (x, y), at flight level `level`, to the pad at `goal`, with the wider berth (without
    it if there is no way through): (plan, seconds, voxels). The planner starts from the lowest free voxel over a cell,
    so it is lent an airspace where the ones under this level are taken."""
    L, R, C = air.free.shape
    m = int(math.floor(p["margin"]))
    r = int(min(max(math.floor(y + 0.5), m), R - 1 - m))
    c = int(min(max(math.floor(x + 0.5), m), C - 1 - m))
    for lent in (wide_berth(air, [goal], p["margin"], p["pad"]), air):
        free = np.array(lent.free, bool)
        free[:level, r, c] = False
        fl = fly(replace(lent, free=free), (r, c), goal, stealth)
        if fl.found:
            break
    plan, total = plan_of(air, fl.voxels, p["dt"])
    return plan, total, fl.voxels


def wake(ground: Ground, air: Airspace, start, goal, key: int, stealth: bool = True, stop: bool = True, dots: int = 0,
         early: int = 0, **settings) -> Run:
    """Waking up lost: a flight with every sensor from the pad at `start` to the pad at `goal` (cells), by a drone whose
    idea of where it starts is wrong by N(0, lost_start^2) on each axis, cut at lost_cut, and that knows no more than
    that and that its pad is on the map. It rises over everything, circles the map's middle until it has found itself,
    plans a route from there, flies it and lands. early: particles to keep at each step of the search, for drawing
    (dots: after it)."""
    p = {**NAV, **settings}
    j = 0
    while True:                                       # drawn again until both are under the cut
        ex, ey = (p["lost_start"] * f(z) for z in gauss(look_seed(key, S_START), 2 * j, 2))
        if abs(ex) <= p["lost_cut"] and abs(ey) <= p["lost_cut"]:
            break
        j += 1
    L, R, C = air.free.shape
    low, high = air.voxel(start) // (R * C), clear_level(air)
    high = max(low, high)
    plan = search_plan(air, low, high, start[1] + ex, start[0] + ey, p)
    search = dict(at=(float(start[1]), float(start[0])), dots=early, route=lambda x, y: route_from(air, high, x, y, goal, stealth, p))
    return navigate(ground, plan, (len(plan) - 1) * p["dt"], key, "all", stop=stop, dots=dots, search=search, **settings)


# ---------------------------------------------------------------- many flights, on whichever engine there is
ENGINE = "auto"                    # "python", "cpp", or "auto": the C++ core if it is built (the flights are the same)


def flights(ground: Ground, plans, which, keys, modes, off=None, stop: bool = True, land: bool = True, dots: int = 0,
            engine: str | None = None, threads: int = 0, bound: bool = False, **settings) -> list[Run]:
    """Many flights: flight i flies plans[which[i]] (each plan as plan_of gives it) with keys[i] and modes[i].
    bound: also work out each flight's Cramer-Rao bound (Run.bound; the C++ core only)."""
    from . import cpp
    engine = ENGINE if engine is None else engine
    off = [(0.0, 0.0)] * len(keys) if off is None else off
    if engine == "python" or (engine == "auto" and not cpp.available()):
        return [navigate(ground, *plans[j], k, m, start_off=o, stop=stop, land=land, dots=dots, **settings)
                for j, k, m, o in zip(which, keys, modes, off)]
    nv = cpp.core().nav
    names = list(MODES)
    res = nv.batch(nv.Ground(ground.surf, ground.top, np.asarray(ground.cover, dtype=np.int32)),
                   [(np.asarray(a, float), float(s)) for a, s in plans], [int(j) for j in which], [int(k) for k in keys],
                   [names.index(m) for m in modes], [(float(a), float(b)) for a, b in off], stop=stop, land=land,
                   dots=dots, settings=flat_settings(settings), threads=threads, bound=bound)
    return [_run(r, ground) for r in res]


def wakes(ground: Ground, air, trips, keys, stealth=True, stop: bool = True, dots: int = 0, early: int = 0,
          engine: str | None = None, threads: int = 0, **settings) -> list[Run]:
    """Many flights that wake up lost: flight i goes from pad to pad trips[i] ((start, goal) cells) with keys[i]. air is
    robotnav.airspace's or robotnav.cpp's airspace, for the engine that runs."""
    from . import cpp
    engine = ENGINE if engine is None else engine
    if engine == "python" or (engine == "auto" and not cpp.available()):
        return [wake(ground, air, a, b, k, stealth, stop=stop, dots=dots, early=early, **settings) for (a, b), k in zip(trips, keys)]
    nv, C = cpp.core().nav, ground.cols
    air = air if isinstance(air, cpp.Airspace) else cpp.make_airspace(air.t, air.towers)
    res = nv.wake(nv.Ground(ground.surf, ground.top, np.asarray(ground.cover, dtype=np.int32)), air._air,
                  [(int(a[0]) * C + int(a[1]), int(b[0]) * C + int(b[1])) for a, b in trips], [int(k) for k in keys],
                  [bool(stealth)] * len(keys), stop=stop, dots=dots, early=early, settings=flat_settings(settings), threads=threads)
    return [_run(r, ground) for r in res]


def _run(r: dict, ground: Ground) -> Run:
    r["end"] = ENDS[r["end"]]
    r["onboard"] = r["onboard"].reshape(ground.rows, ground.cols)
    return Run(**r)


def flat_settings(settings: dict) -> dict:
    """Settings as the C++ core names them: every one a number."""
    out = {}
    for k, v in settings.items():
        if k in ("crown", "rock"):
            out[k + "_lo"], out[k + "_hi"] = (float(q) for q in v)
        else:
            out[k] = float(v)
    return out


def digest_text(t: Terrain, presets, theme: str, seed: int) -> str:
    """robotnav nav-digest on one map, from the reference: the same flights and lines, to the last bit."""
    from .airspace import make_airspace
    from .radar import _bits, _fnv
    air, g = make_airspace(t), ground_of(t)
    out = []
    for k in (2, 19):
        a, b = presets[k]["start"], presets[k]["goal"]
        fl = fly(wide_berth(air, [a, b], NAV["margin"]), a, b)
        plan, total = plan_of(air, fl.voxels)
        out.append(f"nav {theme} path {k + 1} voxels {len(fl.voxels)} {_fnv(np.array(fl.voxels))} plan {_fnv(plan)}")
        for name, mode, kw in [(m, m, {}) for m in MODES] + [("all off", "all", dict(start_off=(6.0, -8.0), stop=False))]:
            r = navigate(g, plan, total, look_seed(seed, k), mode, dots=30, **kw)
            h = _fnv(r.true, r.vel, r.est, r.cov, r.r95, r.state, r.reading, r.ground, r.cloud, np.array(r.alarms),
                     r.onboard, r.dots)
            out.append(f"nav {theme} path {k + 1} {name} end {ENDS.index(r.end)} steps {len(r.true)} alarms {len(r.alarms)} "
                       f"clouds {r.cloud[-1]} error {_bits(r.error)} run {h}")
        r = wake(g, air, a, b, look_seed(seed, k), dots=30, early=200)
        h = _fnv(r.true, r.vel, r.est, r.cov, r.r95, r.state, r.reading, r.ground, r.cloud, np.array(r.alarms), r.onboard,
                 r.early, r.dots)
        out.append(f"nav {theme} path {k + 1} lost end {ENDS.index(r.end)} steps {len(r.true)} found {r.found} "
                   f"voxels {len(r.voxels or [])} {_fnv(np.array(r.voxels or []))} error {_bits(r.error)} run {h}")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- flights of one route, drawn
def preset_plan(theme: str, number: int, seed: int = 3, margin: float | None = None):
    """The stealth route of a map's preset path (numbered from 1) with the wider berth:
    (terrain, ground, start, goal, plan, seconds)."""
    from .airspace import make_airspace
    from .terrain import preset_routes, solvable_map
    t = solvable_map(theme, seed=seed)
    pr = preset_routes(t)[number - 1]
    a, b = pr["start"], pr["goal"]
    air = make_airspace(t)
    m = NAV["margin"] if margin is None else margin
    plan, total = plan_of(air, fly(wide_berth(air, [a, b], m) if m else air, a, b).voxels)
    return t, ground_of(t), a, b, plan, total


def plot_tracks(theme: str, number: int, path, count: int = 40, seed: int = 1) -> dict:
    """`count` flights of one route, on the inertial unit alone and with every sensor: where each one really goes
    and where it comes down. Returns each side's runs."""
    from .radar import BG, BLUE, DIM, INK, _ax, _style
    plt = _style()
    from matplotlib.colors import LightSource, ListedColormap
    t, g, a, b, plan, total = preset_plan(theme, number)
    shade = LightSource(315, 40).hillshade(g.surf, vert_exag=1.5)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.6), dpi=130, facecolor=BG)
    out = {}
    tint = {"inertial": "#ff9d5c", "all": "#ffd34d"}
    for ax, mode in zip(axes, ("inertial", "all")):
        runs = out[mode] = flights(g, [(plan, total)], [0] * count, [look_seed(seed, k) for k in range(count)], [mode] * count)
        down = [r for r in runs if r.end == "landed"]
        _ax(ax, f"{MODE_NAMES[mode]}: {len(down)} of {count} come down, "
                f"{sum(r.error <= 2 for r in down)} of them within 2 m of the pad")
        ax.grid(False)
        ax.imshow(shade, cmap="gray", vmin=-0.4, vmax=1.7, extent=(-0.5, g.cols - 0.5, g.rows - 0.5, -0.5))
        for kind, colour, alpha in ((WATER, "#17405e", 0.75), (TREE, "#2f6b45", 0.6), (ROCK, "#8a8f96", 0.5)):
            ax.imshow(np.where(g.cover == kind, 1.0, np.nan), cmap=ListedColormap([colour]), alpha=alpha,
                      extent=(-0.5, g.cols - 0.5, g.rows - 0.5, -0.5))
        for r in runs:
            ax.plot(r.true[:, 0], r.true[:, 1], color=tint[mode], lw=0.8, alpha=0.5)
        ax.plot(plan[:, 0], plan[:, 1], color=INK, lw=1.3, ls=(0, (4, 3)), label="the plan")
        ax.scatter([r.true[-1, 0] for r in down], [r.true[-1, 1] for r in down], s=20, color=tint[mode],
                   edgecolors=BG, lw=0.6, zorder=5, label=f"comes down ({len(down)})")
        for end, mark, words in (("touched", "x", "touches something"), ("left", "s", "leaves the map")):
            q = [r for r in runs if r.end == end]
            if q:
                ax.scatter([r.true[-1, 0] for r in q], [r.true[-1, 1] for r in q], s=26, marker=mark, color="#ff5a4a",
                           zorder=5, clip_on=False, label=f"{words} ({len(q)})")
        ax.add_patch(plt.Circle((b[1], b[0]), 2.0, fill=False, color=BLUE, lw=1.8, zorder=6, label="2 m round the pad"))
        ax.scatter([a[1]], [a[0]], marker="^", s=55, color=INK, zorder=6, label="take-off")
        ax.set_xlim(-0.5, g.cols - 0.5)
        ax.set_ylim(g.rows - 0.5, -0.5)
        ax.set_xlabel("metres")
        leg = ax.legend(loc="lower left", facecolor=BG, edgecolor="#2a323b", fontsize=8.5, framealpha=0.85)
        for q in leg.get_texts():
            q.set_color(INK)
    fig.text(0.01, 0.01, f"{count} flights of one route without GPS (the {theme}'s path {number}), each with its own "
             "sensor errors, the same ones on both sides.", color=DIM, fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return out
