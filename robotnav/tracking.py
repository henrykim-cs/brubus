"""The towers' tracker: several vehicles, detections that don't say whose they are, and false alarms.

The console's first tracker (robotnav/sensing.py) kept one Kalman filter per vehicle and was told which vehicle each
detection came from. Real towers aren't told. Here every look returns a handful of range-and-bearing detections with
no names on them, some of them false alarms, and the tracker has to work out which detection belongs to which track:

  * Gate. A track predicted to the moment of the look expects a detection at some range and bearing, with an
    uncertainty S (the innovation covariance). A detection is a candidate for that track only if its squared
    Mahalanobis distance d2 = y' S^-1 y is under `gate` (a chi-square bound with 2 degrees of freedom).
  * Assign. Global nearest neighbour: the Hungarian method (robotnav.assign) picks the one-to-one pairing of tracks and
    detections with the least total cost d2 + ln det S, where each track may also take "no detection" at the cost of
    the gate itself. Confirmed tracks choose first; tentative tracks get what is left (`priority`).
    The alternative it is compared with, `assoc="nearest"`, lets each track in turn take its nearest free candidate.
  * Start, confirm, drop. A detection nobody takes starts a tentative track. A tentative track with `hits` detections
    within `window` seconds is confirmed; one that isn't confirmed `window` seconds after it began is deleted; a
    confirmed track with no detection for `drop` seconds is dropped.

The tracker is the same arithmetic as robotnav/tracker.js, which the console runs: plain scalar operations in the
same order (not NumPy's matrix products, which round differently), so tests/test_tracking.py can hold the page's
tracker to this one decision for decision.

The rest of the module makes missions to try it on and scores it:

  * `mission` sends the tank and three drones from pads near a random home to random destinations (the tank by the
    quickest ground route, the drones by the direct air route), `detections` plays the towers' looks over it (each
    tower looks every second, in turn, with the probability of detection from robotnav.sensing.pd_at and a clear line
    of sight, plus `clutter` false alarms a look scattered evenly over the tower's reach), and `run` tracks it.
  * The reference is the console's first tracker, given the names and no false alarms (`Oracle`): the best the
    towers could do with what they saw. Each second, GOSPA (generalized optimal sub-pattern assignment, cutoff `CUT`
    metres, alpha 2) compares a tracker's confirmed tracks with the oracle's and splits the difference into position
    error, the oracle's tracks it is missing and tracks it has that the oracle doesn't: what losing the names and
    adding false alarms costs. (How far the oracle itself is from the vehicles is the sensors' own limit, the same
    for every tracker.)
"""
from __future__ import annotations

import math
from dataclasses import replace

from .airspace import AIR, ground_top, make_airspace
from .assign import hungarian
from .sensing import SENSE, mulberry32, pd_at

TRACK = dict(gate=5.99,         # chi-square bound for a candidate (2 degrees of freedom; 5.99 lets in 95%)
             qa=1.5,            # how hard targets are assumed to manoeuvre (m/s^2, one sigma)
             vel0=4.0,          # a new track's speed is unknown to about this much (m/s, one sigma)
             confirm="score",   # confirm by "score" (evidence against false alarms) or by "hits" (so many in `window`)
             score=3.0,         # the score that confirms a tentative track (log-likelihood ratio)
             fade=-2.0,         # the score under which a tentative track is deleted (with confirm="score")
             hits=3,            # detections within `window` seconds that confirm a track (with confirm="hits")
             window=4.0,        # seconds a tentative track has to be confirmed
             drop=2.0,          # seconds without a detection after which a confirmed track is dropped
             assoc="gnn",       # "gnn" (Hungarian) or "nearest"
             priority=True,     # confirmed tracks take detections before tentative ones
             clutter=0.1,       # false alarms per look per tower (what the score assumes)
             fa_span=0.0,       # where they fall: 0, evenly over the tower's reach (the formula's); a span L (m), with
             fa_near=1.5)       # density clutter / (2 pi L max(rho, fa_near)) at rho metres on the ground (the radar's)
# The radar's false alarms fall evenly in range, not in area, so they crowd round the tower: on noise-only looks their
# density on the ground goes as 1/rho, as if spread evenly over 0 .. 23.2 m and flat inside 1.5 m
# (robotnav.radar.false_alarm_span measures it). Opt-in: a tracker fed by the radar takes RADAR_FA.
RADAR_FA = dict(fa_span=23.2, fa_near=1.5)
# The settings above were chosen on the validation missions (`choose`, robotnav/assets/tracking.card.json).
SR = SENSE["sr"]
SB = math.radians(SENSE["sb_deg"])
QA = SENSE["qa"]                # the console's first tracker's, for the oracle
VEL0 = SENSE["vel0"]
BIG = 1e15                      # the cost of a pairing that is not allowed
CUT = 10.0                      # GOSPA's cutoff (metres)
TAU = 2 * math.pi
GRID = 2.0 ** 20                # a score step is rounded to 2^-20, so Python and JavaScript add up the same numbers


def wrap(a: float) -> float:
    """An angle in [-pi, pi)."""
    return (a + math.pi) % TAU - math.pi


# ---------------------------------------------------------------- the filter: state x, z, vx, vz; P row by row
def measure(tx: float, tz: float, rho: float, beta: float, sr: float = SR, sb: float = SB):
    """A detection (range rho, bearing beta from the tower at (tx, tz)) as a position with its own uncertainty:
    (mx, mz, r00, r01, r11), for a sensor whose range and bearing errors are sr metres and sb radians (one sigma).
    Converting first keeps the update linear, so it still behaves when a drone passes right by a tower, where an
    update in range and bearing breaks down."""
    sn, cs = math.sin(beta), math.cos(beta)
    r2, b2, a, b = sr * sr, sb * sb, rho * cs, -rho * sn
    return (tx + rho * sn, tz + rho * cs, sn * sn * r2 + a * a * b2, sn * cs * r2 + a * b * b2, cs * cs * r2 + b * b * b2)


def start(m, vel0: float):
    """A track's first state from one detection (a `measure`): its position, the velocity unknown to `vel0` m/s."""
    v = vel0 * vel0
    return [m[0], m[1], 0.0, 0.0], [m[2], m[3], 0.0, 0.0, m[3], m[4], 0.0, 0.0, 0.0, 0.0, v, 0.0, 0.0, 0.0, 0.0, v]


def predict(x, P, dt: float, qa: float):
    """dt seconds on: x = F x, P = F P F' + Q (white random accelerations of sigma qa m/s^2)."""
    if dt <= 0:
        return list(x), list(P)
    q = qa * qa
    d2 = dt * dt
    q11, q12, q22 = q * d2 * d2 / 4, q * d2 * dt / 2, q * d2
    A = [0.0] * 16
    for j in range(4):
        A[j] = P[j] + dt * P[8 + j]
        A[4 + j] = P[4 + j] + dt * P[12 + j]
        A[8 + j] = P[8 + j]
        A[12 + j] = P[12 + j]
    B = [0.0] * 16
    for i in range(4):
        B[4 * i] = A[4 * i] + dt * A[4 * i + 2]
        B[4 * i + 1] = A[4 * i + 1] + dt * A[4 * i + 3]
        B[4 * i + 2] = A[4 * i + 2]
        B[4 * i + 3] = A[4 * i + 3]
    B[0] += q11
    B[5] += q11
    B[2] += q12
    B[8] += q12
    B[7] += q12
    B[13] += q12
    B[10] += q22
    B[15] += q22
    return [x[0] + x[2] * dt, x[1] + x[3] * dt, x[2], x[3]], B


def innovation(x, P, m):
    """What a detection says against a predicted state: (y0, y1, s00, s01, s10, s11, det, d2), the innovation y, its
    covariance S = P (position part) + R and the squared Mahalanobis distance d2 = y' S^-1 y."""
    y0, y1 = m[0] - x[0], m[1] - x[1]
    s00, s01, s10, s11 = P[0] + m[2], P[1] + m[3], P[4] + m[3], P[5] + m[4]
    det = s00 * s11 - s01 * s10
    return y0, y1, s00, s01, s10, s11, det, (s11 * y0 * y0 - (s01 + s10) * y0 * y1 + s00 * y1 * y1) / det


def update(x, P, inn):
    """The Kalman update with a detection's innovation (from `innovation` on the same x and P)."""
    y0, y1, s00, s01, s10, s11, det, _ = inn
    K = [((P[4 * i] * s11 - P[4 * i + 1] * s10) / det, (P[4 * i + 1] * s00 - P[4 * i] * s01) / det) for i in range(4)]
    x2 = [x[i] + K[i][0] * y0 + K[i][1] * y1 for i in range(4)]
    Q = list(P)
    for i in range(4):
        for j in range(4):
            Q[4 * i + j] -= K[i][0] * P[j] + K[i][1] * P[4 + j]
    for i in range(4):
        for j in range(i + 1, 4):
            Q[4 * i + j] = Q[4 * j + i] = (Q[4 * i + j] + Q[4 * j + i]) / 2
    return x2, Q


def _round(v: float) -> float:
    return math.floor(v * GRID + 0.5) / GRID


def silence(tx: float, tz: float, x) -> float:
    """What a look that found nothing for a track says: ln(1 - Pd), with Pd from its range to the tower as in
    `evidence` (at most 0.95, so one look can't sink a track). Rounded to 2^-20; 0 beyond the tower's reach."""
    dx, dz = x[0] - tx, x[1] - tz
    r = math.sqrt(dx * dx + dz * dz)
    if r > AIR["sight"]:
        return 0.0
    return _round(math.log(1 - min(pd_at(r), 0.95)))


def evidence(tx: float, tz: float, x, inn, clutter: float, fa_span: float = 0.0, fa_near: float = 1.5) -> float:
    """How much a detection that fell in a track's gate says for the track over a false alarm: the log-likelihood
    ratio ln(Pd N(y; 0, S) / kappa), with Pd from the track's range to the tower (robotnav.sensing.pd_at, as if in
    clear view) and kappa the false alarms' density there: `clutter` a look spread evenly over the tower's reach, or
    with fa_span, as the radar's fall (TRACK's fa_span and fa_near). Rounded to 2^-20."""
    dx, dz = x[0] - tx, x[1] - tz
    r = math.sqrt(dx * dx + dz * dz)
    pd = max(pd_at(r), 1e-3)
    if fa_span > 0:
        kappa = max(clutter, 0.01) / (TAU * fa_span * max(r, fa_near))
    else:
        kappa = max(clutter, 0.01) / (math.pi * AIR["sight"] * AIR["sight"])
    return _round(math.log(pd) - math.log(TAU) - 0.5 * math.log(inn[6]) - 0.5 * inn[7] - math.log(kappa))


# ---------------------------------------------------------------- the tracker
class Tracker:
    """Tracks from unlabelled detections. Feed it the looks in time order with `look`; `confirmed(t)` says where its
    confirmed tracks put the vehicles at time t."""

    def __init__(self, **settings):
        self.s = dict(TRACK, **settings)
        self.tracks: list[dict] = []          # each: id, x, P, t (of x), born, hits (times), last, confirmed, by
        self.next_id = 1
        self.confirmed_ids: list[int] = []    # every track ever confirmed, in the order they were

    def _prune(self, t: float):
        s, keep = self.s, []
        for k in self.tracks:
            if k["confirmed"] and t - k["last"] > s["drop"]:
                continue
            if not k["confirmed"] and (t - k["born"] > s["window"] or (s["confirm"] == "score" and k["score"] < s["fade"])):
                continue
            keep.append(k)
        self.tracks = keep

    def look(self, n: int, t: float, meas, tx: float, tz: float) -> list:
        """Tower n at (tx, tz) looked at time t and got `meas`, a list of detections as `measure` gives them. Returns,
        for each detection, the id of the track it went to (a new track's id if it started one)."""
        s = self.s
        self._prune(t)
        got = [0] * len(meas)
        groups = ([k for k in self.tracks if k["confirmed"]], [k for k in self.tracks if not k["confirmed"]]) \
            if s["priority"] else (list(self.tracks),)
        for group in groups:
            free = [j for j in range(len(meas)) if not got[j]]
            m = len(free)
            rows = []                          # (track, x, P, innovation by free detection)
            for k in group:
                x, P = predict(k["x"], k["P"], t - k["t"], s["qa"])
                inns = [innovation(x, P, meas[j]) for j in free]
                if any(q[7] <= s["gate"] for q in inns):
                    rows.append((k, x, P, inns))
            if not rows:
                continue
            if s["assoc"] == "gnn":            # the least total distance, each track free to take nothing at the gate
                cost = [[inns[j][7] if inns[j][7] <= s["gate"] else BIG for j in range(m)]
                        + [s["gate"] if q == i else BIG for q in range(len(rows))] for i, (_, _, _, inns) in enumerate(rows)]
                pick = hungarian(cost)
            else:                              # nearest neighbour: each track in turn takes its nearest free candidate
                pick, taken = [], [False] * m
                for _, _, _, inns in rows:
                    bj = m
                    for j in range(m):
                        if not taken[j] and inns[j][7] <= s["gate"] and (bj == m or inns[j][7] < inns[bj][7]):
                            bj = j
                    if bj < m:
                        taken[bj] = True
                    pick.append(bj)
            for (k, x, P, inns), j in zip(rows, pick):
                if j < m:
                    if not k["confirmed"]:
                        k["score"] += evidence(tx, tz, x, inns[j], s["clutter"], s["fa_span"], s["fa_near"])
                    k["x"], k["P"] = update(x, P, inns[j])
                    k["t"] = k["last"] = t
                    k["hits"].append(t)
                    k["by"] = n
                    got[free[j]] = k["id"]
        if s["confirm"] == "score":            # a tentative track this look should have seen and didn't loses score
            hit = {g for g in got if g}
            for k in self.tracks:
                if not k["confirmed"] and k["id"] not in hit:
                    x, _ = predict(k["x"], k["P"], t - k["t"], s["qa"])
                    k["score"] += silence(tx, tz, x)
        for j, mj in enumerate(meas):
            if not got[j]:
                x, P = start(mj, s["vel0"])
                self.tracks.append(dict(id=self.next_id, x=x, P=P, t=t, born=t, hits=[t], last=t, confirmed=False, by=n,
                                        score=0.0))
                got[j] = self.next_id
                self.next_id += 1
        for k in self.tracks:
            if not k["confirmed"]:
                k["hits"] = [h for h in k["hits"] if t - h <= s["window"]]
                if (len(k["hits"]) >= s["hits"]) if s["confirm"] == "hits" else (k["score"] >= s["score"]):
                    k["confirmed"] = True
                    self.confirmed_ids.append(k["id"])
        return got

    def confirmed(self, t: float) -> list:
        """(id, x, z) for every confirmed track still held at time t, predicted to t."""
        out = []
        for k in self.tracks:
            if k["confirmed"] and t - k["last"] <= self.s["drop"]:
                x, _ = predict(k["x"], k["P"], t - k["t"], self.s["qa"])
                out.append((k["id"], x[0], x[1]))
        return out


class Oracle:
    """The console's first tracker: one filter per vehicle, told whose each detection is, and no false alarms; two
    detections confirm a track and `drop` seconds without one drop it."""

    def __init__(self, drop: float = SENSE["drop"], qa: float = QA, vel0: float = VEL0):
        self.drop, self.qa, self.vel0, self.tracks = drop, qa, vel0, {}

    def look(self, n, t, meas, srcs):
        for m, v in zip(meas, srcs):
            if v < 0:
                continue
            k = self.tracks.get(v)
            if k is not None and t - k["last"] > self.drop:
                k = None
            if k is None:
                x, P = start(m, self.vel0)
                self.tracks[v] = dict(x=x, P=P, t=t, last=t, hits=1)
            else:
                x, P = predict(k["x"], k["P"], t - k["t"], self.qa)
                k["x"], k["P"] = update(x, P, innovation(x, P, m))
                k["t"] = k["last"] = t
                k["hits"] += 1

    def confirmed(self, t: float) -> list:
        """(vehicle, x, z) for each vehicle with a confirmed track at time t."""
        out = []
        for v in sorted(self.tracks):
            k = self.tracks[v]
            if k["hits"] >= 2 and t - k["last"] <= self.drop:
                x, _ = predict(k["x"], k["P"], t - k["t"], self.qa)
                out.append((v, x[0], x[1]))
        return out


# ---------------------------------------------------------------- missions
def _open(t, cell) -> bool:
    r, c = cell
    return 0 <= r < t.rows and 0 <= c < t.cols and not t.blocked[r, c]


def _ground_route(t, a, b):
    from .algorithms import astar
    res = astar(replace(t, start=tuple(a), goal=tuple(b), checkpoints=[]))
    return res.path if res.path else None


def mission(t, air, seed: int, drones: int = 3, passes: int = 4):
    """A mission round one tower, where its view is: the tank drives past it, from 20-30 m on one side to 20-30 m on
    the other (the quickest ground route), and the drones, leaving 3 s apart from pads near the tank's start, each fly
    `passes` straight passes across it, from 18-24 m on one side to 18-24 m on the other at a random angle (direct air
    routes), and back to their pad. Their passes cross near the tower, which is where telling them apart is hard.
    Each mover: dict(kind, nodes) with nodes = [(time, row, col, height)]. None if this seed's draw doesn't work out."""
    from .airspace import fly, move_time
    rng = mulberry32(seed * 7919 + 17)
    R, C = t.rows, t.cols
    tr, tc = air.towers[math.floor(rng() * len(air.towers))]
    flyable = lambda cell: _open(t, cell) and bool(air.free[:, cell[0], cell[1]].any())

    def around(lo, hi, ang=None, spread=math.pi, ok=None):
        for _ in range(400):
            a = (rng() * TAU) if ang is None else ang + (rng() * 2 - 1) * spread
            d = lo + rng() * (hi - lo)
            cell = (math.floor(tr + d * math.sin(a) + 0.5), math.floor(tc + d * math.cos(a) + 0.5))
            if (ok or (lambda q: _open(t, q)))(cell):
                return cell, a
        return None, None

    home, a0 = around(20.0, 30.0)
    if home is None:
        return None
    goal, _ = around(20.0, 30.0, a0 + math.pi, 0.5)
    path = _ground_route(t, home, goal) if goal else None
    if not path:
        return None
    now, nodes = 0.0, []
    for k, cell in enumerate(path):
        if k:
            now += t.edge_cost(path[k - 1], cell)
        nodes.append((now, cell[0], cell[1], float(t.height[cell]) + 1.0))
    movers, used = [dict(kind="ugv", nodes=nodes)], {home}
    for d in range(drones):
        pad = None
        for _ in range(200):
            cand = (home[0] + math.floor(rng() * 9) - 4, home[1] + math.floor(rng() * 9) - 4)
            if cand not in used and flyable(cand):
                pad = cand
                break
        if pad is None:
            return None
        used.add(pad)
        stops, ang = [pad], None
        for _ in range(passes + 1):
            cell, ang = around(18.0, 24.0, None if ang is None else ang + math.pi, 0.6, flyable)
            if cell is None:
                return None
            stops.append(cell)
        stops.append(pad)
        now, nodes = 3.0 * d, []
        for a, b in zip(stops, stops[1:]):
            if a == b:
                continue
            f = fly(air, a, b, stealth=False)
            if not f.found:
                return None
            for k, v in enumerate(f.voxels):
                kk, rem = divmod(v, R * C)
                r, c = divmod(rem, C)
                if k:
                    pk, prem = divmod(f.voxels[k - 1], R * C)
                    pr, pc = divmod(prem, C)
                    now += move_time(r - pr, c - pc, kk - pk)
                elif nodes:
                    continue                  # each leg starts where the last one ended
                nodes.append((now, r, c, air.alt[kk]))
        movers.append(dict(kind="uav", nodes=nodes))
    return movers


def where(m, t: float, parked: bool = False):
    """A mover at time t: (x, z, row, col, height) with x, z between route nodes and the next node's cell and height
    (what a tower's chance is worked out on, as the console does), or None before it leaves or after it arrives
    (after it arrives, with `parked`, where it stopped)."""
    nodes = m["nodes"]
    if parked and t >= nodes[-1][0]:
        _, r, c, a = nodes[-1]
        return float(c), float(r), r, c, a
    if t < nodes[0][0] or t >= nodes[-1][0]:
        return None
    lo, hi = 0, len(nodes) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if nodes[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    (t0, r0, c0, _), (t1, r1, c1, a1) = nodes[lo], nodes[hi]
    f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
    return c0 + f * (c1 - c0), r0 + f * (r1 - r0), r1, c1, a1


class Towers:
    """The towers of a map: positions (x is the column, z the row, as `where` gives them), eyes and sight lines."""

    def __init__(self, t, air):
        self.t, self.air, self.top = t, air, ground_top(t)
        self.cells = air.towers
        self.eyes = air.eyes
        self.xz = [(float(c), float(r)) for r, c in air.towers]

    def pd(self, n: int, r: int, c: int, a: float) -> float:
        """Tower n's chance, per look, of detecting a mover over cell (r, c) at height a (the console's opsPd)."""
        tr, tc = self.cells[n]
        E = self.eyes[n]
        dr, dc, dy = r - tr, c - tc, a - E
        d2 = dr * dr + dc * dc + dy * dy
        if not (dr or dc) or d2 > AIR["sight"] * AIR["sight"]:
            return 0.0
        steps = max(abs(dr), abs(dc))
        for j in range(1, steps):
            f = j / steps
            if self.top[math.floor(tr + f * dr + 0.5), math.floor(tc + f * dc + 0.5)] > E + f * (a - E):
                return 0.0
        return pd_at(math.sqrt(d2))


def gauss(rng) -> float:
    return math.sqrt(-2 * math.log(1 - rng())) * math.cos(2 * math.pi * rng())


def detections(towers: Towers, movers, seed: int, clutter: float):
    """The towers' looks over a mission, in time order: [(tower, time, dets, srcs)], dets a list of (rho, beta) and
    srcs the mover each came from (-1 for a false alarm), shuffled so the order tells nothing."""
    rng = mulberry32(seed * 104729 + 3)
    T = len(towers.cells)
    end = max(m["nodes"][-1][0] for m in movers) + 4.0
    looks, k = [], 0
    while True:
        n = k % T
        tl = SENSE["look"] * (n + 1) / T + (k // T) * SENSE["look"]
        if tl > end:
            break
        tx, tz = towers.xz[n]
        dets, srcs = [], []
        for v, m in enumerate(movers):
            w = where(m, tl)
            if w is None:
                continue
            x, z, r, c, a = w
            p = towers.pd(n, r, c, a)
            if p > 0 and rng() < p:
                dx, dz = x - tx, z - tz
                dets.append((math.hypot(dx, dz) + SR * gauss(rng), math.atan2(dx, dz) + SB * gauss(rng)))
                srcs.append(v)
        if clutter > 0:
            lim, prod = math.exp(-clutter), rng()
            while prod > lim:                  # Knuth's way to draw a Poisson number
                dets.append((AIR["sight"] * math.sqrt(rng()), TAU * rng() - math.pi))
                srcs.append(-1)
                prod *= rng()
        for i in range(len(dets) - 1, 0, -1):
            j = math.floor(rng() * (i + 1))
            dets[i], dets[j] = dets[j], dets[i]
            srcs[i], srcs[j] = srcs[j], srcs[i]
        looks.append((n, tl, dets, srcs))
        k += 1
    return looks


# ---------------------------------------------------------------- scoring
def gospa(truth, tracks, cut: float = CUT):
    """GOSPA with alpha 2 and p 2 between truth [(x, z)] and tracks [(x, z)]: (squared total, squared position error
    of the matched pairs, vehicles missed, false tracks, pairs) where pairs maps truth index -> track index."""
    m, n = len(truth), len(tracks)
    if m == 0 or n == 0:
        return cut * cut / 2 * (m + n), 0.0, m, n, {}
    c2 = cut * cut
    cost = []
    for i in range(m):
        row = []
        for j in range(n):
            dx, dz = truth[i][0] - tracks[j][0], truth[i][1] - tracks[j][1]
            d2 = dx * dx + dz * dz
            row.append(d2 - c2 if d2 < c2 else 0.0)
        row += [0.0] * m
        cost.append(row)
    pick = hungarian(cost)
    pairs, loc = {}, 0.0
    for i, j in enumerate(pick):
        if j < n and cost[i][j] < 0:
            pairs[i] = j
            loc += cost[i][j] + c2
    k = len(pairs)
    return loc + c2 / 2 * (m - k + n - k), loc, m - k, n - k, pairs


def run(towers: Towers, movers, looks, sr: float = SR, sb: float = SB, **settings) -> dict:
    """Track one mission's looks and score the tracker each second against the oracle's vehicles. sr and sb are the
    detections' range and bearing errors the tracker is told (the formula's by default)."""
    trk, orc = Tracker(**settings), Oracle()
    votes: dict = {}                       # track id -> {source: detections it took}
    given = []                             # (track id, vehicle) for a vehicle's detection given to a confirmed track
    secs = []
    for n, tl, dets, srcs in looks:
        tx, tz = towers.xz[n]
        meas = [measure(tx, tz, rho, beta, sr, sb) for rho, beta in dets]
        before = {k["id"] for k in trk.tracks if k["confirmed"]}
        got = trk.look(n, tl, meas, tx, tz)
        orc.look(n, tl, meas, srcs)
        for tid, v in zip(got, srcs):
            vt = votes.setdefault(tid, {})
            vt[v] = vt.get(v, 0) + 1
            if v >= 0 and tid in before:
                given.append((tid, v))
        if n == len(towers.cells) - 1:     # each whole second, after the last tower's look
            truth = [(x, z) for _, x, z in orc.confirmed(tl)]
            held = trk.confirmed(tl)
            g2, loc, miss, false, pairs = gospa(truth, [(x, z) for _, x, z in held])
            secs.append((g2, loc, miss, false, len(pairs), len(truth)))
    owners = {tid: max(sorted(vt), key=vt.get) for tid, vt in votes.items()}
    right = sum(1 for tid, v in given if owners[tid] == v)
    return dict(secs=secs, right=right, wrong=len(given) - right, owners=owners, tracks=trk.next_id - 1,
                confirmed=len(trk.confirmed_ids),
                false_tracks=sum(1 for k in trk.confirmed_ids if owners.get(k, -1) < 0), seconds=len(secs))


def oracle_error(missions, clutter: float = 0.0) -> float:
    """How far the oracle's confirmed tracks are from the vehicles themselves, on average (m): the sensors' own limit."""
    total = n = 0
    for theme, tw, m, seed in missions:
        orc = Oracle()
        for k, tl, dets, srcs in detections(tw, m, seed, clutter):
            tx, tz = tw.xz[k]
            orc.look(k, tl, [measure(tx, tz, r, b) for r, b in dets], srcs)
            if k == len(tw.cells) - 1:
                for v, x, z in orc.confirmed(tl):
                    w = where(m[v], tl, parked=True)
                    total += math.hypot(x - w[0], z - w[1])
                    n += 1
    return total / max(n, 1)


def summarize(results: list) -> dict:
    """Pool runs: mean GOSPA (m) per second, its parts, the share of detections given to the right track and false
    tracks per minute."""
    secs = [s for r in results for s in r["secs"]]
    n = max(len(secs), 1)
    g = sum(math.sqrt(s[0]) for s in secs) / n
    pairs = sum(s[4] for s in secs)
    loc = math.sqrt(sum(s[1] for s in secs) / pairs) if pairs else 0.0
    right = sum(r["right"] for r in results)
    wrong = sum(r["wrong"] for r in results)
    minutes = sum(r["seconds"] for r in results) / 60
    return dict(gospa=g, rms=loc, missed=sum(s[2] for s in secs) / n, false=sum(s[3] for s in secs) / n,
                truth=sum(s[5] for s in secs) / n, right=right / max(right + wrong, 1),
                false_tracks_per_min=sum(r["false_tracks"] for r in results) / max(minutes, 1e-9), seconds=len(secs))


# ---------------------------------------------------------------- choosing the settings, and the test
VALIDATION_MAPS = (("grassland", 3), ("desert", 3), ("island", 3))       # the viewer's maps
TEST_MAPS = (("grassland", 101), ("desert", 101), ("island", 101))      # maps no setting was chosen on
PER_MAP = 30
OLD_RULES = dict(gate=9.21, qa=QA, vel0=VEL0, confirm="hits", hits=2, window=SENSE["drop"], drop=SENSE["drop"],
                 assoc="nearest", priority=False)   # the first tracker's rules (two detections confirm, drop after 4 s)


def missions_for(which: str, per_map: int = PER_MAP):
    """The validation or test missions: [(theme, towers, movers, seed)], `per_map` on each map."""
    from .terrain import solvable_map
    out = []
    for theme, mseed in (VALIDATION_MAPS if which == "validation" else TEST_MAPS):
        t = solvable_map(theme, seed=mseed)
        air = make_airspace(t)
        tw = Towers(t, air)
        seed, got = (0 if which == "validation" else 100000), 0
        while got < per_map:
            m = mission(t, air, seed)
            if m is not None:
                out.append((theme, tw, m, seed))
                got += 1
            seed += 1
    return out


_LOOKS: dict = {}


def score(missions, clutter: float, **settings) -> dict:
    """Track every mission (its looks with `clutter` false alarms a look) and pool the scores. The tracker is told the
    false-alarm rate unless `settings` says otherwise."""
    res, settings = [], dict(settings)
    settings.setdefault("clutter", clutter)
    for theme, tw, m, seed in missions:
        key = (theme, seed, clutter, id(tw))
        if key not in _LOOKS:
            _LOOKS[key] = detections(tw, m, seed, clutter)
        res.append(run(tw, m, _LOOKS[key], **settings))
    return summarize(res)


DESIGN_CLUTTER = TRACK["clutter"]   # the console's false-alarm rate (a look in ten, per tower)
CLUTTERS = (0.0, 0.1, 0.25, 0.5)
NONE = dict(confirm="hits", hits=10 ** 9)   # a tracker that never confirms anything: the floor any tracker must beat


def screen_grid():
    """Every setting the screen tries: confirmation by hits within a window, or by score."""
    import itertools
    common = list(itertools.product((5.99, 9.21, 13.82), (1.5, 3.0), (2.5, 4.0), (2.0, 4.0, 6.0)))
    out = []
    for gate, qa, vel0, drop in common:
        base = dict(gate=gate, qa=qa, vel0=vel0, drop=drop)
        for hits, window in ((2, 2.0), (2, 3.0), (3, 3.0), (3, 4.0), (4, 4.0)):
            out.append(dict(base, confirm="hits", hits=hits, window=window))
        for sc, fade, window in itertools.product((3.0, 4.0, 5.0, 6.0, 7.0), (-2.0, -4.0), (4.0, 6.0)):
            out.append(dict(base, confirm="score", score=sc, fade=fade, window=window))
    return out


_POOL_MISSIONS: list = []


def _mean_over_rates(st):
    per = {str(c): score(_POOL_MISSIONS, c, **st) for c in CLUTTERS}
    return dict(settings=st, gospa=sum(r["gospa"] for r in per.values()) / len(per), rates=per)


def choose(progress=print, workers: int = 2) -> dict:
    """Screen every setting on the first 10 validation missions of each map, run the best five on all 90 and keep the
    one with the least GOSPA, averaged over the four false-alarm rates (the rate in the field isn't known, so the
    settings shouldn't be tuned to one); then score the comparisons on the validation missions. The test is `test`."""
    import multiprocessing as mp
    import time
    t0 = time.time()
    V = missions_for("validation")
    _POOL_MISSIONS[:] = [m for i, m in enumerate(V) if i % PER_MAP < 10]
    with mp.get_context("fork").Pool(workers) as pool:
        screen = pool.map(_mean_over_rates, screen_grid(), chunksize=8)
    screen.sort(key=lambda r: r["gospa"])
    progress(f"screen: {len(screen)} settings on {len(_POOL_MISSIONS)} missions, {time.time() - t0:.0f} s")
    _POOL_MISSIONS[:] = V
    finals = sorted((_mean_over_rates(r["settings"]) for r in screen[:5]), key=lambda r: r["gospa"])
    chosen = finals[0]["settings"]
    best_hits = next(r["settings"] for r in screen if r["settings"]["confirm"] == "hits")
    compare = {}
    for name, st in (("chosen", chosen), ("nearest", dict(chosen, assoc="nearest")),
                     ("no_priority", dict(chosen, priority=False)), ("best_hits", best_hits),
                     ("old_rules", OLD_RULES), ("none", NONE)):
        compare[name] = {str(c): score(V, c, **st) for c in CLUTTERS}
    progress(f"finals and comparisons on {len(V)} missions, {time.time() - t0:.0f} s")
    return dict(rates=list(CLUTTERS), screen=[dict(settings=r["settings"], gospa=r["gospa"]) for r in screen[:20]],
                screened=len(screen), finals=finals, chosen=chosen, best_hits=best_hits, validation=compare)


def test(chosen: dict, best_hits: dict) -> dict:
    """The held-out missions (maps no setting was chosen on), scored once."""
    T = missions_for("test")
    out = {}
    for name, st in (("chosen", chosen), ("nearest", dict(chosen, assoc="nearest")), ("best_hits", best_hits),
                     ("old_rules", OLD_RULES), ("none", NONE)):
        out[name] = {str(c): score(T, c, **st) for c in CLUTTERS}
    return out


def page_settings(settings: dict | None = None, clutter: float = DESIGN_CLUTTER) -> dict:
    """What robotnav/tracker.js needs: the tracker's settings, the sensors' constants and the false-alarm rate."""
    from .sensing import SNR50
    return dict(TRACK if settings is None else settings, clutter=clutter, sight=AIR["sight"], pfa=SENSE["pfa"],
                r50=SENSE["r50"], snr50=SNR50, sr=SR, sb=SB)
