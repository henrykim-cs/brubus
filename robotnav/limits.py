"""Motion limits: routes that Bruce and the drones can really drive and fly (kinodynamic planning on a state lattice).

The other planners treat a vehicle as a point that turns on the spot at full speed. Here a plan is made of moves the
vehicle can do, so it keeps its speed, turning, acceleration, climb, bank and side-slope limits (LIMITS) by construction.

The drone. A state is a cell, a flight level and one of 33 motions: hovering, or 2.5 or 5 m/s in one of 16 headings.
A move joins two motions over a whole number of cells and at most one level. On the map it is the cubic in time that
fits the position and velocity at both ends, so its acceleration changes in a straight line and only its ends need
checking; its height follows a trapezoid of speed. A* finds the quickest chain of moves from a hover over the start to
a hover over the finish (stealth: time plus 10 s for every second in a tower's sight), 2 m above everything within the
berth.

Bruce. A state is a cell and the heading he drove in on (16). A leg goes to a neighbouring cell or a knight's move
away and takes the time model's time, longer on a side slope; a corner is rounded, or he stops and turns on the spot,
whichever is quicker. After the search the quickest speeds along the rounded path are worked out exactly.

`flown` and `driven` give today's routes the same limits, so the two can be compared.

Every move of a drone lasts a whole number of hundredths of a second, so the search counts in hundredths: its costs are
whole numbers, exact in the 32-bit floats it keeps them in. Only the estimate is rounded, at the same steps in every
engine. Nothing here uses hypot, atan2 or tan, whose last bit differs between platforms.

Positions are in metres from the centre of cell (0, 0): x along the columns, y along the rows (cells are 1 m).
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .airspace import AIR, Airspace, ground_top
from .radar import sincos_turns
from .terrain import Terrain

LIMITS = dict(
    # the drones
    speed=5.0, slow=2.5,           # m/s: the two speeds of the lattice, the first also the limit
    accel=4.0,                     # m/s^2 across the ground, along and across the path together (a 22 degree bank)
    climb=3.0, climb_accel=3.0,    # m/s and m/s^2, up or down
    over=1.01,                     # a move may pass its speed's cap by this much on the way
    berth=2.5, pad=2.5,            # metres clear all round; round the pads only the cell below counts
    reach=7, climb_reach=10,       # how far a move may go on each axis (cells), level and changing level
    cone=0.75,                     # the least cosine between a move and the mean of its two velocities
    keep_turn=3, keep=2,           # moves kept for each pair of motions: a turn, anything else
    headings=16,
    exposure=AIR["exposure"],      # seconds the stealth route pays per second in sight
    # Bruce
    drive=1.0, drive_accel=1.0,    # m/s, m/s^2
    turn=math.pi / 4,              # rad/s
    half_gauge=0.255,              # m: half the distance between his tracks
    side_full=0.6, side_most=1.0, side_speed=0.25,   # full speed up to this side slope, down to a quarter at the most
)
BERTHS = (2.5, 2.0, 1.0, 0.0)      # tried in turn when there is no way through with the first
STEP = 2                           # a move is checked every two hundredths of a second
SHRINK = 0.97                      # the estimate's lengths: a path of king's and knight's steps is up to 2.7% too long

# The 16 headings (dx, dy), their lengths and angles. Not evenly spaced: they are the directions between cells.
HEADINGS = ((1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1),
            (-1, 0), (-2, -1), (-1, -1), (-1, -2), (0, -1), (1, -2), (1, -1), (2, -1))
LENGTH = tuple(math.sqrt(x * x + y * y) for x, y in HEADINGS)
_A = 0.07379180882521663           # atan(1/2) in turns
TURNS = tuple(q / 4 + a for q in range(4) for a in (0.0, _A, 0.125, 0.25 - _A))   # each heading's angle in turns
TWO_PI = 6.283185307179586


# ---------------------------------------------------------------- the drone's moves
@dataclass(frozen=True)
class Moves:
    """The lattice's moves, sorted by the motion they start from: from, to (0 hovering, then the slow headings, then
    the fast ones), level change, cells along x and y, and the time in hundredths of a second."""
    rows: np.ndarray               # (n, 6) int: from, to, dk, dx, dy, hundredths
    vel: np.ndarray                # (motions, 2): each motion's velocity
    first: tuple                   # the rows starting from motion m are first[m]:first[m + 1]
    speed: float                   # m/s: the fastest
    climb: float                   # m/s^2
    kept: dict = field(default_factory=dict, repr=False, compare=False)   # (what `prints` worked out)

    def __len__(self):
        return len(self.rows)


def velocities(p) -> np.ndarray:
    use = range(0, 16, 16 // p["headings"])
    speeds = (p["slow"], p["speed"]) if p["slow"] else (p["speed"],)
    return np.array([(0.0, 0.0)] + [(s * HEADINGS[h][0] / LENGTH[h], s * HEADINGS[h][1] / LENGTH[h])
                                    for s in speeds for h in use])


def ends_accel(dx, dy, v0, v1, T):
    """The accelerations at both ends of the cubic: (ax0, ay0, ax1, ay1)."""
    return (6.0 * dx / (T * T) - (4.0 * v0[0] + 2.0 * v1[0]) / T, 6.0 * dy / (T * T) - (4.0 * v0[1] + 2.0 * v1[1]) / T,
            -6.0 * dx / (T * T) + (2.0 * v0[0] + 4.0 * v1[0]) / T, -6.0 * dy / (T * T) + (2.0 * v0[1] + 4.0 * v1[1]) / T)


def _quickest(dx, dy, v0, v1, cap, floor, p, along=None, keep=0, most=1000):
    """The fewest hundredths each move (arrays dx, dy) takes within the limits. Given each move's progress `along` and
    how many to `keep`, a move that already loses more time than that many finished ones is given up (`most` + 1)."""
    d = np.sqrt(dx * dx + dy * dy)
    n = np.ceil(np.maximum(d / cap, floor) * 100.0 - 1e-9).astype(int)
    top2, a2 = (p["over"] * cap) ** 2, p["accel"] ** 2 + 1e-9
    todo = np.arange(len(dx))

    def fast(i, f):                                # does it pass the cap at any of the fractions f of its time?
        T = (n[i] / 100.0)[:, None]
        ax0, ay0, ax1, ay1 = (a[:, None] for a in ends_accel(dx[i], dy[i], v0, v1, n[i] / 100.0))
        s = f * T
        vx, vy = v0[0] + ax0 * s + (ax1 - ax0) * s * f / 2, v0[1] + ay0 * s + (ay1 - ay0) * s * f / 2
        return (vx * vx + vy * vy > top2).any(axis=1)

    while len(todo):
        ax0, ay0, ax1, ay1 = ends_accel(dx[todo], dy[todo], v0, v1, n[todo] / 100.0)
        bad = (ax0 * ax0 + ay0 * ay0 > a2) | (ax1 * ax1 + ay1 * ay1 > a2)
        ok = np.flatnonzero(~bad)
        bad[ok] = fast(todo[ok], np.arange(1, 32) / 32.0)
        for i in np.flatnonzero(~bad):             # and, for the few that pass, every millisecond
            m = todo[i:i + 1]
            bad[i] = fast(m, np.arange(1, n[m[0]] * 10) / (n[m[0]] * 10.0))[0]
        left = todo[bad]
        n[left] += 1
        if keep:
            lost = n / 100.0 - along / cap
            fit = np.setdiff1d(np.arange(len(n))[n <= most], left)
            if len(fit) >= keep:
                n[left[lost[left] > np.sort(lost[fit])[keep - 1] + 1e-6]] = most + 1
        todo = left[n[left] <= most]
    return n


@lru_cache(maxsize=None)
def _make_moves(key) -> Moves:
    p = dict(key)
    vel, H = velocities(p), p["headings"]
    M, per = len(vel), 16 // H                     # per: sixteenths of a turn in one heading step
    fast = lambda m: m > H or (m > 0 and not p["slow"])
    up = 2.0 * math.sqrt(AIR["dz"] / p["climb_accel"])                     # a level: a triangle of speed, or a trapezoid
    if up * p["climb_accel"] / 2 > p["climb"]:
        up = AIR["dz"] / p["climb"] + p["climb"] / p["climb_accel"]
    grids = {w: tuple(g.ravel().astype(float) for g in np.mgrid[-w:w + 1, -w:w + 1]) for w in (p["reach"], p["climb_reach"])}
    rows = []
    for a in range(M):
        for b in range(M):
            for dk in (0, 1, -1):
                if a == b == 0:                    # hovering: one cell in any of 8 directions, or straight up or down
                    dx, dy = (np.array(q, float) for q in zip(*[(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y])) if not dk else (np.zeros(1), np.zeros(1))
                    n = _quickest(dx, dy, vel[0], vel[0], p["slow"] or p["speed"], up if dk else 0.0, p)
                    rows += [(0, 0, dk, int(x), int(y), int(q)) for x, y, q in zip(dx, dy, n)]
                    continue
                cap = p["speed"] if fast(a) or fast(b) else p["slow"]
                turn = 0
                if a and b:
                    turn = abs((a - 1) % H - (b - 1) % H)
                    turn = min(turn, H - turn)
                    if turn > (1 if fast(a) or fast(b) or dk else 2):
                        continue
                if a == b and not dk:              # flying straight on: one step of the heading
                    x, y = HEADINGS[(a - 1) % H * per]
                    n = _quickest(np.array([float(x)]), np.array([float(y)]), vel[a], vel[b], cap, 0.0, p)
                    rows.append((a, b, 0, x, y, int(n[0])))
                    continue
                dx, dy = grids[p["climb_reach"] if dk else p["reach"]]
                mx, my = (vel[a][0] + vel[b][0]) / 2, (vel[a][1] + vel[b][1]) / 2
                along = (dx * mx + dy * my) / math.sqrt(mx * mx + my * my)
                d = np.sqrt(dx * dx + dy * dy)
                ok = (d > 0) & (along >= p["cone"] * d - 1e-12)
                dx, dy, along = dx[ok], dy[ok], along[ok]
                keep = p["keep_turn"] if turn else p["keep"]
                n = _quickest(dx, dy, vel[a], vel[b], cap, up if dk else 0.0, p, along, keep)
                lost = np.round(n / 100.0 - along / cap, 9)
                order = [i for i in np.lexsort((dy, dx, n, lost)) if n[i] <= 1000]
                last = order[min(keep, len(order)) - 1]
                order = [i for j, i in enumerate(order) if j < keep or (lost[i], n[i]) == (lost[last], n[last])]
                rows += [(a, b, dk, int(dx[i]), int(dy[i]), int(n[i])) for i in order]
    rows = np.array(rows, dtype=np.int64)
    return Moves(rows, vel, tuple(int(i) for i in np.searchsorted(rows[:, 0], np.arange(M + 1))), p["speed"], p["climb_accel"])


MOVE_KEYS = ("speed", "slow", "accel", "climb", "climb_accel", "over", "reach", "climb_reach", "cone", "keep_turn", "keep", "headings")


def make_moves(**settings) -> Moves:
    """The move set for LIMITS, with any of them changed."""
    p = {**LIMITS, **settings}
    return _make_moves(tuple((k, p[k]) for k in MOVE_KEYS))


def rise(t, T, dk, a):
    """Height gained t seconds into a move of T seconds, and how fast: a trapezoid of speed over one level."""
    if not dk:
        return 0.0 * t, 0.0 * t
    d = AIR["dz"]
    v = (a * T - np.sqrt(np.maximum(a * a * T * T - 4.0 * a * d, 0.0))) / 2.0
    ta, left = v / a, T - t
    h = np.where(t < ta, 0.5 * a * t * t, np.where(left < ta, d - 0.5 * a * left * left, 0.5 * a * ta * ta + v * (t - ta)))
    return dk * h, dk * np.where(t < ta, a * t, np.where(left < ta, a * left, v))


def prints(mv: Moves):
    """What each move passes over, from its start: the cells with its least height over each, and the voxels it is
    nearest to with the hundredths of a second near each. A point on the line between two cells is over both."""
    if "prints" in mv.kept:
        return mv.kept["prints"]
    under, near = [], []
    for a, b, dk, dx, dy, n in mv.rows.tolist():
        T, v0, v1 = n / 100.0, mv.vel[a], mv.vel[b]
        ax0, ay0, ax1, ay1 = ends_accel(dx, dy, v0, v1, T)
        low, close, was = {}, {}, 0
        for i in list(range(STEP, n, STEP)) + [n]:
            t = i / 100.0
            x = v0[0] * t + ax0 * t * t / 2.0 + (ax1 - ax0) * t * t * t / (6.0 * T)
            y = v0[1] * t + ay0 * t * t / 2.0 + (ay1 - ay0) * t * t * t / (6.0 * T)
            h = float(rise(t, T, dk, mv.climb)[0])
            if i == n:
                x, y, h = float(dx), float(dy), dk * AIR["dz"]
            for c in {math.floor(x + 0.5 - 1e-9), math.floor(x + 0.5 + 1e-9)}:
                for r in {math.floor(y + 0.5 - 1e-9), math.floor(y + 0.5 + 1e-9)}:
                    low[r, c] = min(low.get((r, c), math.inf), h)
            at = (dk if 2.0 * abs(h) >= AIR["dz"] else 0, math.floor(y + 0.5 + 1e-9), math.floor(x + 0.5 + 1e-9))
            close[at] = close.get(at, 0) + i - was
            was = i
        under.append(sorted((r, c, h) for (r, c), h in low.items()))
        near.append(sorted((k, r, c, w) for (k, r, c), w in close.items()))
    mv.kept["prints"] = under, near
    return under, near


# ---------------------------------------------------------------- the drone's search
def room(air: Airspace, pads, berth: float, pad: float = LIMITS["pad"]) -> np.ndarray:
    """The height a drone must keep over each cell: `clear` above the tallest thing whose cell is within `berth` metres
    (off the map there is no height that will do). Within `pad` metres of the pads only the cell itself counts."""
    need = ground_top(air.t) + AIR["clear"]
    R, C = need.shape
    m = int(math.floor(berth))
    wide = np.full((R + 2 * m, C + 2 * m), np.inf)
    wide[m:m + R, m:m + C] = need
    out = need.copy()
    for dr in range(-m, m + 1):
        for dc in range(-m, m + 1):
            if dr * dr + dc * dc <= berth * berth:
                out = np.maximum(out, wide[m + dr:m + dr + R, m + dc:m + dc + C])
    rr, cc = np.mgrid[0:R, 0:C]
    for r, c in pads:
        at = (rr - r) * (rr - r) + (cc - c) * (cc - c) <= pad * pad
        out[at] = need[at]
    return out


def estimate(air: Airspace, need: np.ndarray, goal: int, stealth: bool, p=LIMITS) -> np.ndarray:
    """The least cost left from every voxel (hundredths, 32-bit floats): a Dijkstra run back from the goal over the
    free voxels with king's and knight's steps, climbing free. Not proven to be a lower bound between obstacles; the
    study checks the routes against searches without it. (Worked out here by sweeps until nothing changes, which gives
    Dijkstra's distances: adding in floats never puts a longer way before a shorter one.)"""
    L, (R, C) = len(air.alt), need.shape
    free = np.stack([a >= need for a in air.alt])
    f = np.float32
    big = np.full((L + 2, R + 4, C + 4), np.inf, f)
    seen = np.zeros(big.shape, bool)
    seen[1:-1, 2:-2, 2:-2] = air.seen
    core = big[1:-1, 2:-2, 2:-2]
    k, rem = divmod(goal, R * C)
    core[k, rem // C, rem % C] = 0.0
    steps = [(dk, dr, dc) for dk in (-1, 0, 1) for dr in range(-2, 3) for dc in range(-2, 3)
             if (dk or dr or dc) and (max(abs(dr), abs(dc)) < 2 or abs(dr) + abs(dc) == 3)]
    cost = [f(SHRINK * 100.0 * math.sqrt(dr * dr + dc * dc) / p["speed"]) for _, dr, dc in steps]
    dear = [f(SHRINK * 100.0 * math.sqrt(dr * dr + dc * dc) / p["speed"] * (1.0 + p["exposure"])) for _, dr, dc in steps]
    while True:
        was = core.copy()
        for (dk, dr, dc), w, x in zip(steps, cost, dear):
            at = (slice(1 + dk, 1 + dk + L), slice(2 + dr, 2 + dr + R), slice(2 + dc, 2 + dc + C))
            step = np.where(air.seen & seen[at], x, w) if stealth else w
            np.minimum(core, np.where(free, big[at] + step, f(np.inf)), out=core)
        if np.array_equal(was, core):
            return core.copy().ravel()


@dataclass
class Flight:
    """A route of moves: the voxel it starts from and the moves' numbers. Times in seconds."""
    name: str
    start: int
    moves: list
    found: bool
    cost: float = math.inf         # what the search minimised (seconds, exposure included)
    time: float = math.inf
    seen: float = math.inf         # seconds in sight, by the nearest voxel
    berth: float = 0.0             # metres kept clear all round
    nodes: int = 0
    runtime_ms: float = 0.0
    mv: Moves = field(default=None, repr=False)


def search(air: Airspace, start, goal, stealth: bool = True, berth: float = LIMITS["berth"], mv: Moves | None = None,
           guided: bool = True, exposure: float = LIMITS["exposure"]) -> Flight:
    """The quickest chain of moves from a hover over `start` to one over `goal` with this berth. guided=False searches
    without the estimate, for checking it."""
    t0 = time.perf_counter()
    mv = make_moves() if mv is None else mv
    under, near = prints(mv)
    L, R, C = air.free.shape
    M, f = len(mv.vel), np.float32
    need = room(air, [start, goal], berth)
    s, g = air.voxel(start), air.voxel(goal)
    p = {**LIMITS, "speed": mv.speed, "exposure": exposure}
    h = estimate(air, need, g, stealth, p) if guided else np.zeros(L * R * C, f)
    pay = int(exposure) if stealth else 0
    alt, seen = np.array(air.alt), air.seen
    # each motion's moves as padded arrays: rows past a move's own cells repeat its first
    packs = []
    for m in range(M):
        ids = range(mv.first[m], mv.first[m + 1])
        wu, wn = max(len(under[i]) for i in ids), max(len(near[i]) for i in ids)
        u = np.array([under[i] + under[i][:1] * (wu - len(under[i])) for i in ids])
        w = np.array([near[i] + [near[i][0][:3] + (0,)] * (wn - len(near[i])) for i in ids])
        rows = mv.rows[ids.start:ids.stop]
        packs.append((u[:, :, 0].astype(int), u[:, :, 1].astype(int), u[:, :, 2], w[:, :, 0], w[:, :, 1], w[:, :, 2], w[:, :, 3],
                      rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4], rows[:, 5], ids.start))
    N = L * R * C * M
    gs, came, done = np.full(N, np.inf, f), np.full(N, -1, np.int32), np.zeros(N, bool)
    s0, g0 = s * M, g * M
    gs[s0] = 0.0
    heap, tie, nodes = [(float(h[s]), 0, s0)], 1, 0
    while heap:
        _, _, v = heapq.heappop(heap)
        if done[v]:
            continue
        done[v] = True
        nodes += 1
        if v == g0:
            break
        vox, m = divmod(v, M)
        k, rem = divmod(vox, R * C)
        r, c = divmod(rem, C)
        ur, uc, uh, nk, nr, nc, nw, to, dk, dx, dy, n, i0 = packs[m]
        k1 = k + dk
        rr, cc = r + ur, c + uc
        inside = (rr >= 0) & (rr < R) & (cc >= 0) & (cc < C)
        ok = (k1 >= 0) & (k1 < L) & (inside & (alt[k] + uh >= need[np.where(inside, rr, 0), np.where(inside, cc, 0)])).all(axis=1)
        j = np.flatnonzero(ok)
        if not len(j):
            continue
        cost = n[j]
        if pay:
            cost = cost + pay * (nw[j] * seen[k + nk[j], r + nr[j], c + nc[j]]).sum(axis=1)
        u = ((k1[j] * R + r + dy[j]) * C + c + dx[j])
        ng = gs[v] + cost.astype(f)
        hu = h[u]
        u = u * M + to[j]
        better = np.flatnonzero((ng < gs[u]) & (hu < np.inf))
        fs = ng + hu
        for q in better:
            w = int(u[q])
            gs[w], came[w], done[w] = ng[q], i0 + j[q], False
            heapq.heappush(heap, (float(fs[q]), tie, w))
            tie += 1
    out = Flight("Stealth" if stealth else "Direct", s, [], bool(done[g0]), berth=berth, nodes=nodes, mv=mv)
    if out.found:
        v = g0
        while v != s0:
            i = int(came[v])
            a, _, dk, dx, dy, _ = mv.rows[i].tolist()
            out.moves.append(i)
            v = (v // M - (dk * R + dy) * C - dx) * M + a
        out.moves.reverse()
        out.cost = float(gs[g0]) / 100.0
        out.time = int(mv.rows[out.moves, 5].sum()) / 100.0
        out.seen = _seen_near(air, out) / 100.0
    out.runtime_ms = (time.perf_counter() - t0) * 1e3
    return out


def _seen_near(air, fl) -> int:
    _, near = prints(fl.mv)
    R, C = air.free.shape[1:]
    k, rem = divmod(fl.start, R * C)
    r, c = divmod(rem, C)
    total = 0
    for i in fl.moves:
        total += sum(w for a, b, d, w in near[i] if air.seen[k + a, r + b, c + d])
        _, _, dk, dx, dy, _ = fl.mv.rows[i].tolist()
        k, r, c = k + dk, r + dy, c + dx
    return total


def plan_flight(air: Airspace, start, goal, stealth: bool = True, berth: float = LIMITS["berth"], mv: Moves | None = None,
                find=search) -> Flight:
    """The flight with the widest berth that has a way through: `berth` metres, or the next of BERTHS. If there is none
    even with no berth, `found` is False (the caller falls back to today's route, and says so)."""
    for b in (berth, *[q for q in BERTHS if q < berth]):
        fl = find(air, start, goal, stealth, b, mv)
        if fl.found:
            break
    return fl


@dataclass
class Track:
    """Where a vehicle is over time: rows of (x, y, height), their velocities and accelerations."""
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    acc: np.ndarray
    time: float


def track(air: Airspace, fl: Flight, dt: float = 0.1, at=None) -> Track:
    """The flight every dt seconds (the last sample at its end), or at the times `at`."""
    R, C = air.free.shape[1:]
    mv, rows = fl.mv, fl.mv.rows[fl.moves]
    ends = np.cumsum(rows[:, 5])
    total = int(ends[-1]) / 100.0
    ts = np.minimum(np.arange(int(math.ceil(total / dt - 1e-9)) + 1) * dt, total) if at is None else np.asarray(at, float)
    j = np.minimum(np.searchsorted(ends / 100.0, ts, side="right"), len(rows) - 1)
    t = ts - (ends - rows[:, 5])[j] / 100.0
    T = rows[j, 5] / 100.0
    k, rem = divmod(fl.start, R * C)
    base = np.array([rem % C, rem // C, 0], float) + np.concatenate([[[0, 0, 0]], np.cumsum(rows[:, [3, 4, 2]], axis=0)])[:-1]
    v0, v1 = mv.vel[rows[j, 0]], mv.vel[rows[j, 1]]
    ax0, ay0, ax1, ay1 = ends_accel(rows[j, 3], rows[j, 4], v0.T, v1.T, T)
    a0, a1 = np.stack([ax0, ay0], 1), np.stack([ax1, ay1], 1)
    t2, T2 = t[:, None], T[:, None]
    pos = base[j, :2] + v0 * t2 + a0 * t2 * t2 / 2.0 + (a1 - a0) * t2 * t2 * t2 / (6.0 * T2)
    vel = v0 + a0 * t2 + (a1 - a0) * t2 * t2 / (2.0 * T2)
    acc = a0 + (a1 - a0) * t2 / T2
    up, vz = np.zeros(len(ts)), np.zeros(len(ts))
    for i in np.flatnonzero(rows[j, 2]):
        up[i], vz[i] = rise(t[i], T[i], rows[j[i], 2], mv.climb)
    az = np.zeros(len(ts))                          # (the climb's acceleration: +a, 0 or -a)
    ta = np.where(rows[j, 2] != 0, (mv.climb * T - np.sqrt(np.maximum(mv.climb * T * mv.climb * T - 4 * mv.climb * AIR["dz"], 0))) / 2 / mv.climb, 0)
    az = np.where(rows[j, 2] != 0, rows[j, 2] * mv.climb * (1.0 * (t < ta) - 1.0 * (T - t < ta)), az)
    height = np.array(air.alt)[k] + base[j, 2] * AIR["dz"] + up
    return Track(ts, np.column_stack([pos, height]), np.column_stack([vel, vz]), np.column_stack([acc, az]), total)


# ---------------------------------------------------------------- today's flight, flown within the limits
def flown(air: Airspace, voxels, dt: float = 0.1, per: int = 16, p=LIMITS) -> Track:
    """The least time today's route takes a drone that keeps the limits: a uniform cubic B-spline with the voxel
    centres as control points (the first and the last three times), and the quickest speeds along it (Bobrow, Dubowsky
    and Gibson): a cap at every point from the speed, the curvature and the climb rate, then a pass forward and one
    back with what the turn leaves of the acceleration. Not checked for clearance: it is here for its time."""
    R, C = air.free.shape[1:]
    pts = [(rem % C, rem // C, air.alt[k]) for k, rem in (divmod(int(v), R * C) for v in voxels)]
    P = np.array(pts[:1] * 2 + pts + pts[-1:] * 2, float)
    u = np.arange(per) / per
    w = 1.0 - u
    b0 = (w * w * w / 6.0, (3.0 * u * u * u - 6.0 * u * u + 4.0) / 6.0, (-3.0 * u * u * u + 3.0 * u * u + 3.0 * u + 1.0) / 6.0, u * u * u / 6.0)
    b1 = (-(w * w) / 2.0, (3.0 * u * u - 4.0 * u) / 2.0, (-3.0 * u * u + 2.0 * u + 1.0) / 2.0, u * u / 2.0)
    b2 = (w, 3.0 * u - 2.0, -3.0 * u + 1.0, u)

    def curve(b, end):                              # each axis: the four products added in order, span by span
        ax = [(P[:-3, q, None] * b[0] + P[1:-2, q, None] * b[1] + P[2:-1, q, None] * b[2] + P[3:, q, None] * b[3]).ravel() for q in range(3)]
        return tuple(np.append(a, e) for a, e in zip(ax, end))

    size = lambda a: np.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    pos, d1, d2 = curve(b0, P[-1]), curve(b1, (0.0, 0.0, 0.0)), curve(b2, (0.0, 0.0, 0.0))
    ds = size(tuple(a[1:] - a[:-1] for a in pos))
    n1 = size(d1)
    still = n1 < 1e-9
    n1 = np.where(still, 1.0, n1)
    tan = tuple(np.where(still, 0.0, a / n1) for a in d1)
    across = (d1[1] * d2[2] - d1[2] * d2[1], d1[2] * d2[0] - d1[0] * d2[2], d1[0] * d2[1] - d1[1] * d2[0])
    bend = np.where(still, 0.0, size(across) / (n1 * n1 * n1))
    flat = np.sqrt(tan[0] * tan[0] + tan[1] * tan[1])
    with np.errstate(divide="ignore"):
        v = np.minimum(np.minimum(p["speed"] / flat, p["climb"] / np.abs(tan[2])), np.sqrt(p["accel"] / bend))
    v, bend, ds, most = v.tolist(), bend.tolist(), ds.tolist(), p["accel"]
    v[0] = v[-1] = 0.0

    def reach(a, b, i):                             # the speed at b, from a's, with what the turn at a leaves
        pull = v[a] * v[a] * bend[a]
        v[b] = min(v[b], math.sqrt(v[a] * v[a] + 2.0 * math.sqrt(max(0.0, most * most - pull * pull)) * ds[i]))

    for i in range(len(ds)):
        reach(i, i + 1, i)
    for i in range(len(ds) - 1, -1, -1):
        reach(i + 1, i, i)
    ts = [0.0]
    for i, d in enumerate(ds):
        ts.append(ts[-1] + (2.0 * d / max(v[i] + v[i + 1], 1e-9) if d > 0 else 0.0))
    total, ts, v = ts[-1], np.array(ts), np.array(v)
    at = np.minimum(np.arange(int(math.ceil(total / dt - 1e-9)) + 1) * dt, total)
    j = np.minimum(np.searchsorted(ts, at, side="right"), len(ds)) - 1
    f = (at - ts[j]) / np.where(ts[j + 1] > ts[j], ts[j + 1] - ts[j], 1.0)     # (np.interp may fuse its product and sum)
    get = lambda a: np.stack([q[j] + f * (q[j + 1] - q[j]) for q in a], 1)
    vel = get(tuple(a * v for a in tan))
    return Track(at, get(pos), vel, np.gradient(vel, at, axis=0), total)


def sight(air: Airspace, tr: Track, top=None) -> float:
    """Seconds of a flight with a clear line from some tower to where the drone really is (not to a voxel's centre)."""
    top = ground_top(air.t) if top is None else top
    R, C = top.shape
    seen = 0
    for x, y, h in tr.pos[1:].tolist():
        for (tr_, tc), E in zip(air.towers, air.eyes):
            dr, dc, dy = y - tr_, x - tc, h - E
            if dr * dr + dc * dc + dy * dy > AIR["sight"] ** 2:
                continue
            n = max(abs(dr), abs(dc))
            f = np.arange(1, max(1, math.ceil(n))) / max(n, 1e-9)
            r, c = np.floor(tr_ + f * dr + 0.5).astype(int), np.floor(tc + f * dc + 0.5).astype(int)
            if not (top[np.clip(r, 0, R - 1), np.clip(c, 0, C - 1)] > E + f * dy).any():
                seen += 1
                break
    return seen * tr.time / max(1, len(tr.pos) - 1)


# ---------------------------------------------------------------- Bruce: legs and corners
def _half_tan(a: int, b: int) -> float:
    """tan of half the angle between two headings (infinity for a turn about)."""
    (x0, y0), (x1, y1) = HEADINGS[a], HEADINGS[b]
    cross, dot = x0 * y1 - y0 * x1, x0 * x1 + y0 * y1
    low = LENGTH[a] * LENGTH[b] + dot
    return abs(cross) / low if cross else (0.0 if dot > 0 else math.inf)


def _turn(a: int, b: int) -> float:
    """The turn from heading a to heading b in turns, in (-1/2, 1/2], + from x towards y."""
    d = TURNS[b] - TURNS[a]
    return d + 1.0 if d <= -0.5 else d - 1.0 if d > 0.5 else d


HALF_TAN = tuple(tuple(_half_tan(a, b) for b in range(16)) for a in range(16))
TURN = tuple(tuple(_turn(a, b) for b in range(16)) for a in range(16))


@dataclass
class Legs:
    """Every leg from every cell: the seconds its two halves take (infinity where there is no leg), and the side slope."""
    first: np.ndarray              # (16, rows, cols)
    second: np.ndarray
    side: np.ndarray


def make_legs(t: Terrain) -> Legs:
    """The time model on 16 headings. A knight's leg is timed as two halves, through the mean height and the mean
    surface of the two cells it passes between. The side slope is what the two tracks feel across the leg."""
    H, B, R, C = t.height, t.blocked, t.rows, t.cols
    S = np.asarray(t.surface_costs, float)[t.surface]
    rr, cc = np.mgrid[0:R, 0:C]
    clip = lambda r, c: (np.clip(r, 0, R - 1), np.clip(c, 0, C - 1))
    first, second, side = (np.full((16, R, C), np.inf) for _ in range(3))

    def half(run, z0, z1, surf):
        up = z1 - z0
        grade = up / run
        secs = np.sqrt(run * run + up * up) * surf * (1.0 + t.uphill_penalty * np.maximum(grade, 0.0))
        return np.where(np.abs(grade) <= t.max_grade, secs, np.inf)

    def across(r, c, dr, dc):                       # the slope across a straight leg at one of its cells
        a, b = clip(r + dc, c + dr), clip(r - dc, c - dr)
        return np.abs(H[a] - H[b]) / np.maximum(np.abs(a[0] - b[0]) + np.abs(a[1] - b[1]), 1)

    for h, (dx, dy) in enumerate(HEADINGS):
        r1, c1 = rr + dy, cc + dx
        ok = (r1 >= 0) & (r1 < R) & (c1 >= 0) & (c1 < C) & ~B
        to = clip(r1, c1)
        ok &= ~B[to]
        if LENGTH[h] > 2:                           # a knight's leg: between p (straight on) and q (the diagonal)
            sx, sy = (dx > 0) - (dx < 0), (dy > 0) - (dy < 0)
            pc = clip(rr + (sy if abs(dy) == 2 else 0), cc + (sx if abs(dx) == 2 else 0))
            qc = clip(rr + sy, cc + sx)
            ok &= ~B[pc] & ~B[qc]
            mid, surf = (H[pc] + H[qc]) / 2.0, (S[pc] + S[qc]) / 2.0
            run = LENGTH[h] / 2.0
            a, b = half(run, H, mid, surf), half(run, mid, H[to], S[to])
            gx = ((H[to] - H) + (H[pc] - H[qc])) / 2.0   # the least-squares plane: per cell the long way, and across it
            gy = H[qc] - H[pc]
            sl = np.abs(2.0 * gy - gx) / LENGTH[h]
        else:
            run = LENGTH[h]
            if dx and dy:
                p, q = clip(rr + dy, cc), clip(rr, cc + dx)
                ok &= ~B[p] & ~B[q]
                sl = np.abs(H[p] - H[q]) / run
            else:
                sl = np.maximum(across(rr, cc, dy, dx), across(*to, dy, dx))
            a = b = half(run, H, H[to], S[to]) / 2.0
        ok &= np.isfinite(a) & np.isfinite(b)
        first[h], second[h], side[h] = (np.where(ok, q, np.inf) for q in (a, b, sl))
    return Legs(first, second, side)


def side_factor(s, p=LIMITS):
    """How much of his speed a side slope leaves him (over the most he may cross: what its edge leaves)."""
    cut = (1.0 - p["side_speed"]) * (s - p["side_full"]) / (p["side_most"] - p["side_full"])
    return np.where(s <= p["side_full"], 1.0, np.where(s <= p["side_most"], 1.0 - cut, p["side_speed"]))


def corner(a: int, b: int, short: float, v0: float, v1: float, p=LIMITS):
    """A corner from heading a to b between legs driven at v0 and v1, the shorter `short` metres long.
    Returns (seconds it adds, the arc's radius or 0 if he stops and turns on the spot, his speed on the arc)."""
    if a == b:
        return 0.0, 0.0, 0.0
    angle = abs(TURN[a][b]) * TWO_PI
    stop = angle / p["turn"] + (v0 + v1) / (2.0 * p["drive_accel"])
    ht = HALF_TAN[a][b]
    if ht == math.inf:
        return stop, 0.0, 0.0
    half = short / 2.0
    rad = half / ht
    v = min(min(v0, v1) / (1.0 + p["half_gauge"] / rad), p["turn"] * rad)
    arc = rad * angle / v - (half / v0 + half / v1)
    return (arc, rad, v) if arc <= stop else (stop, 0.0, 0.0)


# ---------------------------------------------------------------- Bruce: the search
@dataclass
class Drive:
    """A ground route: where it starts, the heading of each leg, and the drive worked out from them."""
    found: bool
    start: tuple
    legs: list                     # headings
    cost: float = math.inf         # what the search minimised (seconds, without pulling away and braking at the ends)
    time: float = math.inf         # what it takes to drive
    steep: int = 0                 # legs with a side slope over the most
    nodes: int = 0
    runtime_ms: float = 0.0
    parts: list = field(default_factory=list, repr=False)

    @property
    def cells(self):
        out = [self.start]
        for h in self.legs:
            out.append((out[-1][0] + HEADINGS[h][1], out[-1][1] + HEADINGS[h][0]))
        return out


def plan_drive(t: Terrain, start, goal, legs: Legs | None = None, guided: bool = True, p=LIMITS) -> Drive:
    """Bruce's quickest route within his limits. guided=False searches without the straight-line estimate."""
    t0 = time.perf_counter()
    legs = make_legs(t) if legs is None else legs
    R, C = t.rows, t.cols
    f = side_factor(legs.side, p)
    A, B = legs.first / f, legs.second / f
    fine = (legs.side <= p["side_most"]) & np.isfinite(A)
    A, B, fine, edge = A.tolist(), B.tolist(), fine.tolist(), np.isfinite(A).tolist()
    (sr, sc), (gr, gc) = start, goal
    est = (lambda r, c: math.sqrt((r - gr) * (r - gr) + (c - gc) * (c - gc)) / p["drive"]) if guided else (lambda r, c: 0.0)
    s = (sr * C + sc) * 17 + 16                     # 16: no heading yet
    gs, came, done = {s: 0.0}, {s: -1}, set()
    heap, tie, nodes, end = [(est(sr, sc), 0, s)], 1, 0, -1
    while heap:
        _, _, v = heapq.heappop(heap)
        if v in done:
            continue
        done.add(v)
        nodes += 1
        cell, h0 = divmod(v, 17)
        r, c = divmod(cell, C)
        if r == gr and c == gc:
            end = v
            break
        if h0 < 16:                                 # the end of the leg he came in on: its second half's speed
            (dx, dy), l0 = HEADINGS[h0], LENGTH[h0]
            v0 = l0 / 2.0 / B[h0][r - dy][c - dx]
        for h in range(16):
            if not edge[h][r][c]:
                continue
            dx, dy = HEADINGS[h]
            r1, c1 = r + dy, c + dx
            if not (fine[h][r][c] or h0 == 16 or (r1 == gr and c1 == gc)):
                continue
            a = A[h][r][c]
            step = a + B[h][r][c]
            if h0 < 16:
                step += corner(h0, h, min(l0, LENGTH[h]), v0, LENGTH[h] / 2.0 / a, p)[0]
            ng, u = gs[v] + step, (r1 * C + c1) * 17 + h
            if u not in gs or ng < gs[u]:
                gs[u], came[u] = ng, v
                done.discard(u)
                heapq.heappush(heap, (ng + est(r1, c1), tie, u))
                tie += 1
    if end < 0:
        return Drive(False, tuple(start), [], nodes=nodes, runtime_ms=(time.perf_counter() - t0) * 1e3)
    hs, v = [], end
    while v != s:
        hs.append(v % 17)
        v = came[v]
    out = drive_legs(t, start, hs[::-1], legs, p)
    out.cost, out.nodes, out.runtime_ms = gs[end], nodes, (time.perf_counter() - t0) * 1e3
    return out


def driven(t: Terrain, path, legs: Legs | None = None, p=LIMITS) -> Drive:
    """One of today's ground routes (its cells) driven within the limits. Where it crosses a side slope steeper than he
    may, it counts at a quarter of his speed (`steep` says how many legs do)."""
    hs = [HEADINGS.index((b[1] - a[1], b[0] - a[0])) for a, b in zip(path, path[1:])]
    return drive_legs(t, path[0], hs, legs, p)


def drive_legs(t: Terrain, start, hs, legs: Legs | None = None, p=LIMITS) -> Drive:
    """The quickest drive along legs with these headings: corners rounded into half the shorter leg, or a stop and a turn
    on the spot, then the speeds. A part is [length, speed limit, x, y, heading (turns), bend (turns, signed),
    speed in, speed out, seconds]; a part of no length is a turn on the spot. The limits are constant along each part,
    so with one pass forward and one back over the parts the speeds are exact."""
    legs = make_legs(t) if legs is None else legs
    a, w = p["drive_accel"], p["turn"]
    (r, c), info = start, []
    for h in hs:
        s = float(legs.side[h, r, c])
        f = float(side_factor(s, p))
        half = LENGTH[h] / 2.0
        info.append((h, r, c, half / (float(legs.first[h, r, c]) / f), half / (float(legs.second[h, r, c]) / f), s))
        r, c = r + HEADINGS[h][1], c + HEADINGS[h][0]
    parts, cut = [], 0.0                            # cut: how much of this leg the corner behind it used
    for i, (h, r, c, va, vb, _) in enumerate(info):
        ux, uy, half = HEADINGS[h][0] / LENGTH[h], HEADINGS[h][1] / LENGTH[h], LENGTH[h] / 2.0
        rad = nxt = 0.0
        if i + 1 < len(info) and info[i + 1][0] != h:
            h1, short = info[i + 1][0], min(LENGTH[h], LENGTH[info[i + 1][0]])
            _, rad, v = corner(h, h1, short, vb, info[i + 1][3], p)
            nxt = short / 2.0 if rad else 0.0
        if half - cut > 1e-12:
            parts.append([half - cut, va, c + ux * cut, r + uy * cut, TURNS[h], 0.0])
        if half - nxt > 1e-12:
            parts.append([half - nxt, vb, c + ux * half, r + uy * half, TURNS[h], 0.0])
        if i + 1 < len(info) and info[i + 1][0] != h:
            turn, x, y = TURN[h][h1], c + ux * (2.0 * half - nxt), r + uy * (2.0 * half - nxt)
            parts.append([rad * abs(turn) * TWO_PI, v if rad else 0.0, x, y, TURNS[h], turn])
        cut = nxt
    n = len(parts)
    node = [0.0] * (n + 1)
    for i in range(1, n):
        node[i] = min(parts[i - 1][1], parts[i][1])
    for i in range(n):
        node[i + 1] = min(node[i + 1], math.sqrt(node[i] * node[i] + 2.0 * a * parts[i][0]))
    for i in range(n - 1, -1, -1):
        node[i] = min(node[i], math.sqrt(node[i + 1] * node[i + 1] + 2.0 * a * parts[i][0]))
    total = 0.0
    for i, q in enumerate(parts):
        v0, v1 = node[i], node[i + 1]
        if q[0]:
            top = max(v0, v1, min(q[1], math.sqrt((v0 * v0 + v1 * v1) / 2.0 + a * q[0])))
            secs = (top - v0) / a + (top - v1) / a + max(0.0, q[0] - (2.0 * top * top - v0 * v0 - v1 * v1) / (2.0 * a)) / top
        else:
            secs = abs(q[5]) * TWO_PI / w
        q += [v0, v1, secs]
        total += secs
    out = Drive(True, tuple(start), list(hs), time=total, parts=parts)
    out.steep = sum(q[5] > p["side_most"] for q in info)
    return out


def drive_track(d: Drive, dt: float = 0.1, at=None, p=LIMITS) -> np.ndarray:
    """Rows of (x, y, heading in turns, speed, turning rate in turns a second) every dt seconds, or at the times `at`."""
    a, ends = p["drive_accel"], np.cumsum([q[8] for q in d.parts])
    ts = np.minimum(np.arange(int(math.ceil(d.time / dt - 1e-9)) + 1) * dt, d.time) if at is None else np.asarray(at, float)
    out = np.empty((len(ts), 5))
    for i, tt in enumerate(ts):
        j = min(int(np.searchsorted(ends, tt, side="right")), len(d.parts) - 1)
        ln, cap, x, y, head, bend, v0, v1, secs = d.parts[j]
        t = min(max(tt - (ends[j] - secs), 0.0), secs)
        if not ln:
            out[i] = x, y, head + bend * t / secs, 0.0, bend / secs
            continue
        top = max(v0, v1, min(cap, math.sqrt((v0 * v0 + v1 * v1) / 2.0 + a * ln)))
        up, down = (top - v0) / a, (top - v1) / a
        if t < up:
            s, v = v0 * t + a * t * t / 2.0, v0 + a * t
        elif secs - t < down:
            q = secs - t
            s, v = ln - v1 * q - a * q * q / 2.0, v1 + a * q
        else:
            s, v = v0 * up + a * up * up / 2.0 + top * (t - up), top
        sn, cs = (float(q) for q in sincos_turns(np.float64(head)))
        if bend:
            rad, sg = ln / (abs(bend) * TWO_PI), 1.0 if bend > 0 else -1.0
            sp, cp = (float(q) for q in sincos_turns(np.float64(abs(bend) * s / ln)))
            along, off = rad * sp, sg * rad * (1.0 - cp)
            out[i] = x + cs * along - sn * off, y + sn * along + cs * off, head + bend * s / ln, v, bend * v / ln
        else:
            out[i] = x + cs * s, y + sn * s, head, v, 0.0
    return out


# ---------------------------------------------------------------- one trip, both ways, drawn
def pull(tr: Track, at: np.ndarray, w: float = 0.25) -> np.ndarray:
    """The sideways acceleration a plan asks for at the times `at`, as the motion layer reads it off the plan
    (dynamics.js: a central difference over `w` seconds each way)."""
    p = lambda q: np.stack([np.interp(q, tr.t, tr.pos[:, i]) for i in range(2)], 1)
    a = (p(at + w) - 2.0 * p(at) + p(at - w)) / (w * w)
    return np.sqrt((a * a).sum(1))


def as_claimed(air: Airspace, voxels) -> Track:
    """Today's flight as its planner has it: straight between voxel centres, at full speed round every corner."""
    from .nav import plan_of
    pos, total = plan_of(air, voxels, 0.01)
    t = np.minimum(np.arange(len(pos)) * 0.01, total)
    zero = np.zeros_like(pos)
    return Track(t, pos, zero, zero, total)


def plot_routes(theme: str, number: int, path, seed: int = 3, stealth: bool = True) -> dict:
    """A preset's flight as planned today and with the limits: from above, and the sideways pull each asks for."""
    from matplotlib.colors import LightSource, ListedColormap

    from .airspace import fly, make_airspace
    from .nav import ground_of
    from .radar import BG, DIM, INK, _ax, _style
    from .terrain import ROCK, TREE, WATER, preset_routes, solvable_map
    plt = _style()
    t = solvable_map(theme, seed=seed)
    pr = preset_routes(t)[number - 1]
    a, b, air, g = pr["start"], pr["goal"], make_airspace(t), ground_of(t)
    old = fly(air, a, b, stealth)
    claim, real = as_claimed(air, old.voxels), flown(air, old.voxels)
    fl = plan_flight(air, a, b, stealth)
    new = track(air, fl, 0.01)
    OLD, NEW = "#ff9d5c", "#5cc8ff"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14.5, 7.0), dpi=130, facecolor=BG, width_ratios=(1, 1.15))
    _ax(ax, f"The {theme}'s path {number} from above")
    ax.grid(False)
    ext = (-0.5, g.cols - 0.5, g.rows - 0.5, -0.5)
    ax.imshow(LightSource(315, 40).hillshade(g.surf, vert_exag=1.5), cmap="gray", vmin=-0.4, vmax=1.7, extent=ext)
    for kind, colour, alpha in ((WATER, "#17405e", 0.75), (TREE, "#2f6b45", 0.6), (ROCK, "#8a8f96", 0.5)):
        ax.imshow(np.where(g.cover == kind, 1.0, np.nan), cmap=ListedColormap([colour]), alpha=alpha, extent=ext)
    ax.plot(claim.pos[:, 0], claim.pos[:, 1], color=OLD, lw=2.0, label="today's route")
    ax.plot(new.pos[:, 0], new.pos[:, 1], color=NEW, lw=2.0, label="planned with the limits")
    ax.scatter([a[1]], [a[0]], marker="^", s=60, color=INK, zorder=6, label="take-off")
    ax.scatter([b[1]], [b[0]], marker="o", s=45, color=INK, zorder=6, label="landing")
    ax.set_xlabel("metres")
    _ax(bx, "The sideways pull each plan asks for")
    out = {}
    for tr, colour, name in ((claim, OLD, "today's route"), (new, NEW, "planned with the limits")):
        at = np.arange(0.0, tr.time, 0.02)
        q = pull(tr, at)
        bx.plot(at, q, color=colour, lw=1.4, label=f"{name}: up to {q.max():.1f} m/s²")
        out[name] = float(q.max())
    bx.axhline(LIMITS["accel"], color=INK, lw=1.2, ls=(0, (4, 3)), label="the limit, 4 m/s²")
    bx.set_xlabel("seconds")
    bx.set_ylabel("m/s²")
    bx.set_ylim(0, None)
    bx.set_xlim(0, None)
    for q in (ax, bx):
        leg = q.legend(loc="best", facecolor=BG, edgecolor="#2a323b", fontsize=9, framealpha=0.85)
        for w in leg.get_texts():
            w.set_color(INK)
    hid = {k: sight(air, q) for k, q in (("flown", real), ("planned", track(air, fl)))}
    fig.text(0.01, 0.012, f"On paper today's route takes {claim.time:.1f} s; flown within the limits, {real.time:.1f} s, "
             f"{hid['flown']:.1f} s of it in a tower's sight. The one planned with them takes {new.time:.1f} s, "
             f"{hid['planned']:.1f} s of it in sight.", color=DIM, fontsize=10)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return dict(claim=claim.time, flown=real.time, planned=new.time, berth=fl.berth, pull=out, seen=hid)


# ---------------------------------------------------------------- the C++ core's table, and the digest
def moves_text() -> str:
    """The standard moves as the C++ core includes them (cpp/src/limits_moves.inc)."""
    rows = ["{" + ",".join(str(v) for v in q) + "}," for q in make_moves().rows.tolist()]
    return ("// The drone's moves for the default limits, worked out by robotnav/limits.py (python main.py limits moves):\n"
            "// from, to (motions), levels, cells along x and y, hundredths of a second.\n"
            + "\n".join("".join(rows[i:i + 7]) for i in range(0, len(rows), 7)) + "\n")


def digest_text(t: Terrain, presets, theme: str, flights=(2, 19), paths=None, find=search) -> str:
    """robotnav limits-digest on one map, from the reference: the same routes, times and tracks, to the last bit. paths: only
    these presets' lines."""
    from dataclasses import replace

    from .airspace import fly, make_airspace
    from .algorithms import astar
    from .radar import _bits, _fnv
    air, legs, top = make_airspace(t), make_legs(t), ground_top(t)
    out = [f"limits {theme} legs {_fnv(legs.first)} {_fnv(legs.second)} {_fnv(legs.side)}"]
    for k, pr in enumerate(presets):
        if paths is not None and k not in paths:
            continue
        a, b = tuple(pr["start"]), tuple(pr["goal"])
        d, o = plan_drive(t, a, b, legs), driven(t, astar(replace(t, start=a, goal=b, checkpoints=[])).path, legs)
        path = f"limits {theme} path {k + 1}"
        out.append(f"{path} drive legs {len(d.legs)} {_fnv(np.array(d.legs))} cost {_bits(d.cost)} time {_bits(d.time)} "
                   f"nodes {d.nodes} track {_fnv(drive_track(d))}")
        out.append(f"{path} driven steep {o.steep} time {_bits(o.time)} track {_fnv(drive_track(o))}")
        for stealth in (True, False):
            w = flown(air, fly(air, a, b, stealth).voxels)
            name = f"{path} {'stealth' if stealth else 'direct'}"
            out.append(f"{name} flown time {_bits(w.time)} sight {_bits(sight(air, w, top))} track {_fnv(w.pos)}")
            if k in flights:
                f = plan_flight(air, a, b, stealth, find=find)
                tr = track(air, f)
                out.append(f"{name} moves {len(f.moves)} {_fnv(np.array(f.moves))} berth {_bits(f.berth)} cost {_bits(f.cost)} "
                           f"time {_bits(f.time)} seen {_bits(f.seen)} nodes {f.nodes} sight {_bits(sight(air, tr, top))} track {_fnv(tr.pos)}")
    return "\n".join(out) + "\n"
