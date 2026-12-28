"""Motion limits (robotnav/limits.py): the moves, the searches and the speeds, held to the limits they are made for."""
import json
import math
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from robotnav import airspace as A
from robotnav import cpp
from robotnav import limits as L
from robotnav.mapfile import read_map
from robotnav.terrain import NONE, THEMES, Terrain, make_map

ROOT = Path(__file__).resolve().parents[1]
P = L.LIMITS
needs_cpp = pytest.mark.skipif(not cpp.available(), reason=cpp.HOW_TO_BUILD)


# ---------------------------------------------------------------- helpers
def field(rows, cols, start, goal, height=None):
    h = np.zeros((rows, cols)) if height is None else np.asarray(height, float)
    none = np.full((rows, cols), NONE, np.int8)
    return Terrain(blocked=none != NONE, start=start, goal=goal, diagonal=True, height=h, surface=none.copy(), obstacle=none)


@lru_cache(maxsize=None)
def course(theme):
    t, presets = read_map(ROOT / "maps" / f"{theme}.map")
    return t, A.make_airspace(t), [(tuple(p["start"]), tuple(p["goal"])) for p in presets], L.make_legs(t)


@lru_cache(maxsize=None)
def small(theme):
    """A small map with two towers, and two open cells near opposite corners."""
    t = make_map(theme, size=28, seed=5)
    open_ = [tuple(int(v) for v in q) for q in np.argwhere(~t.blocked)]
    a = min(open_, key=lambda q: abs(q[0] - 23) + abs(q[1] - 5))
    b = min(open_, key=lambda q: abs(q[0] - 5) + abs(q[1] - 22))
    return t, A.make_airspace(t, towers=A.place_towers(t, 2, 8.0)), a, b


@lru_cache(maxsize=None)
def cpp_air(theme):
    return cpp.make_airspace(course(theme)[0])


def preset_flight(theme, number, stealth):
    """A preset's flight, on the C++ core if it is built (the tests at the end hold the two equal)."""
    _, air, trips, _ = course(theme)
    if cpp.available():
        return L.plan_flight(cpp_air(theme), *trips[number], stealth, find=cpp.limits_search)
    return L.plan_flight(air, *trips[number], stealth)


# ---------------------------------------------------------------- the moves
def test_every_move_keeps_the_limits_every_millisecond_and_ends_where_it_says():
    mv = L.make_moves()
    speed = np.sqrt((mv.vel ** 2).sum(axis=1))
    for a, b, dk, dx, dy, n in mv.rows.tolist():
        T, v0, v1 = n / 100, mv.vel[a], mv.vel[b]
        t = np.arange(n * 10 + 1) / 1000
        ax0, ay0, ax1, ay1 = L.ends_accel(dx, dy, v0, v1, T)
        ax, ay = ax0 + (ax1 - ax0) * t / T, ay0 + (ay1 - ay0) * t / T
        vx, vy = v0[0] + ax0 * t + (ax1 - ax0) * t * t / (2 * T), v0[1] + ay0 * t + (ay1 - ay0) * t * t / (2 * T)
        cap = P["speed"] if max(speed[a], speed[b]) > 3 else P["slow"]
        assert np.hypot(ax, ay).max() <= P["accel"] + 1e-6
        assert np.hypot(vx, vy).max() <= 1.01 * cap + 1e-9
        assert (vx[-1], vy[-1]) == pytest.approx(tuple(v1), abs=1e-9)
        end = (v0[0] * T + ax0 * T * T / 2 + (ax1 - ax0) * T * T / 6, v0[1] * T + ay0 * T * T / 2 + (ay1 - ay0) * T * T / 6)
        assert end == pytest.approx((dx, dy), abs=1e-9)
        h, vz = L.rise(t, T, dk, mv.climb)
        assert abs(h[0]) < 1e-9 and h[-1] == pytest.approx(3.0 * dk, abs=1e-9)
        assert np.abs(vz).max() <= P["climb"] + 1e-9 and np.abs(np.diff(vz)).max() <= P["climb_accel"] * 1e-3 + 1e-9
        assert not dk or n >= 200


def test_the_moves_are_the_same_turned_and_mirrored():
    rows = {tuple(q) for q in L.make_moves().rows.tolist()}
    turn = lambda m: m and (m - 1) // 16 * 16 + ((m - 1) % 16 + 4) % 16 + 1
    flip = lambda m: m and (m - 1) // 16 * 16 + -(m - 1) % 16 + 1
    assert rows == {(turn(a), turn(b), dk, -dy, dx, n) for a, b, dk, dx, dy, n in rows}
    assert rows == {(flip(a), flip(b), dk, dx, -dy, n) for a, b, dk, dx, dy, n in rows}
    assert rows == {(a, b, -dk, dx, dy, n) for a, b, dk, dx, dy, n in rows}


# ---------------------------------------------------------------- whole flights
@pytest.mark.parametrize("theme,number,stealth", [("grassland", 3, False), ("desert", 7, False), ("island", 1, False), ("island", 16, False),
                                                   *([("grassland", 9, True), ("desert", 10, True), ("island", 19, True)] if cpp.available() else [])])
def test_a_flight_keeps_every_limit_and_its_berth(theme, number, stealth):
    t, air, trips, _ = course(theme)
    a, b = trips[number]
    fl = preset_flight(theme, number, stealth)
    assert fl.found and fl.berth == 2.5
    tr = L.track(air, fl, 0.01)
    assert np.sqrt((tr.vel[:, :2] ** 2).sum(1)).max() <= 1.01 * P["speed"] + 1e-9
    assert np.sqrt((tr.acc[:, :2] ** 2).sum(1)).max() <= P["accel"] + 1e-6
    assert np.abs(tr.vel[:, 2]).max() <= P["climb"] + 1e-9 and np.abs(tr.acc[:, 2]).max() <= P["climb_accel"] + 1e-9
    # continuous across the joins: every step is the mean velocity's, every change of velocity within the acceleration
    d = np.diff(tr.t)[:, None]
    assert np.abs(np.diff(tr.pos, axis=0) - (tr.vel[1:] + tr.vel[:-1]) / 2 * d).max() < 1e-3
    assert np.abs(np.diff(tr.vel, axis=0)).max() <= P["accel"] * 0.01 + 1e-6
    assert tuple(tr.pos[0, 1::-1]) == a and tuple(tr.pos[-1, 1::-1]) == b
    assert np.abs(tr.vel[[0, -1]]).max() < 1e-9
    top = A.ground_top(t)
    for x, y, h in tr.pos.tolist():
        r, c = math.floor(y + 0.5), math.floor(x + 0.5)
        at_pad = min(math.dist((r, c), q) for q in (a, b)) <= 2.5
        assert h >= top[r, c] + 2.0 - 1e-9
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                if not at_pad and dr * dr + dc * dc <= 6.25:
                    assert 0 <= r + dr < t.rows and 0 <= c + dc < t.cols
                    # (checked every 0.02 s: between two checks a climb is at most 0.06 m lower over a new cell)
                    assert h >= top[r + dr, c + dc] + 2.0 - 0.06


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("stealth", [True, False])
def test_the_estimate_does_not_cost_the_drone_its_best_route(theme, stealth):
    t, air, a, b = small(theme)
    one, all_ = (L.search(air, a, b, stealth, 1.0, guided=g) for g in (True, False))
    assert one.found and one.cost == all_.cost and one.nodes < all_.nodes


def test_over_flat_ground_a_flight_is_as_quick_as_it_could_be():
    for d in (10, 21, 40, 60):
        t = field(12, 70, (6, 4), (6, 4 + d))
        fl = L.search(A.make_airspace(t, towers=[]), t.start, t.goal, False)
        assert d / 5 + 1.25 - 1e-9 <= fl.time <= d / 5 + 1.25 + 0.35, d


def test_with_its_berth_the_drone_takes_the_wide_gap():
    h = np.zeros((40, 24))
    h[:, 12] = 60.0                                  # a wall higher than every level, with two gaps
    h[8:11, 12] = 0.0
    h[25:32, 12] = 0.0
    t = field(40, 24, (9, 4), (9, 20), h)
    air = A.make_airspace(t, towers=[])
    through = {}
    for berth in (2.5, 0.0):
        fl = L.search(air, t.start, t.goal, False, berth)
        pos = L.track(air, fl, 0.01).pos
        through[berth] = pos[np.abs(pos[:, 0] - 12).argmin(), 1]
    assert 25 <= through[2.5] <= 31 and 8 <= through[0.0] <= 10


# ---------------------------------------------------------------- Bruce
def test_on_flat_ground_bruce_drives_a_line_in_its_length_and_a_second():
    for h, (dx, dy) in enumerate(L.HEADINGS):
        t = field(41, 41, (20, 20), (20 + 9 * dy, 20 + 9 * dx))
        d = L.plan_drive(t, t.start, t.goal)
        assert set(d.legs) == {h} and d.time == pytest.approx(9 * L.LENGTH[h] + 1.0, abs=1e-9)


@pytest.mark.parametrize("theme", THEMES)
def test_the_estimate_does_not_cost_bruce_his_best_route(theme):
    t, _, trips, legs = course(theme)
    for a, b in trips[::10]:
        one, all_ = (L.plan_drive(t, a, b, legs, guided=g) for g in (True, False))
        assert one.cost == all_.cost and one.nodes < all_.nodes


@pytest.mark.parametrize("theme", THEMES)
def test_a_drive_keeps_every_limit(theme):
    t, _, trips, legs = course(theme)
    for a, b in trips[::4]:
        d = L.plan_drive(t, a, b, legs)
        cells = d.cells
        assert cells[0] == a and cells[-1] == b and not any(t.blocked[c] for c in cells)
        side = [legs.side[h, r, c] for h, (r, c) in zip(d.legs, cells)]
        assert max(side[1:-1]) <= 1.0                # (the first and the last leg may be steeper)
        q = L.drive_track(d, 0.005)
        step = np.diff(np.minimum(np.arange(len(q)) * 0.005, d.time))
        assert q[:, 3].max() <= 1.0 + 1e-9 and np.abs(q[:, 4]).max() <= 0.125 + 1e-9       # 45 degrees a second
        assert np.abs(np.diff(q[:, 3])).max() <= 0.005 + 1e-9                             # 1 m/s^2
        gone = np.sqrt((np.diff(q[:, :2], axis=0) ** 2).sum(1))
        assert np.abs(gone - (q[1:, 3] + q[:-1, 3]) / 2 * step).max() < 1e-4              # no jumps
        turned = np.abs((np.diff(q[:, 2]) + 0.5) % 1.0 - 0.5)
        assert (turned <= 0.125 * step + 1e-9).all()
        outer = q[:, 3] + np.abs(q[:, 4]) * L.TWO_PI * P["half_gauge"]
        assert outer[q[:, 3] > 0].max() <= 1.0 + 1e-9                                     # his outer track
        assert tuple(np.round(q[-1, 1::-1], 9)) == b and q[-1, 3] == pytest.approx(0, abs=1e-9)


def test_todays_routes_take_bruce_longer_than_they_say():
    from dataclasses import replace

    from robotnav.algorithms import astar
    t, _, trips, legs = course("desert")
    for a, b in trips[::5]:
        old = astar(replace(t, start=a, goal=b, checkpoints=[]))
        real = L.driven(t, old.path, legs)
        assert real.time > old.cost and L.plan_drive(t, a, b, legs).time < real.time


def test_a_side_slope_slows_bruce_and_turns_him_away():
    assert L.side_factor(np.array([0.0, 0.6, 0.8, 1.0])) == pytest.approx([1.0, 1.0, 0.625, 0.25])
    rr, cc = np.mgrid[0:21, 0:41]
    h = np.zeros((21, 41))
    h[8:13] = 1.2 * np.arange(5)[:, None]            # a bank across his way, 120% steep
    h[13:] = 4.8
    t = field(21, 41, (10, 4), (10, 36), h)
    legs = L.make_legs(t)
    assert legs.side[0, 10, 20] == pytest.approx(1.2)
    d = L.driven(t, [(10, c) for c in range(4, 37)], legs)
    assert d.steep == 32 and d.time > 4 * 31
    assert not L.plan_drive(t, t.start, t.goal, legs).found   # (too steep to climb off as well, so there is no way)


# ---------------------------------------------------------------- today's flights, flown
def test_a_flown_route_keeps_the_limits_too():
    t, air, trips, _ = course("island")
    old = A.fly(air, *trips[19])
    tr = L.flown(air, old.voxels, 0.02)
    v = np.sqrt((tr.vel[:, :2] ** 2).sum(1))
    acc = np.sqrt((np.diff(tr.vel, axis=0)[:-1] ** 2).sum(1)) / 0.02
    assert v.max() <= P["speed"] + 1e-6 and np.abs(tr.vel[:, 2]).max() <= P["climb"] + 1e-6
    assert np.percentile(acc, 99) <= P["accel"] * 1.05 and tr.time > 1.3 * old.time


# ---------------------------------------------------------------- the study, and the page's physics
def test_the_settings_are_the_ones_the_study_chose():
    card = json.loads((ROOT / "robotnav" / "assets" / "limits.card.json").read_text())
    assert card["settings"] == {k: P[k] for k in ("berth", "keep_turn", "keep")}
    row = next(r for r in card["choice"]["berth"] if r["berth"] == P["berth"])
    assert row["flights"] == 2880 and all(v["body"] == v["tip"] == 0 for v in row["physics"].values())


@needs_cpp
@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_the_physics_flies_a_dozen_plans_and_touches_nothing():
    """Two preset paths a map, both kinds, in calm air and in a storm (the study flies them all, in all four weathers)."""
    from robotnav.limits_study import Course
    runs = []
    for theme in THEMES:
        t, _, trips, _ = course(theme)
        c = Course.__new__(Course)
        c.t, c.air, c.top = t, cpp_air(theme), A.ground_top(t)
        tracks = [L.track(c.air, preset_flight(theme, k, s)) for k in (9, 18) for s in (True, False)]
        runs += c.physics([c.as_flown(q.pos, q.time) for q in tracks], ("calm", "storm"))
    assert len(runs) == 12
    for w, most in ((0, 0.1), (1, 0.3)):
        assert np.mean([r[w]["rms"] for r in runs]) < most
        assert all(r[w]["landed"] and not r[w]["body"] and not r[w]["tip"] for r in runs)


# ---------------------------------------------------------------- the C++ core and WebAssembly, to the last bit
FLIGHT_FIELDS = ("start", "moves", "found", "cost", "time", "seen", "berth", "nodes")


def same_flight(a, b):
    return all(getattr(a, f) == getattr(b, f) for f in FLIGHT_FIELDS)


def test_the_core_carries_the_moves_the_reference_works_out():
    assert (ROOT / "cpp" / "src" / "limits_moves.inc").read_text() == L.moves_text()


@needs_cpp
def test_the_core_has_the_same_settings_and_checks_the_same_cells():
    lm, mv = cpp.core().limits, L.make_moves()
    assert all(v == L.LIMITS[k] for k, v in lm.defaults().items())
    kept = lm.standard_moves()
    under, near = L.prints(mv)
    assert np.array_equal(kept.rows, mv.rows) and np.array_equal(kept.vel, mv.vel)
    assert [[tuple(q) for q in u] for u in kept.under] == [[tuple(q) for q in u] for u in under]
    assert [[tuple(q) for q in u] for u in kept.near] == [[tuple(q) for q in u] for u in near]


@needs_cpp
@pytest.mark.parametrize("theme", THEMES)
def test_the_core_finds_the_same_flights(theme):
    t, air, a, b = small(theme)
    fast = cpp.make_airspace(t, towers=air.towers)
    other = L.make_moves(accel=3.0)                  # (the study's other tables go over too)
    for stealth in (True, False):
        for berth, mv, guided in ((2.5, None, True), (1.0, other, stealth)):
            assert same_flight(L.search(air, a, b, stealth, berth, mv, guided), cpp.limits_search(fast, a, b, stealth, berth, mv, guided))
    runs = [cpp.limits_flights(fast, [(a, b, True), (b, a, False)] * 4, threads=n) for n in (1, 4)]
    assert all(same_flight(p, q) for p, q in zip(*runs))


@needs_cpp
def test_the_core_says_when_there_is_no_way():
    h = np.zeros((20, 24))
    h[:, 12] = 60.0
    t = field(20, 24, (9, 4), (9, 20), h)
    one = L.plan_flight(A.make_airspace(t, towers=[]), t.start, t.goal)
    two = L.plan_flight(cpp.make_airspace(t, towers=[]), t.start, t.goal, find=cpp.limits_search)
    assert not one.found and same_flight(one, two)


@needs_cpp
def test_the_core_finds_the_same_flight_on_a_whole_map():
    t, air, trips, _ = course("island")
    assert same_flight(L.plan_flight(air, *trips[1], False), preset_flight("island", 1, False))


@pytest.mark.parametrize("theme", THEMES)
def test_the_reference_gives_the_kept_limits_digest(theme):
    """cpp/tests/limits.digest, which the native (ctest) and WebAssembly (cpp/wasm/test.mjs) builds print: the legs, and
    three paths' drives, flown routes and planned flights, whose searches (a minute here) are left to the C++ core."""
    t, presets = read_map(ROOT / "maps" / f"{theme}.map")
    paths = (2, 11, 19)
    heads = tuple([f"limits {theme} legs "] + [f"limits {theme} path {k + 1} " for k in paths])
    want = [q for q in (ROOT / "cpp" / "tests" / "limits.digest").read_text().splitlines() if q.startswith(heads)]
    if cpp.available():
        got = L.digest_text(t, presets, theme, paths=paths, find=lambda air, *q: cpp.limits_search(cpp_air(theme), *q))
    else:
        got = L.digest_text(t, presets, theme, flights=(), paths=paths)
        want = [q for q in want if " moves " not in q]
    assert got.splitlines() == want


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_the_webassembly_build_plans_the_same_routes():
    out = subprocess.run(["node", str(ROOT / "cpp" / "wasm" / "test.mjs")], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "ok   the routes within the limits on the three maps are cpp/tests/limits.digest" in out.stdout
