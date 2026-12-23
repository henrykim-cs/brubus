"""Flying without GPS (robotnav/nav.py): the drift, the filters, the alarm and the wider berth."""
import json
import math
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from robotnav import airspace as A
from robotnav import cpp, nav
from robotnav.mapfile import read_map
from robotnav.radar import look_seed
from robotnav.terrain import NONE, SHORTEST_TIE, TREE, WATER, preset_routes, solvable_map
from robotnav.tracking import VALIDATION_MAPS

ROOT = Path(__file__).resolve().parents[1]
needs_cpp = pytest.mark.skipif(not cpp.available(), reason=cpp.HOW_TO_BUILD)
THEMES = [m[0] for m in VALIDATION_MAPS]


# ---------------------------------------------------------------- helpers
def flat_ground(rows, cols, surf=None, cover=NONE):
    surf = np.zeros((rows, cols)) if surf is None else np.asarray(surf, float)
    return nav.Ground(rows, cols, surf, surf.copy(), np.full((rows, cols), cover))


def straight(seconds, x0=20.0, y0=20.0, vx=4.0, vy=3.0, h=30.0):
    n = int(round(seconds / 0.1))
    t = np.arange(n + 1) * 0.1
    return np.stack([x0 + vx * t, y0 + vy * t, np.full(n + 1, h)], axis=1), seconds


def there_and_back(seconds, side=60.0, speed=5.0, h=30.0):
    """Round a square, for long flights over a small map."""
    n = int(round(seconds / 0.1))
    out = []
    for i in range(n + 1):
        s = (i * 0.1 * speed) % (4 * side)
        k, q = divmod(s, side)
        out.append([(20 + q, 20.0), (20 + side, 20 + q), (20 + side - q, 20 + side), (20.0, 20 + side - q)][int(k)] + (h,))
    return np.array(out), seconds


@lru_cache(maxsize=None)
def course(theme):
    t = solvable_map(theme, seed=dict(VALIDATION_MAPS)[theme])
    return t, A.make_airspace(t), preset_routes(t)


@lru_cache(maxsize=None)
def cpp_air(theme):
    return cpp.make_airspace(course(theme)[0])


def plan_berth(theme, pads, margin):
    """The route with a wider berth, on the C++ core if it is built (the tests hold the two equal)."""
    e, air = (cpp, cpp_air(theme)) if cpp.available() else (nav, course(theme)[1])
    return (cpp.fly if e is cpp else A.fly)(e.wide_berth(air, pads, margin), *pads)


@lru_cache(maxsize=None)
def route(theme, k, margin=2):
    t, air, presets = course(theme)
    p = presets[k]
    fl = plan_berth(theme, [p["start"], p["goal"]], margin)
    return nav.plan_of(air, fl.voxels)


# ---------------------------------------------------------------- the inertial unit alone
def test_the_inertial_drift_is_the_formula():
    g = flat_ground(220, 260)
    plan, total = straight(30)
    n = 400
    runs = nav.flights(g, [(plan, total)], [0] * n, [nav.look_seed(5, k) for k in range(n)], ["inertial"] * n, land=False, stop=False)
    d = [(r.est - r.true)[[100, 200, 300], :2] for r in runs]
    rms = np.sqrt((np.array(d) ** 2).mean(axis=(0, 2)))                 # both axes, 800 draws each
    for t, got in zip((10.0, 20.0, 30.0), rms):
        want = math.sqrt(0.3 ** 2 + (0.05 * t) ** 2 + (0.01 * t * t) ** 2 + 0.01 ** 2 * t ** 3 / 3)
        assert got == pytest.approx(want, rel=0.10), t


# ---------------------------------------------------------------- the particle filter where the answer is known
def test_on_a_plain_slope_the_particles_give_the_kalman_filters_answer():
    """A tilted plane, an exact map and no wild readings: the problem is linear and Gaussian, so the Kalman filter is
    the exact answer, and the particles must land on it: the same errors and the same claimed ellipse. (The alarm is off: it leaves the
    linear answer on purpose, and with nothing wrong and no margin in the errors assumed, 20 squared surprises average
    over 1.5 one time in fourteen.)"""
    rr, cc = np.mgrid[0:140, 0:160]
    g = flat_ground(140, 160, 0.25 * cc + 0.1 * rr)
    plan, total = straight(20, h=80.0)
    exact = dict(map=0.0, map_assumed=0.0, outlier=0.0, alarm=1e9)
    out = {}
    for mode in ("laser", "laser-kf"):
        runs = nav.flights(g, [(plan, total)], [0] * 100, [nav.look_seed(6, k) for k in range(100)], [mode] * 100,
                           land=False, stop=False, **exact)
        off, cov = [r.off[50:] for r in runs], [r.cov[50:] for r in runs]
        out[mode] = math.sqrt(float((np.array(off) ** 2).mean())), np.array(cov).mean(axis=(0, 1))
    (e, c), (e0, c0) = out["laser"], out["laser-kf"]
    assert e == pytest.approx(e0, rel=0.05)
    axes = lambda q: np.sqrt(np.linalg.eigvalsh([[q[0], q[1]], [q[1], q[2]]]))
    assert axes(c) == pytest.approx(axes(c0), rel=0.05)


# ---------------------------------------------------------------- honest uncertainty
@pytest.mark.parametrize("theme", THEMES)
def test_the_truth_is_inside_r95_about_as_often_as_it_says(theme):
    g = nav.ground_of(course(theme)[0])
    which = [i for i in range(20) for _ in range(10)]
    runs = nav.flights(g, [route(theme, i) for i in range(20)], which, [nav.look_seed(7, k) for k in range(200)],
                       ["all"] * 200, stop=False)
    inside = [(r.off <= r.r95)[:r.route + 1].mean() for r in runs]
    assert 0.93 <= np.mean(inside) <= 0.99


def test_over_nothing_but_water_the_uncertainty_never_shrinks():
    g = flat_ground(100, 100, cover=WATER)
    plan, total = there_and_back(300)
    [r] = nav.flights(g, [(plan, total)], [0], [8], ["laser"], land=False, stop=False)
    for a in (r.true, r.est, r.cov, r.r95):
        assert np.isfinite(a).all()
    second = r.r95[::10]
    peak = np.maximum.accumulate(second)
    assert (second >= 0.93 * peak).all()                                # 1,000 particles place r95 to a few per cent
    assert second[-1] > 50


def test_one_crown_reading_hardly_moves_a_settled_estimate():
    rr, cc = np.mgrid[0:60, 0:60]
    g = flat_ground(60, 60, 2.0 * np.sin(cc / 5.0) + 2.0 * np.cos(rr / 4.0))
    g.cover[25:36, 25:36] = TREE
    flt = nav.ParticleFilter(g, g.surf, nav.NAV, 9, 30.0, 30.0, 0.3)
    flt.settle()
    x, y = flt.mx, flt.my
    ground = nav.height1(g.surf, 30.0, 30.0)
    assert flt.laser(20.0, 20.0 - ground - 4.0) == nav.R_CROWN
    flt.settle()
    assert math.hypot(flt.mx - x, flt.my - y) < 0.5


# ---------------------------------------------------------------- the alarm
def test_the_alarm_catches_a_drone_that_is_not_where_it_is_sure_it_is():
    false = caught = n = 0
    for theme in THEMES:
        g = nav.ground_of(course(theme)[0])
        plans, which, keys = [route(theme, i) for i in range(20)], [k % 20 for k in range(200)], [nav.look_seed(10, k) for k in range(200)]
        off = [(10 * math.cos(2 * math.pi * k / 200), 10 * math.sin(2 * math.pi * k / 200)) for k in range(200)]
        false += sum(bool(r.alarms) for r in nav.flights(g, plans, which, keys, ["all"] * 200, stop=False))
        caught += sum(bool(r.alarms) for r in nav.flights(g, plans, which, keys, ["all"] * 200, off=off, stop=False))
        n += 200
    assert false <= 0.01 * n
    assert caught >= 0.8 * n


# ---------------------------------------------------------------- the wider berth
@pytest.mark.parametrize("theme", THEMES)
def test_a_wide_berth_keeps_its_distance(theme):
    t, air, presets = course(theme)
    L, R, C = air.free.shape
    blocked = np.pad(~air.free, ((0, 0), (3, 3), (3, 3)), constant_values=True)
    for p in presets[::5]:
        pads = [p["start"], p["goal"]]
        for margin in (1, 2, 3):
            fl = plan_berth(theme, pads, margin)
            assert fl.found
            for v in fl.voxels:
                k, rem = divmod(v, R * C)
                r, c = divmod(rem, C)
                if min(math.dist((r, c), q) for q in pads) <= 2.5:
                    continue
                for dr in range(-3, 4):
                    for dc in range(-3, 4):
                        if math.hypot(dr, dc) <= margin:
                            assert not blocked[k, r + dr + 3, c + dc + 3]
        assert np.array_equal(nav.wide_berth(air, pads, 0).free, air.free)      # no margin: today's airspace, so today's route
    pads = [presets[0]["start"], presets[0]["goal"]]
    assert A.fly(nav.wide_berth(air, pads, 0), *pads).voxels == A.fly(air, *pads).voxels
    assert A.fly(nav.wide_berth(air, pads, 2), *pads).voxels == plan_berth(theme, pads, 2).voxels


# ---------------------------------------------------------------- the same flight every time
def test_the_same_key_gives_the_same_flight_and_sensors_do_not_disturb_each_other():
    g = nav.ground_of(course("island")[0])
    plan, total = route("island", 3)
    a, b = (nav.navigate(g, plan, total, 11, "all") for _ in range(2))
    for f in ("true", "est", "cov", "r95", "state", "reading", "ground", "onboard"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    other = nav.navigate(g, plan, total, 12, "all")
    assert not np.array_equal(a.true, other.true)
    # the first step is before any sensor has said anything: every setting starts the same distance off
    starts = {m: tuple(nav.navigate(g, plan, total, 11, m).true[0]) for m in nav.MODES}
    assert len(set(starts.values())) == 1


# ---------------------------------------------------------------- three engines, one flight
@needs_cpp
def test_the_core_has_the_references_settings():
    assert cpp.core().nav.defaults() == nav.flat_settings(nav.NAV)


def test_the_reference_gives_the_kept_digest():
    """cpp/tests/nav.digest: six ways of flying two paths of each map, and one with the alarm, to the last bit. The
    native build prints it under ctest."""
    want = (ROOT / "cpp" / "tests" / "nav.digest").read_text()
    got = ""
    for theme in THEMES:
        t, presets = read_map(ROOT / "maps" / f"{theme}.map")
        got += nav.digest_text(t, presets, theme, 3)
    assert got == want


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")
def test_the_webassembly_build_flies_the_same_flights():
    out = subprocess.run(["node", str(ROOT / "cpp" / "wasm" / "test.mjs")], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "ok   the flights without GPS on the three maps are cpp/tests/nav.digest" in out.stdout


@needs_cpp
def test_changed_settings_reach_the_core():
    g = nav.ground_of(course("desert")[0])
    kw = dict(particles=700, map=0.5, map_assumed=0.6, crown=(1.0, 3.0), jitter=0.05)
    a, b = (nav.flights(g, [route("desert", 4)], [0], [13], ["laser"], off=[(1.0, -2.0)], dots=20, engine=e, **kw)[0]
            for e in ("python", "cpp"))
    assert a.end == b.end and a.error == b.error and a.alarms == b.alarms
    for f in ("true", "vel", "est", "cov", "r95", "state", "reading", "ground", "onboard", "dots", "cloud"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f


@needs_cpp
@pytest.mark.parametrize("theme", THEMES)
def test_no_filter_beats_the_bound_where_only_the_ground_tells(theme):
    """Without trees and rocks the ground's slopes are all there is to go by, and then no filter does better than the
    Cramer-Rao bound. If one does, the bound assumes other errors than the ones simulated."""
    g = nav.ground_of(course(theme)[0])
    which = [i for i in range(20) for _ in range(20)]
    for mode in ("inertial", "all"):
        runs = nav.flights(g, [route(theme, i) for i in range(20)], which, [nav.look_seed(14, k) for k in range(400)],
                           [mode] * 400, stop=False, bound=True, canopy=0.0)
        rms, bound = (math.sqrt(np.mean([(getattr(r, f)[:r.route + 1] ** 2).mean() for r in runs])) for f in ("off", "bound"))
        assert 0.93 < rms / bound < 1.4, (mode, rms, bound)


# ---------------------------------------------------------------- waking up lost
@lru_cache(maxsize=None)
def woken(theme, stealth=True):
    """Every trip of a map three times over, by a drone that wakes up lost: (trips, runs)."""
    t, _, presets = course(theme)
    trips = [(p["start"], p["goal"]) for p in presets for _ in range(3)]
    return trips, nav.wakes(nav.ground_of(t), cpp_air(theme), trips, [look_seed(31, k) for k in range(len(trips))], stealth, engine="cpp", early=40, dots=10)


@needs_cpp
def test_a_lost_drone_starts_with_the_wrong_idea():
    """N(0, 15^2) m on each axis, drawn again until both are under 30 m."""
    off = np.concatenate([[r.est[0, :2] - r.true[0, :2] for r in woken(th)[1]] for th in THEMES])
    assert len(off) == 180 and np.abs(off).max() < 33.0              # (the cloud's own mean is not quite its centre)
    assert abs(off.mean()) < 3.0 and 11.0 < off.std() < 16.0         # (cut at two standard deviations: 13.2 m)
    for th in THEMES:
        for (a, _), r in zip(*woken(th)):
            assert tuple(r.true[0, :2]) == (a[1], a[0])
            assert r.r95[0] > 25.0 and r.state[0] == nav.LOST        # and it knows no better


@needs_cpp
@pytest.mark.parametrize("theme", THEMES)
def test_it_says_it_has_found_itself_after_three_quiet_seconds(theme):
    """Not a step sooner or later; then it plans from where it is, and never above the search's height."""
    trips, runs = woken(theme)
    t, air, _ = course(theme)
    N, high = t.rows * t.cols, nav.clear_level(air)
    assert np.asarray(air.free[high]).all() and not np.asarray(air.free[high - 1]).all()
    wrong = 0
    for (_, goal), r in zip(trips, runs):
        if r.found < 0:
            assert r.voxels is None or not len(r.voxels)
            continue
        ok = 0
        for i, s in enumerate(r.state[:r.found + 1]):
            ok = ok + 1 if s == nav.OK else 0
            assert (ok > 30) == (i == r.found)
        assert (r.r95[r.found - 30:r.found + 1] < nav.NAV["find"]).all()
        k, cell = divmod(r.voxels[0], N)
        y, x = divmod(cell, t.cols)
        assert k == high and math.hypot(x - r.est[r.found, 0], y - r.est[r.found, 1]) < 3.0
        assert r.voxels[-1] % N == goal[0] * t.cols + goal[1]
        assert len(r.early) == r.found + 1 and len(r.dots) == len(r.true) - r.found - 1
        wrong += r.off[r.found] > 4.0
    assert sum(r.found >= 0 for r in runs) >= 58 and wrong <= 2
    assert sum(r.end == "landed" for r in runs) >= 56


@needs_cpp
def test_a_drone_that_never_finds_itself_stays_up():
    """Over flat ground every place looks the same: it keeps looking until it gives up, and says it is still flying."""
    t, air, presets = course("grassland")
    p = presets[4]
    g = flat_ground(t.rows, t.cols)
    a, b = (nav.wakes(g, air, [(p["start"], p["goal"])], [5], engine=e, give_up=30.0, particles=300, lost_particles=1500)[0] for e in ("python", "cpp"))
    assert a.end == b.end == "flying" and a.found == b.found == -1 and len(a.true) == 301
    assert np.array_equal(a.true, b.true) and np.array_equal(a.est, b.est)


# ---------------------------------------------------------------- the page
def flight_key(name: str, number: int) -> int:
    """robotnav/nav.js's flightKey: the FNV-1a hash of the trip's name, and the number of the flight."""
    h = 0x811C9DC5
    for ch in name.encode():
        h = (h ^ ch) * 0x01000193 & 0xFFFFFFFF
    return look_seed(h, number)


def page_map(t, air):
    """A map as the page hands it to robotnav/radar.js."""
    C = t.cols
    return dict(key=t.meta["theme"], rows=t.rows, cols=C, cell=float(t.cell_size), max_grade=float(t.max_grade),
                uphill=float(t.uphill_penalty), short_tie=SHORTEST_TIE, heights=[float(v) for v in t.height.ravel()],
                surface=[int(v) for v in t.surface.ravel()], obstacle=[int(v) for v in t.obstacle.ravel()],
                costs=[float(c) for c in t.surface_costs], sea=None if t.sea_level is None else float(t.sea_level),
                ponds=[dict(level=float(p["level"]), cells=[r * C + c for r, c in p["cells"]]) for p in t.ponds],
                towers=[[int(r), int(c)] for r, c in air.towers])


def lost_jobs(theme):
    """Three trips woken up lost, as the page asks for them: both routes with the same key, so the same search."""
    t, air, presets = course(theme)
    jobs, runs = [], []
    for k in (4, 12, 19):
        a, b = presets[k]["start"], presets[k]["goal"]
        for stealth in (True, False):
            j = dict(name=f"{theme}/{k}/lost", number=k % 3, start=int(a[0] * t.cols + a[1]), goal=int(b[0] * t.cols + b[1]), stealth=stealth, early=2000, dots=20)
            r = nav.wakes(nav.ground_of(t), air, [(a, b)], [flight_key(j["name"], j["number"])], stealth, early=2000, dots=20)[0]
            total = (len(r.true) - 1) * 0.1 if r.found < 0 else r.found * 0.1 + nav.plan_of(air, r.voxels)[1]
            jobs.append(dict(j, plan=[float(v) for v in route(theme, k)[0].ravel()], total=float(total)))
            runs.append(r)
    return jobs, runs


@lru_cache(maxsize=None)
def in_the_page(theme):
    """Six trips of a map, each in all three settings, and three woken up lost, flown and played back as the page does it (tools/nav_check.js)."""
    import tempfile
    t, air, presets = course(theme)
    g = nav.ground_of(t)
    jobs, berths = [], []
    for k in (1, 4, 8, 12, 16, 19):
        plan, total = route(theme, k)
        for mode in ("inertial", "laser", "all"):
            jobs.append(dict(plan=[float(v) for v in plan.ravel()], total=total, name=f"{theme}/{k}/stealth", number=k % 3, mode=mode))
    for k in (1, 12):
        pads = [[int(v) for v in presets[k][w]] for w in ("start", "goal")]
        berths.append(dict(free="".join("1" if v else "0" for v in air.free.ravel()), levels=air.free.shape[0], pads=pads,
                           margin=nav.NAV["margin"], pad=nav.NAV["pad"]))
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "cases.json"
        f.write_text(json.dumps(dict(map=page_map(t, air), top=[float(v) for v in g.surf.ravel()], flights=jobs, lost=lost_jobs(theme)[0], berths=berths, hold=nav.NAV["hold"])))
        out = subprocess.run(["node", str(ROOT / "tools" / "nav_check.js"), str(f)], capture_output=True, text=True, check=True)
    return jobs, berths, json.loads(out.stdout)


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's flights")


@needs_node
@pytest.mark.parametrize("theme", THEMES)
def test_the_page_flies_the_flights_python_flies(theme):
    """The same plan and key: the same flight, to the last bit; and the key comes from the trip alone, so every setting
    meets the same sensor errors."""
    jobs, _, out = in_the_page(theme)
    g = nav.ground_of(course(theme)[0])
    keys = [flight_key(j["name"], j["number"]) for j in jobs]
    runs = nav.flights(g, [route(theme, k) for k in (1, 4, 8, 12, 16, 19)], [i // 3 for i in range(len(jobs))], keys, [j["mode"] for j in jobs])
    for j, key, r, p in zip(jobs, keys, runs, out["flights"]):
        assert p["key"] == [key & 0xFFFFFFFF, key >> 32]
        assert p["planned"] < 1e-9                                  # the page's plan of the route is the plan
        assert nav.ENDS[p["end"]] == r.end and p["error"] == r.error
        T = np.array(p["table"]).reshape(-1, 17)
        for col, a in ((0, r.true), (3, r.vel), (6, r.est), (9, r.cov)):
            assert np.array_equal(T[:, col:col + 3], a), (j["name"], j["mode"], col)
        assert np.array_equal(T[:, 12], r.r95) and np.array_equal(T[:, 13], r.state)
    assert len(set(keys)) == 6


@needs_node
@pytest.mark.parametrize("theme", THEMES)
def test_the_page_plays_back_the_flight_that_was_flown(theme):
    """The ghost stands off the drone by the run's own error, at 30 and at 144 frames a second and after going back;
    the drone's path goes through the run's true positions; and a drone that lands stands still on the ground that is
    there, pad or not, while one that touched something or left the map hovers where that happened."""
    jobs, _, out = in_the_page(theme)
    ends = set()
    for j, p in zip(jobs, out["flights"]):
        w, rest = p["play"], p["play"]["rest"]
        assert w["asked"] > 1000 and w["ghost"] < 1e-9 and w["same"], (j["name"], j["mode"])
        assert w["trail"] < 1e-9
        assert w["dots"] == (0 if j["mode"] == "inertial" else 20)
        ends.add(p["end"])
        if w["landed"]:
            assert rest["on"] and rest["speed"] < 0.05 and rest["from"] < 1.0, (j["name"], j["mode"], rest)
            assert -0.1 < rest["over"] < 0.6                        # (on a slope its middle stands higher over the ground)
        else:
            assert not rest["on"] and rest["speed"] < 1.0 and rest["from"] < 1.5, (j["name"], j["mode"], rest)
    assert nav.LANDED in ends


@needs_node
@pytest.mark.parametrize("theme", THEMES)
def test_the_page_wakes_up_lost_as_python_does(theme):
    """The same flight to the last bit, the search shared by both routes; 2,000 dots until it has found itself and the
    usual few after; and its playback goes through the run's own positions."""
    jobs, runs = lost_jobs(theme)
    out = in_the_page(theme)[2]["lost"]
    for j, r, p in zip(jobs, runs, out):
        T = np.array(p["table"]).reshape(-1, 17)
        assert p["found"] == r.found and p["voxels"] == [int(v) for v in r.voxels] and nav.ENDS[p["end"]] == r.end and p["error"] == r.error
        assert np.array_equal(T[:, 0:3], r.true) and np.array_equal(T[:, 6:9], r.est) and np.array_equal(T[:, 12], r.r95)
        assert np.array_equal(np.array(p["early"], np.float32), r.early.astype(np.float32).ravel())
        assert np.array_equal(np.array(p["dot"], np.float32), r.dots.astype(np.float32).ravel())
        assert r.found > 0 and abs(p["knew"] - r.found * 0.1) < 1e-9
        for t, n, spread, r95 in p["shown"]:
            assert n == (2000 if t <= r.found * 0.1 + 1e-9 else 20), t
            if n == 2000:
                assert 0.2 * r95 < spread < r95                      # the dots lie where the filter says it may be
        w, rest = p["play"], p["play"]["rest"]
        assert w["ghost"] < 1e-9 and w["same"] and w["trail"] < 1e-9
        assert w["landed"] == (r.end == "landed")
        if w["landed"]:
            assert rest["on"] and rest["speed"] < 0.05 and rest["from"] < 1.0, (j["name"], rest)
        assert p["never"].startswith("Still looking for where it is after ")
    for a, b in zip(out[::2], out[1::2]):
        n = 17 * (a["found"] + 1)
        assert a["found"] == b["found"] and a["table"][:n - 17] == b["table"][:n - 17]


@needs_node
def test_the_page_says_how_a_flight_ended():
    seen = set()
    for theme in THEMES:
        jobs, _, out = in_the_page(theme)
        for p in out["flights"]:
            e, s, line = p["error"], f"{math.floor((len(p['table']) // 17 - 1) * 0.1 + 0.5)} s", p["play"]["line"]
            seen.add(nav.ENDS[p["end"]])
            if p["end"] == nav.LANDED:
                assert line[0].startswith("Down ") and line[0].endswith(" m from the pad") and abs(float(line[0].split()[1]) - e) <= 0.0501
                assert [q[len(line[0]):] for q in line] == ["", ", on a rock", ", in a tree", ", in the sea", ", in a pond"]
            elif p["end"] == nav.TOUCHED:
                assert line == [f"Touched {w} after {s}" for w in ("the ground", "a rock", "a tree", "the water", "the water")]
            else:
                assert line == [f"Left the map after {s}"] * 5
    assert seen >= {"landed", "touched"}


@needs_node
@pytest.mark.parametrize("theme", THEMES)
def test_the_pages_wide_berth_is_the_references(theme):
    _, berths, out = in_the_page(theme)
    air = course(theme)[1]
    for b, got in zip(berths, out["berths"]):
        want = nav.wide_berth(air, b["pads"], b["margin"], b["pad"]).free
        assert got == "".join("1" if v else "0" for v in want.ravel())


@needs_node
def test_the_strip_of_ground_is_what_was_measured():
    """The panel's last 60 m of ground: the laser's readings against the map it carries, back along the believed track."""
    jobs, _, out = in_the_page(THEMES[0])
    for j, p in zip(jobs, out["flights"]):
        T = np.array(p["table"]).reshape(-1, 17)
        strip = p["play"]["strip"]
        i1 = min(int(p["play"]["until"] / 0.1 + 1e-9), len(T) - 1)
        rows = T[i1 - len(strip) + 1:i1 + 1]
        assert strip[-1]["s"] == 0 and strip[0]["s"] >= -60
        assert [q["seen"] for q in strip] == [r[15] if r[14] else None for r in rows]
        if j["mode"] == "inertial":
            assert all(q["seen"] is None for q in strip)
        else:
            assert abs(sum(q["seen"] is not None for q in strip) + strip[0]["s"]) <= 2     # a reading for every metre flown


def test_the_page_has_the_gps_control_and_the_navigation_panel(tmp_path):
    from robotnav.scene3d import write_viewer
    html = write_viewer([solvable_map("grassland", seed=3, size=32)], tmp_path / "v.html").read_text()
    for el in ('id="nav-row"', 'data-nav="" aria-pressed="true"', 'data-nav="inertial"', 'data-nav="laser"', 'data-nav="all"', 'data-nav="lost"',
               'id="nav-next"', 'id="nav-why"', 'id="nav-r95"', 'id="nav-off"', 'id="nav-strip"', 'id="nav-msg"', "only the simulation knows this"):
        assert el in html, el
    assert 'id="nav-core"' in html and "const NAVJS" in html and "/*__NAV__*/" not in html
    assert 'if (w === "nogps") out.nogps = true;' in html and 'parts.push("nogps")' in html      # the link words
    assert 'w === "inertial" || w === "laser" || w === "lost"' in html
    assert 'if (w === "overview") out.view = "course";' in html and 'else if (air.on) parts.push("overview");' in html
    assert '"nav":{"margin":' in html.replace(" ", "")
    lent = html[html.index("function airPlan("):html.index("function navFlight(")]
    assert "finally { airspace = real; }" in lent                   # the narrowed airspace is only lent to the planner
