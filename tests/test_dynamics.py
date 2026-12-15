"""The page's motion layer (robotnav/dynamics.js), run under Node: Bruce's suspension and tracks, the drones' flight
through the wind, and the wind itself, held to numbers."""
import json
import math
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

from robotnav.terrain import THEMES, preset_routes, solvable_map

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's dynamics")


def run(tmp_path, cases):
    f = tmp_path / "cases.json"
    f.write_text(json.dumps({"cases": cases}))
    out = subprocess.run(["node", str(ROOT / "tools" / "dynamics_check.js"), str(f)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@lru_cache(maxsize=None)
def course_maps():
    """The three maps the page shows (python main.py course: seed 3, 96 x 96, grade limit 60%), with their presets."""
    return [solvable_map(theme, seed=3, size=96, max_grade=0.6) for theme in THEMES]


@lru_cache(maxsize=None)
def presets(theme):
    return preset_routes(next(t for t in course_maps() if t.meta["theme"] == theme))


def page_map(t):
    return dict(rows=t.rows, cols=t.cols, heights=[float(v) for v in t.height.ravel()], surf=[int(v) for v in t.surface.ravel()],
                names=list(t.surface_names))


def ground_route(t, p):
    """A preset as the page drives it: its cells and the seconds each step takes (the time model)."""
    cells = [tuple(c) for c in p["path"]]
    step = [0.0] + [t.edge_cost(a, b) for a, b in zip(cells, cells[1:])]
    return dict(name=p["name"], cells=[list(c) for c in cells], stepT=step)


# ---------------------------------------------------------------- Bruce
def test_bruce_sags_by_his_weight_over_his_springs(tmp_path):
    [r] = run(tmp_path, [dict(kind="tank_sag")])
    for c in r["comp"]:
        assert c == pytest.approx(r["expected"], rel=0.01)                # m g / (N k)
    assert abs(r["pitch"]) < 1e-9 and abs(r["roll"]) < 1e-9


def test_bruce_settles_level_on_flat_ground(tmp_path):
    [r] = run(tmp_path, [dict(kind="tank_level", v=1.0, after=2.0)])
    assert r["start_pitch_deg"] > 1.0                                      # pulling away squats him back on his springs
    assert abs(r["pitch_deg"]) < 0.1 and abs(r["roll_deg"]) < 1e-6         # level again within 2 s


def test_bruce_pitches_with_a_slope(tmp_path):
    flat, real = run(tmp_path, [dict(kind="tank_slope", slope=0.2, v=1.0, opts=dict(hc=0.0)),
                                dict(kind="tank_slope", slope=0.2, v=1.0)])
    # with no height to his centre of mass the hull lies along the slope; with it, the climb loads his rear wheels and
    # he sits a little steeper than the ground, as a real tank does: the static answer, worked out on its own
    assert flat["pitch_deg"] == pytest.approx(math.degrees(math.atan(0.2)), abs=0.3)
    assert real["pitch_deg"] == pytest.approx(real["expected_deg"], abs=0.3)
    assert 1.0 < real["pitch_deg"] - real["slope_deg"] < 4.0


def test_bruce_tracks_run_at_the_plan_speed_and_split_in_turns(tmp_path):
    [r] = run(tmp_path, [dict(kind="tank_tracks", radius=4.0, v=1.0)])
    assert r["worst_avg"] < 1e-9 and r["worst_diff"] < 1e-9               # they average v and differ by yaw rate x gauge
    assert r["yaw_rate"] == pytest.approx(r["expect_rate"], rel=0.01)
    assert 0.05 < r["roll_deg"] < 2.0                                      # he leans out of the turn
    assert r["pivot"][0] < 0 < r["pivot"][1] and r["pivot"][0] == pytest.approx(-r["pivot"][1])   # pivot: opposite ways


@pytest.mark.parametrize("theme", THEMES)
def test_bruce_wheels_stay_on_the_ground_along_every_preset(tmp_path, theme):
    t = next(m for m in course_maps() if m.meta["theme"] == theme)
    [r] = run(tmp_path, [dict(kind="tank_route", map=page_map(t), routes=[ground_route(t, p) for p in presets(theme)])])
    worst = max(r["routes"], key=lambda q: q["depth_mm"])
    for q in r["routes"]:
        assert q["depth_mm"] <= 2.0, q                                     # never more than 2 mm into the ground
        assert 0.0 <= q["min_comp"] and q["max_comp"] <= r["travel"] + 1e-12
    print(theme, "deepest", worst["name"], round(worst["depth_mm"], 2), "mm;",
          "most travel", round(max(q["max_comp"] for q in r["routes"]), 4), "m;",
          "past a bump stop", round(max(q["pen_mm"] for q in r["routes"]), 2), "mm;",
          "us/step", round(max(q["us_per_step"] for q in r["routes"]), 2))


def test_bruce_is_the_same_at_any_frame_rate(tmp_path):
    t = next(m for m in course_maps() if m.meta["theme"] == "desert")
    [r] = run(tmp_path, [dict(kind="tank_frames", map=page_map(t), route=ground_route(t, presets("desert")[18]), playback=8, seconds=40)])
    assert r["same"] and r["checks"] == 40


# ---------------------------------------------------------------- the drones
def test_a_drone_hovers_at_its_weight_on_four_equal_rotors(tmp_path):
    [r] = run(tmp_path, [dict(kind="drone_hover")])
    assert r["thrust"] == pytest.approx(r["weight"], rel=0.005)
    assert max(r["W"]) - min(r["W"]) < 1e-6 * max(r["W"]) and r["err"] < 0.01
    assert 700 < r["power"] < 2000                                      # momentum theory over a figure of merit of 0.7


def test_a_drone_leans_into_a_steady_wind_and_holds_its_place(tmp_path):
    [r] = run(tmp_path, [dict(kind="drone_steady", speeds=[3.0, 7.0, 11.0])])
    for q in r:
        # the rotors' axis tilts to atan(horizontal air force / (m g less its vertical part)): drag, H-force and lift
        assert q["tilt_deg"] == pytest.approx(q["expect_deg"], abs=0.5), q
        assert q["err"] < 0.01                                           # the observer takes up the wind: no error left
    assert r[0]["tilt_deg"] < r[1]["tilt_deg"] < r[2]["tilt_deg"]
    assert r[0]["power"] < r[1]["power"] < r[2]["power"]                 # and the wind costs power


AIR_LIMITS = {"calm": (1.0, 7.0), "breeze": (1.0, 7.0), "windy": (1.0, 7.0), "storm": (1.5, 10.0)}   # mean RMS, worst peak (m), from 2 s in


@lru_cache(maxsize=None)
def air_routes(theme):
    """Every preset's two flights (stealth and direct) as the page flies them: voxel centres and the time model."""
    import numpy as np
    from robotnav.airspace import fly, make_airspace, move_time, water_levels
    t = next(m for m in course_maps() if m.meta["theme"] == theme)
    air = make_airspace(t)
    L, R, C = air.free.shape
    wl = water_levels(t)
    floor = np.where(np.isnan(wl), t.height, np.maximum(t.height, np.nan_to_num(wl, nan=-1e9)))
    flights = []
    for p in presets(theme):
        for stealth in (True, False):
            f = fly(air, tuple(p["start"]), tuple(p["goal"]), stealth=stealth)
            if not f.found:
                continue
            pts, step, prev = [], [0.0], None
            for v in f.voxels:
                k, rem = divmod(v, R * C)
                r, c = divmod(rem, C)
                pts.append([c - (C - 1) / 2, float(air.alt[k]), r - (R - 1) / 2])
                if prev:
                    step.append(move_time(r - prev[1], c - prev[2], k - prev[0]))
                prev = (k, r, c)
            flights.append(dict(name=f'{p["name"]} {"stealth" if stealth else "direct"}', pts=pts, stepT=step))
    ground = dict(rows=R, cols=C, heights=[float(v) for v in floor.ravel()], surf=[0] * (R * C), names=["Grass"])
    return ground, flights


@pytest.mark.parametrize("theme", THEMES)
def test_drones_fly_every_air_route_in_every_weather(tmp_path, theme):
    ground, flights = air_routes(theme)
    [r] = run(tmp_path, [dict(kind="drone_routes", map=ground, flights=flights, weathers=["calm", "breeze", "windy", "storm"])])
    for q in r["flights"]:
        assert q["tilt_deg"] <= r["tilt_max_deg"] + 1e-6, q             # the body never past 35 degrees in the air
        assert r["nac_min_deg"] - 1e-6 <= q["nacelle_min_deg"] and q["nacelle_max_deg"] <= r["nac_max_deg"] + 1e-6, q
        assert 0.0 <= q["thrust_min"] and q["thrust_max"] <= 1.0 + 1e-9, q
        assert q["landed"] and q["rotors_end"] < 25.0, q                # down on its skids, rotors all but stopped (hover: 150 rad/s)
    for w in ("calm", "breeze", "windy", "storm"):
        qs = [q for q in r["flights"] if q["weather"] == w]
        mean = sum(q["rms"] for q in qs) / len(qs)
        print(f"{theme} {w}: RMS mean {mean:.2f} m, worst {max(q['rms'] for q in qs):.2f} m; peak {max(q['peak'] for q in qs):.2f} m;"
              f" the plan asks up to {max(q['demand'] for q in qs):.0f} m/s2 sideways")
        if w in AIR_LIMITS:
            assert mean < AIR_LIMITS[w][0] and max(q["peak"] for q in qs) < AIR_LIMITS[w][1]


def test_a_drone_is_the_same_at_any_frame_rate(tmp_path):
    [r] = run(tmp_path, [dict(kind="drone_frames", weather="windy", playback=2, seconds=30)])
    assert r["same"] and r["checks"] == 30


# ---------------------------------------------------------------- the wind
@pytest.mark.parametrize("weather", ["breeze", "storm"])
def test_the_turbulence_has_drydens_strength_and_scale(tmp_path, weather):
    [r] = run(tmp_path, [dict(kind="wind_stats", weather=weather, seed=20170, height=10.0, samples=200000, dt=0.05)])
    for c in r["components"]:                                          # u, v, w
        assert c["sigma"] == pytest.approx(c["sigma_target"], rel=0.10)
        assert c["length"] == pytest.approx(c["length_target"], rel=0.10)
    assert r["same_seed_same"] and r["other_seed_differs"]


def test_calm_has_no_wind_and_the_mean_grows_with_height(tmp_path):
    f = tmp_path / "w.js"
    f.write_text(f'const D = require({json.dumps(str(ROOT / "robotnav" / "dynamics.js"))});'
                 'const c = D.makeWind("calm"), s = D.makeWind("storm"), o = [0, 0, 0];'
                 'c.at(1, 5, 2, 5, 3, o); console.log(JSON.stringify([o, s.mean(6.096), s.mean(2), s.mean(20)]));')
    o, at20ft, low, high = json.loads(subprocess.run(["node", str(f)], capture_output=True, text=True, check=True).stdout)
    assert o == [0, 0, 0] and at20ft == pytest.approx(11.0) and low < at20ft < high


# ---------------------------------------------------------------- nothing measured changed
BEFORE = "3ab836e"                                  # the last commit before the motion layer
MEASURED = ["stepCost", "stepDist", "bestFirst", "bfs", "runPlanners", "sAtTime", "buildRouteVisual", "installPair",
            "buildAirspace", "lineOfSight", "airVoxel", "airMoveOk", "airMoveTime", "airFly", "airRoute", "whoSees",
            "sensorRoute", "senseTick", "aiRoutes", "eyesRoutes", "pdAt", "opsGroundRoute", "opsStep", "opsSense",
            "opsSight", "opsFinish", "opsRecord", "opsAt", "opsTick", "opsTrial", "opsReport", "opsDemo", "opsDemoTick"]


def _function(src, name):
    """The text of `function name(...) {...}` in the page (braces matched)."""
    i = src.index(f"function {name}(")
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i:k + 1]
    raise ValueError(name)


def _before(path):
    try:
        return subprocess.run(["git", "show", f"{BEFORE}:{path}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip(f"needs the git history back to {BEFORE}")


def test_nothing_measured_changed():
    """The motion layer is display-only. Every function that plans, times, senses, tracks or reports is the same text
    as before it, and none of them reads the motion layer; the Python side (planners, time model, sensing, the
    tracker, Bruce's camera) is untouched. (Running the console demo on both pages under one fake clock gives the same
    log, tasks, plans, risks and times; only the sensors' random draws differ, as they do between two runs of one page.)"""
    before, now = _before("robotnav/viewer3d.html"), (ROOT / "robotnav" / "viewer3d.html").read_text()
    for name in MEASURED:
        body = _function(now, name)
        assert body == _function(before, name), name
        assert not any(w in body for w in ("DYNAMICS", "bruce.", ".dyn", "air.clock", "weather")), name
    changed = subprocess.run(["git", "diff", "--name-only", BEFORE, "--", "robotnav", "tools", "cpp", "maps"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.split()
    assert set(changed) <= {"robotnav/viewer3d.html", "robotnav/scene3d.py", "robotnav/dynamics.js", "tools/dynamics_check.js"}, changed
    assert "DYNAMICS" not in (ROOT / "robotnav" / "tracker.js").read_text() and "DYNAMICS" not in (ROOT / "robotnav" / "eyes.js").read_text()
