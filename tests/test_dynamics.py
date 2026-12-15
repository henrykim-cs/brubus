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
