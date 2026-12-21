"""The page's motion layer (robotnav/dynamics.js), run under Node: Bruce's suspension and tracks, the drones' flight
through the wind, and the wind itself, held to numbers."""
import hashlib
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
# SHA-256 of what plans, times, senses, tracks and reports, taken at 3ab836e (the last commit before the motion layer):
# each function's text in the page, and the Python and JavaScript files it rests on. Stored here, so the test runs
# without the git history (a CI checkout has only the latest commit). A deliberate change to one of them updates its
# hash here, and says so.
MEASURED = {
    "stepCost": "cb323852c7fb50791f5cd344a2f835e4c22499e5e07ab8c3273c38b2e375a3cf",
    "stepDist": "2f1b9ada2d06334801bbad232f26b76aab63018d3069052a24167d7b6485c9f6",
    "bestFirst": "f4de75d511e8660b3b635a375ff36b6f8159d8cae97ac61497b9a1e7ef71cfbe",
    "bfs": "b509a5d7275c1b363c8fe91e6d3c996bdfd87a4c609224baa424cfe704d9fe51",
    "runPlanners": "4798c8bad2dea708f92924cd79ceafaf60d4ab5d63af53ab182d864f38ca8261",
    "sAtTime": "91a3252bfe0b42ebc17b709868ff2a77856ed34feab3e7f8c95a7b47725eee3e",
    "buildRouteVisual": "f2c36d06dcc4dd3c08c5728e9265e49edc3f0dbccc1c81f0b2e85b669af3ca86",
    "installPair": "e52572534cab0ca99a3a3dea3b42da2d013113bc6607024dfbf1e526f9c2dc6c",
    "buildAirspace": "606ad4eab49c8526082cc2fccec77c3d2aec57d52939e7ad0290fe41a9805432",
    "lineOfSight": "991aaa2fc0b14bdb374a80b527e534e019ac471663ba45efa592c7299060fe84",
    "airVoxel": "aef3eaf9926b4a30de1b944cc1264375a615f74e04ea5dc16b010111c2b37068",
    "airMoveOk": "ea4d02db9d7c78cc3af7f8615285fe2633caf1e174e962d051ae1db6541fe578",
    "airMoveTime": "7ba68026fc52a10be5da4f69b619b596872bf1c87031f4a235b429f8f4f107f5",
    "airFly": "6e490b69f6429ea8867070d7c8fce0841ed29a8bc390f1682fe23c4c9a4b1eba",
    "airRoute": "c8a6d5a06ab32a3a8613c618ec857e92714dfbdb9519e366e66bb83e32cd5b20",
    "whoSees": "c64be9860224a43e55f121c2c45bf6e24fa1120867381c60d30ac57c8ccf756b",
    "sensorRoute": "5fdf18f411a4751fac777ad0d3b51580d34ba63598e0e31df8a245b7dcd88e74",
    "senseTick": "f27c35a351aa6232684c8f9de6c321d515acb8d74738f80c24aefc93f83254f4",
    "aiRoutes": "f51e4eafeb6b097579d09f8594093d4e7dd78eecd7391130aea07b78ae7a6680",
    "eyesRoutes": "5a2860eb2d4bf5e8f8f09837f989f0f47d82188a362e0a927d91de39997852b0",
    "pdAt": "be6a4311809cf31c6247413461acb000d055d26de6231567426af532fc2bb63e",
    "opsGroundRoute": "a4615d30919ba8a64a99048b5e148b448416c4d94e6b3649ab0fda5c1b4f96a2",
    "opsStep": "9b25704f19d83762537f4e2ab4fa6b8701e940f57cbb45e2d98970ba7b902197",
    "opsSense": "e57288f6db6bb9b34e4c1e544f5d925e6cbb1d5d93b5e5a501fec26e8894699f",
    "opsSight": "a97e55db71008dc20e27cbd327d5adcd7c047a916355150985ca2d81a3889130",
    "opsFinish": "e5ed363f7b5a9fd23af91e9157ba93a2d6b42eb5bc3538571f079ef13951d881",
    "opsRecord": "9979f59ba5b9c1cd2c3ed0d4fef93f36eb9694ea41b6461c8a9dd3cbd63755cf",
    "opsAt": "5cf378178fdfbfd293f5b29928ead64b2ec82ab2dd0378c4fbf820bc374109db",
    "opsTick": "f3082cd100bab5999e60e4f2036f17861842f8696a14b53b36e1229575d8db7f",
    "opsTrial": "50ed6ecb805ae5c7b785e1c3f2dfae9022e6cc61e89c6ea0411ce06ebb614414",
    "opsReport": "308a3fa169fd800415be4ea7e20ff7abd98a01a39c93abf97f7ffe60f00e8e07",
    "opsDemo": "f4f648e7bd94a0490ca5cd52702f8f5d497276c57b7c91b2e94dd726b6341a82",
    "opsDemoTick": "6317e21050bebf0f35cb96e33b68abf15dd9f09b887c080572084753ab3dc8ec",
}
UNTOUCHED = {
    "robotnav/algorithms.py": "6c8739912bdc10b37c89eacecb5984c96ac1296b6f4de2e9c7b01984c9b3c377",
    "robotnav/terrain.py": "e2b68427175503572f93109f7fced5c8f76ea1c843f6dfefcb62c3070e590703",
    "robotnav/replan.py": "d0df949a472a5a2ac91d12a3e0b50463c5252baa2192358becd2f4c57765d596",
    "robotnav/airspace.py": "05b5b54f34b57f4762a77dc0a171b91dd9a61b8ba668f27f89f5598e6a62e364",
    "robotnav/sensing.py": "bef5edae3f596754c22dc7c7b61405869f2271334a03494947e09bfc5db06e5a",
    "robotnav/tracking.py": "8fb212605d962e59278d74f6455160f4232ea4d4d11a30bfa741507d9c7d485d",
    "robotnav/tracker.js": "ed2a04cd16b21013f2651a14cab8e378a92c71216f7c2955cd5bfb05936adca3",
    "robotnav/eyes.js": "eadbf97c7d4c20694b820db4fabb3450e57b0de7b7a644a722c2bce60938d965",
}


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


def _sha(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def test_nothing_measured_changed():
    """The motion layer is display-only. Every function that plans, times, senses, tracks or reports is the same text
    as before it (by SHA-256), and none of them reads the motion layer; the Python side (planners, time model,
    sensing, the tracker) and the page's tracker and camera are byte for byte as they were. (The trackers' hashes were
    renewed once, for the radar: robotnav/tracking.py and robotnav/tracker.js took opt-in settings for a sensor's
    errors (sr, sb) and for where its false alarms fall (fa_span, fa_near); their defaults keep today's results, which
    tests/test_tracking.py holds to the tracking card. Running the console demo
    on both pages under one fake clock gives the same log, tasks, plans, risks and times; only the sensors' random
    draws differ, as they do between two runs of one page.)"""
    now = (ROOT / "robotnav" / "viewer3d.html").read_text()
    for name, digest in MEASURED.items():
        body = _function(now, name)
        assert _sha(body) == digest, f"{name} changed"
        assert not any(w in body for w in ("DYNAMICS", "bruce.", ".dyn", "air.clock", "weather")), name
    for path, digest in UNTOUCHED.items():
        assert _sha((ROOT / path).read_bytes()) == digest, f"{path} changed"
