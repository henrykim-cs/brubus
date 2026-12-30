"""Motion limits on the page: what limits.js works out against limits.py, the routes that ship, and the switch in a browser."""
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robotnav import airspace as A
from robotnav import cpp
from robotnav import limits as L
from robotnav import limits_page as LP
from robotnav.algorithms import astar
from robotnav.mapfile import read_map
from robotnav.scene3d import map_scene, write_viewer
from robotnav.terrain import THEMES

ROOT = Path(__file__).resolve().parents[1]
SHIPPED = json.loads(LP.ASSET.read_text())
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node")


def moves_of(text):
    d = [LP.DIGITS.index(ch) for ch in text]
    return [a * 64 + b for a, b in zip(d[::2], d[1::2])]


# ---------------------------------------------------------------- limits.js against limits.py
@pytest.fixture(scope="module")
def both(tmp_path_factory):
    """Every preset path as limits.py has it, and as limits.js does."""
    cases, py = [], []
    for theme in THEMES:
        t, presets = read_map(ROOT / "maps" / f"{theme}.map")
        air, legs = A.make_airspace(t), L.make_legs(t)
        old = [astar(replace(t, start=tuple(p["start"]), goal=tuple(p["goal"]), checkpoints=[])).path for p in presets]
        py.append((t, air, legs, presets, old))
        cases.append(dict(theme=theme, alt=[float(v) for v in air.alt], old=[[[int(v) for v in c] for c in q] for q in old],
                          map=dict(rows=t.rows, cols=t.cols, heights=t.height.ravel().tolist(), surface=t.surface.ravel().tolist(),
                                   obstacle=t.obstacle.ravel().tolist(), costs=[float(v) for v in t.surface_costs], max_grade=t.max_grade,
                                   uphill=t.uphill_penalty, towers=[[int(v) for v in q] for q in air.towers])))
    f = tmp_path_factory.mktemp("page") / "cases.json"
    f.write_text(json.dumps(cases))
    out = subprocess.run(["node", str(ROOT / "tools" / "limits_page_check.js"), str(f)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return py, json.loads(out.stdout)


@needs_node
def test_the_page_has_the_vehicles_where_the_plan_has_them(both):
    for (t, air, legs, presets, old), js in zip(*both):
        for p, path, q, kept in zip(presets, old, js["paths"], SHIPPED["maps"][js["theme"]]["paths"]):
            for d, w in ((L.driven(t, path, legs), q["old"]),
                         (L.drive_legs(t, tuple(p["start"]), [int(h, 16) for h in kept["drive"]["legs"]], legs), q["now"])):
                assert w["total"] == pytest.approx(d.time, abs=1e-9) and w["steep"] == d.steep
                assert np.allclose(L.drive_track(d, at=np.linspace(0, 1, 201) * d.time)[:, :4], w["track"], atol=1e-6)
            for kind, w in zip(("stealth", "direct"), q["flights"]):
                f = L.Flight(kind, kept[kind]["flight"]["start"], moves_of(kept[kind]["flight"]["moves"]), True, mv=L.make_moves())
                tr = L.track(air, f, at=np.linspace(0, 1, 201) * w["total"])
                assert np.allclose(np.column_stack([tr.pos, tr.vel]), w["track"], atol=1e-9)
                assert w["total"] == pytest.approx(kept[kind]["flight"]["time"], abs=1e-3)


@needs_node
def test_the_clock_can_run_at_any_rate_and_back(both):
    for js in both[1]:
        for q in js["paths"]:
            assert q["now"]["replay"] == 0 and all(f["replay"] == 0 for f in q["flights"])


@needs_node
def test_the_dial_never_leaves_its_circle_and_the_drone_never_snaps_round(both):
    for js in both[1]:
        for f in (f for q in js["paths"] for f in q["flights"]):
            assert f["pull"] <= L.LIMITS["accel"] + 1e-9
            assert f["turn"] < 0.06                                # radians in a hundredth of a second, above 1 m/s
            assert len(set(f["lengths"])) == 1 and f["clock"] == pytest.approx(f["total"])


@needs_node
def test_routes_over_the_side_slope_limit_are_counted(both):
    """16 of the 60 old routes cross more than 100%; his own never do, but for the first and last leg."""
    paths = [q for js in both[1] for q in js["paths"]]
    assert sum(q["old"]["steep"] > 0 for q in paths) == 16
    assert all(q["now"]["over"] == 0 for q in paths)


@needs_node
def test_shipped_routes_are_used_on_their_own_map_only(both):
    for js in both[1]:
        assert js["same"] and js["nudged"] and not js["other"]     # (a map's last bits differ between machines)


# ---------------------------------------------------------------- the routes that ship
@pytest.mark.skipif(not cpp.available(), reason=cpp.HOW_TO_BUILD)
def test_the_shipped_routes_are_the_ones_the_planner_finds():
    """Every flight's moves and every drive's legs; the rest of a row (times, sight, today's route flown) on one path a map."""
    assert LP.table_text() == SHIPPED["moves"]
    assert SHIPPED["limits"] == dict({k: L.LIMITS[k] for k in LP.SETTINGS}, dz=A.AIR["dz"])
    for theme in THEMES:
        t, presets = read_map(ROOT / "maps" / f"{theme}.map")
        air, legs, kept = cpp.make_airspace(t), L.make_legs(t), SHIPPED["maps"][theme]
        assert kept["hash"] == LP.map_hash(t, air.towers)
        trips = [(tuple(p["start"]), tuple(p["goal"])) for p in presets]
        flights = cpp.limits_flights(air, [(a, b, s) for a, b in trips for s in (True, False)])
        for k, ((a, b), q) in enumerate(zip(trips, kept["paths"], strict=True)):
            for f, kind in zip(flights[2 * k:2 * k + 2], ("stealth", "direct")):
                g = q[kind]["flight"]
                assert (f.start, list(f.moves), f.berth, f.nodes) == (g["start"], moves_of(g["moves"]), g["berth"], g["nodes"]), f"{theme} P{k + 1}"
            assert "".join(f"{h:x}" for h in L.plan_drive(t, a, b, legs).legs) == q["drive"]["legs"]
        assert LP.path_routes(t, air, legs, *trips[19], today=cpp.fly, find=cpp.limits_search) == kept["paths"][19]


@needs_node
@pytest.mark.skipif(not cpp.available(), reason=cpp.HOW_TO_BUILD)
def test_trips_only_one_side_can_make():
    for theme, a, b, old, new in (("grassland", (72, 5), (73, 51), True, False), ("island", (33, 68), (23, 18), False, True)):
        t, _ = read_map(ROOT / "maps" / f"{theme}.map")
        assert bool(astar(replace(t, start=a, goal=b, checkpoints=[])).path) == old
        assert L.plan_drive(t, a, b, L.make_legs(t)).found == new


def test_the_demo_maps_flights_as_the_page_flies_them_touch_nothing():
    card = json.loads((ROOT / "robotnav" / "assets" / "limits.card.json").read_text())["page"]
    assert card["flights"] == 2880
    for q in card["all"].values():
        assert q["flights"] == q["landed"] == 720 and q["body"] == q["tip"] == 0 and q["demand"] < 4.0


# ---------------------------------------------------------------- the switch, in a browser
HOOK = """window.__t = { lim, air, tryAdd, draw, commitRoute, commitPair, planPair, setLimits, setAir, setNav, setAi, setEyes, setOps, loadMap, drivePreset, startTour, startReplay,
  get routes() { return routes; }, get current() { return current; }, get START() { return START; }, get GOAL() { return GOAL; }, get MAP() { return MAP; } };
"""
STATE = """() => { const t = __t, c = t.current; return { map: t.MAP.key, on: t.lim.on, wait: t.lim.wait, air: t.air.on, key: c.key, lim: !!c.lim, keys: t.routes.map(r => r.key),
  notes: Object.fromEntries(t.routes.map(r => [r.key, r.note || ""])), found: t.routes.filter(r => r.found).map(r => r.key), pending: t.routes.some(r => r.pending),
  ends: c.cells && c.cells.length ? [c.cells[0] + "", c.cells[c.cells.length - 1] + ""] : null, trip: [t.START + "", t.GOAL + ""], hash: location.hash, worker: !!t.lim.worker,
  line: document.getElementById("board-save").textContent, panel: !document.getElementById("lim").hidden }; }"""
GO = "([s, g]) => { const r = __t.planPair(s, g); __t.commitPair(s, g, r, ''); }"
GL = ["--use-angle=metal"] if sys.platform == "darwin" else ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
FAR = [[72, 25], [60, 40]]                                          # a trip on the island that isn't a preset path


@pytest.fixture(scope="module")
def browser():
    api = pytest.importorskip("playwright.sync_api", reason="needs Playwright")
    with api.sync_playwright() as pw:
        for how in ({"channel": "chrome"}, {}):
            try:
                b = pw.chromium.launch(args=GL, **how)
                break
            except api.Error:
                continue
        else:
            pytest.skip("needs Chrome or Playwright's Chromium")
        yield b
        b.close()


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    maps = [read_map(ROOT / "maps" / f"{k}.map")[0] for k in THEMES]
    for t, k in zip(maps, THEMES):
        t.meta.setdefault("theme", k)
    f = write_viewer(maps, tmp_path_factory.mktemp("site") / "v.html", scenes=[map_scene(t) for t in maps])
    html = f.read_text()
    end = html.rindex("})();")
    f.write_text(html[:end] + HOOK + html[end:])
    return f.as_uri()


@pytest.fixture
def page(browser, site):
    pages = []

    def open_(where, init=None, size=(1100, 760)):
        ctx = browser.new_context(viewport=dict(width=size[0], height=size[1]))
        p = ctx.new_page()
        p.errors = []
        p.on("pageerror", lambda e: p.errors.append(str(e)))
        if init:
            p.add_init_script(init)
        p.goto(site + where)
        try:
            p.wait_for_function("() => window.__t && __t.MAP", timeout=20000)
        except Exception:
            pytest.skip("the page did not start (no network for three.js, or no WebGL)")
        pages.append((ctx, p))
        return p
    yield open_
    for ctx, p in pages:
        assert p.errors == []
        ctx.close()


def settle(p):
    p.wait_for_function("() => !__t.lim.wait && !__t.lim.busy", timeout=60000)
    p.wait_for_timeout(150)
    return p.evaluate(STATE)


def test_a_link_opens_on_the_shipped_route(page):
    p = page("#island/p20/air/limits")
    s = p.evaluate(STATE)
    assert s["key"] == "stealth" and s["lim"] and not s["wait"] and not s["worker"] and s["panel"]
    assert "in sight)" in s["line"] and "On paper the old route takes" in s["line"]
    p.evaluate("() => __t.setAir(false)")
    s = settle(p)
    assert s["key"] == "limits" and "dstar" not in s["keys"] and s["notes"]["astar"] == "4 legs over 100% side slope"
    assert "only because it crosses side slopes" in s["line"]


def test_another_trip_waits_for_its_plan(page):
    p = page("#island/air/limits")
    first = p.evaluate("(ends) => { (" + GO + ")(ends); const s = (" + STATE + ")(); s.clock = __t.air.clock; return s; }", FAR)
    assert first["wait"] and first["pending"] and first["key"] == "stealth" and not first["lim"] and "Planning" in first["line"]
    s = settle(p)
    assert s["lim"] and not s["pending"] and s["ends"] == s["trip"] == ["72,25", "60,40"]


@pytest.mark.parametrize("act, gone", [
    ("__t.loadMap(0, false)", False), ("__t.drivePreset(4, false)", False), ("__t.setAir(false)", False), ("__t.setLimits(false)", True),
    ("__t.setNav('all')", True), ("__t.setAi(true)", True), ("__t.setEyes(true)", True), ("__t.startTour('island')", True), ("__t.setOps(true)", True)])
def test_a_change_while_planning_or_on_the_way_leaves_nothing_behind(page, act, gone):
    p = page("#island/air/limits")
    p.evaluate("(ends) => { (" + GO + ")(ends); " + act + "; }", FAR)   # before the worker can answer
    for _ in range(2):
        s = settle(p)
        assert s["on"] != gone and not s["pending"]
        if gone:
            assert not s["lim"] and "limits" not in s["keys"] and (not s["panel"])
        elif s["trip"][0] != "null":
            assert s["lim"] and s["ends"] == s["trip"]
        if gone or s["map"] == "grassland":
            break
        p.evaluate("(ends) => { (" + GO + ")(ends); }", FAR)
        settle(p)
        p.evaluate("() => { __t.loadMap(1, false); __t.drivePreset(2, false); }")   # and in the middle of a trip


def test_trips_only_one_side_can_make_say_so(page):
    p = page("#grassland/limits")
    p.evaluate(GO, [[72, 5], [73, 51]])
    s = settle(p)
    assert s["key"] == "astar" and s["ends"] == s["trip"] and s["notes"]["limits"] == "No way within his limits" and "no way within his limits" in s["line"]
    p.evaluate("(ends) => { __t.loadMap(2, false); (" + GO + ")(ends); }", [[33, 68], [23, 18]])
    s = settle(p)
    assert s["key"] == "limits" and s["found"] == ["limits"] and "old planners find no way" in s["line"]
    p.evaluate("() => __t.setLimits(false)")
    assert p.evaluate(STATE)["trip"] == ["null", "null"]


@pytest.mark.parametrize("init, plans", [("window.Worker = undefined", True), ("Object.defineProperty(window, 'WebAssembly', { value: undefined })", False)])
def test_without_a_worker_or_webassembly(page, init, plans):
    p = page("#island/p20/air/limits", init)
    assert p.evaluate(STATE)["lim"]                                 # the shipped trips always work
    p.evaluate(GO, FAR)
    s = settle(p)
    assert s["lim"] == plans and s["ends"] == s["trip"] and ("needs WebAssembly" in s["line"]) != plans


def test_with_the_switch_off_the_board_is_the_old_one(page):
    p = page("#island/p20")
    s = p.evaluate(STATE)
    assert not s["on"] and not s["lim"] and "limits" not in s["keys"] and "dstar" in s["keys"] and not s["panel"] and s["hash"] == "#island/p20"
    cost = "() => __t.routes.map(r => [r.key, r.cost])"
    before = p.evaluate(cost)
    p.evaluate("() => { __t.setLimits(true); __t.setLimits(false); }")
    assert sorted(p.evaluate(cost)) == sorted(before)


IN_VIEW = """() => { const b = document.getElementById("t-lim").getBoundingClientRect(), e = document.getElementById("board").getBoundingClientRect();
  const at = y => { const q = document.elementFromPoint(b.left + b.width / 2, y); return !!q && q.id; };
  return { inside: b.top >= e.top && b.bottom <= e.bottom, top: at(b.top + 2), bottom: at(b.bottom - 2), y: Math.round(b.top) }; }"""


@pytest.mark.parametrize("where, key", [("#island/p20", "limits"), ("#island/p20/air", "stealth")])
def test_the_switch_stays_in_view_once_pressed(page, where, key):
    p = page(where, size=(1280, 720))
    p.click("#t-lim")
    s = settle(p)
    assert s["on"] and s["key"] == key and s["panel"]
    v = p.evaluate(IN_VIEW)
    assert v["inside"] and v["top"] == v["bottom"] == "t-lim", v
    p.click("#t-lim")
    assert not settle(p)["on"]


@pytest.mark.parametrize("where, why", [
    ("#island/p20/limits", "The old planners can't drive out of that spot, and every mode shares the same start and finish. Pick another spot."),
    ("#island/p20", "That spot is walled in by obstacles, water or slopes too steep to drive. Pick another spot.")])
def test_a_spot_the_old_planners_cannot_leave_is_refused_with_the_reason(page, where, why):
    """Bruce could drive from 33, 68 to 23, 18 within his limits, but no other mode could."""
    p = page(where)
    p.click("#plan-btn")
    for box, cell in (("#pb-start-at", "33, 68"), ("#pb-finish-at", "23, 18")):
        p.fill(box, cell)
        p.press(box, "Enter")
    assert p.text_content("#pb-msg") == why
    s = settle(p)
    assert s["trip"][0] == "33,68" and s["trip"][1] != "23,18"
