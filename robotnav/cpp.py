"""The C++ core from Python: give it a Terrain, get the Python reference's own result types back.

The route-deciding code (the five planners, the hill-blind shortest route, D* Lite with a limited sensor and the
air route) also exists in C++ (cpp/), computing with the same operations in the same order, so it finds the same
routes with the same times, to the last bit. This module runs it through its pybind11 module, robotnav_cpp, so the
tests and `python main.py parity` can hold the two side by side, and the CLI can use it (--engine cpp).

Build the module first (it lands in cpp/build, where this module looks for it):

    cmake -S cpp -B cpp/build
    cmake --build cpp/build
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .airspace import Flight
from .algorithms import SearchResult
from .replan import Roadblock, SensorRun
from .terrain import NONE, SHORTEST_TIE, Terrain

BUILD = Path(__file__).resolve().parent.parent / "cpp" / "build"
HOW_TO_BUILD = "Build the C++ core first:\n  cmake -S cpp -B cpp/build\n  cmake --build cpp/build"
_core = None


def core():
    """The compiled robotnav_cpp module; ImportError (with the build commands) if it has not been built."""
    global _core
    if _core is None:
        try:
            import robotnav_cpp
        except ImportError:
            for d in (BUILD, *sorted(BUILD.glob("*"))):        # single-config builds, and Release/ Debug/ ones
                if d.is_dir() and str(d) not in sys.path:
                    sys.path.append(str(d))
            try:
                import robotnav_cpp
            except ImportError as e:
                raise ImportError(f"The C++ core (robotnav_cpp) is not built. {HOW_TO_BUILD}") from e
        _core = robotnav_cpp
    return _core


def available() -> bool:
    try:
        core()
        return True
    except ImportError:
        return False


def to_cpp(t: Terrain, presets=()):
    """The C++ Map of a Terrain: the same heights, surfaces, obstacles, water and cost model."""
    if not np.array_equal(t.blocked, t.obstacle != NONE):
        raise ValueError("the C++ core reads obstacles, so the map's blocked cells must be exactly its obstacles")
    rc = core()
    m = rc.Map()
    m.set_grids(np.asarray(t.height, dtype=float), np.asarray(t.surface, dtype=np.int32),
                np.asarray(t.obstacle, dtype=np.int32))
    m.theme = str(t.meta.get("theme", "course"))
    m.seed = int(t.meta.get("seed") or 0)
    m.cell, m.max_grade, m.uphill, m.short_tie = float(t.cell_size), float(t.max_grade), float(t.uphill_penalty), SHORTEST_TIE
    m.surface_cost = [float(c) for c in t.surface_costs]
    m.surface_names = list(t.surface_names)
    m.sea = None if t.sea_level is None else float(t.sea_level)
    C = t.cols
    m.ponds = [rc.Pond(float(p["level"]), [r * C + c for r, c in p["cells"]]) for p in t.ponds]
    m.start, m.goal = t.start[0] * C + t.start[1], t.goal[0] * C + t.goal[1]
    m.presets = [rc.Preset(p["start"][0] * C + p["start"][1], p["goal"][0] * C + p["goal"][1], p.get("name", ""))
                 for p in presets]
    return m


def _flat(t: Terrain, cell) -> int:
    return int(cell[0]) * t.cols + int(cell[1])


def _cells(C: int, flat) -> list:
    return [divmod(i, C) for i in flat]


def _result(r, C: int) -> SearchResult:
    return SearchResult(r.algorithm, _cells(C, r.path), r.cost, r.nodes_expanded, r.max_frontier, r.runtime_ms,
                        _cells(C, r.explored))


def plan_pair(t: Terrain, start, goal) -> list[SearchResult]:
    """BFS, Dijkstra, A*, Weighted A* and Greedy from start to goal: robotnav.terrain.plan_pair, in C++."""
    m = to_cpp(t)
    return [_result(r, t.cols) for r in core().plan_pair(m, _flat(t, start), _flat(t, goal))]


def shortest_route(t: Terrain, start=None, goal=None) -> SearchResult:
    """The hill-blind shortest route: robotnav.terrain.shortest_route, in C++."""
    s, g = (t.start if start is None else start), (t.goal if goal is None else goal)
    return _result(core().shortest_route(to_cpp(t), _flat(t, s), _flat(t, g)), t.cols)


def race(t: Terrain, start, goal) -> list[SearchResult]:
    """The five planners plus the hill-blind shortest route, as the viewer's board shows them."""
    m, rc = to_cpp(t), core()
    s, g = _flat(t, start), _flat(t, goal)
    return [_result(r, t.cols) for r in [*rc.plan_pair(m, s, g), rc.shortest_route(m, s, g)]]


def sensor_drive(t: Terrain, start=None, goal=None, sensor_range: float = 10.0, prior: str = "none",
                 roadblocks=(), check: bool = False, max_steps: int | None = None) -> SensorRun:
    """robotnav.replan.sensor_drive, in C++: the same drive, step for step."""
    s, g = (t.start if start is None else start), (t.goal if goal is None else goal)
    blocks = []
    for rb in roadblocks:
        rb = rb if isinstance(rb, Roadblock) else Roadblock(tuple(rb))
        blocks.append((_flat(t, rb.cell), int(rb.appears)))
    run = core().sensor_drive(to_cpp(t), _flat(t, s), _flat(t, g), float(sensor_range), prior, blocks, bool(check),
                              int(max_steps or 0))
    steps = []
    for st in run.steps:
        rec = dict(cell=st.cell, changed=st.changed, work=st.work, broke=st.broke, astar=st.astar)
        if st.has_plan:
            rec["plan"] = list(st.plan)
        steps.append(rec)
    return SensorRun(found=run.found, driven=list(run.driven), time=run.time, optimal=run.optimal, steps=steps,
                     dstar_work=run.dstar_work, astar_work=run.astar_work, replans=run.replans, sensed=run.sensed,
                     runtime_ms=run.runtime_ms, max_check_error=run.max_check_error, first_seen=list(run.first_seen))


class Airspace:
    """The C++ airspace, shaped like robotnav.airspace.Airspace (towers, alt, free, seen, eyes, voxel)."""

    def __init__(self, t: Terrain, air):
        self.t, self._air = t, air
        self.towers = [tuple(tw) for tw in air.towers]
        self.alt, self.eyes = list(air.alt), list(air.eyes)
        self.free, self.seen = air.free, air.seen

    @property
    def shape(self):
        return self.free.shape

    def voxel(self, cell) -> int:
        return self._air.voxel(_flat(self.t, cell))


def make_airspace(t: Terrain, towers=None) -> Airspace:
    """robotnav.airspace.make_airspace, in C++."""
    tw = None if towers is None else [(int(r), int(c)) for r, c in towers]
    return Airspace(t, core().make_airspace(to_cpp(t), tw))


def place_towers(t: Terrain, n: int | None = None, spacing: float | None = None) -> list[tuple[int, int]]:
    rc = core()
    return [tuple(tw) for tw in rc.place_towers(to_cpp(t), rc.AIR["towers"] if n is None else n,
                                                 rc.AIR["spacing"] if spacing is None else spacing)]


def fly(air: Airspace, start, goal, stealth: bool = True, heuristic: bool = True) -> Flight:
    """robotnav.airspace.fly, in C++."""
    f = core().fly(air._air, _flat(air.t, start), _flat(air.t, goal), stealth, heuristic)
    return Flight(name=f.name, voxels=list(f.voxels), found=f.found, cost=f.cost, time=f.time, seen=f.seen,
                  nodes=f.nodes, runtime_ms=f.runtime_ms, distance=f.distance, top=f.top)


def wide_berth(air: Airspace, pads, margin: float, pad: float | None = None) -> Airspace:
    """robotnav.nav.wide_berth, in C++."""
    nv = core().nav
    return Airspace(air.t, nv.wide_berth(air._air, [_flat(air.t, c) for c in pads], float(margin),
                                         nv.defaults()["pad"] if pad is None else float(pad)))


# ---------------------------------------------------------------- sensing: the field, risk-weighted plans, Monte Carlo
def make_field(cmap, air: Airspace):
    """Every place as the towers see it (robotnav_cpp.Field), for a C++ map and its airspace."""
    return core().make_field(cmap, air._air)


def monte_carlo(cmap, field, route, w: float, trials: int, seed: int = 20261111, arrive_by: float = -1.0,
                threads: int = 1) -> dict:
    """`trials` runs of a plan (a robotnav_cpp.RiskRoute) on `threads` worker threads (0: all the machine has)."""
    return core().monte_carlo(cmap, field, route, w, trials, seed, arrive_by, threads)


def cost_to_go(t: Terrain, goal, cmap=None) -> np.ndarray:
    """robotnav.learn.labels.cost_to_go, in C++: the same field, to the last bit."""
    return core().cost_to_go(cmap if cmap is not None else to_cpp(t), _flat(t, goal))


def astar_table(t: Terrain, start, goal, h, w: float = 1.0, name: str = "A* (table)", cmap=None) -> SearchResult:
    """robotnav.learn.labels.astar_table, in C++: the same search, cell for cell."""
    r = core().astar_table(cmap if cmap is not None else to_cpp(t), _flat(t, start), _flat(t, goal),
                           np.asarray(h, dtype=float), float(w), name)
    return _result(r, t.cols)


def astar_reopen(t: Terrain, start, goal, h, name: str = "A* (re-expanding)", cmap=None) -> SearchResult:
    """robotnav.learn.labels.astar_reopen, in C++."""
    r = core().astar_reopen(cmap if cmap is not None else to_cpp(t), _flat(t, start), _flat(t, goal),
                            np.asarray(h, dtype=float), name)
    return _result(r, t.cols)


def heuristic(model_text: str):
    """The learned estimate in C++, from the text of its file (robotnav/assets/heuristic.txt)."""
    return core().Heuristic(model_text)


def features(t: Terrain, goal, cells=None, cmap=None):
    """robotnav.learn.features.features, in C++: (x (n, 16), climb (n,))."""
    cells = list(range(t.rows * t.cols)) if cells is None else [int(c) for c in cells]
    return core().features(cmap if cmap is not None else to_cpp(t), _flat(t, goal), cells)


def learned_table(t: Terrain, goal, model, w: float = float("inf"), cmap=None) -> np.ndarray:
    """robotnav.learn.model.Model.table, in C++ (model from heuristic())."""
    return core().learned_table(model, cmap if cmap is not None else to_cpp(t), _flat(t, goal), float(w))


def astar_learned(t: Terrain, start, goal, model, w: float = float("inf"), name: str = "A* (learned)",
                  cmap=None) -> SearchResult:
    """robotnav.learn.model.plan, in C++: the estimate is worked out only for the cells the search reaches."""
    r = core().astar_learned(cmap if cmap is not None else to_cpp(t), _flat(t, start), _flat(t, goal), model,
                             float(w), name)
    return _result(r, t.cols)


def pick_landmarks(t: Terrain, k: int = 8, cmap=None):
    """robotnav.landmarks.pick, in C++ (the C++ Landmarks object: cells, from_, to, setup_ms)."""
    return core().pick_landmarks(cmap if cmap is not None else to_cpp(t), int(k))


def landmark_table(t: Terrain, lm, goal, cmap=None) -> np.ndarray:
    """robotnav.landmarks.table, in C++."""
    return core().landmark_table(cmap if cmap is not None else to_cpp(t), lm, _flat(t, goal))


def astar_landmarks(t: Terrain, lm, start, goal, cmap=None) -> SearchResult:
    """robotnav.landmarks.astar, in C++: the same search, cell for cell."""
    return _result(core().astar_landmarks(cmap if cmap is not None else to_cpp(t), lm, _flat(t, start), _flat(t, goal)),
                   t.cols)


def astar_costs(t: Terrain, costs, start, goal, name: str = "A* (move times)", cmap=None) -> SearchResult:
    """robotnav.learn.speeds.astar_costs, in C++: A* with every move's time read from a (cells, 8) table."""
    r = core().astar_costs(cmap if cmap is not None else to_cpp(t), np.asarray(costs, dtype=float).reshape(-1, 8),
                           _flat(t, start), _flat(t, goal), name)
    return _result(r, t.cols)


def cost_to_go_costs(t: Terrain, costs, goal, cmap=None) -> np.ndarray:
    """robotnav.learn.speeds.cost_to_go_costs, in C++: the same field, to the last bit, shape (rows, cols)."""
    d = core().cost_to_go_costs(cmap if cmap is not None else to_cpp(t), np.asarray(costs, dtype=float).reshape(-1, 8),
                                _flat(t, goal))
    return np.asarray(d, dtype=float).reshape(t.rows, t.cols)


def route_time(t: Terrain, costs, path, cmap=None) -> float:
    """robotnav.learn.speeds.route_time, in C++."""
    return core().route_time(cmap if cmap is not None else to_cpp(t), np.asarray(costs, dtype=float).reshape(-1, 8),
                             [_flat(t, c) for c in path])


# ---------------------------------------------------------------- motion limits (robotnav.limits)
def _moves(mv=None):
    """A table of moves for the core (kept with the table)."""
    lm = core().limits
    if mv is None:
        return lm.standard_moves()
    if "cpp" not in mv.kept:
        mv.kept["cpp"] = lm.Moves(mv.rows, mv.vel, mv.speed, mv.climb)
    return mv.kept["cpp"]


def _limits_flight(f, stealth: bool, mv):
    from . import limits as LM
    return LM.Flight(name="Stealth" if stealth else "Direct", start=f.start, moves=list(f.moves), found=f.found, cost=f.cost,
                     time=f.time, seen=f.seen, berth=f.berth, nodes=f.nodes, runtime_ms=f.runtime_ms, mv=mv or LM.make_moves())


def limits_search(air: Airspace, start, goal, stealth: bool = True, berth: float = 2.5, mv=None, guided: bool = True, exposure: float = 10.0):
    """robotnav.limits.search, in C++ (its plan_flight takes this as `find`)."""
    f = core().limits.search(air._air, _flat(air.t, start), _flat(air.t, goal), stealth, float(berth), _moves(mv), guided, {"exposure": float(exposure)})
    return _limits_flight(f, stealth, mv)


def limits_flights(air: Airspace, trips, mv=None, guided: bool = True, threads: int = 0, **settings) -> list:
    """robotnav.limits.plan_flight for many trips (start, goal, stealth) on the core's thread pool. guided=False: the
    exhaustive search, with the berth asked for only."""
    jobs = [(_flat(air.t, a), _flat(air.t, b), bool(s)) for a, b, s in trips]
    return [_limits_flight(f, j[2], mv) for f, j in zip(core().limits.batch(air._air, jobs, _moves(mv), guided, settings, threads), jobs)]


def limits_flown(air: Airspace, voxels, dt: float = 0.1, **settings):
    """robotnav.limits.flown, in C++: the positions every dt seconds, and the flight's seconds."""
    return core().limits.flown(air._air, [int(v) for v in voxels], float(dt), settings)


def limits_sight(air: Airspace, pos, seconds: float) -> float:
    """robotnav.limits.sight, in C++, of positions evenly spaced over a flight of `seconds`."""
    return core().limits.sight(air._air, np.asarray(pos, float), float(seconds))


def limits_digest(t: Terrain, presets, flights=(2, 19)) -> str:
    """robotnav.limits.digest_text, in C++."""
    return core().limits.digest(to_cpp(t, presets), list(flights))
