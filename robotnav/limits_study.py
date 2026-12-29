"""What planning within the vehicles' limits is worth: the study behind robotnav/limits.py's settings and the README's
numbers.

Every row makes the same trips: each map's 20 preset paths, and 100 random ones of at least 45 m (picked as
`nav.trips` picks them, from every pair of open cells today's planner can join). A trip with no way in one row is left
out of all of them, and counted. The rows for the drones: today's plan as it claims; today's route flown within the
limits; today's planner with the wider berth, flown the same way; and the one planned within the limits. For Bruce:
today's plan as it claims, the same route driven within the limits, and the one planned within them.

A stealth flight is scored as its planner scores it: its seconds, and ten more for each second in a tower's sight.
Seconds in sight are those with a clear line from a tower to where the drone really is (today's plan's own claim: to its
voxels). The page's physics (dynamics.js, through tools/dynamics_check.js) then flies every plan in all four weathers.

The berth and the moves are chosen on the validation maps (seed 3, the viewer's) by rules fixed beforehand (RULES); the
test maps (seed 101) are run once, after the card with the settings is committed. Planning runs on the C++ core.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import cpp, nav
from . import limits as L
from .airspace import AIR, ground_top, move_time, water_levels
from .radar import look_seed, mix64, splitmix64
from .terrain import preset_routes, solvable_map
from .tracking import TEST_MAPS, VALIDATION_MAPS

ROOT = Path(__file__).resolve().parents[1]
CARD = Path(__file__).with_name("assets") / "limits.card.json"
WEATHERS = ("calm", "breeze", "windy", "storm")
TRIPS = 100
KINDS = ("stealth", "direct")
DRONE_ROWS = ("claim", "flown", "berth", "new")
BRUCE_ROWS = ("claim", "driven", "new")
ROW_NAMES = dict(claim="today's plan, as it claims", flown="today's route, flown within the limits",
                 berth="today's planner with the same berth, flown so", driven="today's route, driven within the limits",
                 new="planned within the limits")
BERTHS = (0.0, 1.0, 2.0, 2.5, 3.0)
KEEP = ((1, 1), (1, 2), (2, 2), (3, 2), (4, 2))       # moves kept for a turn, and for anything else but straight on
WORSE = 0.01
RULES = dict(berth="the smallest with no body or wing tip touching anything, on any flight in any weather",
             moves="the fewest whose mean score is within 1% of the largest set's, on every map, stealth and direct")


# ---------------------------------------------------------------- the maps, their trips and every planner's routes
class Course:
    def __init__(self, theme: str, seed: int):
        self.theme, self.seed = theme, seed
        self.t = t = solvable_map(theme, seed=seed)
        self.air, self.top, self.core_map, self.legs = cpp.make_airspace(t), ground_top(t), cpp.to_cpp(t), L.make_legs(t)
        self.core_legs = cpp.core().limits.make_legs(self.core_map)
        key = look_seed(9000 + seed, ("grassland", "desert", "island").index(theme))
        self.ends = [(tuple(p["start"]), tuple(p["goal"])) for p in preset_routes(t)]
        self.presets = len(self.ends)
        self.ends += [e for e, _, _ in nav.trips(nav.ground_of(t), self.air, key, 0, n=TRIPS, engine=cpp)]
        self._today = {}

    def today(self, berth: float) -> dict:
        """Today's planner's voxels for each kind and trip (None: no way), with this berth."""
        if berth not in self._today:
            airs = [cpp.wide_berth(self.air, e, berth) if berth else self.air for e in self.ends]
            runs = {k: [cpp.fly(q, *e, stealth=k == "stealth") for q, e in zip(airs, self.ends)] for k in KINDS}
            self._today[berth] = {k: [f if f.found else None for f in v] for k, v in runs.items()}
        return self._today[berth]

    def plan(self, mv, berth: float, guided: bool = True, trips=None) -> dict:
        ends = self.ends if trips is None else self.ends[:trips]
        runs = cpp.limits_flights(self.air, [(a, b, k == "stealth") for k in KINDS for a, b in ends], mv, guided, berth=berth)
        return {k: runs[i * len(ends):(i + 1) * len(ends)] for i, k in enumerate(KINDS)}

    # ---- what the physics is given: points and the seconds between them, as the page flies them
    def points(self, pos):
        R, C = self.t.rows, self.t.cols
        return [[x - (C - 1) / 2, h, y - (R - 1) / 2] for x, y, h in np.asarray(pos).tolist()]

    def as_flown(self, pos, total: float, dt: float = 0.1):
        at = np.minimum(np.arange(len(pos)) * dt, total)
        return dict(pts=self.points(pos), stepT=[0.0] + np.diff(at).tolist())

    def as_moves(self, fl):
        """A planned flight as the page flies it: from its moves (robotnav/limits.js), not from points along the way."""
        return dict(moves=[int(i) for i in fl.moves], start=int(fl.start))

    def as_claimed(self, voxels):
        R, C = self.t.rows, self.t.cols
        at = [(v // (R * C), v % (R * C) // C, v % C) for v in voxels]
        return dict(pts=self.points([(c, r, self.air.alt[k]) for k, r, c in at]),
                    stepT=[0.0] + [move_time(q[1] - p[1], q[2] - p[2], q[0] - p[0]) for p, q in zip(at, at[1:])])

    def physics(self, flights, weathers=WEATHERS) -> list[list[dict]]:
        """Each flight in each weather."""
        wl = water_levels(self.t)
        floor = np.where(np.isnan(wl), self.t.height, np.fmax(self.t.height, wl))
        case = dict(kind="drone_routes", weathers=weathers, top=self.top.ravel().tolist(),
                    air=dict(alt=[float(v) for v in self.air.alt], dz=AIR["dz"], rows=self.t.rows, cols=self.t.cols),
                    map=dict(rows=self.t.rows, cols=self.t.cols, heights=floor.ravel().tolist(), surf=[0] * self.t.height.size, names=["Grass"]))
        out = in_parallel(case, "flights", [dict(f, name=str(i)) for i, f in enumerate(flights)])
        return [out[i:i + len(weathers)] for i in range(0, len(out), len(weathers))]

    def tank_physics(self, routes) -> list[dict]:
        t = self.t
        case = dict(kind="tank_plans", map=dict(rows=t.rows, cols=t.cols, heights=t.height.ravel().tolist(),
                                                surf=t.surface.ravel().tolist(), names=list(t.surface_names)))
        return in_parallel(case, "routes", [dict(r, name=str(i)) for i, r in enumerate(routes)])


def in_parallel(case: dict, what: str, items: list, each: int = 12) -> list:
    """The items through tools/dynamics_check.js, a dozen to a process, one process a core."""
    def go(part):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "cases.json"
            f.write_text(json.dumps(dict(cases=[{**case, what: part}])))
            out = subprocess.run(["node", str(ROOT / "tools" / "dynamics_check.js"), str(f)], capture_output=True, text=True, check=True)
            return json.loads(out.stdout)[0][what]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        return [q for part in pool.map(go, [items[i:i + each] for i in range(0, len(items), each)]) for q in part]


_COURSES: dict = {}


def courses(maps) -> list[Course]:
    for m in maps:
        if m not in _COURSES:
            _COURSES[m] = Course(*m)
    return [_COURSES[m] for m in maps]


# ---------------------------------------------------------------- scores
def cost(kind: str, seconds, seen):
    return np.asarray(seconds) + (AIR["exposure"] * np.asarray(seen) if kind == "stealth" else 0.0)


def planned(c: Course, fl) -> tuple:
    """A planned flight's track (every 0.1 s), its seconds, and the seconds in sight."""
    tr = L.track(c.air, fl)
    return tr.pos, tr.time, cpp.limits_sight(c.air, tr.pos, tr.time)


def flown(c: Course, voxels, **settings) -> tuple:
    pos, total = cpp.limits_flown(c.air, voxels, **settings)
    return pos, total, cpp.limits_sight(c.air, pos, total)


def touches(runs: list[list[dict]]) -> dict:
    """What the physics says of some flights, for each weather: how many touch, how far they are from their plans."""
    out = {}
    for w, name in enumerate(WEATHERS):
        q = [r[w] for r in runs]
        out[name] = dict(flights=len(q), body=sum(r["body"] for r in q), tip=sum(r["tip"] for r in q), landed=sum(bool(r["landed"]) for r in q),
                         rms=float(np.mean([r["rms"] for r in q])), peak=max(r["peak"] for r in q), above=max(r["above"] for r in q),
                         below=max(r["below"] for r in q), across=max(r["across"] for r in q), demand=max(r["demand"] for r in q))
    return out


def paired(a, b, draws: int = 2000, seed: int = 5) -> list:
    """The mean of a - b over the trips, and its 95% interval from a paired bootstrap."""
    d, rng = np.asarray(a) - np.asarray(b), splitmix64(mix64(seed))
    pick = np.array([int(rng() * len(d)) for _ in range(draws * len(d))]).reshape(draws, -1)
    means = d[pick].mean(axis=1)
    return [float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def against(new, old) -> dict:
    new, old = np.asarray(new), np.asarray(old)
    return dict(diff=paired(new, old), better=int((new < old - 1e-9).sum()), trips=len(new), median_gain=float(np.median(1 - new / old)))


def _count(phys: dict, what: str) -> int:
    return sum(v[what] for v in phys.values())


# ---------------------------------------------------------------- the choices, on the validation maps
def choose(progress=print) -> dict:
    cs, out = courses(VALIDATION_MAPS), dict(rules=RULES)
    progress(f"the berth: {RULES['berth']}")
    out["berth"] = []
    for berth in BERTHS:
        runs, fell, none, score = [], 0, 0, {}
        for c in cs:
            plans = c.plan(None, berth)
            tracks = {k: [planned(c, f) for f in v if f.found] for k, v in plans.items()}
            fell += sum(f.found and f.berth < berth for v in plans.values() for f in v)
            none += sum(not f.found for v in plans.values() for f in v)
            for k in KINDS:
                score[f"{c.theme} {k}"] = float(np.mean([cost(k, q[1], q[2]) for q in tracks[k]]))
            runs += c.physics([c.as_flown(q[0], q[1]) for k in KINDS for q in tracks[k]])
        p = touches(runs)
        row = dict(berth=berth, flights=len(runs) * len(WEATHERS), narrower=fell, no_way=none, score=score, physics=p)
        out["berth"].append(row)
        progress(f"  {berth:g} m: {row['flights']} flights, body touches {_count(p, 'body')}, wing tips {_count(p, 'tip')} "
                 f"({', '.join(str(p[w]['tip']) for w in WEATHERS)}); {fell} of {len(runs)} fell back to a narrower berth, {none} with no way; "
                 f"mean score {np.mean(list(score.values())):.2f} s")
    clear = [r["berth"] for r in out["berth"] if not _count(r["physics"], "body") + _count(r["physics"], "tip")]
    if not clear:
        raise SystemExit("no berth keeps every flight clear")
    berth = clear[0]
    progress(f"  -> {berth:g} m")

    progress(f"the moves: {RULES['moves']}")
    out["moves"] = []
    for turn, other in KEEP:
        mv, score, nodes = L.make_moves(keep_turn=turn, keep=other), {}, []
        for c in cs:
            for k, v in c.plan(mv, berth).items():
                score[f"{c.theme} {k}"] = float(np.mean([cost(k, *planned(c, f)[1:]) for f in v if f.found]))
                nodes += [f.nodes for f in v]
        out["moves"].append(dict(keep_turn=turn, keep=other, moves=len(mv), score=score, states=float(np.mean(nodes))))
    most = out["moves"][-1]["score"]
    for r in out["moves"]:
        r["worse"] = {k: v / most[k] - 1 for k, v in r["score"].items()}
        progress(f"  {r['keep_turn']} a turn, {r['keep']} otherwise: {r['moves']:,} moves, {np.mean(list(r['worse'].values())):.2%} worse than the most "
                 f"(at worst {max(r['worse'].values()):.2%}), {r['states']:,.0f} states a search")
    pick = next(r for r in out["moves"] if max(r["worse"].values()) <= WORSE)
    progress(f"  -> {pick['keep_turn']} a turn, {pick['keep']} otherwise")
    out["settings"] = dict(berth=berth, keep_turn=pick["keep_turn"], keep=pick["keep"])
    return out


def sensitivity(settings: dict, progress=print) -> dict:
    """On the validation maps: other accelerations, half the headings, one speed. Today's planner with the same berth is
    flown with the same acceleration."""
    out = {}
    moves = dict(keep_turn=settings["keep_turn"], keep=settings["keep"])
    for name, kw in (("as chosen", {}), ("3 m/s2", dict(accel=3.0)), ("5 m/s2", dict(accel=5.0)), ("6 m/s2", dict(accel=6.0)),
                     ("8 headings", dict(headings=8)), ("no 2.5 m/s speed", dict(slow=None))):
        mv, row, runs = L.make_moves(**moves, **kw), dict(rows={}), []
        for c in courses(VALIDATION_MAPS):
            old, new = c.today(settings["berth"]), c.plan(mv, settings["berth"])
            for k in KINDS:
                pairs = [(planned(c, f), flown(c, o.voxels, **({"accel": kw["accel"]} if "accel" in kw else {})))
                         for f, o in zip(new[k], old[k]) if f.found and o]
                a, b = (np.array([cost(k, *q[i][1:]) for q in pairs]) for i in (0, 1))
                row["rows"][f"{c.theme} {k}"] = dict(new=float(a.mean()), berth=float(b.mean()), time=float(np.mean([q[0][1] for q in pairs])))
                runs += [c.as_flown(q[0][0], q[0][1]) for q in pairs]
            row.setdefault("physics", []).extend(c.physics(runs))
            runs = []
        p = row["physics"] = touches(row["physics"])
        out[name] = dict(moves=len(mv), **row)
        new, old = (np.mean([q[w] for q in row["rows"].values()]) for w in ("new", "berth"))
        base = np.mean([q["new"] for q in out["as chosen"]["rows"].values()])
        progress(f"  {name}: {len(mv):,} moves, mean score {new:.2f} s ({new / base - 1:+.1%}), today's with the berth {old:.2f} s; "
                 f"touches {_count(p, 'body') + _count(p, 'tip')}, storm RMS {p['storm']['rms']:.2f} m")
    return out


# ---------------------------------------------------------------- all rows
def over_the_most(c: Course, path) -> list:
    """Today's ground route's legs that cross more than he may, and aren't its first or last: (leg, side slope)."""
    hs = [L.HEADINGS.index((b[1] - a[1], b[0] - a[0])) for a, b in zip(path, path[1:])]
    side = [float(c.legs.side[h, r, q]) for h, (r, q) in zip(hs, path)]
    return [(i + 1, s) for i, s in enumerate(side) if 0 < i < len(side) - 1 and s > L.LIMITS["side_most"]]


def as_searched(c: Course, path) -> float:
    """What Bruce's search would count for one of today's routes: its legs and corners, without the speeds between them."""
    hs = [L.HEADINGS.index((b[1] - a[1], b[0] - a[0])) for a, b in zip(path, path[1:])]
    at = [(h, r, q) for h, (r, q) in zip(hs, path)]
    f = [float(L.side_factor(float(c.legs.side[i]), L.LIMITS)) for i in at]
    A, B = ([float(half[i]) / v for i, v in zip(at, f)] for half in (c.legs.first, c.legs.second))
    total = sum(A) + sum(B)
    for i in range(len(hs) - 1):
        a, b = L.LENGTH[hs[i]], L.LENGTH[hs[i + 1]]
        total += L.corner(hs[i], hs[i + 1], min(a, b), a / 2.0 / B[i], b / 2.0 / A[i + 1], L.LIMITS)[0]
    return total


def groups(c: Course, kept: list) -> dict:
    kept = np.array(kept)
    return dict(presets=kept[kept < c.presets], random=kept[kept >= c.presets], all=kept)


def drones(c: Course, settings: dict, progress) -> dict:
    mv = L.make_moves(keep_turn=settings["keep_turn"], keep=settings["keep"])
    today, wide, new = c.today(0.0), c.today(settings["berth"]), c.plan(mv, settings["berth"])
    kept = [i for i in range(len(c.ends)) if all(today[k][i] and wide[k][i] and new[k][i].found for k in KINDS)]
    out = dict(trips=len(c.ends), left_out=len(c.ends) - len(kept), kinds={}, physics={},
               narrower=sum(new[k][i].found and new[k][i].berth < settings["berth"] for k in KINDS for i in range(len(c.ends))),
               narrower_kept=sum(new[k][i].berth < settings["berth"] for k in KINDS for i in kept))
    everything = c.plan(mv, settings["berth"], guided=False, trips=c.presets)
    out["exhaustive"] = dict(flights=2 * c.presets, same_cost=sum(a.cost == b.cost for k in KINDS for a, b in zip(new[k], everything[k])))
    feed = {r: [] for r in DRONE_ROWS}
    for k in KINDS:
        data = {r: [] for r in DRONE_ROWS}
        for i in kept:
            data["claim"].append((None, today[k][i].time, today[k][i].seen))
            data["flown"].append(flown(c, today[k][i].voxels))
            data["berth"].append(flown(c, wide[k][i].voxels))
            data["new"].append(planned(c, new[k][i]))
            feed["claim"].append(c.as_claimed(today[k][i].voxels))
        for r in DRONE_ROWS[1:]:
            feed[r] += [c.as_flown(q[0], q[1]) for q in data[r]]
        secs, seen = ({r: np.array([q[j] for q in data[r]]) for r in DRONE_ROWS} for j in (1, 2))
        score, v = {r: cost(k, secs[r], seen[r]) for r in DRONE_ROWS}, {}
        for g, at in groups(c, kept).items():
            j = np.searchsorted(kept, at)
            v[g] = dict(trips=len(j), rows={r: dict(time=float(secs[r][j].mean()), sight=float(seen[r][j].mean()), score=float(score[r][j].mean()))
                                            for r in DRONE_ROWS},
                        against={r: against(score["new"][j], score[r][j]) for r in ("flown", "berth")},
                        against_time={r: against(secs["new"][j], secs[r][j]) for r in ("flown", "berth")})
        out["kinds"][k] = dict(v, dots={r: [round(float(q), 2) for q in score[r]] for r in ("flown", "berth", "new")})
    for r in DRONE_ROWS:
        runs, n = c.physics(feed[r]), len(kept)
        first = [i for i in range(2 * n) if kept[i % n] < c.presets]
        out["physics"][r] = dict(all=touches(runs), presets=touches([runs[i] for i in first]))
    # (the flights planned on trips another row has no way for are flown too: none may touch anything)
    rest = [new[k][i] for k in KINDS for i in range(len(c.ends)) if i not in set(kept) and new[k][i].found]
    out["left_out_physics"] = touches(c.physics([c.as_flown(*planned(c, f)[:2]) for f in rest])) if rest else None
    for k in KINDS:
        q = out["kinds"][k]
        for g in ("presets", "all"):
            progress(f"  {c.theme} {k}, {g} ({q[g]['trips']}): " + "; ".join(
                f"{r} {v['time']:.1f} s ({v['sight']:.1f}) {v['score']:.1f}" for r, v in q[g]["rows"].items())
                + "; new against the same berth {better} of {trips} better, {median_gain:.0%} median".format(**q[g]["against"]["berth"]))
    for r in DRONE_ROWS:
        p = out["physics"][r]["all"]
        progress(f"  {c.theme} {r}: RMS " + ", ".join(f"{w} {p[w]['rms']:.2f}" for w in WEATHERS)
                 + f"; body touches {[p[w]['body'] for w in WEATHERS]}, tips {[p[w]['tip'] for w in WEATHERS]} of {p['calm']['flights']};"
                 f" storm above {p['storm']['above']:.2f}, below {p['storm']['below']:.2f}, across {p['storm']['across']:.2f}; asks {p['calm']['demand']:.1f}")
    progress(f"  {c.theme}: {out['left_out']} trips left out; {out['narrower']} flights fell back to a narrower berth; "
             f"same cost as the exhaustive search {out['exhaustive']['same_cost']} of {out['exhaustive']['flights']}")
    return out


def bruce(c: Course, progress) -> dict:
    lm, C = cpp.core().limits, c.t.cols
    kept, data, routes, losses, steep, why = [], {r: [] for r in BRUCE_ROWS}, {r: [] for r in BRUCE_ROWS}, [], 0, dict(today=0, new=0)
    for i, (a, b) in enumerate(c.ends):
        old = cpp.core().astar(c.core_map, a[0] * C + a[1], b[0] * C + b[1])
        run = lm.plan_drive(c.core_map, c.core_legs, a[0] * C + a[1], b[0] * C + b[1])
        why["today"] += not old.path
        why["new"] += not run.found
        if not old.path or not run.found:
            continue
        path = [divmod(int(v), C) for v in old.path]
        real, new = L.driven(c.t, path, c.legs), L.drive_legs(c.t, a, list(run.legs), c.legs)
        kept.append(i)
        steep += real.steep > 0
        for r, v in zip(BRUCE_ROWS, (old.cost, real.time, new.time)):
            data[r].append(v)
        routes["claim"].append(dict(cells=[list(q) for q in path], stepT=[0.0] + [c.t.edge_cost(p, q) for p, q in zip(path, path[1:])]))
        for r, d in (("driven", real), ("new", new)):
            q = L.drive_track(d, 0.05)
            plan = np.column_stack([q[:, 0] - (C - 1) / 2, q[:, 1] - (c.t.rows - 1) / 2, math.pi / 2 - 2 * math.pi * q[:, 2], q[:, 3]])
            routes[r].append(dict(plan=plan.tolist(), dt=0.05, total=d.time))
        if new.time >= real.time:
            losses.append(dict(trip=i + 1, preset=i < c.presets, driven=real.time, new=new.time, legs=len(path) - 1,
                               searched=dict(driven=as_searched(c, path), new=run.cost), over=over_the_most(c, path)))
    secs = {r: np.array(v) for r, v in data.items()}
    out = dict(trips=len(c.ends), left_out=len(c.ends) - len(kept), no_way=why, steep=steep, losses=losses)
    phys = {r: c.tank_physics(routes[r]) for r in BRUCE_ROWS}
    for g, at in groups(c, kept).items():
        j = np.searchsorted(kept, at)
        rows = {}
        for r in BRUCE_ROWS:
            q = [phys[r][i] for i in j]
            total = sum(v["seconds"] for v in q)
            rows[r] = dict(time=float(secs[r][j].mean()), held=sum(v["tip_s"] for v in q) / total, held_s=sum(v["tip_s"] for v in q),
                           held_near_s=sum(v["tip_near_s"] for v in q), side=max(v["side"] for v in q), turn=max(v["turn_deg"] for v in q))
        out[g] = dict(trips=len(j), rows=rows, against=against(secs["new"][j], secs["driven"][j]))
        progress(f"  {c.theme} Bruce, {g} ({len(j)}): " + "; ".join(
            f"{r} {v['time']:.1f} s, held upright {v['held']:.2%} ({v['held_near_s']:.1f} of {v['held_s']:.1f} s near an end), side slope {v['side']:.0%}, turns {v['turn']:.0f} deg/s"
            for r, v in rows.items()) + "; quicker on {better} of {trips}, {median_gain:.1%} median".format(**out[g]["against"]))
    for q in losses:
        progress(f"    not quicker on {'preset' if q['preset'] else 'random trip'} {q['trip']}: {q['new']:.1f} s against {q['driven']:.1f} "
                 f"(by the search's own count {q['searched']['new']:.1f} against {q['searched']['driven']:.1f}); today's crosses more than he may on "
                 + (", ".join(f"leg {n} ({s:.0%})" for n, s in q["over"]) or "no leg") + f" of {q['legs']}")
    progress(f"  {c.theme} Bruce: {out['left_out']} trips left out (no way today {why['today']}, within the limits {why['new']}); today's route crosses over 100% on {steep}")
    out["dots"] = {r: [round(float(q), 2) for q in secs[r]] for r in ("driven", "new")}
    return out


def evaluate(maps, settings: dict, progress=print) -> dict:
    return {c.theme: dict(drones=drones(c, settings, progress), bruce=bruce(c, progress)) for c in courses(maps)}


def page(settings: dict, progress=print) -> dict:
    """The demo maps' trips (the validation maps') flown once more, the way the page flies them. Nothing is chosen here."""
    mv, out, maps = L.make_moves(keep_turn=settings["keep_turn"], keep=settings["keep"]), {}, {}
    everything = []
    for c in courses(VALIDATION_MAPS):
        new = c.plan(mv, settings["berth"])
        runs = c.physics([c.as_moves(f) for k in KINDS for f in new[k] if f.found])
        maps[c.theme], everything = touches(runs), everything + runs
    out = dict(flights=len(everything) * len(WEATHERS), maps=maps, all=touches(everything),
               climbs_over_2m={w: sum(r[i]["above"] > 2 for r in everything) for i, w in enumerate(WEATHERS)})
    for w, q in out["all"].items():
        progress(f"  {w}: {q['flights']} flights, body touches {q['body']}, wing tips {q['tip']}, landed {q['landed']}, RMS {q['rms']:.3f} m, above {q['above']:.2f}, "
                 f"below {q['below']:.2f}, across {q['across']:.2f}, asks {q['demand']:.2f} m/s2; more than 2 m above on {out['climbs_over_2m'][w]}")
    return out


def committed() -> bool:
    """Is the card, with its settings, in the repository as it stands on disk?"""
    git = lambda *q: subprocess.run(["git", *q], cwd=ROOT, capture_output=True, text=True)
    return git("ls-files", "--error-unmatch", str(CARD)).returncode == 0 and not git("status", "--porcelain", "--", str(CARD)).stdout


def write(card: dict) -> None:
    text = json.dumps(card, indent=1)
    CARD.write_text(re.sub(r"\[[^\[\]{}]*\]", lambda m: " ".join(m[0].split()), text) + "\n")   # (a list on one line)


def run(parts=("choose", "validation", "sensitivity"), progress=print) -> dict:
    """The study, or parts of it, into robotnav/assets/limits.card.json."""
    card = json.loads(CARD.read_text()) if CARD.exists() else {}
    for part in parts:
        t0 = time.time()
        progress(f"== {part}")
        if part == "choose":
            card["choice"] = choose(progress)
            card["settings"] = card["choice"].pop("settings")
        elif part == "sensitivity":
            card[part] = sensitivity(card["settings"], progress)
        elif part == "page":
            card[part] = page(card["settings"], progress)
        elif part == "test":
            if "test" in card:
                raise SystemExit("The test maps have been run: they are run once.")
            if not committed():
                raise SystemExit("Commit the card with the settings before the test maps are run.")
            card[part] = evaluate(TEST_MAPS, card["settings"], progress)
        else:
            card[part] = evaluate(VALIDATION_MAPS, card["settings"], progress)
        progress(f"   ({time.time() - t0:.0f} s)")
        write(card)
    return card


# ---------------------------------------------------------------- the figure
def plot(card: dict, path, which: str = "test") -> None:
    """A dot per trip: today's against the new one, for the drones (each planner's own score) and for Bruce."""
    from .radar import BG, BLUE, DIM, INK, _ax, _style
    plt = _style()
    maps = card[which]
    fig, axes = plt.subplots(3, len(maps), figsize=(13.5, 13.6), dpi=130, facecolor=BG)
    for col, (theme, v) in enumerate(maps.items()):
        for row, what in enumerate(("stealth", "direct", "bruce")):
            ax = axes[row, col]
            name = dict(stealth="drones, stealth", direct="drones, direct", bruce="Bruce")[what]
            _ax(ax, f"{theme.capitalize()}: {name}")
            q = v["bruce"]["dots"] if what == "bruce" else v["drones"]["kinds"][what]["dots"]
            if what == "bruce":
                ax.scatter(q["driven"], q["new"], s=16, color=BLUE, alpha=0.8, lw=0, label="today's route, driven within his limits")
            else:
                ax.scatter(q["flown"], q["new"], s=16, facecolors="none", edgecolors="#ff9d5c", lw=0.9, alpha=0.85, label="today's route, flown within the limits")
                ax.scatter(q["berth"], q["new"], s=16, color=BLUE, alpha=0.8, lw=0, label="today's planner with the same berth, flown so")
            hi = 1.05 * max(max(w) for w in q.values())
            ax.plot([0, hi], [0, hi], color=INK, lw=1.0, ls=(0, (4, 3)), label="equal")
            ax.set_xlim(0, hi)
            ax.set_ylim(0, hi)
            ax.set_aspect("equal")
            unit = "seconds + 10 × seconds in sight" if what == "stealth" else "seconds"
            ax.set_xlabel(f"today's: {unit}")
            if col == 0:
                ax.set_ylabel(f"planned within the limits: {unit}")
                leg = ax.legend(loc="upper left", facecolor=BG, edgecolor="#2a323b", fontsize=8, framealpha=0.85)
                for w in leg.get_texts():
                    w.set_color(INK)
    seeds = {"test": "the test maps", "validation": "the validation maps"}[which]
    fig.text(0.01, 0.008, f"A dot per trip on {seeds}: 20 preset paths and up to {TRIPS} random trips each. Below the line the new route is better.",
             color=DIM, fontsize=9.5)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
