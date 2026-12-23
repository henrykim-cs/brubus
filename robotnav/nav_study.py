"""How well a drone finds its way without GPS: the study behind robotnav/nav.py's settings and the README's numbers.

Every row (what the drone carries, and which filter) flies the same missions with the same sensor errors: each map's 20
preset paths and 100 random trips of at least 45 m, several times each with fresh errors, and 24 ten-minute patrols
made of such trips. The settings are chosen on the validation maps (seed 3, the viewer's) by rules fixed beforehand;
the test maps (seed 101) are flown once, with the settings chosen.

Flights are worked out to their end even if they touch something on the way, so the error along the way is measured on
every flight; where the drone first touches something or leaves the map is then read off its true path, which up to
there is the very flight that `navigate` stops. Runs on the C++ core.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import cpp, nav
from .nav import MODE_NAMES, NAV, look_seed
from .radar import mix64, splitmix64
from .terrain import preset_routes, solvable_map
from .tracking import TEST_MAPS, VALIDATION_MAPS

CARD = Path(__file__).with_name("assets") / "nav.card.json"
ROWS = ("inertial", "camera", "laser", "all", "laser-kf", "all-kf")
MARGINS = (0, 1, 2, 3)
TRIPS, KEYS, PATROLS, MINUTES = 100, 10, 24, (1, 2, 5, 10)
LOST_AT = 10.0                     # a patrol whose RMS error in its last minute is over this (m) is lost
FALSE_ALARMS = 1 / 500             # flights the alarm may disturb for nothing
TOUCHING = 0.01                    # flights that may touch something
INSIDE = 0.95
WRONG = 4.0                        # it says it has found itself and is off by more than this (m)


class Course:
    """One map with its missions: plans for each berth, and patrols."""

    def __init__(self, theme: str, seed: int):
        self.theme, self.seed = theme, seed
        t = solvable_map(theme, seed=seed)
        self.air, self.g = cpp.make_airspace(t), nav.ground_of(t)
        key = look_seed(9000 + seed, ("grassland", "desert", "island").index(theme))
        ends = [(tuple(p["start"]), tuple(p["goal"])) for p in preset_routes(t)]
        # a route with the widest berth is a route with every narrower one, so all margins fly the same trips
        ends += [e for e, _, _ in nav.trips(self.g, self.air, key, max(MARGINS), n=TRIPS, engine=cpp)]
        self.ends, self._plans, self._patrols, self.key = ends, {}, {}, key

    def plans(self, margin):
        if margin not in self._plans:
            out = []
            for a, b in self.ends:
                fl = cpp.fly(cpp.wide_berth(self.air, [a, b], margin) if margin else self.air, a, b)
                assert fl.found, (self.theme, a, b, margin)
                out.append(nav.plan_of(self.air, fl.voxels))
            self._plans[margin] = out
        return self._plans[margin]

    def patrols(self, margin):
        if margin not in self._patrols:
            self._patrols[margin] = [nav.patrol(self.g, self.air, look_seed(self.key, 100 + k), margin, engine=cpp) for k in range(PATROLS)]
        return self._patrols[margin]

    def fly(self, mode, margin, keys=KEYS, off=0.0, bound=False, **settings) -> list[dict]:
        """Every mission `keys` times; a summary of each flight. off: start this many metres from where it thinks."""
        plans = self.plans(margin)
        which = [i for i in range(len(plans)) for _ in range(keys)]
        ks = [look_seed(self.key, 1000 + k) for k in range(len(which))]
        turn = [2 * math.pi * k / 7.3 for k in range(len(which))]
        runs = nav.flights(self.g, plans, which, ks, [mode] * len(which), engine="cpp", stop=False, bound=bound,
                           off=[(off * math.cos(a), off * math.sin(a)) for a in turn], **settings)
        return [dict(self.ending(r, plans[i][1]), mission=i, inside=float((r.off <= r.r95)[:r.route + 1].mean()),
                     mse=float((r.off[:r.route + 1] ** 2).mean()), alarms=list(r.alarms), steps=r.route + 1,
                     mcrb=float((r.bound[:r.route + 1] ** 2).mean()) if bound else None) for i, r in zip(which, runs)]

    def lost(self, keys=KEYS, **settings) -> dict:
        """Waking up lost on every mission, `keys` times: when it had found itself, how wrong it then was, how it ended."""
        which = [i for i in range(len(self.ends)) for _ in range(keys)]
        runs = nav.wakes(self.g, self.air, [self.ends[i] for i in which], [look_seed(self.key, 200000 + k) for k in range(len(which))],
                         engine="cpp", **settings)
        n, ok = len(runs), [r for r in runs if r.found >= 0]
        after = np.array([r.found for r in ok]) * NAV["dt"]
        off = np.array([r.off[r.found] for r in ok])
        down = np.array([r.error for r in runs if r.end == "landed"])
        rise = np.array([np.argmax(r.true[:, 2] >= r.true[:r.found + 1, 2].max() - 1.0) for r in ok]) * NAV["dt"]
        return dict(flights=n, found=len(ok) / n, median=float(np.median(after)), p90=float(np.percentile(after, 90)), rise=float(np.median(rise)),
                    wrong=int((off > WRONG).sum()), start=float(np.median([r.off[0] for r in runs])),
                    landed=len(down) / n, touched=sum(r.end == "touched" for r in runs) / n, left=sum(r.end == "left" for r in runs) / n,
                    error=float(np.median(down)), error_p95=float(np.percentile(down, 95)))

    def ending(self, r, total) -> dict:
        """How the flight ends by navigate's rules, read off a run that was not stopped."""
        g, t = self.g, np.arange(len(r.true)) * NAV["dt"]
        x, y, h = r.true.T
        left = ~g.inside(x, y)
        touch = ~left & (t >= 2.0) & (t < total + NAV["hold"]) & (h < g.top.ravel()[g.cell(x, y)])
        stop = np.flatnonzero(left | touch)
        if len(stop):
            return dict(end="left" if left[stop[0]] else "touched", at=float(t[stop[0]]), error=None)
        return dict(end="landed", at=r.seconds, error=r.error)

    def patrol(self, mode, margin, bound=False, keys=1, **settings) -> list[dict]:
        """The patrols, `keys` times each: each one's error at every second, and what its filter said."""
        plans = self.patrols(margin)
        n = len(plans) * keys
        runs = nav.flights(self.g, plans, [k % len(plans) for k in range(n)], [look_seed(self.key, 50000 + k) for k in range(n)], [mode] * n,
                           engine="cpp", stop=False, land=False, bound=bound, **settings)
        out = []
        for r in runs:
            sq = r.off[:6000].reshape(10, 600) ** 2
            q = dict(off=r.off[::10], mse=sq.mean(axis=1), inside=float((r.off <= r.r95).mean()), alarms=len(r.alarms))
            if bound:
                q["mcrb"] = (r.bound[:6000].reshape(10, 600) ** 2).mean(axis=1)
            out.append(q)
        return out


_COURSES: dict = {}


def courses(maps) -> list[Course]:
    for m in maps:
        if m not in _COURSES:
            _COURSES[m] = Course(*m)
    return [_COURSES[m] for m in maps]


# ---------------------------------------------------------------- scores
def score(fl: list[dict]) -> dict:
    down = np.array([f["error"] for f in fl if f["end"] == "landed"])
    n = len(fl)
    return dict(flights=n, landed=len(down) / n, touched=sum(f["end"] == "touched" for f in fl) / n,
                left=sum(f["end"] == "left" for f in fl) / n, median=float(np.median(down)),
                p95=float(np.percentile(down, 95)), within2=float((down <= 2).mean()),
                within2_of_all=float((down <= 2).sum() / n), rms=math.sqrt(np.mean([f["mse"] for f in fl])),
                inside=float(np.mean([f["inside"] for f in fl])), alarmed=float(np.mean([bool(f["alarms"]) for f in fl])))


def score_patrols(ps: list[dict]) -> dict:
    mse = np.array([p["mse"] for p in ps])
    return dict(patrols=len(ps), rms={m: math.sqrt(mse[:, m - 1].mean()) for m in MINUTES},
                median={m: float(np.median(np.sqrt(mse[:, m - 1]))) for m in MINUTES},
                lost=int((np.sqrt(mse[:, 9]) > LOST_AT).sum()), inside=float(np.mean([p["inside"] for p in ps])),
                alarms_per_hour=sum(p["alarms"] for p in ps) / (len(ps) * 600 / 3600))


def paired(a: list[dict], b: list[dict], missions: int, draws: int = 2000, seed: int = 5) -> dict:
    """A paired bootstrap over the missions: the same resample of them scored for both rows, and the 95% interval of
    each difference (a - b): the RMS error on the way (m), and the share of flights that touch something or leave."""
    rng = splitmix64(mix64(seed))
    by = lambda fl, f: np.array([np.mean([f(q) for q in fl if q["mission"] == m]) for m in range(missions)])
    ma, mb = by(a, lambda q: q["mse"]), by(b, lambda q: q["mse"])
    ba, bb = by(a, lambda q: q["end"] != "landed"), by(b, lambda q: q["end"] != "landed")
    pick = np.array([[int(rng() * missions) for _ in range(missions)] for _ in range(draws)])
    rms = np.sqrt(ma[pick].mean(axis=1)) - np.sqrt(mb[pick].mean(axis=1))
    bad = ba[pick].mean(axis=1) - bb[pick].mean(axis=1)
    return dict(rms=[float(np.percentile(rms, q)) for q in (2.5, 97.5)], bad=[float(np.percentile(bad, q)) for q in (2.5, 97.5)])


# ---------------------------------------------------------------- the choices, on the validation maps
def choose(progress=print) -> dict:
    """The settings, one at a time, each by its own rule: what the filters assume of the map's error, the particles,
    the alarm's level, the berth."""
    cs, out = courses(VALIDATION_MAPS), {}
    base = dict(map_assumed=NAV["map_assumed"], particles=NAV["particles"], alarm=NAV["alarm"])
    margin = NAV["margin"]

    progress("map error assumed: the smallest with the truth inside r95 at least 95% of the time on every map (laser and map, and all sensors)")
    rows = []
    for v in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        s = {c.theme: score(c.fly("all", margin, **{**base, "map_assumed": v})) for c in cs}
        l = {c.theme: score(c.fly("laser", margin, **{**base, "map_assumed": v})) for c in cs}
        p = {c.theme: score_patrols(c.patrol("all", margin, **{**base, "map_assumed": v})) for c in cs}
        rows.append(dict(value=v, inside={k: q["inside"] for k, q in s.items()}, inside_laser={k: q["inside"] for k, q in l.items()},
                         inside_patrols={k: q["inside"] for k, q in p.items()}, rms={k: q["rms"] for k, q in s.items()},
                         rms_laser={k: q["rms"] for k, q in l.items()}))
        progress(f"  {v:.2f} m: inside " + _by(rows[-1]["inside"], "{:.1%}") + "; laser and map " + _by(rows[-1]["inside_laser"], "{:.1%}")
                 + "; patrols " + _by(rows[-1]["inside_patrols"], "{:.1%}") + "; RMS " + _by(rows[-1]["rms"], "{:.2f}")
                 + ", " + _by(rows[-1]["rms_laser"], "{:.2f}"))
    good = [r["value"] for r in rows if min(*r["inside"].values(), *r["inside_laser"].values()) >= INSIDE]
    base["map_assumed"] = good[0] if good else rows[-1]["value"]
    out["map_assumed"] = dict(chosen=base["map_assumed"], met=bool(good), tried=rows)
    progress(f"  -> {base['map_assumed']}")

    progress("particles: the fewest whose patrols are within 5% of 10,000 particles' error (RMS over the ten minutes) and lose no more")
    rows = []
    for n in (300, 1000, 2000, 3000, 5000, 10000):
        r = dict(value=n, rms={}, lost={})
        for c in cs:
            for mode in ("laser", "all"):
                ps = c.patrol(mode, margin, keys=4, **{**base, "particles": n})
                k = f"{c.theme} {mode}"
                r["rms"][k] = math.sqrt(np.median([p["mse"].mean() for p in ps]))   # (the median patrol: a lost one would drown the rest)
                r["lost"][k] = score_patrols(ps)["lost"]
        rows.append(r)
        progress(f"  {n:>6}: error {_by(r['rms'], '{:.3f}')}; lost {sum(r['lost'].values())} of {4 * len(r['lost']) * PATROLS}")
    top = rows[-1]
    good = [r["value"] for r in rows if all(r["rms"][k] <= 1.05 * top["rms"][k] and r["lost"][k] <= top["lost"][k] for k in top["rms"])]
    base["particles"] = good[0]
    out["particles"] = dict(chosen=good[0], tried=rows)
    progress(f"  -> {good[0]}")

    progress(f"alarm: the lowest level that disturbs at most 1 in {round(1 / FALSE_ALARMS)} ordinary flights (laser and map, and all sensors)")
    rows = []
    for v in (1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5):
        r = dict(value=v, false={}, caught={}, after={}, per_hour={})
        for mode in ("laser", "all"):
            a = [f for c in cs for f in c.fly(mode, margin, **{**base, "alarm": v})]
            b = [f for c in cs for f in c.fly(mode, margin, keys=2, off=10.0, **{**base, "alarm": v})]
            r["false"][mode] = float(np.mean([bool(f["alarms"]) for f in a]))
            r["caught"][mode] = float(np.mean([bool(f["alarms"]) for f in b]))
            r["after"][mode] = float(np.median([f["alarms"][0] for f in b if f["alarms"]]))
            r["per_hour"][mode] = float(np.mean([score_patrols(c.patrol(mode, margin, **{**base, "alarm": v}))["alarms_per_hour"] for c in cs]))
        rows.append(r)
        progress(f"  {v}: false {_by(r['false'], '{:.2%}')}; catches 10 m off {_by(r['caught'], '{:.1%}')} after {_by(r['after'], '{:.1f}')} s; "
                 f"{_by(r['per_hour'], '{:.2f}')} an hour on patrol")
    good = [r["value"] for r in rows if max(r["false"].values()) <= FALSE_ALARMS]
    base["alarm"] = good[0] if good else rows[-1]["value"]
    out["alarm"] = dict(chosen=base["alarm"], met=bool(good), tried=rows)
    progress(f"  -> {base['alarm']}")

    progress(f"margin: the smallest, never under 2 m, with at most {TOUCHING:.0%} of flights touching something (all sensors)")
    rows = []
    for m in MARGINS:
        fl = {c.theme: c.fly("all", m, keys=2 * KEYS, **base) for c in cs}
        s = {k: score(v) for k, v in fl.items()}
        secs = {c.theme: sum(p[1] for p in c.plans(m)) / sum(p[1] for p in c.plans(0)) for c in cs}
        rows.append(dict(value=m, touched={k: q["touched"] for k, q in s.items()}, time=secs,
                         all=float(np.mean([f["end"] == "touched" for v in fl.values() for f in v]))))
        progress(f"  {m} m: touch {_by(rows[-1]['touched'], '{:.2%}')}, together {rows[-1]['all']:.2%}; flight time x {_by(secs, '{:.3f}')}")
    good = [r["value"] for r in rows if r["value"] >= 2 and r["all"] <= TOUCHING]
    base["margin"] = good[0] if good else min((r for r in rows if r["value"] >= 2), key=lambda r: r["all"])["value"]
    out["margin"] = dict(chosen=base["margin"], met=bool(good), tried=rows)
    progress(f"  -> {base['margin']}")
    out["settings"] = base
    return out


def _by(d: dict, fmt: str) -> str:
    return " / ".join(fmt.format(v) for v in d.values())


# ---------------------------------------------------------------- the rows
def evaluate(maps, settings: dict, progress=print) -> dict:
    """Every row on every mission of the maps, and on the patrols."""
    s = dict(settings)
    margin = s.pop("margin")
    out = {}
    for c in courses(maps):
        fl = {m: c.fly(m, margin, bound=True, **s) for m in ROWS}
        pt = {m: c.patrol(m, margin, bound=True, **s) for m in ROWS}
        rows = {}
        for m in ROWS:
            q = np.array([p["off"][:601] for p in pt[m]])
            rows[m] = dict(score(fl[m]), presets=score([f for f in fl[m] if f["mission"] < 20]), patrol=score_patrols(pt[m]),
                           bound=math.sqrt(np.mean([f["mcrb"] for f in fl[m]])),
                           bound_patrol={k: math.sqrt(np.mean([p["mcrb"][k - 1] for p in pt[m]])) for k in MINUTES},
                           curve={k: [round(float(v), 3) for v in np.percentile(q, p, axis=0)[::5]] for k, p in (("p10", 10), ("p50", 50), ("p90", 90))})
        pairs = {f"{a} - {b}": paired(fl[a], fl[b], len(c.ends))
                 for a, b in (("all", "camera"), ("all", "laser"), ("laser", "laser-kf"), ("all", "all-kf"))}
        # the bound counts the ground's slopes only, and trees are landmarks too: like for like is without them
        bare = {}
        for m in ("laser", "all"):
            ps = [p for p in c.patrol(m, margin, bound=True, keys=4, canopy=0.0, **s) if math.sqrt(p["mse"][9]) <= LOST_AT]
            bare[m] = math.sqrt(np.mean([p["mse"][1:].mean() for p in ps]) / np.mean([p["mcrb"][1:].mean() for p in ps]))
        alarm = {}
        for m in ("laser", "all"):
            b = c.fly(m, margin, keys=2, off=10.0, **s)
            hit = [f["alarms"][0] for f in b if f["alarms"]]
            alarm[m] = dict(false=float(np.mean([bool(f["alarms"]) for f in fl[m]])), caught=len(hit) / len(b), after=float(np.median(hit)))
        berth = sum(p[1] for p in c.plans(margin)) / sum(p[1] for p in c.plans(0)) - 1.0
        out[c.theme] = dict(rows=rows, paired=pairs, alarm=alarm, berth_time=berth, over_bound_without_trees=bare)
        progress(f"{c.theme} (seed {c.seed}): {len(c.ends)} missions x {KEYS}, {PATROLS} patrols; the berth costs {berth:.1%} more time")
        for m in ROWS:
            r, p = rows[m], rows[m]["patrol"]
            progress(f"  {MODE_NAMES[m]:<24} down {r['median']:5.2f} ({r['p95']:5.2f}) m, within 2 m {r['within2']:4.0%}; touch {r['touched']:5.1%}, "
                     f"leave {r['left']:5.1%}; RMS {r['rms']:5.2f} (bound {r['bound']:5.2f}); in r95 {r['inside']:5.1%}; patrols "
                     + " ".join(f"{v:.2f}" for v in p["rms"].values()) + f" (tenth's median {p['median'][10]:.2f}, bound {r['bound_patrol'][10]:.2f}), in r95 {p['inside']:.1%}, "
                     f"lost {p['lost']}, {p['alarms_per_hour']:.2f} alarms/h")
        for k, v in pairs.items():
            progress(f"  {k:<18} RMS {v['rms'][0]:+.2f} to {v['rms'][1]:+.2f} m, not landing {v['bad'][0]:+.1%} to {v['bad'][1]:+.1%}")
        progress("  without trees and rocks, RMS over the bound on patrols (minutes 2 to 10): "
                 + ", ".join(f"{k} {v:.2f}" for k, v in bare.items()))
        for k, v in alarm.items():
            progress(f"  alarm, {k:<6} false {v['false']:.2%}, catches {v['caught']:.1%} after {v['after']:.1f} s")
    return out


def lost(settings: dict, progress=print) -> dict:
    """Waking up lost, on the validation maps (where its rules were chosen) and on the test maps."""
    s = {k: v for k, v in settings.items()}
    out = {}
    for name, maps in (("validation", VALIDATION_MAPS), ("test", TEST_MAPS)):
        out[name] = {c.theme: c.lost(**s) for c in courses(maps)}
        for k, r in out[name].items():
            progress(f"  {name} {k:<10} {r['flights']} flights, {r['start']:.0f} m wrong at the start (median): found {r['found']:.1%}, after {r['median']:.1f} s "
                     f"(90%: {r['p90']:.1f} s; {r['rise']:.1f} s of it rising), {r['wrong']} over {WRONG:.0f} m wrong; land {r['landed']:.1%}, "
                     f"{r['error']:.2f} ({r['error_p95']:.2f}) m from the pad, touch {r['touched']:.1%}, leave {r['left']:.1%}")
    return out


def sensitivity(settings: dict, progress=print) -> dict:
    """How the answer moves with the map's error, the inertial unit's grade and the particles (validation maps)."""
    s = dict(settings)
    margin, k = s.pop("margin"), settings["map_assumed"] / NAV["map"]
    sweeps = dict(map=[dict(map=v, map_assumed=v * k) for v in (0.1, 0.25, 0.5, 1.0)],       # (assumed in the same proportion)
                  ins_a=[dict(ins_a=v) for v in (0.01, 0.02, 0.05, 0.1)],
                  particles=[dict(particles=v) for v in (300, 1000, 3000, 10000)])
    out = {}
    for name, tries in sweeps.items():
        out[name] = []
        for kw in tries:
            r = dict(value=kw[name])
            for m in ("laser", "all"):
                fl = [f for c in courses(VALIDATION_MAPS) for f in c.fly(m, margin, keys=4, **{**s, **kw})]
                pt = [p for c in courses(VALIDATION_MAPS) for p in c.patrol(m, margin, **{**s, **kw})]
                a, b = score(fl), score_patrols(pt)
                r[m] = dict(median=a["median"], p95=a["p95"], touched=a["touched"], inside=a["inside"], tenth=b["median"][10], lost=b["lost"])
            out[name].append(r)
            progress(f"  {name} {kw[name]:<6} " + "; ".join(
                f"{m}: down {r[m]['median']:.2f} ({r[m]['p95']:.2f}) m, touch {r[m]['touched']:.1%}, in r95 {r[m]['inside']:.1%}, "
                f"tenth minute {r[m]['tenth']:.2f} m, lost {r[m]['lost']} of {3 * PATROLS}" for m in ("laser", "all")))
    return out


def run(parts=("choose", "validation", "sensitivity", "test", "lost"), progress=print) -> dict:
    """The study, or parts of it, into robotnav/assets/nav.card.json."""
    card = json.loads(CARD.read_text()) if CARD.exists() else {}
    for part in parts:
        t0 = time.time()
        progress(f"== {part}")
        if part == "choose":
            card["choice"] = choose(progress)
            card["settings"] = card["choice"].pop("settings")
        elif part == "lost":
            card[part] = lost(card["settings"], progress)
        elif part == "sensitivity":
            card[part] = sensitivity(card["settings"], progress)
        else:
            card[part] = evaluate(VALIDATION_MAPS if part == "validation" else TEST_MAPS, card["settings"], progress)
        progress(f"   ({time.time() - t0:.0f} s)")
        CARD.write_text(json.dumps(card, indent=1))
    return card


# ---------------------------------------------------------------- the figure
TINT = {"inertial": "#d95926", "camera": "#3987e5", "laser": "#199e70", "all": "#c98500", "laser-kf": "#9085e9", "all-kf": "#d55181"}


def plot(card: dict, path, which: str = "test") -> None:
    """Error against time over the ten-minute patrols, one panel per map: each row's median and its 10-90% band."""
    from .radar import BG, DIM, INK, _ax, _style
    plt = _style()
    maps = card[which]
    fig, axes = plt.subplots(1, len(maps), figsize=(15.5, 6.0), dpi=130, facecolor=BG, sharey=True)
    for ax, (theme, v) in zip(axes, maps.items()):
        _ax(ax, theme.capitalize())
        for m in ROWS:
            q = v["rows"][m]["curve"]
            t = np.arange(len(q["p50"])) * 5 / 60                        # a point every 5 s
            lo, mid, hi = (np.maximum(q[k], 0.02) for k in ("p10", "p50", "p90"))
            kf = m.endswith("-kf")
            ax.fill_between(t, lo, hi, color=TINT[m], alpha=0.10 if kf else 0.16, lw=0)
            ax.plot(t, mid, color=TINT[m], lw=1.6 if kf else 2.0, ls=(0, (4, 2)) if kf else "-", label=MODE_NAMES[m])
        ax.set_yscale("log")
        ax.set_ylim(0.05, 10000)
        ax.set_xlim(0, 10)
        ax.set_yticks([0.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1,000", "10,000"])
        ax.set_xlabel("minutes since GPS dropped out")
    axes[0].set_ylabel("how far off it is (m)")
    leg = fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=6, facecolor=BG, edgecolor=BG, fontsize=9.5)
    for q in leg.get_texts():
        q.set_color(INK)
    seeds = {"test": "the test maps", "validation": "the validation maps"}[which]
    fig.text(0.01, 0.01, f"{PATROLS} ten-minute patrols on each of {seeds}. Lines: the median patrol; bands: 10% to 90% of them. "
             "The scale is logarithmic.", color=DIM, fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 0.94))
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
