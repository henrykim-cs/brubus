"""The preset paths' routes within the vehicles' limits, as the page carries them (robotnav/assets/limits.routes.json).

Planning takes a browser up to a second or so. With these a shared link opens on its route, and the page's list of paths
fills at once, even where there is no WebAssembly. A flight is kept as its moves and a drive as the headings of its legs;
robotnav/limits.js rebuilds both. Each map's routes come with a fingerprint of the map: on any other the page plans anew.

    python main.py limits routes
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import limits as L
from .airspace import AIR, fly, ground_top, make_airspace
from .terrain import Terrain

ASSET = Path(__file__).with_name("assets") / "limits.routes.json"
DIGITS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
SETTINGS = ("speed", "slow", "accel", "climb", "climb_accel", "berth", "drive", "drive_accel", "turn", "half_gauge",
            "side_full", "side_most", "side_speed")


def pair(n: int) -> str:
    return DIGITS[n // 64] + DIGITS[n % 64]


def table_text() -> str:
    """The table of moves, seven digits each: from, to, levels + 1, cells along x and y + 10, hundredths (two digits)."""
    return "".join("".join(DIGITS[v] for v in (a, b, dk + 1, dx + 10, dy + 10)) + pair(n) for a, b, dk, dx, dy, n in L.make_moves().rows.tolist())


def map_hash(t: Terrain, towers) -> str:
    """A map's fingerprint (32-bit FNV-1a over its numbers as the page holds them; LIMITSJS.mapHash). Heights count to
    the micrometre: the last bits of a map differ with the machine it was made on."""
    i32, f64 = (lambda v, d=d: np.asarray(v, d).ravel().tobytes() for d in ("<i4", "<f8"))
    data = (i32([t.rows, t.cols]) + i32(np.floor(t.height * 1e6 + 0.5)) + i32(t.surface) + i32(t.obstacle) + f64(t.surface_costs)
            + f64([t.max_grade, t.uphill_penalty]) + i32(towers))
    h = 0x811C9DC5
    for b in data:
        h = (h ^ b) * 0x01000193 & 0xFFFFFFFF
    return f"{h:08x}"


def path_routes(t: Terrain, air, legs, start, goal, today=fly, find=L.search) -> dict:
    """One trip: both flights and the drive within the limits, and what today's flights are on paper and flown for real
    ([seconds, seconds in sight]), with the most they ask for sideways (m/s^2). None where there is no way."""
    out, top = {}, ground_top(t)
    pair_of = lambda tr: [round(tr.time, 3), round(L.sight(air, tr, top), 3)]
    for kind in ("stealth", "direct"):
        f, old = L.plan_flight(air, start, goal, kind == "stealth", find=find), today(air, start, goal, kind == "stealth")
        out[kind] = dict(flight=None, claim=None, flown=None, pull=None)
        if f.found:
            time, seen = pair_of(L.track(air, f))
            out[kind]["flight"] = dict(start=f.start, moves="".join(pair(i) for i in f.moves), berth=f.berth, time=time, seen=seen, nodes=f.nodes)
        if old.found:
            claim = L.as_claimed(air, old.voxels)
            out[kind].update(claim=[round(old.time, 3), round(old.seen, 3)], flown=pair_of(L.flown(air, old.voxels)),
                             pull=round(float(L.pull(claim, np.arange(0.0, claim.time, 0.02)).max()), 2))
    d = L.plan_drive(t, start, goal, legs)
    out["drive"] = dict(legs="".join(f"{h:x}" for h in d.legs), time=round(d.time, 3), nodes=d.nodes) if d.found else None
    return out


def map_routes(t: Terrain, presets) -> dict:
    """Every preset path of a map, on the C++ core if it is built (it finds the same routes)."""
    from . import cpp
    core = cpp.available()
    air, legs = (cpp.make_airspace if core else make_airspace)(t), L.make_legs(t)
    engine = dict(today=cpp.fly, find=cpp.limits_search) if core else {}
    return dict(hash=map_hash(t, air.towers), paths=[path_routes(t, air, legs, tuple(p["start"]), tuple(p["goal"]), **engine) for p in presets])


def page_data(maps: dict) -> dict:
    """The whole file: the limits, the table of moves, and each map's routes. maps: {theme: (terrain, presets)}."""
    return dict(limits=dict({k: L.LIMITS[k] for k in SETTINGS}, dz=AIR["dz"]), moves=table_text(),
                maps={theme: map_routes(*m) for theme, m in maps.items()})


def write(maps: dict) -> Path:
    data = page_data(maps)
    rows = lambda m: "".join(f"\n   {json.dumps(p, separators=(',', ':'))}{',' if i + 1 < len(m['paths']) else ''}" for i, p in enumerate(m["paths"]))
    text = ",\n".join(f'  "{k}": {{"hash": "{m["hash"]}", "paths": [{rows(m)}]}}' for k, m in data["maps"].items())
    ASSET.write_text(f'{{"limits": {json.dumps(data["limits"])},\n "moves": "{data["moves"]}",\n "maps": {{\n{text}}}}}\n')
    return ASSET
