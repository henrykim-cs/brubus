"""Command-line entry point.

    python main.py demo                 # compare algorithms on one map + GIF
    python main.py demo --map maze --diagonal
    python main.py benchmark            # full sweep -> CSV + charts
    python main.py benchmark --quick
    python main.py course               # 3D viewer with grassland, desert and island maps
    python main.py route --map desert --start 80,10 --goal 12,85   # same as two clicks in the viewer
    python main.py paths --map island    # the 20 preset paths (More paths in the viewer)
    python main.py route --map island --preset 3
    python main.py terrain-bench        # sweep hilliness / grade limit / obstacles
    python main.py score-route my_route.json   # score a route drawn in the 3D viewer
    python main.py explore --map desert --preset 19 --sensor 5   # drive seeing 5 m, re-planning with D* Lite
    python main.py explore-bench        # every preset at 5, 10 and 20 m: time lost, D* Lite vs A* from scratch
    python main.py fly --map desert --preset 19   # the air route: a drone flies out of the watchtowers' sight
    python main.py route --map desert --preset 19 --engine cpp   # the same, computed by the C++ core
    python main.py export               # map files for the C++ tool (cpp/build/robotnav route maps/desert.map ...)
    python main.py parity               # the C++ core against the Python reference: identical results, and the speed-up
    python main.py dataset build        # the learning data: 450 maps labelled with the true time to their goals
    python main.py dataset check        # checksums, splits, and labels re-derived by the Python reference
    python main.py dataset baseline     # how much A* searches with today's estimate, and with a perfect one
    python main.py learn train          # train the network that estimates the time left (needs PyTorch)
    python main.py learn eval           # the benchmark: the network and landmarks against the classical planners
    python main.py route --map desert --preset 19 --landmarks   # add A* guided by 8 landmarks to the race
    python main.py speeds learn         # Bruce learns his terrain speeds from his driving, plain and exploring (PyTorch)
    python main.py speeds eval          # plan with what he learned on maps he never drove, scored in the true world
    python main.py nav show --map island --preset 20   # flying without GPS: 40 flights of one route, drawn
    python main.py nav study            # the study: settings chosen on the validation maps, then the test maps once
    python main.py nav bench            # how long a flight without GPS takes to work out, on each engine
    python main.py limits show --map island --preset 20   # motion limits: today's flight and one planned with them, drawn
    python main.py limits study           # the study: settings chosen on the validation maps (--part test: the test maps, once)
    python main.py limits routes        # the preset paths' routes within the limits, as the page carries them
    python main.py limits bench         # how long the planning takes in Python, C++ and WebAssembly, and whether they agree
    python main.py vision build         # stage 4: camera frames from stage 1's maps, every pixel labelled
    python main.py vision check         # checksums, splits, and frames rendered again bit for bit
    python main.py vision train         # two baselines and the network that sees the ground (PyTorch)
    python main.py vision choose        # each way of seeing's drive settings, chosen on validation maps
    python main.py vision eval          # how well each one sees, then drives that plan with what it sees
    python main.py vision heights       # stage 4g: a guess for every cell's ground from the heights (PyTorch)
    python main.py vision fill          # stage 4h: a network fills in the ground he hasn't seen (PyTorch)
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from robotnav import ALGORITHMS, maze_grid, random_grid, rooms_grid
from robotnav.grid import solvable
from robotnav.benchmark import plot_benchmark, run_benchmark, run_map_type_benchmark, summarize
from robotnav.visualize import animate_search, plot_comparison

OUT = Path("output")
ROOT = Path(__file__).resolve().parent
PAGES_URL = "https://henrykim-cs.github.io/brubus/"   # where GitHub Pages serves docs/


def demo(args) -> None:
    OUT.mkdir(exist_ok=True)
    gen = {"random": random_grid, "maze": maze_grid, "rooms": rooms_grid}[args.map]
    kw = dict(diagonal=args.diagonal, seed=args.seed)
    if args.map == "random":
        grid = solvable(gen, args.size, args.size, args.density, terrain=args.terrain, **kw)
    else:
        grid = solvable(gen, args.size, args.size, **kw)

    results = [fn(grid) for fn in ALGORITHMS.values()]
    print(f"{'algorithm':<20}{'cost':>9}{'expanded':>10}{'frontier':>10}{'ms':>9}")
    for r in results:
        print(f"{r.algorithm:<20}{r.cost:>9.2f}{r.nodes_expanded:>10}"
              f"{r.max_frontier:>10}{r.runtime_ms:>9.2f}")

    moves = "8-way" if args.diagonal else "4-way"
    tag = f"{args.map}_{args.size}_{moves}"
    plot_comparison(grid, results, OUT / f"compare_{tag}.png",
                    title=f"{args.map} map · {args.size}×{args.size} · {moves}")
    astar_res = next(r for r in results if r.algorithm == "A*")
    animate_search(grid, astar_res, OUT / f"astar_{tag}.gif")
    print(f"\nSaved images to {OUT.resolve()}")


def benchmark(args) -> None:
    OUT.mkdir(exist_ok=True)
    if args.quick:
        df = run_benchmark(sizes=(20, 40), densities=(0.1, 0.3), trials=3)
    else:
        df = run_benchmark(trials=args.trials)
    df.to_csv(OUT / "benchmark_results.csv", index=False)

    print("\n=== Overall (all conditions) ===")
    print(summarize(df).to_string())
    print("\n=== By movement model ===")
    print(summarize(df, by=("moves", "algorithm")).to_string())

    mt = run_map_type_benchmark(trials=3 if args.quick else 10)
    mt.to_csv(OUT / "map_type_results.csv", index=False)
    print("\n=== By map type (41×41, 4-way) ===")
    print(mt.groupby(["map", "algorithm"])[["nodes_expanded", "runtime_ms", "optimality"]]
            .mean().round(3).to_string())

    for p in plot_benchmark(df, OUT):
        print("chart:", p)


def _cell(text: str) -> tuple[int, int]:
    """'80,10', '80, 10', '80 10' or '(80, 10)' -> (80, 10): the same forms the viewer's position boxes take."""
    parts = [v for v in re.split(r"[,;\s]+", text.strip().strip("()[]").strip()) if v]
    if len(parts) != 2 or not all(re.fullmatch(r"-?\d+", v) for v in parts):
        raise SystemExit(f"Give a cell as row,col (for example 80,10), not {text!r}.")
    return int(parts[0]), int(parts[1])


def _print_results(t, results, extra=()) -> None:
    rows = [(r.algorithm.split(" (")[0], r.cost, t.path_stats(r.path), r.nodes_expanded, r.runtime_ms)
            for r in results if r.found] + list(extra)
    best = min(r[1] for r in rows)
    print(f"  {'planner':<16}{'time':>8}{'vs best':>9}{'dist m':>8}{'climb m':>9}{'rough m':>9}{'searched':>10}{'ms':>8}")
    for name, cost, st, nodes, ms in sorted(rows, key=lambda r: (round(r[1], 6), r[3] is None, r[3] or 0)):
        m, sec = divmod(round(cost), 60)
        print(f"  {name:<16}{m:>5}:{sec:02d}{(cost / best - 1) * 100:>+8.1f}%{st['distance_m']:>8.0f}"
              f"{st['climb_m']:>9.1f}{st['rough_m']:>9.0f}{'—' if nodes is None else nodes:>10}"
              f"{'—' if ms is None else f'{ms:.1f}':>8}")


def _race(t, start, goal, engine=None):
    """The five planners plus the hill-blind shortest route, as the viewer's stage board shows them."""
    if engine is not None:
        return engine.race(t, start, goal)
    from robotnav.terrain import plan_pair, shortest_route
    return plan_pair(t, start, goal) + [shortest_route(t, start, goal)]


def _engine(args):
    """robotnav.cpp (the C++ core) for --engine cpp, None for the Python reference."""
    if getattr(args, "engine", "python") != "cpp":
        return None
    from robotnav import cpp
    try:
        cpp.core()
    except ImportError as e:
        raise SystemExit(str(e))
    return cpp


def course(args) -> None:
    """Build the 3D viewer with the grassland, desert and island maps and their 20 preset paths."""
    from robotnav.scene3d import map_scene, write_viewer
    from robotnav.terrain import THEMES, solvable_map

    OUT.mkdir(exist_ok=True)
    maps = [solvable_map(theme, seed=args.seed, size=args.size, max_grade=args.grade) for theme in THEMES]
    scenes = [map_scene(t) for t in maps]
    out = write_viewer(maps, OUT / "course_3d.html", scenes=scenes)
    site = write_viewer(maps, ROOT / "docs" / "index.html", scenes=scenes, site_url=PAGES_URL)   # the live demo
    (site.parent / ".nojekyll").touch()             # GitHub Pages: serve the files as they are
    for t, sc in zip(maps, scenes):
        ps = sc["presets"]
        longer = [p["short_time"] / p["time"] - 1 for p in ps]
        print(f"{t.meta['theme'].title():<10} (seed {t.meta['seed']}): {len(ps)} preset paths; on them the hill-blind "
              f"shortest route takes {min(longer):.0%} to {max(longer):.0%} longer than the quickest")
    print(f"\n3D viewer: {out.resolve()}  (open in a browser)")
    print(f"Live demo page (GitHub Pages serves docs/): {site.resolve()}")
    print("List a map's paths with: python main.py paths --map grassland")


def route(args) -> None:
    """Race the planners between any two cells, exactly like setting START and FINISH in the viewer."""
    from robotnav.terrain import solvable_map

    t = solvable_map(args.map, seed=args.seed, size=args.size, max_grade=args.grade)
    start, goal = _trip(args, t)
    engine = _engine(args)
    results = _race(t, start, goal, engine)
    if getattr(args, "landmarks", False):                   # A* guided by 8 landmarks: the same route, fewer cells
        if engine is not None:
            results.append(engine.astar_landmarks(t, engine.pick_landmarks(t), start, goal))
        else:
            from robotnav import landmarks
            results.append(landmarks.astar(t, landmarks.pick(t), start, goal))
    print(f"{t.meta['theme'].title()} (seed {t.meta['seed']}): start {start} -> destination {goal}")
    if not any(r.found for r in results):
        raise SystemExit("No drivable route between those cells: one is walled in by obstacles, water or steep slopes.")
    _print_results(t, results)


def terrain_bench(args) -> None:
    from robotnav.terrain_bench import plot_terrain_benchmark, run_terrain_benchmark

    OUT.mkdir(exist_ok=True)
    df = run_terrain_benchmark(trials=args.trials)
    df.to_csv(OUT / "terrain_results.csv", index=False)
    for factor in ("hilliness", "max_grade", "obstacles"):
        part = df[df.factor == factor]
        print(f"\n=== varying {factor} ===")
        tbl = (part.groupby(["order", "level", "algorithm"])
                   [["success", "time_ratio", "climb_m", "nodes", "ms"]].mean().round(2))
        print(tbl.droplevel("order").to_string())
    for p in plot_terrain_benchmark(df, OUT):
        print("chart:", p)


def paths(args) -> None:
    """List each map's 20 preset paths (More paths in the viewer)."""
    from robotnav.terrain import THEMES, preset_routes, solvable_map

    clock = lambda sec: "{}:{:02d}".format(*divmod(round(sec), 60))
    for theme in ([args.map] if args.map else THEMES):
        t = solvable_map(theme, seed=args.seed, size=args.size, max_grade=args.grade)
        print(f"\n{theme.title()} (seed {t.meta['seed']}): quickest route over the hills vs the hill-blind shortest route")
        print(f"  {'path':<5}{'from → to':<17}{'start':>10}{'destination':>13}{'quickest':>10}{'shortest':>10}"
              f"{'longer':>8}{'dist m':>8}")
        for k, pr in enumerate(preset_routes(t), start=1):
            print(f"  P{k:<4}{pr['name']:<17}{str(pr['start']):>10}{str(pr['goal']):>13}{clock(pr['time']):>10}"
                  f"{clock(pr['short_time']):>10}{pr['short_time'] / pr['time'] - 1:>+8.0%}{pr['distance_m']:>8.0f}")


def _trip(args, t):
    """Start and destination from --preset, or --start/--goal (default: the map's flags), checked like the viewer does."""
    if args.preset is not None and (args.start or args.goal):
        raise SystemExit("Use --preset, or --start and --goal, not both.")
    start = _cell(args.start) if args.start else t.start
    goal = _cell(args.goal) if args.goal else t.goal
    if args.preset is not None:
        from robotnav.terrain import preset_routes
        presets = preset_routes(t)
        if not 1 <= args.preset <= len(presets):
            raise SystemExit(f"Pick a preset from 1 to {len(presets)}.")
        start, goal = presets[args.preset - 1]["start"], presets[args.preset - 1]["goal"]
    for name, (r, c) in (("start", start), ("destination", goal)):
        if not (0 <= r < t.rows and 0 <= c < t.cols):
            raise SystemExit(f"The {name} {(r, c)} is outside the {t.rows}x{t.cols} map.")
        if t.blocked[r, c]:
            raise SystemExit(f"The {name} {(r, c)} is on an obstacle or water. Pick an open cell.")
    if start == goal:
        raise SystemExit("The start and destination are the same cell. Pick two different cells.")
    return tuple(start), tuple(goal)


PRIOR_WORDS = {"none": "knowing nothing beforehand", "elevation": "knowing the hills but not the obstacles",
               "map": "knowing the map but not the roadblocks"}


def explore(args) -> None:
    """Drive with a limited sensor, re-planning with D* Lite: the viewer's D* Lite row."""
    from robotnav.replan import Roadblock, sensor_drive
    from robotnav.terrain import solvable_map

    t = solvable_map(args.map, seed=args.seed, size=args.size, max_grade=args.grade)
    start, goal = _trip(args, t)
    engine = _engine(args)
    blocks = [Roadblock(_cell(b)) for b in (args.block or [])]
    for b in blocks:
        if not (0 <= b.cell[0] < t.rows and 0 <= b.cell[1] < t.cols):
            raise SystemExit(f"The roadblock {b.cell} is outside the {t.rows}x{t.cols} map.")
        if t.blocked[b.cell] or b.cell in (start, goal):
            raise SystemExit(f"A roadblock at {b.cell} would sit on an obstacle, water, the start or the destination.")
    drive = sensor_drive if engine is None else engine.sensor_drive
    run = drive(t, start, goal, sensor_range=args.sensor, prior=args.prior, roadblocks=blocks, check=True)
    clock = lambda sec: "{}:{:02d}".format(*divmod(round(sec), 60))
    print(f"{t.meta['theme'].title()} (seed {t.meta['seed']}): start {start} -> destination {goal}, "
          f"sensor {args.sensor:g} m, {PRIOR_WORDS[args.prior]}" + (f", {len(blocks)} roadblock(s)" if blocks else ""))
    if not run.found:
        raise SystemExit("The rover could not reach the destination: the roadblocks wall it off.")
    cells = [divmod(i, t.cols) for i in run.driven]
    more = run.astar_work / max(1, run.dstar_work)
    print(f"  drive time       {clock(run.time):>7}   {run.extra:+.1%} on A* with the whole map known ({clock(run.optimal)})")
    print(f"  distance         {t.path_stats(cells)['distance_m']:>5.0f} m   in {len(cells) - 1} moves")
    print(f"  re-plans         {run.replans:>7}   times newly sensed ground broke the plan")
    print(f"  D* Lite work     {run.dstar_work:>7,}   cells expanded over the whole drive")
    print(f"  A* from scratch  {run.astar_work:>7,}   cells, planning again each time the plan broke "
          f"({more:.1f}x {'more' if more >= 1 else 'less'})")
    print(f"  sensed           {run.sensed:>7,}   cells ({run.sensed / (t.rows * t.cols):.0%} of the map)")
    print(f"  every repaired plan was exactly as quick as A* from scratch (largest difference {run.max_check_error:.1e} s)")


def explore_bench(args) -> None:
    """Every preset path of every map at several sensor ranges: the time lost by not knowing, and D* Lite's work."""
    import pandas as pd
    from robotnav.replan import sensor_drive
    from robotnav.terrain import THEMES, preset_routes, solvable_map

    OUT.mkdir(exist_ok=True)
    rows = []
    for theme in THEMES:
        t = solvable_map(theme, seed=args.seed)
        for k, pr in enumerate(preset_routes(t), start=1):
            for rng in args.ranges:
                run = sensor_drive(t, pr["start"], pr["goal"], sensor_range=rng, prior=args.prior)
                rows.append(dict(map=theme, path=k, sensor_m=rng, found=run.found, extra=run.extra, replans=run.replans,
                                 dstar_work=run.dstar_work, astar_work=run.astar_work,
                                 work_ratio=run.astar_work / max(1, run.dstar_work), ms=run.runtime_ms))
        print(f"{theme}: done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "explore_results.csv", index=False)
    print(f"\nDriving with a limited sensor, {PRIOR_WORDS[args.prior]} (seed {args.seed}, 20 preset paths per map)")
    print(f"  {'map':<11}{'sensor':>7}{'time lost':>11}{'worst':>8}{'re-plans':>10}{'D* Lite':>9}{'A* again':>10}{'A*/D*':>8}")
    for (theme, rng), g in df.groupby(["map", "sensor_m"], sort=False):
        print(f"  {theme:<11}{rng:>5g} m{g.extra.median():>+10.0%}{g.extra.max():>+8.0%}{g.replans.median():>10.0f}"
              f"{g.dstar_work.median():>9,.0f}{g.astar_work.median():>10,.0f}{g.work_ratio.median():>7.2f}x")
    print("\n(medians; time lost is the extra drive time over A* with the whole map known; A*/D* above 1 means")
    print(" D* Lite did less work than planning again from scratch with A* each time the plan broke)")
    print(f"Saved {OUT / 'explore_results.csv'}")


def fly_cmd(args) -> None:
    """The air route between two cells: the stealth flight against the direct one, as the viewer's Air mode races them."""
    from robotnav.airspace import AIR, fly, make_airspace
    from robotnav.terrain import solvable_map

    t = solvable_map(args.map, seed=args.seed, size=args.size, max_grade=args.grade)
    start, goal = _trip(args, t)
    engine = _engine(args)
    if engine is not None:
        make_airspace, fly = engine.make_airspace, engine.fly
    air = make_airspace(t)
    flights = [fly(air, start, goal, stealth=True), fly(air, start, goal, stealth=False)]
    clock = lambda sec: "{}:{:02d}".format(*divmod(round(sec), 60))
    print(f"{t.meta['theme'].title()} (seed {t.meta['seed']}): start {start} -> destination {goal}; "
          f"{len(air.towers)} watchtowers see {AIR['sight']:g} m (towers at {', '.join(map(str, air.towers))})")
    print(f"  {'route':<10}{'time':>7}{'in sight':>10}{'dist m':>8}{'top m':>7}{'searched':>10}{'ms':>8}")
    for f in flights:
        print(f"  {f.name:<10}{clock(f.time):>7}{f.seen:>9.1f}s{f.distance:>8.0f}{f.top:>7.1f}{f.nodes:>10,}{f.runtime_ms:>8.1f}")
    st, di = flights
    print(f"Staying hidden costs {st.time / di.time - 1:+.0%} flight time and cuts the time in sight from {di.seen:.1f} s to {st.seen:.1f} s.")


def export(args) -> None:
    """Write each map, with its default flags and its 20 preset trips, to a map file for the C++ tool."""
    from robotnav.mapfile import write_map
    from robotnav.terrain import THEMES, solvable_map

    for theme in ([args.map] if args.map else THEMES):
        t = solvable_map(theme, seed=args.seed, size=args.size, max_grade=args.grade)
        path = write_map(t, Path(args.out) / f"{theme}.map")
        print(f"{path}  ({theme}, seed {t.meta['seed']}, {t.rows}x{t.cols})")
    print(f"The C++ tool reads them, for example: cpp/build/robotnav route {Path(args.out) / 'desert.map'} --preset 19")


def _secs(ms: float) -> str:
    return f"{ms / 1e3:.2f} s" if ms >= 1e3 else f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms"


def dataset(args) -> None:
    """The learning data set (robotnav/learn): build it, check it, or measure the baseline on it."""
    import json
    from robotnav.learn import baseline, dataset as ds

    folder = Path(args.dir)
    if args.action == "build":
        command = (f"python main.py dataset build --per-theme {args.per_theme} --goals {args.goals} "
                   f"--size {args.size}")
        print(f"Building {args.per_theme} maps per theme, {args.goals} goals each, into {folder}")
        m = ds.build(folder, per_theme=args.per_theme, goals=args.goals, size=args.size, jobs=args.jobs,
                     engine=args.engine, command=command)
        print(f"{len(m['maps'])} maps with {sum(m['labelled'].values()):,} labelled (cell, goal) pairs, "
              f"labelled by {m['engine']} in {m['build_seconds']:.0f} s")
        for sp in ds.SPLITS:
            per = ", ".join(f"{th} {n}" for th, n in m["counts"][sp].items())
            print(f"  {sp:<6} {per}  ({m['labelled'][sp]:,} pairs)")
        print(f"manifest: {folder / 'manifest.json'}  (sha256 {m['sha256'][:16]}...)")
    elif args.action == "check":
        problems = ds.check(folder, audit=args.audit)
        m = ds.load_manifest(folder)
        same = sum(ds.rebuilt_from_seed(folder, e) for e in m["maps"][:: max(1, len(m["maps"]) // 6)])
        print(f"rebuilt from their seeds on this machine: {same} of {len(m['maps'][:: max(1, len(m['maps']) // 6)])} "
              "sampled maps bit-identical")
        for p_ in problems:
            print("  PROBLEM:", p_)
        if problems:
            raise SystemExit(1)
        print("all good")
    else:
        rows = baseline.measure(folder, split=args.split, starts=args.starts, engine=args.engine)
        summary = baseline.summarize(rows)
        print(baseline.table(summary))
        if args.out:
            Path(args.out).write_text(json.dumps(dict(split=args.split, summary=summary, trips=rows), indent=1))
            print(f"saved {args.out}")


def learn(args) -> None:
    """Stage 2 of the learning work: train the network, or run the benchmark on maps it has never seen."""
    import json
    from robotnav.learn import evaluate as ev
    from robotnav.learn.model import ASSET

    folder = Path(args.dir)
    if args.action == "train":
        from robotnav.learn import train as tr
        try:
            import torch  # noqa: F401
        except ImportError:
            raise SystemExit("Training needs PyTorch: python -m pip install torch (nothing else in Brubus does)")
        tr.train(folder, out=Path(args.model or ASSET), themes=tuple(args.themes), alpha=args.alpha,
                 epochs=args.epochs)
        return
    from robotnav import cpp
    try:
        cpp.core()
    except ImportError as e:
        raise SystemExit(str(e))
    text = Path(args.model or ASSET).read_text()
    print(f"The {args.split} maps: {args.starts} trips per goal, the C++ core")
    rows, setup = ev.evaluate(text, folder, split=args.split, starts=args.starts, themes=tuple(args.themes))
    summary = ev.summarize(rows)
    print(ev.table(summary))
    print(f"  (landmarks: {sum(setup) / len(setup):.0f} ms per map, once, to pick them and fill their fields)")
    acc = ev.accuracy(text, folder, split=args.split, themes=tuple(args.themes))
    print("How close each estimate is to the true time (every cell at least 10 s from its goal):")
    for a in acc:
        if a["theme"] == "all":
            print(f"  {a['estimate']:<15} on average {100 * a['ratio']:.1f}% of it, off by {100 * a['error']:.1f}%, "
                  f"too high on {100 * a['too_high']:.1f}% of cells")
    if args.out:
        Path(args.out).write_text(json.dumps(dict(split=args.split, summary=summary, landmark_setup_ms=setup,
                                                  accuracy=acc), indent=1))
        print(f"saved {args.out}")


def speeds(args) -> None:
    """Stage 3: Bruce learns his own terrain speeds from his driving logs (and, 3b, explores to learn them)."""
    from robotnav.learn import speeds as sp

    folder = Path(args.dir)
    path = Path(args.model or sp.ASSET)
    if args.action == "learn":
        try:
            import torch  # noqa: F401
        except ImportError:
            raise SystemExit("Learning needs PyTorch: python -m pip install torch (nothing else in Brubus does)")
        print(f"Five careers of Bruce's on the same missions; a network is trained after "
              f"{', '.join(map(str, args.checkpoints))} trips")
        card = sp.run(folder, tuple(args.checkpoints), out=path)
        last = args.checkpoints[-1]
        shown = ["built-in", *(f"{c['name']}, {last} trips" for c in card["careers"]), "true"]
        summary = card["summary"]
        for c in card["careers"]:
            print(f"  {c['name']:<36} {c['sorts_driven']} of {card['explore']['sorts']} sorts of move driven; "
                  f"{c['scouting_trips']} scouting trips ({100 * c['scouting_share']:.1f}% of his driving), detours "
                  f"{100 * c['detours']:+.2f}% on his missions")
            for pick in c["chosen"]:
                print(f"      after {pick['trips']:>3} trips he chose {pick['network']} (held-out errors: "
                      + ", ".join(f"{e:.4f}" for e in pick["errors"]) + ")")
        learned = card["careers"][-1]["learned"]
    else:
        stage3 = path.with_name(sp.STAGE3_ASSET.name)
        models = {"built-in": "built-in"}
        if stage3.exists():
            models["stage 3 network"] = sp.load(stage3)
        models["stage 3c network"] = model = sp.load(path)
        models["true"] = "true"
        summary = sp.summarize(sp.evaluate(models, folder, split=args.split))
        shown = None
        card = path.with_suffix(".card.json")
        learned = (json.loads(card.read_text())["careers"][-1]["learned"] if card.exists()
                   else sp.what_it_learned(model))
    print("Routes planned with each model, driven in the true world:")
    print(sp.table(summary, models=shown))
    print("What Bruce learned (seconds per metre on flat, smooth ground; what climbing adds, as a multiple of the flat "
          "time per unit of grade):")
    for w in learned:
        drove = f"   ({w['logged']:,} moves driven, {w['logged_climbs']:,} of them climbs over 10%)" if "logged" in w else ""
        print(f"  {w['ground']:<13} built-in {w['built_in']:.2f}  true {w['true']:.2f}  learned {w['learned']:.2f}   |  "
              f"climbing: built-in {w['built_in_uphill']:.1f}  true {w['true_uphill']:.1f}  learned "
              f"{w['learned_uphill']:.1f}{drove}")


def tracking(args) -> None:
    """The towers' tracker: several vehicles, unlabelled detections and false alarms."""
    import json
    from robotnav import tracking as T

    card_path = Path(__file__).with_name("robotnav") / "assets" / "tracking.card.json"
    if args.action == "choose":
        print("Screening the tracker's settings on the validation missions (about 8 minutes on 2 cores)")
        card = T.choose()
        print("chosen:", card["chosen"])
        if args.out:
            Path(args.out).write_text(json.dumps(card, indent=1))
            print(f"saved {args.out}")
        return
    card = json.loads(card_path.read_text())
    if args.action == "test":
        print("Scoring the chosen settings on the test missions")
        res = T.test(card["chosen"], card["best_hits"])
    else:
        res = card["test"]
    print(f"Test missions ({len(T.TEST_MAPS)} maps x {T.PER_MAP}): GOSPA (m) against the tracker told whose each "
          f"detection is, false tracks a minute, detections to the right track")
    for name in res:
        cells = "  ".join(f"{float(c):4.2f}: {v['gospa']:5.2f} m {v['false_tracks_per_min']:5.2f}/min {v['right']:4.0%}"
                          for c, v in res[name].items())
        print(f"  {name:<10} {cells}")


def radar(args) -> None:
    """The towers as radars: the Monte Carlo study, one look's range-Doppler map, the speed of a look."""
    import json
    import time
    from robotnav import radar as RD

    docs = Path(__file__).with_name("docs")
    card = Path(__file__).with_name("robotnav") / "assets" / "radar.card.json"
    if args.action == "validate":
        print(f"The radar's Monte Carlo study ({args.looks} looks a point)")
        v = RD.validate(looks=args.looks)
        old = json.loads(card.read_text()) if card.exists() else {}
        old["validation"] = v
        card.write_text(json.dumps(old, indent=1))
        RD.plot_validation(v, docs / "radar-validation.png")
        print(f"wrote {docs / 'radar-validation.png'} and {card}")
    elif args.action == "show":
        dets = RD.plot_map(docs / "radar-map.png")
        for name, d in zip(("Calm", "Storm"), dets):
            print(f"{name}: " + ", ".join(f"{q['range']:.1f} m {q['speed']:+.2f} m/s {q['snr']:.0f} dB" for q in d))
        print(f"wrote {docs / 'radar-map.png'}")
    elif args.action == "track":
        print("The tracker study with the radar's detections (validation missions, then the test missions once)")
        tr = RD.track_study()
        tr["false_track_breakdown"] = RD.false_track_breakdown(tr["sr"], tr["sb"])
        old = json.loads(card.read_text()) if card.exists() else {}
        old["tracking"] = tr
        card.write_text(json.dumps(old, indent=1))
        print(f"the radar's errors on the validation missions: range {tr['sr']} m, bearing {tr['sb']} rad")
        for name, v in tr["test"].items():
            if "gospa" in v:
                print(f"  {name:<20} GOSPA {v['gospa']:5.2f} m (against the vehicles {v['truth_gospa']:5.2f} m)  "
                      f"false tracks {v['false_tracks_per_min']:5.2f}/min  right {v['right']:4.0%}")
        print(f"wrote {card}")
    elif args.action == "bench":
        import os
        tw, movers = RD.show_scene()
        n = max(100, args.looks // 8)                # 1,000 by default: 5,000 timed on one core, 20,000 on all
        t0 = time.perf_counter()
        for k in range(min(n, 300)):
            RD.look(tw, movers, RD.look_seed(1, k))
        dt = (time.perf_counter() - t0) / min(n, 300)
        print(f"Python (NumPy) reference: {dt * 1e3:.2f} ms a look, {1 / dt:.0f} looks a second")
        from robotnav import cpp
        if not cpp.available():
            print(f"(the C++ core is not built, so that is all. {cpp.HOW_TO_BUILD})")
            return
        rc = cpp.core().radar
        ct = RD._cpp_tower(rc, tw)
        ms = [list(m) for m in movers]
        keys = [RD.look_seed(1, k) for k in range(20 * n)]
        for name, (rate, wind) in (("Calm", (0.0, 0.0)), ("Storm", RD.WEATHER["storm"])):
            rc.batch(ct, [ms], keys[:200], rate, wind, threads=1)
            t0 = time.perf_counter()
            rc.batch(ct, [ms], keys[:5 * n], rate, wind, threads=1)
            one = (time.perf_counter() - t0) / (5 * n)
            t0 = time.perf_counter()
            rc.batch(ct, [ms], keys, rate, wind, threads=0)
            every = (time.perf_counter() - t0) / len(keys)
            print(f"C++, {name:<5}: {one * 1e3:.2f} ms a look on one core ({1 / one:,.0f} looks a second), "
                  f"{1 / every:,.0f} looks a second on all {os.cpu_count()} cores")


def nav(args) -> None:
    """Flying without GPS: forty flights of one route, drawn; the study; how long a flight takes to work out."""
    import numpy as np
    from robotnav import nav as NV

    if args.action == "bench":
        nav_bench()
        return
    docs = Path(__file__).with_name("docs")
    if args.action == "study":
        from robotnav import cpp, nav_study
        if not cpp.available():
            raise SystemExit(f"The study needs the C++ core. {cpp.HOW_TO_BUILD}")
        card = nav_study.run(args.part or ("choose", "validation", "sensitivity", "test", "lost"))
        print(f"wrote {nav_study.CARD}")
        if "test" in card:                            # (the picture is of the test maps)
            nav_study.plot(card, docs / "nav-study.png")
            print(f"wrote {docs / 'nav-study.png'}")
        return
    runs = NV.plot_tracks(args.map, args.preset, docs / "nav-tracks.png", count=args.flights)
    for mode, rs in runs.items():
        down = np.array([r.error for r in rs if r.end == "landed"])
        print(f"{NV.MODE_NAMES[mode]:<14} {len(down)} of {len(rs)} land, {np.median(down):.2f} m from the pad (median), "
              f"{np.percentile(down, 95):.2f} m (95th percentile), {np.mean(down <= 2):.0%} of them within 2 m; "
              f"{sum(r.end == 'touched' for r in rs)} touch something, {sum(r.end == 'left' for r in rs)} leave the map")
    print(f"wrote {docs / 'nav-tracks.png'}")


def limits_bench() -> None:
    """The time to plan flights within the limits on each engine, the memory in the browser, and whether they agree."""
    import shutil
    import subprocess
    import sys
    import tempfile
    import time

    import numpy as np
    from robotnav import cpp
    from robotnav import limits as LM
    from robotnav.airspace import make_airspace
    from robotnav.mapfile import read_map

    root = Path(__file__).resolve().parent
    if not cpp.available():
        sys.exit(f"the C++ core is not built. {cpp.HOW_TO_BUILD}")
    maps = {theme: read_map(root / "maps" / f"{theme}.map") for theme in ("grassland", "desert", "island")}
    t, presets = maps["island"]
    a, b = tuple(presets[19]["start"]), tuple(presets[19]["goal"])
    ref, one = [LM.plan_flight(make_airspace(t), a, b, s) for s in (True, False)], cpp.limits_flights(cpp.make_airspace(t), [(a, b, True), (a, b, False)])
    same = all((p.moves, p.cost, p.nodes) == (q.moves, q.cost, q.nodes) for p, q in zip(ref, one))
    print(f"Both flights of the island's path 20: {sum(f.runtime_ms for f in ref) / 1e3:.1f} s in Python, "
          f"{sum(f.runtime_ms for f in one) / 1e3:.2f} s in C++; {'the same moves' if same else 'THEY DIFFER'}")
    times = {1: 0.0, 0: 0.0}
    both, digest = [], ""
    for theme, (t, presets) in maps.items():
        air = cpp.make_airspace(t)
        trips = [(tuple(p["start"]), tuple(p["goal"]), s) for p in presets for s in (True, False)]
        for threads in times:
            t0 = time.perf_counter()
            runs = cpp.limits_flights(air, trips, threads=threads)
            times[threads] += time.perf_counter() - t0
            if threads == 1:
                both += [runs[i].runtime_ms + runs[i + 1].runtime_ms for i in range(0, len(runs), 2)]
        digest += cpp.limits_digest(t, presets, range(len(presets)))
    print(f"C++, both flights of a trip: median {np.median(both) / 1e3:.3f} s, slowest {max(both) / 1e3:.3f} s")
    print(f"C++, the 120 preset flights: {times[1]:.1f} s on one core, {times[0]:.1f} s on all {os.cpu_count()}")
    if not shutil.which("node"):
        print("(no Node here, so the WebAssembly build wasn't timed)")
        return
    with tempfile.TemporaryDirectory() as d:
        kept = Path(d) / "digest.txt"
        out = subprocess.run(["node", str(root / "tools" / "limits_check.js"), str(kept)], capture_output=True, text=True)
        if out.returncode:
            sys.exit(out.stdout + out.stderr)
        print(out.stdout, end="")
        print("C++ and WebAssembly on all 120 flights and 60 drives: "
              + ("the same to the last bit" if kept.read_text() == digest else "THEY DIFFER"))


def limits(args) -> None:
    """Routes planned with the vehicles' limits: one trip drawn, against today's route."""
    from robotnav import limits as LM

    if args.action == "bench":
        return limits_bench()
    if args.action == "study":
        from robotnav import cpp, limits_study
        if not cpp.available():
            raise SystemExit(f"The study needs the C++ core. {cpp.HOW_TO_BUILD}")
        card = limits_study.run(args.part or ("choose", "validation", "sensitivity"))
        print(f"wrote {limits_study.CARD}")
        if "test" in card:                            # (the picture is of the test maps)
            limits_study.plot(card, Path(__file__).with_name("docs") / "limits-study.png")
            print(f"wrote {Path(__file__).with_name('docs') / 'limits-study.png'}")
        return
    if args.action == "moves":
        inc = Path(__file__).with_name("cpp") / "src" / "limits_moves.inc"
        inc.write_text(LM.moves_text())
        print(f"wrote {inc}: {len(LM.make_moves()):,} moves")
        return
    if args.action == "routes":
        from robotnav import limits_page
        from robotnav.mapfile import read_map
        out = limits_page.write({k: read_map(Path(__file__).with_name("maps") / f"{k}.map") for k in ("grassland", "desert", "island")})
        print(f"wrote {out}: {out.stat().st_size / 1024:.0f} KB")
        return
    out = Path(__file__).with_name("docs") / "limits-routes.png"
    r = LM.plot_routes(args.map, args.preset, out)
    print(f"today's route: {r['claim']:.1f} s on paper, {r['flown']:.1f} s flown within the limits, "
          f"{r['seen']['flown']:.1f} s in sight; planned with them: {r['planned']:.1f} s, {r['seen']['planned']:.1f} s in sight, "
          f"{r['berth']:g} m clear all round")
    print("; ".join(f"{k}: up to {v:.1f} m/s2 sideways" for k, v in r["pull"].items()))
    print(f"wrote {out}")


def nav_bench() -> None:
    """The time to work out 40 s of flight, on each engine, and whether they agree."""
    import shutil
    import subprocess
    import time
    import numpy as np
    from robotnav import cpp
    from robotnav import nav as NV

    _, g, _, _, plan, total = NV.preset_plan("island", 20)
    key = NV.look_seed(1, 0)
    for mode in ("all", "all-kf"):
        t0 = time.perf_counter()
        ref = NV.navigate(g, plan, total, key, mode)
        dt = time.perf_counter() - t0
        per40 = 40.0 / ref.seconds
        print(f"{NV.MODE_NAMES[mode]}, for 40 s of flight:")
        print(f"  Python (NumPy) reference   {dt * per40 * 1e3:7.1f} ms")
        if not cpp.available():
            print(f"  (the C++ core is not built. {cpp.HOW_TO_BUILD})")
            continue
        fly = lambda n, threads: NV.flights(g, [(plan, total)], [0] * n, [NV.look_seed(1, k) for k in range(n)], [mode] * n,
                                            engine="cpp", threads=threads)
        same = all(np.array_equal(getattr(ref, f), getattr(fly(1, 1)[0], f)) for f in ("true", "est", "cov", "r95", "state"))
        for n, threads, words in ((20, 1, "C++, one core"), (400, 0, f"C++, all {os.cpu_count()} cores")):
            t0 = time.perf_counter()
            runs = fly(n, threads)
            dt = time.perf_counter() - t0
            print(f"  {words:<26} {dt * 40.0 / sum(r.seconds for r in runs) * 1e3:7.1f} ms a flight")
        print(f"  C++ gives the reference's flight {'to the last bit' if same else 'DIFFERENTLY'}")
    if shutil.which("node"):
        out = subprocess.run(["node", str(ROOT / "cpp" / "wasm" / "test.mjs")], capture_output=True, text=True).stdout
        print("WebAssembly, under Node:")
        print("\n".join("  " + ln.strip() for ln in out.splitlines() if "without GPS" in ln))


def vision(args) -> None:
    """Stage 4: Bruce knows his map's heights but not its ground, and sees the ground with his camera."""
    from robotnav.learn import vision as V

    folder, terrain = Path(args.dir), Path(args.terrain)
    path = Path(args.model or V.ASSET)
    if args.action == "build":
        print(f"Rendering camera frames from the maps in {terrain} into {folder}")
        m = V.build(folder, terrain_dir=terrain, jobs=args.jobs, command="python main.py vision build")
        for sp, per in m["frames"].items():
            print(f"  {sp:<6} " + ", ".join(f"{th} {n:,}" for th, n in per.items()) + " frames")
        print(f"manifest: {folder / 'manifest.json'}  (sha256 {m['sha256'][:16]}...), {m['build_seconds']:.0f} s")
    elif args.action == "check":
        problems = V.check(folder, terrain, audit=args.audit)
        for p_ in problems:
            print("  PROBLEM:", p_)
        if problems:
            raise SystemExit(1)
        print("all good")
    elif args.action == "train":
        try:
            import torch  # noqa: F401
        except ImportError:
            raise SystemExit("Training needs PyTorch: python -m pip install torch (nothing else in Brubus does)")
        models = V.train(folder, epochs=args.epochs)
        ref = V.save_models(models, path)
        print(f"saved {path}  (network checksum on the reference frame {ref['net_logits_sha256'][:16]}...)")
        frames = V.load_split(folder, "val")
        print(f"How well each one labels the pixels of the {len(frames['labels'])} validation frames:")
        print(V.score_table([V.pixel_scores(m, frames) for m in V.models_from(path).values()]))
    elif args.action == "heights":
        from robotnav.learn import heights as HT
        try:
            import torch  # noqa: F401
        except ImportError:
            raise SystemExit("Training needs PyTorch: python -m pip install torch (nothing else in Brubus does)")
        print(f"What the heights say about the ground: a network per kind of map, trained on the cells of {terrain}'s "
              "training maps")
        pixels = V.load_manifest(folder)["pixels"]["train"]
        c = HT.build({th: V.kind_prior(th, pixels) for th in HT.THEMES}, terrain_dir=terrain)
        print("On the validation maps' cells (water left out):")
        print(HT.table(c))
        print(f"saved {HT.ASSET}")
    elif args.action == "fill":
        from robotnav.learn import fill as F
        try:
            import torch  # noqa: F401
        except ImportError:
            raise SystemExit("Training needs PyTorch: python -m pip install torch (nothing else in Brubus does)")
        print("Filling in the ground he hasn't seen: a network per kind of map reads his whole map so far, trained on "
              "partial maps of 2,000 freshly made training maps of each kind")
        c = F.build(terrain_dir=terrain)
        print(f"On partial maps of {terrain}'s validation maps (the open cells he doesn't know):")
        print(F.table(c))
        print(f"saved {F.ASSET}")
    elif args.action == "choose":
        print("How well the camera finds obstacles (frame_obstacles, within 20 m) on 16 frames from each of 15 "
              "validation maps:")
        found = V.obstacle_scores(V.models_from(path), terrain_dir=terrain, log=None)
        for f in found:
            print(f"  {V.VARIANT_NAMES[f['eye']]:<24} {f['feet']} feet a cell: {f['marks']:>5} marks, "
                  f"{100 * f['on_obstacle']:.0f}% on an obstacle, {100 * f['within_1']:.0f}% within a cell of one; "
                  "trees and rocks found " + ", ".join(f"{b['band'][0]:.0f}-{b['band'][1]:.0f} m {100 * b['found']:.0f}%"
                                                         for b in f["found_by_distance"]))
        print(f"The validation drives each way of seeing's settings are chosen from ({len(V.VALIDATION_RUNS)} runs, "
              "5 maps per theme, 2 trips each; extra time over the quickest route):")
        res = V.choose(model_path=path, terrain_dir=terrain, vision_dir=folder, jobs=args.jobs)
        print("Chosen (robotnav/learn/vision.py keeps them as CHOSEN):")
        for v, over in res["chosen"].items():
            print(f"  {V.VARIANT_NAMES[v]:<24} {json.dumps(over)}" + ("" if over == V.CHOSEN.get(v) else
                                                                     f"   (CHOSEN has {json.dumps(V.CHOSEN.get(v))})"))
        print("How much finding obstacles early could win at best: an oracle marks every obstacle the camera truly "
              "shows (not settings to choose from):")
        res["ceiling"] = [V.validation_run(v, over, path, terrain, folder, jobs=args.jobs) for v, over in V.CEILING_RUNS]
        res["found"] = found
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=1))
            print(f"saved {args.out}")
    else:
        models = V.models_from(path)
        frames = V.load_split(folder, args.split)
        print(f"How well each one labels the pixels of the {len(frames['labels'])} {args.split} frames "
              "(ground: is it the right kind of ground?):")
        scores = [V.pixel_scores(m, frames) for m in models.values()]
        print(V.score_table(scores))
        print(f"Drives on the {args.split} maps, {args.trips} per map, against the quickest route the whole map allows"
              + (" (only his 5 m sensor finds obstacles, as in stage 4):" if args.sensor_only else
                 " (his camera looks along his next move, as in stage 4c):" if args.ahead else
                 " (his camera's lens is 90 degrees, as in stage 4d):" if args.narrow else
                 " (unseen ground priced by how common each kind is, as in stages 4e and 4f):" if args.shares else
                 " (unseen ground filled in by the ground round it, as in stage 4g):" if args.spread else ":"))
        chosen = (V.STAGE4 if args.sensor_only else V.STAGE4C if args.ahead else V.STAGE4D if args.narrow
                  else V.STAGE4E if args.shares else V.STAGE4G if args.spread else V.CHOSEN)
        rows = V.drive_study(args.split, chosen=chosen, model_path=path, terrain_dir=terrain, vision_dir=folder,
                             trips=args.trips, jobs=args.jobs)
        summary = V.summarize_drives(rows)
        for theme in ("all", "grassland", "desert", "island"):
            print(f" {theme}:")
            print(V.drive_table(summary, theme))
        if args.out:
            Path(args.out).write_text(json.dumps(dict(split=args.split, pixels=scores, drives=summary, trips=rows),
                                                 indent=1))
            print(f"saved {args.out}")


def parity(args) -> None:
    """The C++ core against the Python reference on the preset trips: identical results, and how much faster."""
    from robotnav import cpp
    from robotnav.parity import compare_map
    from robotnav.terrain import THEMES, preset_routes, solvable_map

    try:
        cpp.core()
    except ImportError as e:
        raise SystemExit(str(e))
    n = 5 if args.quick else 20
    print(f"C++ core vs the Python reference: seed {args.seed}, {args.size}x{args.size} maps, {n} preset trips each")
    rows = []
    for theme in THEMES:
        t = solvable_map(theme, seed=args.seed, size=args.size)
        print(f"{theme:<10}", end="", flush=True)
        rows.append((theme, compare_map(t, preset_routes(t)[:n], log=print)))
    print(f"\n  {'map':<11}{'edge costs':>14}{'planners':>10}{'path stats':>12}{'D* Lite':>9}{'airspace':>10}{'flights':>9}")
    for theme, res in rows:
        print(f"  {theme:<11}{str(res['edges']):>14}{str(res['planners']):>10}{str(res['stats']):>12}"
              f"{str(res['drives']):>9}{str(res['airspace']):>10}{str(res['flights']):>9}")
    diffs = [d for _, res in rows for tally in res.values() for d in tally.diffs]
    if diffs:
        print("\nDifferences:")
        for d in diffs[:20]:
            print("  " + d)
        raise SystemExit(f"{len(diffs)} result(s) differ.")
    print("\nIdentical, compared with == (no tolerance): every edge cost, route, cell searched (in order), frontier peak,")
    print("drive time and path statistic; every step of every D* Lite drive; the airspace; every flight.")
    print(f"\n  {'speed, all trips together':<44}{'Python':>10}{'C++':>10}{'faster':>9}")
    for key, label in (("planners", "five planners + shortest route"), ("drives", "D* Lite drives, A* baseline included"),
                       ("flights", "air routes, stealth and direct"), ("airspace", "building the airspace")):
        py = sum(res[key].py_ms for _, res in rows)
        cc = sum(res[key].cpp_ms for _, res in rows)
        count = sum(res[key].total for _, res in rows)
        print(f"  {f'{label} ({count})':<44}{_secs(py):>10}{_secs(cc):>10}{py / max(cc, 1e-9):>8.0f}x")


def score_route(args) -> None:
    """Score a route copied from the 3D viewer against the five planners."""
    import json
    from dataclasses import replace

    from robotnav.terrain import evaluate_route, make_map

    data = json.loads(Path(args.file).read_text())
    t = make_map(**data["map"])
    t = replace(t, start=tuple(data["start"]), goal=tuple(data["goal"]), checkpoints=[])
    mine = evaluate_route(t, data["path"])
    if not mine["valid"]:
        raise SystemExit(f"That route is not drivable: {mine['reason']}.")
    print(f"{t.meta['theme'].title()} (seed {t.meta['seed']}): start {t.start} -> destination {t.goal}")
    _print_results(t, _race(t, t.start, t.goal), extra=[("Your route", mine["time"], mine, None, None)])


def main() -> None:
    ap = argparse.ArgumentParser(description="Robot obstacle navigation with pathfinding")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run all algorithms on one map and visualize")
    d.add_argument("--map", choices=["random", "maze", "rooms"], default="random")
    d.add_argument("--size", type=int, default=40)
    d.add_argument("--density", type=float, default=0.25)
    d.add_argument("--diagonal", action="store_true", help="allow 8-way movement")
    d.add_argument("--terrain", action="store_true", help="add high-cost rough cells")
    d.add_argument("--seed", type=int, default=7)
    d.set_defaults(func=demo)

    b = sub.add_parser("benchmark", help="sweep conditions and measure performance")
    b.add_argument("--trials", type=int, default=10)
    b.add_argument("--quick", action="store_true")
    b.set_defaults(func=benchmark)

    c = sub.add_parser("course", help="3D viewer with grassland, desert and island maps")
    c.add_argument("--size", type=int, default=96)
    c.add_argument("--grade", type=float, default=0.6, help="max drivable slope (0.6 = 60%%)")
    c.add_argument("--seed", type=int, default=3)
    c.set_defaults(func=course)

    rt = sub.add_parser("route", help="quickest path for each planner between two cells")
    rt.add_argument("--map", choices=["grassland", "desert", "island"], default="grassland")
    rt.add_argument("--start", help="row,col (default: the map's start flag)")
    rt.add_argument("--goal", help="row,col (default: the map's destination flag)")
    rt.add_argument("--preset", type=int, help="plan one of the 20 preset paths (1-20) instead")
    rt.add_argument("--size", type=int, default=96)
    rt.add_argument("--grade", type=float, default=0.6)
    rt.add_argument("--seed", type=int, default=3)
    rt.add_argument("--landmarks", action="store_true", help="add A* guided by 8 landmarks (worked out once per map)")
    rt.set_defaults(func=route)

    tb = sub.add_parser("terrain-bench", help="measure planners as terrain gets harder")
    tb.add_argument("--trials", type=int, default=8)
    tb.set_defaults(func=terrain_bench)

    pp = sub.add_parser("paths", help="list the 20 preset paths of each map")
    pp.add_argument("--map", choices=["grassland", "desert", "island"])
    pp.add_argument("--size", type=int, default=96)
    pp.add_argument("--grade", type=float, default=0.6)
    pp.add_argument("--seed", type=int, default=3)
    pp.set_defaults(func=paths)

    sr = sub.add_parser("score-route", help="score a route copied from the 3D viewer")
    sr.add_argument("file", help="JSON file with the copied route")
    sr.set_defaults(func=score_route)

    ex = sub.add_parser("explore", help="drive seeing only a few metres, re-planning with D* Lite")
    ex.add_argument("--map", choices=["grassland", "desert", "island"], default="grassland")
    ex.add_argument("--start", help="row,col (default: the map's start flag)")
    ex.add_argument("--goal", help="row,col (default: the map's destination flag)")
    ex.add_argument("--preset", type=int, help="drive one of the 20 preset paths (1-20) instead")
    ex.add_argument("--sensor", type=float, default=5.0, help="how far the rover sees, in metres (default 5)")
    ex.add_argument("--prior", choices=["none", "elevation", "map"], default="none",
                    help="what it knows beforehand: nothing, the hills only, or the map without the roadblocks")
    ex.add_argument("--block", action="append", metavar="ROW,COL", help="a roadblock not on the map (repeatable)")
    ex.add_argument("--size", type=int, default=96)
    ex.add_argument("--grade", type=float, default=0.6)
    ex.add_argument("--seed", type=int, default=3)
    ex.set_defaults(func=explore)

    fl = sub.add_parser("fly", help="the air route: a drone flies out of the watchtowers' sight")
    fl.add_argument("--map", choices=["grassland", "desert", "island"], default="grassland")
    fl.add_argument("--start", help="row,col (default: the map's start flag)")
    fl.add_argument("--goal", help="row,col (default: the map's destination flag)")
    fl.add_argument("--preset", type=int, help="fly one of the 20 preset paths (1-20) instead")
    fl.add_argument("--size", type=int, default=96)
    fl.add_argument("--grade", type=float, default=0.6)
    fl.add_argument("--seed", type=int, default=3)
    fl.set_defaults(func=fly_cmd)

    for p in (rt, ex, fl):
        p.add_argument("--engine", choices=["python", "cpp"], default="python",
                       help="python (the reference) or cpp (the C++ core, built in cpp/build)")

    xp = sub.add_parser("export", help="write the maps to map files for the C++ tool")
    xp.add_argument("--map", choices=["grassland", "desert", "island"], help="one map (default: all three)")
    xp.add_argument("--out", default="maps", help="folder for the map files (default maps/)")
    xp.add_argument("--size", type=int, default=96)
    xp.add_argument("--grade", type=float, default=0.6)
    xp.add_argument("--seed", type=int, default=3)
    xp.set_defaults(func=export)

    pa = sub.add_parser("parity", help="the C++ core against the Python reference: identical results, and the speed-up")
    pa.add_argument("--quick", action="store_true", help="5 preset trips per map instead of 20")
    pa.add_argument("--size", type=int, default=96)
    pa.add_argument("--seed", type=int, default=3)
    pa.set_defaults(func=parity)

    da = sub.add_parser("dataset", help="the learning data: build, check, or measure the baseline A* has to beat")
    da.add_argument("action", choices=["build", "check", "baseline"])
    da.add_argument("--dir", default="data/terrain-v1", help="where the data set lives (default data/terrain-v1)")
    da.add_argument("--per-theme", type=int, default=150, help="maps per theme (default 150)")
    da.add_argument("--goals", type=int, default=8, help="goals per map (default 8)")
    da.add_argument("--size", type=int, default=96)
    da.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="maps built at once")
    da.add_argument("--engine", choices=["auto", "cpp", "python"], default="auto")
    da.add_argument("--audit", type=int, default=3, help="maps per split whose labels are re-derived (check)")
    da.add_argument("--split", choices=["train", "val", "test"], default="test", help="maps to measure (baseline)")
    da.add_argument("--starts", type=int, default=4, help="trips per goal (baseline)")
    da.add_argument("--out", help="save the baseline's numbers as JSON")
    da.set_defaults(func=dataset)

    le = sub.add_parser("learn", help="the network that estimates the time left: train it, or benchmark it")
    le.add_argument("action", choices=["train", "eval"])
    le.add_argument("--dir", default="data/terrain-v1", help="the data set (python main.py dataset build)")
    le.add_argument("--model", help="the network's file (default robotnav/assets/heuristic.txt)")
    le.add_argument("--themes", nargs="+", default=["grassland", "desert", "island"],
                    choices=["grassland", "desert", "island"], help="train on (or measure) these themes only")
    le.add_argument("--alpha", type=float, default=4.0, help="how much more an overestimate costs in the loss")
    le.add_argument("--epochs", type=int, default=40)
    le.add_argument("--split", choices=["train", "val", "test"], default="test", help="maps to benchmark on")
    le.add_argument("--starts", type=int, default=4, help="trips per goal (eval)")
    le.add_argument("--out", help="save the benchmark's numbers as JSON")
    le.set_defaults(func=learn)

    spd = sub.add_parser("speeds", help="Bruce learns his terrain speeds from his driving, and plans with them")
    spd.add_argument("action", choices=["learn", "eval"])
    spd.add_argument("--dir", default="data/terrain-v1", help="the data set (python main.py dataset build)")
    spd.add_argument("--model", help="the learned speeds file (default robotnav/assets/speeds.txt; stage 3's network "
                                     "is read from speeds-stage3.txt beside it)")
    spd.add_argument("--checkpoints", type=int, nargs="+", default=[10, 30, 100, 300],
                     help="train a network after this many trips (learn)")
    spd.add_argument("--split", choices=["train", "val", "test"], default="test", help="maps to score on (eval)")
    spd.set_defaults(func=speeds)

    vi = sub.add_parser("vision", help="Bruce sees the ground with his camera: the frames, the models, the drives")
    vi.add_argument("action", choices=["build", "check", "train", "heights", "fill", "choose", "eval"])
    vi.add_argument("--dir", default="data/vision-v1", help="the camera frames (default data/vision-v1)")
    vi.add_argument("--terrain", default="data/terrain-v1", help="stage 1's maps (python main.py dataset build)")
    vi.add_argument("--model", help="the models' file (default robotnav/assets/vision.npz)")
    vi.add_argument("--epochs", type=int, default=16, help="the network's training epochs (train)")
    vi.add_argument("--split", choices=["train", "val", "test"], default="test", help="frames and maps (eval)")
    vi.add_argument("--trips", type=int, default=2, help="drives per map (eval)")
    vi.add_argument("--sensor-only", action="store_true",
                    help="only the 5 m sensor finds obstacles, not the camera too (eval: stage 4's drives)")
    vi.add_argument("--ahead", action="store_true",
                    help="the camera finds obstacles too but doesn't turn (eval: stage 4c's drives)")
    vi.add_argument("--narrow", action="store_true",
                    help="the camera keeps its 90-degree lens (eval: stage 4d's drives)")
    vi.add_argument("--shares", action="store_true",
                    help="unseen ground priced by how common each kind is, not guessed from the heights "
                         "(eval: stage 4e's and 4f's drives)")
    vi.add_argument("--spread", action="store_true",
                    help="unseen ground filled in by the ground round it, not by the fill-in network "
                         "(eval: stage 4g's drives)")
    vi.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="maps rendered or driven at once")
    vi.add_argument("--audit", type=int, default=2, help="maps per split rendered again (check)")
    vi.add_argument("--out", help="save the numbers as JSON (choose, eval)")
    vi.set_defaults(func=vision)

    tk = sub.add_parser("tracking", help="the towers' tracker: several vehicles, no names on the detections, false alarms")
    tk.add_argument("action", choices=["show", "test", "choose"],
                    help="show the card's test numbers, score the test missions again, or choose the settings again")
    tk.add_argument("--out", help="save what choose found as JSON")
    tk.set_defaults(func=tracking)

    ra = sub.add_parser("radar", help="the towers as radars: a simulated FMCW signal chain, validated")
    ra.add_argument("action", choices=["validate", "show", "track", "bench"],
                    help="the Monte Carlo study, one look's range-Doppler map, the tracker on radar detections, "
                         "or the speed of a look")
    ra.add_argument("--looks", type=int, default=8000, help="looks a point (validate) or looks timed (bench)")
    ra.set_defaults(func=radar)

    nv = sub.add_parser("nav", help="flying without GPS: finding the way by the shape of the ground")
    nv.add_argument("action", choices=["show", "study", "bench"],
                    help="draw many flights of one route, on the inertial unit alone and with every sensor; "
                         "the study (settings chosen on the validation maps, the test maps flown once); or time a flight on each engine")
    nv.add_argument("--map", choices=["grassland", "desert", "island"], default="island")
    nv.add_argument("--preset", type=int, default=20, help="one of the 20 preset paths")
    nv.add_argument("--part", action="append", choices=["choose", "validation", "sensitivity", "test", "lost"],
                    help="only this part of the study (can be given again for more)")
    nv.add_argument("--flights", type=int, default=40)
    nv.set_defaults(func=nav)

    lm = sub.add_parser("limits", help="motion limits: routes the vehicles can really drive and fly")
    lm.add_argument("action", choices=["show", "study", "bench", "moves", "routes"],
                    help="draw one trip: today's flight and the one planned with the limits; the study; time the "
                         "planners on every engine; or write the C++ core's table of moves, or the routes the page carries, again")
    lm.add_argument("--map", choices=["grassland", "desert", "island"], default="island")
    lm.add_argument("--preset", type=int, default=20, help="one of the 20 preset paths")
    lm.add_argument("--part", action="append", choices=["choose", "validation", "sensitivity", "page", "test"],
                    help="only this part of the study (again for more; page: the demo maps' trips as the page flies them); the test maps are run once, after the card is committed")
    lm.set_defaults(func=limits)

    eb = sub.add_parser("explore-bench", help="sensor drives on every preset: time lost, D* Lite vs A* from scratch")
    eb.add_argument("--ranges", type=float, nargs="+", default=[5.0, 10.0, 20.0], help="sensor ranges in metres")
    eb.add_argument("--prior", choices=["none", "elevation", "map"], default="none")
    eb.add_argument("--seed", type=int, default=3)
    eb.set_defaults(func=explore_bench)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
