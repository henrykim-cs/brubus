"""Stage 4 (robotnav.learn.vision): the frames are reproducible, a pixel can only be what its map and the geometry
allow, perfect labels give perfect cells, the belief behaves, and the seeing drive gets there. The trained models'
own tests are next (they read the committed weights; no PyTorch needed), then the page's copy of it all (stage 4b)."""
import json
import math
import shutil

import numpy as np
import pytest

from robotnav.learn import camera as cam
from robotnav.learn import vision as V
from robotnav.terrain import make_map, solvable_map


def test_distance_bytes_round_trip():
    d = np.geomspace(0.25, 100.0, 500)
    back = V.decode_dist(V.encode_dist(d))
    assert np.all(np.abs(back / d - 1) <= 0.0121)                    # half a 2.4% step
    assert V.encode_dist(np.array([np.inf]))[0] == 0 and np.isinf(V.decode_dist(np.array([0]))[0])
    assert V.encode_dist(np.array([1e-3, 1e6])).tolist() == [1, 255]


def test_what_a_pixel_can_be():
    names = [c for c, ok in zip(cam.CLASSES, V.allowed("grassland")) if ok]
    assert names == ["Grass", "Tall grass", "Rock", "Tree", "Sky"]
    assert V.allowed("desert")[cam.WATER_C] and V.allowed("island")[cam.WATER_C]
    g = V.geometry(np.array([0, 7]))
    assert g[0, cam.SKY_C] and not g[0, :cam.GROUND].any() and g[0, cam.TREE_C]
    assert not g[1, cam.SKY_C] and g[1, :cam.GROUND].all()
    lp = V.finish(np.zeros((2, len(cam.CLASSES))), "grassland", np.array([0, 7]))
    assert np.allclose(np.exp(lp).sum(-1), 1.0)
    assert np.isneginf(lp[1, cam.SKY_C]) and np.isneginf(lp[1, cam.KINDS.index("Jungle")])


def test_frames_of_a_map_are_reproducible():
    from robotnav.learn import dataset as ds
    t = make_map("desert", size=48, seed=11)
    arrays = dict(height=t.height, surface=t.surface, obstacle=t.obstacle, surface_costs=np.asarray(t.surface_costs),
                  goals=np.array([[5, 5]]), meta=np.array(json.dumps(dict(
                      theme="desert", seed=11, cell_size=1.0, max_grade=0.6, uphill_penalty=3.0, sea_level=None,
                      surface_names=list(t.surface_names)))))
    a, b = V.render_map(arrays, "desert", 11, 3), V.render_map(arrays, "desert", 11, 3)
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert a["images"].shape == (3, cam.CAMERA.height, cam.CAMERA.width, 3)
    assert ds.content_hash(a) == ds.content_hash(b)


@pytest.fixture(scope="module")
def desert():
    t = solvable_map("desert", seed=3, size=96, max_grade=0.6)
    return t, cam.Scene(t)


def test_perfect_labels_give_the_right_cells(desert):
    t, sc = desert
    kinds = np.array([cam.KINDS.index(n) for n in t.surface_names])
    f = cam.render(sc, (50.0, 30.0, 1.2))
    cells, ev = V.frame_evidence(V.truth_log_probs(f.label), f.dem_cell, f.dem_dist, kinds)
    ground = f.label < cam.GROUND
    assert set(cells.tolist()) == set(f.dem_cell[ground].tolist())
    assert np.array_equal(ev.argmax(1), np.asarray(t.surface).ravel()[cells])


def test_the_belief(desert):
    t, sc = desert
    prior = np.log(np.full(len(t.surface_names), 1 / len(t.surface_names)))
    b = V.GroundBelief(t, prior, mode="expected")
    assert b.S[0] == pytest.approx(float(np.mean(t.surface_costs)))  # unseen: what the prior expects
    assert V.GroundBelief(t, prior, unseen="fastest").S[0] == min(t.surface_costs)
    soft = list(t.surface_names).index("Soft sand")
    ev = np.full((1, len(t.surface_names)), V.SURE)
    ev[0, soft] = 0.0
    assert b.observe(np.array([5]), ev) == [5]
    assert b.S[5] == pytest.approx(t.surface_costs[soft], rel=1e-9) and b.likeliest()[5] == soft
    assert b.observe(np.array([5]), ev) == []                         # nothing new: no change to report
    assert b.feel(5, 0) == [5] and b.S[5] == t.surface_costs[0]      # driven over: known
    assert b.observe(np.array([5]), ev) == []                         # and felt ground stays known
    assert b.cost(0, 1, 0, 1) >= b.h(0, 1)                            # the estimate stays a lower bound


def test_ground_comes_in_fields(desert):
    """With `spread`, ground he hasn't seen is priced by the ground round it, the prior counting as one cell."""
    t, sc = desert
    prior = np.log(np.full(len(t.surface_names), 1 / len(t.surface_names)))
    soft = list(t.surface_names).index("Soft sand")
    ev = np.full((1, len(t.surface_names)), V.SURE)
    ev[0, soft] = 0.0
    c = 50 * t.cols + 50
    assert V.GroundBelief(t, prior).neighbourhood() == []             # off unless asked for
    b = V.GroundBelief(t, prior, spread=2)
    b.observe(np.array([c]), ev)
    changed = b.neighbourhood()
    assert len(changed) == 24 and c not in changed                    # the 5 x 5 round it, less the cell itself
    average = float(np.mean(t.surface_costs))
    assert b.S[c + 2] == pytest.approx((average + t.surface_costs[soft]) / 2) and b.S[c + 3] == pytest.approx(average)
    assert b.neighbourhood() == []                                    # nothing new: no change to report
    b.feel(c + 1, 0)                                                  # firm sand driven over, next to it
    b.neighbourhood()
    assert b.S[c + 2] < (average + t.surface_costs[soft]) / 2         # pulls its neighbours' price down


def test_the_seeing_drive_gets_there(desert):
    from dataclasses import replace

    from robotnav.algorithms import astar
    t, sc = desert
    s, g = (70, 20), (25, 60)
    best = astar(replace(t, start=s, goal=g, checkpoints=[])).cost
    prior = np.log(np.full(len(t.surface_names), 1 / len(t.surface_names)))
    look = cam.random_look(np.random.default_rng(1))
    runs = {see: V.see_drive(t, sc, s, g, see, look, prior) for see in ("map", "blind", "truth")}
    runs["fields"] = V.see_drive(t, sc, s, g, "truth", look, prior, spread=6)
    for see, r in runs.items():
        assert r["found"] and r["driven"][0] == s[0] * t.cols + s[1] and r["driven"][-1] == g[0] * t.cols + g[1]
        assert r["time"] >= best - 1e-9
        assert all(not t.blocked[divmod(x, t.cols)] for x in r["driven"])
    assert runs["truth"]["frames"] > 10 and runs["truth"]["seen_right"] == runs["truth"]["seen"]
    assert runs["blind"]["frames"] == 0 and runs["map"]["frames"] == 0


def test_the_camera_finds_obstacles_where_they_meet_the_ground(desert):
    """frame_obstacles with perfect labels: the cells it finds are ones the frame shows obstacles on, within reach; an
    obstacle's sides put a foot or so on the cells beside it, which asking for 3 feet a cell leaves out."""
    t, sc = desert
    kinds = np.array([cam.KINDS.index(n) for n in t.surface_names])
    blocked = np.asarray(t.blocked).ravel()
    f = cam.render(sc, (28.0, 22.0, 4.8))
    lp = V.truth_log_probs(f.label)
    every = V.frame_obstacles(lp, f.pose, f.dem_dist, kinds, t.rows, t.cols, 20.0, 1.5, 0.5, feet=1)
    sure = V.frame_obstacles(lp, f.pose, f.dem_dist, kinds, t.rows, t.cols, 20.0, 1.5, 0.5, feet=3)
    shown = set(f.cell[(f.label >= cam.GROUND) & (f.label != cam.SKY_C)].tolist())
    assert set(sure.tolist()) < set(every.tolist()) and len(sure) >= 10
    assert blocked[sure].all() and not blocked[every].all()           # three feet: obstacles only; one: their sides too
    assert set(sure.tolist()) <= shown
    near = V.frame_obstacles(lp, f.pose, f.dem_dist, kinds, t.rows, t.cols, 8.0, 1.5, 0.5, feet=3)
    assert set(near.tolist()) < set(sure.tolist())
    assert all(math.dist(divmod(x, t.cols), (28.0, 22.0)) <= 8.0 + 0.75 for x in near.tolist())


def test_the_belief_takes_the_cameras_obstacles(desert):
    """GroundBelief.spot: a cell is marked once enough frames agree, never the goal nor a cell the sensor has
    checked; a mark blocks it (mark_cost infinite) or makes it that many times dearer to drive onto; doubt() forgets
    the blocks only the camera has seen."""
    t, sc = desert
    prior = np.log(np.full(len(t.surface_names), 1 / len(t.surface_names)))
    u, x, goal, seen = 50 * t.cols + 49, 50 * t.cols + 50, 50 * t.cols + 51, 50 * t.cols + 52
    hard = V.GroundBelief(t, prior)
    base = hard.cost(u, x, 0, 1)
    hard.checked[seen] = True
    assert hard.spot(np.array([x, goal, seen]), votes=2, keep_clear=goal) == []
    assert hard.spot(np.array([x, goal, seen]), votes=2, keep_clear=goal) == [x]
    assert hard.blk[x] and not hard.blk[goal] and not hard.blk[seen] and hard.cost(u, x, 0, 1) == math.inf
    assert hard.doubt() == [x] and not hard.blk[x] and hard.cost(u, x, 0, 1) == base
    soft = V.GroundBelief(t, prior)
    soft.mark_cost = 4.0
    squeeze = soft.cost(u, x - t.cols, -1, 1)                         # diagonally past x, between it and the cell above u
    assert soft.spot(np.array([x]), votes=1) == [x] and soft.spot(np.array([x]), votes=1) == []
    assert not soft.blk[x] and soft.mark[x] and soft.cost(u, x, 0, 1) == base * 4.0
    assert soft.cost(u, x - t.cols, -1, 1) == squeeze                 # past it diagonally: left to the sensor
    soft.mark_corners = True
    assert soft.cost(u, x - t.cols, -1, 1) == squeeze * 4.0           # or priced too, as an obstacle there would forbid it
    assert soft.cost(x, u, 0, -1) == hard.cost(x, u, 0, -1) < math.inf   # driving off it costs what it did


def test_the_seeing_drive_with_the_camera_finding_obstacles(desert):
    t, sc = desert
    s, g = (70, 20), (25, 60)
    prior = np.log(np.full(len(t.surface_names), 1 / len(t.surface_names)))
    look = cam.random_look(np.random.default_rng(1))
    lidar = V.see_drive(t, sc, s, g, "truth", look, prior, spread=10)
    for cost in (math.inf, 4.0):
        r = V.see_drive(t, sc, s, g, "truth", look, prior, spread=10, obstacles="camera", obstacle_votes=1,
                        obstacle_feet=3, obstacle_cost=cost)
        assert r["found"] and r["driven"][-1] == g[0] * t.cols + g[1]
        assert all(not t.blocked[divmod(x, t.cols)] for x in r["driven"])
        assert r["marks"] > 20 and 0 <= r["wrong"] < r["marks"] / 4 and r["frames"] == len(r["driven"]) - 1
        assert r["driven"] != lidar["driven"]                          # it saw them coming
    assert lidar["marks"] == lidar["wrong"] == lidar["doubts"] == 0
    with pytest.raises(ValueError):
        V.see_drive(t, sc, s, g, "blind", look, prior, obstacles="camera")


def test_where_the_turning_camera_can_look():
    """Sixteen headings, the eight along the neighbours as the camera always took them; what a frame along each
    shows (90 degrees, 2 to 20 cells); and the order he tries them in, from along his move outwards."""
    from robotnav.replan import NB_C, NB_R
    for dr, dc in zip(NB_R, NB_C):
        assert V.head_angle(V.HEADS.index((dr, dc))) == math.atan2(dc, -dr)
    up, right = set(V.view_offsets(0)), set(V.view_offsets(4))
    assert (-10, 0) in up and (-10, 10) in up and (-10, 11) not in up and (0, 10) not in up and (-1, 0) not in up
    assert (-20, 0) in up and (-21, 0) not in up and right == {(dc, -dr) for dr, dc in up}   # a quarter turn on
    assert [len(V.view_offsets(k)) for k in range(16)] == [325, 318, 331, 318] * 4
    assert V.turn_order(0, 2) == [0, 1, 15, 2, 14] and V.turn_order(3, 8)[-1] == 11 and len(V.turn_order(3, 8)) == 16


def test_the_camera_turns_by_its_rule(desert):
    t, sc = desert
    s, g = (70, 20), (25, 60)
    prior = np.log(np.full(len(t.surface_names), 1 / len(t.surface_names)))
    look = cam.random_look(np.random.default_rng(1))
    ahead = V.see_drive(t, sc, s, g, "truth", look, prior, spread=10)              # (turn="ahead": as before stage 4d)
    moves = {V.HEADS.index((dr, dc)) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc}
    assert ahead["turned"] == 0 and set(ahead["heads"]) <= moves and len(ahead["heads"]) == ahead["frames"]
    sweep = V.see_drive(t, sc, s, g, "truth", look, prior, spread=10, turn="sweep", turn_most=2)
    assert sweep["turned"] == sum(1 for n in range(sweep["frames"]) if n % 4 in (1, 3)) and sweep["seen"] > ahead["seen"]
    for rule in ("plan", "unseen"):
        r = V.see_drive(t, sc, s, g, "truth", look, prior, spread=10, turn=rule)
        assert r["found"] and len(r["heads"]) == r["frames"] and 0 < r["turned"] < r["frames"]
        assert all(not t.blocked[divmod(x, t.cols)] for x in r["driven"])
    with pytest.raises(ValueError):
        V.see_drive(t, sc, s, g, "truth", look, prior, turn="around")


def test_a_wider_lens_sees_more_beside_him(desert):
    """Stage 4e: the drive takes its frames through the lens it is given (its wider view for turning by the unseen
    rule too), and on the same trip a wider lens sees more ground in as many frames."""
    t, sc = desert
    s, g = (70, 20), (25, 60)
    prior = np.log(np.full(len(t.surface_names), 1 / len(t.surface_names)))
    look = cam.random_look(np.random.default_rng(1))
    for k in range(16):                                    # the 90-degree view, and a wider one round it
        narrow, wide = set(V.view_offsets(k)), set(V.view_offsets(k, width=224))
        assert narrow == set(V.view_offsets(k, width=cam.CAMERA.width)) and narrow < wide
    n = 12
    narrow = V.see_drive(t, sc, s, g, "truth", look, prior, spread=10, max_steps=n)
    for width in (160, 224):
        wide = V.see_drive(t, sc, s, g, "truth", look, prior, spread=10, max_steps=n, lens=width)
        assert wide["frames"] == narrow["frames"] == n and wide["seen"] > narrow["seen"]
        assert wide["seen_right"] == wide["seen"]                                     # perfect labels, wider
        narrow = wide
    with pytest.raises(ValueError):
        V.see_drive(t, sc, s, g, "truth", look, prior, lens=130)                    # not whole 4-pixel columns


def test_the_routes_that_could_change_his_plan(desert):
    """Stage 4f: plan_band finds exactly the cells on routes at most (1 + slack) times his best under the belief (held
    to two plain Dijkstras over every cell), and the value rule turns the camera towards them."""
    import heapq
    from robotnav.replan import NB_C, NB_R
    t, sc = desert
    prior = np.log(np.full(len(t.surface_names), 1 / len(t.surface_names)))
    b = V.GroundBelief(t, prior, spread=10)
    rng = np.random.default_rng(0)
    for x in rng.choice(b.N, 600, replace=False):                   # an uneven belief: ground priced high and low ...
        b.S[x] = float(rng.uniform(1.0, 3.0))
    for x in rng.choice(b.N, 150, replace=False):                   # ... and obstacles
        b.blk[x] = True
    s, g = 70 * b.C + 20, 25 * b.C + 60
    b.blk[s] = b.blk[g] = False

    def dijkstra(src, forward):
        d, heap, done = [math.inf] * b.N, [(0.0, src)], set()
        d[src] = 0.0
        while heap:
            du, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            r, c = divmod(u, b.C)
            for dr, dc in zip(NB_R, NB_C):
                nr, nc = (r + dr, c + dc) if forward else (r - dr, c - dc)
                if 0 <= nr < b.R and 0 <= nc < b.C:
                    v = nr * b.C + nc
                    w = (b.cost(u, v, dr, dc) if forward else b.cost(v, u, dr, dc)) + du
                    if w < d[v]:
                        d[v] = w
                        heapq.heappush(heap, (w, v))
        return d

    F, B = dijkstra(s, True), dijkstra(g, False)
    for slack in (0.02, 0.05, 0.1):
        bound, band = V.plan_band(b, s, g, slack)
        assert bound == B[s] * (1 + slack)
        assert np.array_equal(band, np.array([F[x] + B[x] <= bound for x in range(b.N)]))
    assert 300 < V.plan_band(b, s, g, 0.05)[1].sum() < 1000 and V.plan_band(b, s, s + 1, 0.05)[1][s]
    b.blk[g - 1] = b.blk[g + 1] = True
    for dr in (-1, 1):
        b.blk[g + dr * b.C - 1] = b.blk[g + dr * b.C] = b.blk[g + dr * b.C + 1] = True
    assert V.plan_band(b, s, g, 0.05) == (math.inf, None)                  # walled in: no way, no band
    look = cam.random_look(np.random.default_rng(1))
    r = V.see_drive(t, sc, (70, 20), (25, 60), "truth", look, prior, spread=10, turn="value", turn_slack=0.05)
    assert r["found"] and len(r["heads"]) == r["frames"] and 0 < r["turned"] < r["frames"]


# ---------------------------------------------------------------- the committed models (robotnav/assets/vision.npz)
@pytest.fixture(scope="module")
def committed():
    return V.models_from(), V.arrays_from(), json.loads(V.ASSET.with_suffix(".card.json").read_text())


def test_the_committed_network_to_the_last_bit(committed):
    """Its scores for the reference frame come from sums and products in one fixed order, so they are the same on
    every machine: the checksum the card recorded when the network was saved."""
    models, a, card = committed
    net = models["net"]
    assert net.parameters() == card["network"]["parameters"] == 61_564
    assert V.logits_digest(net, a["reference.image"], a["reference.dist"]) == card["reference"]["net_logits_sha256"]


def test_the_committed_models_label_the_reference_frame(committed):
    models, a, card = committed
    for k, m in models.items():
        lp = m.log_probs(a["reference.image"], a["reference.dist"], "desert")
        assert np.allclose(np.exp(lp).sum(-1), 1.0)
        right = float(np.mean(lp.argmax(-1) == a["reference.label"]))
        assert right == pytest.approx(card["reference"]["accuracy"][k], abs=0.002) and right > 0.9


def test_the_reference_frame_is_what_the_camera_sees(committed):
    _, a, _ = committed
    f = V.reference_frame()
    assert np.mean(f.label == a["reference.label"]) > 0.995
    assert np.mean(np.abs(f.image.astype(int) - a["reference.image"]) <= 1) > 0.995


# ---------------------------------------------------------------- the page's copy (robotnav/eyes.js, stage 4b)
def test_numpy_random_numbers_step_by_step():
    """robotnav.learn.rng draws exactly what np.random.default_rng does, uniform and normal (the ziggurat's rare slow
    paths included): the recipe the page's camera follows for its sensor noise (rng.normal(0, noise, shape))."""
    from robotnav.learn import rng as RN
    for seed in (0, 1, 7, 123_456_789, 2**31 + 5, 2**40 + 3):
        mine, ref = RN.PCG64(seed), np.random.default_rng(seed)
        assert [mine.random() for _ in range(64)] == ref.random(64).tolist()
        assert [mine.normal(0.5, 2.0) for _ in range(3000)] == ref.normal(0.5, 2.0, 3000).tolist()


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_the_pages_camera_and_drives_match_python(desert, committed, tmp_path, monkeypatch):
    """robotnav/eyes.js, the page's copy of the camera, the models and the seeing drive, run under Node
    (tools/eyes_check.js): the camera's frames byte for byte, sensor noise included; the network's scores to the last
    bit (the card's checksum); the other models' to rounding, with the same likeliest class for every pixel; and a
    seeing drive's first steps, every way of seeing, step for step, with the camera finding obstacles (its marks
    dearer to cross, or blocked outright) for each model, turning by each rule (the value rule's band, cell for cell),
    with a guess for every cell from the heights (the guesses and their features bit for bit), and with the fill-in
    network reading his map (stage 4h: its probabilities bit for bit, on the desert's map and the grassland's)."""
    import base64
    import subprocess
    from pathlib import Path

    from robotnav.scene3d import map_core, page_look, vision_scene
    from robotnav.terrain import make_map
    t, sc = desert
    models, a, card = committed
    grass = make_map("grassland", size=96, seed=3)                             # (for the fill-in network's check)
    vis = vision_scene([t, grass])
    b64 = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()   # noqa: E731
    dec = lambda s, dt: np.frombuffer(base64.b64decode(s), dtype=dt)               # noqa: E731
    poses, looks = [(50.0, 30.0, 1.2), (70.4, 20.7, 4.1), (61.3, 44.8, 2.6)], [cam.random_look(np.random.default_rng(k))
                                                                                for k in (1, 2, 3)]
    lenses = [cam.CAMERA.width, cam.CAMERA.width, 224]                           # the last through a wider lens (4e)
    wide = cam.render(sc, poses[2], looks[2], cam.wider(224))                    # and the models on that wide frame
    s, g, prior, steps = (70, 20), (25, 60), np.array(vis["prior"]["desert"]), 12
    eyes = ("net", "pixel", "colour", "truth")
    found = [(eye, dict(obstacles="camera", obstacle_range=20.0, obstacle_votes=2, obstacle_feet=3, obstacle_cost=4.0))
             for eye in eyes] + [("truth", dict(obstacles="camera", obstacle_range=20.0, obstacle_votes=1, obstacle_feet=1,
                                                obstacle_cost=math.inf)),
                                 ("truth", dict(obstacles="camera", obstacle_range=20.0, obstacle_votes=1, obstacle_feet=2,
                                                obstacle_cost=4.0, obstacle_corners=True))]
    turning = [("truth", dict(turn="plan", turn_reach=6)), ("truth", dict(turn="sweep", turn_most=2)),
               ("truth", dict(turn="unseen", turn_width=4, turn_most=4, lens=128)), ("net", dict(turn="plan", turn_reach=8)),
               ("net", dict(turn="ahead")), ("colour", dict(turn="sweep", turn_most=2)),   # (the network sweeps as chosen)
               ("truth", dict(turn="value", turn_slack=0.05)), ("net", dict(turn="value", turn_slack=0.1, turn_most=2))]
    lensed = [("truth", dict(lens=224)), ("net", dict(lens=192)), ("pixel", dict(lens=224, turn="ahead")),
              ("colour", dict(lens=160)), ("truth", dict(lens=224, turn="unseen", turn_width=4, turn_most=4))]
    guessed = [("truth", dict(ground_prior="heights")), ("net", dict(ground_prior="heights")),   # stage 4g: a guess
               ("blind", dict(ground_prior="heights")), ("pixel", dict(ground_prior="heights", spread_weight=10.0)),
               ("colour", dict(ground_prior="cells")), ("truth", dict(ground_prior="heights", guess_weight=50.0))]
    filled = [("truth", dict(ground_fill="net")), ("net", dict(ground_fill="net", fill_every=4)),   # stage 4h
              ("blind", dict(ground_fill="net", fill_reach=10)), ("colour", dict(ground_fill="net", mode="likeliest")),
              ("pixel", dict(ground_fill="net", ground_prior="cells")), ("truth", dict(ground_fill="net", fill_reach=6))]
    runs = [(eye, {}, steps) for eye in V.VARIANTS] + [(eye, over, 20) for eye, over in found + turning + lensed + guessed
                                                       + filled]
    bands, plan_band = [], V.plan_band

    def spy(b, start, goal, slack):                  # each frame the value rule looks by: the band's unseen cells
        bound, band = plan_band(b, start, goal, slack)
        if band is not None:
            bands[-1].append(np.flatnonzero(band & ~b.seen & ~b.felt).tolist())
        return bound, band
    monkeypatch.setattr(V, "plan_band", spy)
    drives = []
    for eye, over, n in runs:
        bands.append([])
        drives.append(V.see_drive(t, sc, s, g, models.get(eye, eye), looks[0], prior, max_steps=n,
                                  **{**V.SETTINGS, **V.CHOSEN.get(eye, {}), **over}))
    page = lambda over: {k: (None if v == math.inf else v) for k, v in over.items()}   # noqa: E731 (JSON has no inf)
    from robotnav.learn import fill as FL
    from robotnav.learn import heights as HT
    fills = []                                       # partial maps of the desert's and the grassland's (stage 4h)
    for key, m, k in (("desert", t, 0), ("grassland", grass, 1), ("desert", t, 2)):
        lp = HT.prior_for(key, np.asarray(m.height, float))
        _, _, _, known, kp = FL.partial_map(m.height, m.surface, m.obstacle, lp, np.random.default_rng(10 + k))
        fills.append((key, m, lp, known, kp))
    cases = dict(vision=vis, uphill=t.uphill_penalty, maps={"desert": map_core(t), "grassland": map_core(grass)},
                 frames=[dict(map="desert", r=r, c=c, dir=[math.cos(h), math.sin(h)], look=page_look(lk), seed=lk.seed,
                              lens=w) for (r, c, h), lk, w in zip(poses, looks, lenses)],
                 models=[dict(eye=e, theme="desert", image=b64(a["reference.image"]), dcode=b64(a["reference.dist"]),
                              label=b64(a["reference.label"])) for e in eyes]
                 + [dict(eye=e, theme="desert", image=b64(wide.image), dcode=b64(V.encode_dist(wide.dem_dist)),
                         label=b64(wide.label), lens=224) for e in eyes],
                 priors=[dict(map="desert", kind=k) for k in ("heights", "cells")],
                 fills=[dict(map=key, known=b64(known.astype(np.uint8)), kp=b64(kp.astype("<f8")),
                             prior=b64(np.ravel(lp).astype("<f8"))) for key, _, lp, known, kp in fills],
                 drives=[dict(map="desert", si=s[0] * t.cols + s[1], gi=g[0] * t.cols + g[1], eye=eye, look=page_look(looks[0]),
                              settings={**vis["settings"], **vis["chosen"].get(eye, {}), **page(over), "max_steps": n})
                         for eye, over, n in runs])
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    check = Path(__file__).resolve().parents[1] / "tools" / "eyes_check.js"
    out = json.loads(subprocess.run(["node", str(check), str(tmp_path / "cases.json")], capture_output=True, text=True,
                                    check=True).stdout)
    for pose, lk, w, js in zip(poses, looks, lenses, out["frames"]):
        f = cam.render(sc, pose, lk, cam.wider(w))
        assert np.array_equal(dec(js["image"], np.uint8), f.image.ravel())
        assert np.array_equal(dec(js["label"], np.uint8), f.label.ravel())
        assert np.array_equal(dec(js["cell"], np.int32), f.cell.ravel())
        assert np.array_equal(dec(js["dist"], np.float32), f.dist.ravel())
        assert np.array_equal(dec(js["demCell"], np.int32), f.dem_cell.ravel())
        assert np.array_equal(dec(js["demDist"], np.float32), f.dem_dist.ravel())
        assert np.array_equal(dec(js["dcode"], np.uint8), V.encode_dist(f.dem_dist).ravel())
    assert out["models"][0]["logits"] == card["reference"]["net_logits_sha256"]
    assert out["models"][len(eyes)]["logits"] == V.logits_digest(models["net"], wide.image, V.encode_dist(wide.dem_dist))
    frames = [(a["reference.image"], a["reference.dist"], a["reference.label"])] * len(eyes) \
        + [(wide.image, V.encode_dist(wide.dem_dist), wide.label)] * len(eyes)
    for eye, (image, dcode, label), js in zip(eyes + eyes, frames, out["models"]):
        want = V.truth_log_probs(label) if eye == "truth" else models[eye].log_probs(image, dcode, "desert")
        got, fin = dec(js["lp"], "<f8").reshape(want.shape), np.isfinite(want)
        assert np.array_equal(np.isfinite(got), fin) and np.array_equal(got.argmax(-1), want.argmax(-1))
        assert np.abs(got[fin] - want[fin]).max() < 1e-9
    for (eye, over, n), py, js in zip(runs, drives, out["drives"]):
        assert js["driven"] == py["driven"] and len(py["driven"]) == n + 1, (eye, over)
        assert ((js["frames"], js["work"], js["seen"], js["seenRight"], js["marks"], js["wrong"], js["doubts"])
                == (py["frames"], py["work"], py["seen"], py["seen_right"], py["marks"], py["wrong"], py["doubts"])), (eye, over)
        assert js["heads"] == py["heads"] and js["turned"] == py["turned"], (eye, over)   # where the camera looked
    for kind, js in zip(("heights", "cells"), out["priors"]):                 # the guesses, bit for bit
        assert np.array_equal(dec(js["lp"], "<f8"), np.ravel(HT.prior_for("desert", t.height, kind))), kind
        assert all(np.array_equal(dec(f, "<f8"), F) for f, F in zip(js["features"], HT.features(t.height).T))
    for (key, m, lp, known, kp), js in zip(fills, out["fills"]):              # the fill-in network, bit for bit
        guess = FL.guess_probs(lp, m.rows * m.cols)
        assert np.array_equal(dec(js["guess"], "<f8"), guess.ravel()), key
        want = FL.models_from()[key].cell_probs(FL.inputs(known, kp, guess, m.rows, m.cols), m.rows, m.cols)
        assert np.array_equal(dec(js["p"], "<f8"), want.ravel()), key
    for (eye, over, n), band, js in zip(runs, bands, out["drives"]):
        assert js["bands"] == band and (len(band) > 0) == (over.get("turn") == "value"), (eye, over)
    assert all(py["marks"] > 0 for py in drives[len(V.VARIANTS):len(V.VARIANTS) + len(found)])
    for (eye, over, n), py in zip(runs, drives):                    # the camera turned where its rule says, only there
        assert (py["turned"] > 0) == ({**V.CHOSEN.get(eye, {}), **over}.get("turn", "ahead") != "ahead"), (eye, over)
