"""The towers' tracker (robotnav/tracking.py) and its port in the page (robotnav/tracker.js)."""
import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest

from robotnav import tracking as T
from robotnav.airspace import make_airspace
from robotnav.sensing import ground_field
from robotnav.terrain import solvable_map

ROOT = Path(__file__).resolve().parents[1]
CARD = ROOT / "robotnav" / "assets" / "tracking.card.json"


def _meas(x, z, var=0.25):
    """A detection right at (x, z) with a round uncertainty."""
    return (x, z, var, 0.0, var)


def _confirmed_at(trk, x, z):
    trk.tracks.append(dict(id=trk.next_id, x=[x, z, 0.0, 0.0], P=[0.25, 0, 0, 0, 0, 0.25, 0, 0, 0, 0, 0.01, 0, 0, 0, 0, 0.01],
                           t=0.0, born=0.0, hits=[0.0], last=0.0, confirmed=True, by=0, score=0.0))
    trk.next_id += 1


def test_the_filter_moves_toward_a_detection_and_grows_more_sure():
    x, P = T.start(T.measure(0.0, 0.0, 10.0, 0.0), vel0=2.0)
    assert x[:2] == pytest.approx([0.0, 10.0])                  # straight up the z axis from the tower
    x2, P2 = T.predict(x, P, 1.0, 1.5)
    assert P2[0] > P[0] and P2[5] > P[5]                         # less sure after a second without news
    inn = T.innovation(x2, P2, _meas(1.0, 10.0))
    x3, P3 = T.update(x2, P2, inn)
    assert 0 < x3[0] < 1.0 and P3[0] < P2[0]                     # pulled toward the detection, more sure
    assert P3[1] == P3[4]                                        # still symmetric


def test_global_assignment_beats_nearest_first_where_tracks_cross():
    # Two tracks a metre apart and two detections: the first track's nearest detection is the second track's, and
    # taking it leaves the second track a poor one. The Hungarian method swaps them; nearest-first doesn't.
    picks = {}
    for assoc in ("gnn", "nearest"):
        trk = T.Tracker(assoc=assoc, gate=100.0, priority=False)
        _confirmed_at(trk, 0.0, 0.0)
        _confirmed_at(trk, 1.0, 0.0)
        picks[assoc] = trk.look(0, 0.0, [_meas(0.9, 0.0), _meas(-1.2, 0.0)], 0.0, -20.0)
    assert picks["gnn"] == [2, 1] and picks["nearest"] == [1, 2]


def test_hits_within_the_window_confirm_and_silence_drops():
    trk = T.Tracker(confirm="hits", hits=2, window=2.0, drop=2.0, gate=9.21)
    trk.look(0, 1.0, [_meas(5.0, 5.0)], 0.0, 0.0)
    assert not trk.tracks[0]["confirmed"]
    trk.look(0, 2.0, [_meas(5.5, 5.0)], 0.0, 0.0)
    assert trk.confirmed_ids == [1] and len(trk.confirmed(2.0)) == 1
    trk.look(0, 4.5, [], 0.0, 0.0)                               # 2.5 s without a detection: dropped
    assert trk.tracks == [] and trk.confirmed(4.5) == []


def test_a_lone_false_alarm_near_a_tower_fades_but_a_steady_target_confirms():
    s = dict(confirm="score", score=3.0, fade=-2.0, window=4.0, gate=9.21, clutter=0.1)
    trk = T.Tracker(**s)
    trk.look(0, 1.0, [T.measure(0.0, 0.0, 6.0, 1.0)], 0.0, 0.0)          # one detection 6 m off, then silence
    trk.look(0, 2.0, [], 0.0, 0.0)                              # a look that should have seen it, and didn't
    assert trk.tracks[0]["score"] < s["fade"] and trk.confirmed_ids == []
    trk.look(0, 3.0, [], 0.0, 0.0)
    assert trk.tracks == []                                     # faded out
    trk = T.Tracker(**s)
    for t in (1.0, 2.0, 3.0):                                   # a target crossing 6 m from the tower at 2 m/s
        trk.look(0, t, [_meas(2.0 * t, 6.0, 0.5)], 0.0, 0.0)
    assert trk.confirmed_ids == [1]


def test_gospa_parts():
    assert T.gospa([(0.0, 0.0)], [(0.0, 0.0)])[0] == 0.0
    g2, loc, miss, false, pairs = T.gospa([(0.0, 0.0)], [(3.0, 4.0), (40.0, 0.0)])
    assert (loc, miss, false, pairs) == (25.0, 0, 1, {0: 0}) and g2 == 25.0 + T.CUT ** 2 / 2
    assert T.gospa([], [(1.0, 1.0)])[0] == T.CUT ** 2 / 2       # a track with nothing to match is false
    assert T.gospa([(0.0, 0.0)], [(20.0, 0.0)])[2:4] == (1, 1)  # beyond the cutoff: missed and false


@pytest.fixture(scope="module")
def grassland():
    t = solvable_map("grassland", seed=3)
    air = make_airspace(t)
    return t, air, T.Towers(t, air)


def test_missions_and_looks_are_repeatable(grassland):
    t, air, tw = grassland
    m1, m2 = T.mission(t, air, 1), T.mission(t, air, 1)
    assert m1 == m2 and [m["kind"] for m in m1] == ["ugv", "uav", "uav", "uav"]
    assert T.detections(tw, m1, 1, 0.1) == T.detections(tw, m2, 1, 0.1)
    looks = T.detections(tw, m1, 1, 0.1)
    times = [tl for _, tl, _, _ in looks]
    assert times == sorted(times) and looks[0][0] == 0 and looks[3][0] == 3    # the towers take turns, in time order


def test_a_towers_chance_is_the_consoles(grassland):
    t, air, tw = grassland
    pd, _ = ground_field(t, air)
    for r in range(0, t.rows, 7):
        for c in range(0, t.cols, 5):
            if not t.blocked[r, c]:
                for n in range(len(tw.cells)):
                    assert tw.pd(n, r, c, float(t.height[r, c]) + 1.0) == pytest.approx(float(pd[r, c, n]), rel=1e-6, abs=1e-7)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's tracker")
def test_the_pages_tracker_takes_pythons_decisions(grassland, tmp_path):
    t, air, tw = grassland
    variants = [dict(T.TRACK), dict(T.TRACK, confirm="score", score=4.0, fade=-4.0, window=4.0),
                dict(T.TRACK, confirm="hits", hits=2, window=2.0, priority=False), dict(T.TRACK, assoc="nearest"),
                dict(T.TRACK, **T.RADAR_FA)]                   # the radar's false alarms, crowding round the tower
    cases, ours = [], []
    seed = 0
    for st in variants:
        m = None
        while m is None:
            m = T.mission(t, air, seed)
            seed += 1
        settings = T.page_settings(st, 0.25)
        trk = T.Tracker(**{k: v for k, v in settings.items() if k in T.TRACK})
        rows, got, held = [], [], []
        for n, tl, dets, _ in T.detections(tw, m, seed, 0.25):
            tx, tz = tw.xz[n]
            meas = [T.measure(tx, tz, r, b) for r, b in dets]
            rows.append([n, tl, tx, tz, [list(q) for q in meas]])
            got.append(trk.look(n, tl, meas, tx, tz))
            if n == 3:
                held.append([list(q) for q in trk.confirmed(tl)])
        cases.append(dict(settings=settings, every=3, looks=rows))
        ours.append(dict(got=got, held=held, confirmed=trk.confirmed_ids, next=trk.next_id))
    f = tmp_path / "cases.json"
    f.write_text(json.dumps(dict(cases=cases)))
    out = json.loads(subprocess.run(["node", str(ROOT / "tools" / "track_check.js"), str(f)],
                                    capture_output=True, text=True, check=True).stdout)
    for a, b in zip(ours, out):
        assert a["got"] == b["got"]                              # every detection to the same track
        assert a["held"] == b["held"]                            # the same tracks, to the last bit
        assert a["confirmed"] == b["confirmed"] and a["next"] == b["next"]
    assert sum(len(a["confirmed"]) for a in ours) > 10           # and there was something to agree on


def test_the_card_says_what_the_tracker_runs():
    card = json.loads(CARD.read_text())
    assert {k: T.TRACK[k] for k in card["chosen"]} == card["chosen"]   # the chosen settings are the defaults
    assert T.TRACK["clutter"] == T.DESIGN_CLUTTER
    v, test = card["validation"], card["test"]
    for name in ("chosen", "old_rules", "none"):
        assert set(v[name]) == set(test[name]) == {str(c) for c in T.CLUTTERS}
    # the chosen tracker beats the first tracker's rules wherever there are false alarms, on the held-out missions
    for c in T.CLUTTERS[1:]:
        assert test["chosen"][str(c)]["gospa"] < test["old_rules"][str(c)]["gospa"]


def test_the_default_tracker_gives_the_cards_numbers_exactly():
    """The tracker took settings for the radar (sr and sb, the detections' errors; fa_span and fa_near, where false
    alarms fall). With their defaults it must be today's tracker: the test missions score exactly as the card says,
    every figure but `rms` to the last bit. `rms` is the square root of a total Python's sum() adds up, and since
    Python 3.12 sum() compensates for rounding: under 3.13 the card's rms comes out one or two units in the last place
    away (the tracker as it was before these settings gives the same), so rms is held to two units."""
    card = json.loads(CARD.read_text())
    missions = T.missions_for("test")
    for c in T.CLUTTERS:
        got, want = T.score(missions, c, **card["chosen"]), card["test"]["chosen"][str(c)]
        assert set(got) == set(want)
        for k in want:
            if k == "rms":
                assert abs(got[k] - want[k]) <= 2 * math.ulp(want[k]), (c, k)
            else:
                assert got[k] == want[k], (c, k)


def test_the_radars_false_alarm_density_counts_them_all():
    # spread as clutter / (2 pi L max(rho, near)) out to the reach, the density adds up to about `clutter` a look
    L, near, reach = T.RADAR_FA["fa_span"], T.RADAR_FA["fa_near"], 24.0
    assert (near / 2 + (reach - near)) / L == pytest.approx(1.0, abs=0.04)
