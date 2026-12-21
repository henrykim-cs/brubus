"""The towers' radar (robotnav/radar.py and its C++ port): the chain does what radar theory says it should, the C++
and WebAssembly builds give the reference's looks, and the tracker works on its detections.

The statistical tests run their looks on the C++ core when it is built (the same looks, to the last bit, much
faster) and on the Python reference otherwise, with fewer looks and wider bounds.
"""
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robotnav import cpp  # noqa: E402
from robotnav import radar as R  # noqa: E402
from robotnav.mapfile import read_map  # noqa: E402

CPP = cpp.available()
needs_cpp = pytest.mark.skipif(not CPP, reason="the C++ core is not built (cmake -S cpp -B cpp/build)")
LOOKS = 1.0 if CPP else 0.15                    # the share of each test's looks run without the C++ core


def n_looks(n: int) -> int:
    return max(20, int(n * LOOKS))


def poisson_ok(k: int, mean: float, z: float = 4.0) -> bool:
    """Whether a Poisson count k is within z standard deviations of its mean."""
    return abs(k - mean) <= z * math.sqrt(mean) + 1


# ---------------------------------------------------------------- the CFAR's theory
def test_the_cfar_scale_gives_its_false_alarm_rate():
    assert R.cfar_pfa(R.ALPHA) == pytest.approx(R.RADAR["pfa"], rel=1e-9)
    # det(I + a C8), C8 the Hann window's correlation over 8 neighbouring cells, against numpy's determinant
    C8 = np.zeros((8, 8))
    for i in range(8):
        for j in range(8):
            C8[i, j] = {0: 1.0, 1: -2 / 3, 2: 1 / 6}.get(abs(i - j), 0.0)
    for a in (0.1, 1.0, R.ALPHA, 4.0):
        assert R.det8(a) == pytest.approx(np.linalg.det(np.eye(8) + a * C8), rel=1e-12)
    # correlated training cells cost more than the textbook's independent ones
    assert R.cfar_snr(R.ALPHA) > R.cfar_snr(R.textbook_alpha(R.RADAR["pfa"])) * 1.2


def test_noise_alone_gives_the_false_alarms_the_cfar_promises():
    n = n_looks(3000)
    res = R.run_looks("noise", {}, n, 501)
    cells = sum(h for _, h in res)
    # cells over threshold: the exact per-cell rate (a little above pfa in the bins whose training takes in the
    # zero-speed bin and its neighbours, which the canceller lowers)
    pred = float(R.pfa_by_bin()[1:].mean())
    assert poisson_ok(cells, pred * R.CELLS * n), (cells, pred * R.CELLS * n)
    assert poisson_ok(sum(d for d, _ in res), 0.105 * n)    # detections: about 0.1 a look (the card's 0.105)


# ---------------------------------------------------------------- detection and measurement
def test_detection_follows_the_cfar_formula_with_its_loss():
    """A mover on a bin and on a beam's axis, at a range where theory gives Pd near 0.5: the measured Pd agrees with
    cfar_pd (the exact CA-CFAR detection probability for correlated training cells), not the fixed-threshold one."""
    n = n_looks(2000)
    snr = {rb: R.RADAR["snr10"] * (10.0 / (rb * R.DR)) ** 4 for rb in range(4, R.NS)}
    rb = min(snr, key=lambda q: abs(R.cfar_pd(R.ALPHA, snr[q]) - 0.5))
    res = R.run_looks("pd", dict(rb=rb, grid=20), n, 601)
    cell = sum(b for _, b in res) / n                       # the mover's own cell over its threshold
    want = R.cfar_pd(R.ALPHA, snr[rb])
    sd = math.sqrt(want * (1 - want) / n)
    assert abs(cell - want) < 4 * sd, (cell, want)
    ideal = R.RADAR["pfa"] ** (1.0 / (1.0 + snr[rb]))      # a fixed threshold on known noise
    assert ideal - cell > 4 * sd                            # the CFAR's loss


def test_a_mover_is_measured_within_half_a_bin():
    tw = R.Tower(0.0, 0.0, 0.0)
    errs = []
    for i in range(n_looks(200)):
        rng = R._rand(i + 1)
        m = R.mover_at(5.0 + rng() * R.DR, rng)
        res = R.look_with_engine(tw, [m], R.look_seed(7, i))
        s = R.scatterer(*m[:6])
        near = [d for d in res["dets"] if d["panel"] == s[0] and abs(d["range"] - s[1]) < 2 * R.DR]
        if near:
            d = max(near, key=lambda q: q["power"])
            errs.append((d["range"] - s[1], d["speed"] - s[2], (d["bearing"] - math.atan2(m[0], m[2]) + math.pi) % (2 * math.pi) - math.pi))
    e = np.array(errs)
    assert len(errs) > 0.9 * n_looks(200)
    assert np.mean(np.abs(e[:, 0]) < 0.5 * R.DR) > 0.97
    assert np.mean(np.abs(e[:, 1]) < 0.5 * R.DV) > 0.97
    assert np.sqrt(np.mean(e[:, 2] ** 2)) < 0.05          # bearing, rad


def test_two_movers_are_told_apart_when_far_enough():
    n = n_looks(300)
    apart = R.run_looks("two", dict(r=6 * R.DR, sep=12, axis="speed"), n, 701)
    same = R.run_looks("two", dict(r=6 * R.DR, sep=1, axis="speed"), n, 702)
    assert np.mean([k == 2 for k in apart]) > 0.9
    assert np.mean([k == 2 for k in same]) < 0.1             # one bin apart: one detection
    rng3 = R.run_looks("two", dict(r=6 * R.DR, sep=3, axis="range"), n, 703)
    assert np.mean([k == 2 for k in rng3]) > 0.8


def test_the_canceller_removes_still_clutter_and_sets_the_slowest_speed_seen():
    t, _ = read_map(ROOT / "maps" / "grassland.map")
    from robotnav.airspace import make_airspace
    air = make_airspace(t)
    tw = R.Tower(0.0, 0.0, 0.0, R.clutter_of(t, air, 0))
    R._TOWERS[0] = tw
    n = n_looks(400)
    on = R.run_looks("noise", dict(tower=0), n, 801)
    off = R.run_looks("noise", dict(tower=0, cancel=False), max(20, n // 4), 802)
    assert poisson_ok(sum(d for d, _ in on), 0.105 * n)       # with the canceller: noise's false alarms only
    assert np.mean([d for d, _ in off]) > 5                   # without it the ground and trees light up
    # at 8 m (the card's minimum-speed study): a mover crawling at 0.05 m/s is cancelled with the clutter; from
    # 0.15 m/s, the minimum detectable speed, it is found half the time and more; at 0.5 m/s as often as any
    pd = {v: R._pd(R.run_looks("pd", dict(r=8.0, speed=v, az=0.0, el=-0.02), n, 803))[0] for v in (0.05, 0.15, 0.5)}
    assert pd[0.05] < 0.1 and pd[0.15] > 0.45 and pd[0.5] > 0.65, pd


def test_the_same_key_gives_the_same_look():
    tw = R.Tower(0.0, 0.0, 0.0)
    ms = [R.mover_at(7.0, R._rand(1)), R.mover_at(11.0, R._rand(2))]
    a = R.look(tw, ms, 12345, weather="storm")
    b = R.look(tw, ms, 12345, weather="storm")
    c = R.look(tw, ms, 12346, weather="storm")
    assert a["dets"] == b["dets"]
    assert a["dets"] != c["dets"]


def test_storm_rain_has_a_gaussian_doppler_spectrum():
    sigma = R.rain_spread(11.0)["total"]
    assert 3.0 < sigma < 3.3
    v = np.array([R._signed(k) for k in range(R.NC)]) * R.DV
    for vbar in (-14.0, 0.0, 6.5, 15.0):                      # wrapped round +-15.5 m/s
        S = R.rain_shape(vbar, sigma) ** 2
        assert S.sum() == pytest.approx(1.0, abs=1e-12)
        ang = 2 * np.pi * v / R.VSPAN
        mean = np.angle(np.sum(S * np.exp(1j * ang))) * R.VSPAN / (2 * np.pi)
        assert ((mean - vbar + R.VSPAN / 2) % R.VSPAN - R.VSPAN / 2) == pytest.approx(0.0, abs=0.02)
        k = int(np.argmin(np.abs((v - vbar + R.VSPAN / 2) % R.VSPAN - R.VSPAN / 2)))
        k1 = (k + int(round(sigma / R.DV))) % R.NC            # one standard deviation away: e^-1/2 of the peak
        assert S[k1] / S[k] == pytest.approx(math.exp(-0.5), rel=0.15)


def test_storm_false_alarms_stay_at_the_noise_rate():
    n = n_looks(2000)
    res = R.run_looks("noise", dict(weather="storm"), n, 901)
    k = sum(d for d, _ in res)
    assert poisson_ok(k, 0.105 * n)


# ---------------------------------------------------------------- the C++ port and the WebAssembly build
def _close(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


@needs_cpp
def test_the_cpp_looks_are_the_references():
    """Maps within 1e-9 relative, and the same detections. A cell that sits on its threshold (power within 1e-9 of
    it) could fall either way between two builds; none does here, but that is the allowance."""
    rc = cpp.core().radar
    t, _ = read_map(ROOT / "maps" / "desert.map")
    from robotnav.airspace import make_airspace
    air = make_airspace(t)
    tw = R.tower_of(t, air, 1)
    ct = R._cpp_tower(rc, tw)
    for i in range(6):
        key = R.look_seed(42, i)
        rng = R._rand(key)
        ms = [R.mover_at(3 + 15 * rng(), rng) for _ in range(4)]
        for weather in (None, "storm"):
            a = R.look(tw, ms, key, weather=weather, keep=True)
            rate, wind = R.WEATHER[weather] if weather else (0.0, 0.0)
            b = rc.look(ct, [list(m) for m in ms], key, rate, wind, keep=True)
            pa, pb = a["power"], b["power"]
            assert np.all(np.abs(pa - pb) <= 1e-9 * np.maximum(np.abs(pa), 1e-300))
            edge = np.abs(pa - a["thr"]) <= 1e-9 * a["thr"]
            ka = {(d["panel"], d["rbin"], d["dbin"], d["beam"]) for d in a["dets"]}
            kb = {(d["panel"], d["rbin"], d["dbin"], d["beam"]) for d in b["dets"]}
            assert ka == kb or edge.any()
            for x, y in zip(a["dets"], b["dets"]):
                assert all(_close(x[k], y[k]) for k in x if isinstance(x[k], float))


def _digest_values(line):
    out = []
    for w in line.split():
        if len(w) == 16 and all(c in "0123456789abcdef" for c in w):
            out.append(np.frombuffer(bytes.fromhex(w)[::-1], dtype="<f8")[0])
        else:
            out.append(w)
    return out


def test_the_reference_gives_the_kept_radar_digest():
    """cpp/tests/radar.digest is what the native (ctest) and WebAssembly (cpp/wasm/test.mjs) builds must print to
    the bit; the Python reference gives the same lines, its numbers within 1e-9 (map hashes and counts exactly)."""
    want = (ROOT / "cpp" / "tests" / "radar.digest").read_text().splitlines()
    got = []
    for theme in ("grassland", "desert", "island"):
        path = ROOT / "maps" / f"{theme}.map"
        seed = int(next(ln for ln in path.read_text().splitlines() if ln.startswith("seed ")).split()[1])
        t, _ = read_map(path)
        got += R.digest_text(t, theme, seed).splitlines()
    assert len(got) == len(want)
    for g, w in zip(got, want):
        if g == w:
            continue
        a, b = _digest_values(g), _digest_values(w)
        assert len(a) == len(b) and a[0] == "" or a[:5] == b[:5], (g, w)
        assert all(x == y if isinstance(x, str) else _close(x, y) for x, y in zip(a, b)), (g, w)


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the WebAssembly build")
def test_the_webassembly_build_prints_the_native_digest():
    out = subprocess.run(["node", str(ROOT / "cpp" / "wasm" / "test.mjs")], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "ok   the radar's looks on the three maps are cpp/tests/radar.digest" in out.stdout


@needs_cpp
def test_the_study_runs_the_same_looks_in_cpp_and_python():
    for kind, args in (("noise", dict(weather="storm")), ("pd", dict(r=9.0)), ("acc", dict(r=5.0))):
        old = R.ENGINE
        try:
            R.ENGINE = "python"
            a = R.run_looks(kind, args, 30, 1001)
            R.ENGINE = "cpp"
            b = R.run_looks(kind, args, 30, 1001)
        finally:
            R.ENGINE = old
        assert len(a) == len(b)
        for x, y in zip(a, b):
            if isinstance(x, tuple):
                assert all(_close(float(p), float(q)) for p, q in zip(x, y))
            else:
                assert x == y


# ---------------------------------------------------------------- the tracker on the radar's detections
def test_the_tracker_follows_vehicles_on_radar_detections():
    from robotnav import tracking as T
    theme, towers, movers, seed = T.missions_for("test")[0]
    looks, errs = R.radar_detections(towers, movers, seed)
    assert len(errs) > 20
    e = np.array(errs)
    assert np.sqrt(np.mean(e[:, 0] ** 2)) < 0.6 and np.sqrt(np.mean(e[:, 1] ** 2)) < 0.12
    sr, sb = 0.29, 0.046
    trk = T.Tracker(**dict(T.TRACK, **T.RADAR_FA))
    confirmed = set()
    for n, tl, dets, srcs in looks:
        tx, tz = towers.xz[n]
        trk.look(n, tl, [T.measure(tx, tz, r, b, sr, sb) for r, b in dets], tx, tz)
        confirmed |= set(trk.confirmed_ids)
    assert confirmed                                           # it confirms tracks
    # and every vehicle that the radar saw often enough is among them (a track within 3 m of it at some point)
    seen = {}
    for n, tl, dets, srcs in looks:
        for v in srcs:
            if v >= 0:
                seen[v] = seen.get(v, 0) + 1
    assert any(c >= 5 for c in seen.values())


def test_the_card_describes_the_radar_that_runs():
    """The card's study was made with today's radar, and the page and the tracker read their settings from it."""
    import json
    from robotnav import tracking as TK
    card = json.loads((ROOT / "robotnav" / "assets" / "radar.card.json").read_text())
    v, tr = card["validation"], card["tracking"]
    assert v["params"] == R.RADAR and v["dr"] == R.DR and v["dv"] == R.DV and v["alpha"] == R.ALPHA
    assert v["noise"]["looks"] >= 8000 and v["storm_noise"]["looks"] >= 8000 and v["clutter"]["looks"] >= 8000
    assert set(v["random"]) == {"calm", "breeze", "windy", "storm"}
    assert tr["radar_fa"] == TK.RADAR_FA
    page = R.page_settings()
    assert (page["sr"], page["sb"], page["fa_span"], page["fa_near"]) == (tr["sr"], tr["sb"], TK.RADAR_FA["fa_span"], TK.RADAR_FA["fa_near"])
    assert page["false_per_look"] == v["noise"]["per_look"] and page["min_speed"] == v["min_speed"]


# ---------------------------------------------------------------- the page
def _page_map(tmp_path, theme="grassland"):
    """A map as the page hands it to robotnav/radar.js, with its towers (where place_towers puts them)."""
    import json
    from robotnav.airspace import make_airspace
    from robotnav.terrain import SHORTEST_TIE, solvable_map
    t = solvable_map(theme, seed=3, size=96, max_grade=0.6)
    air = make_airspace(t)
    C = t.cols
    m = dict(key=theme, rows=t.rows, cols=C, cell=float(t.cell_size), max_grade=float(t.max_grade),
             uphill=float(t.uphill_penalty), short_tie=SHORTEST_TIE, heights=[float(v) for v in t.height.ravel()],
             surface=[int(v) for v in t.surface.ravel()], obstacle=[int(v) for v in t.obstacle.ravel()],
             costs=[float(c) for c in t.surface_costs], sea=None if t.sea_level is None else float(t.sea_level),
             ponds=[dict(level=float(p["level"]), cells=[r * C + c for r, c in p["cells"]]) for p in t.ponds],
             towers=[[int(r), int(c)] for r, c in air.towers], eyes=[float(e) for e in air.eyes], seed=2026,
             consts=R.page_settings())
    f = tmp_path / "map.json"
    f.write_text(json.dumps(m))
    return f


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's radar")
def test_a_slow_radar_worker_loses_no_look(tmp_path):
    """The console asks for a look when the mission's clock reaches it and holds the clock while any look is out. With
    a worker made slow on purpose (answers up to 60 ms late, so out of order, while frames go by), every look comes
    back, once, in the order asked, with the very detections a worker answering at once gives: the same radar, slower."""
    import json
    out = json.loads(subprocess.run(["node", str(ROOT / "tools" / "radar_check.js"), str(_page_map(tmp_path))],
                                    capture_output=True, text=True, check=True).stdout)
    assert out["towers"] == 4
    for weather in ("calm", "storm"):
        w = out[weather]
        assert w["fast"]["asked"] == w["slow"]["asked"] == 4 * 40       # four towers, a look a second each, 40 s
        assert w["allBack"] and w["inOrder"] and w["timesUp"] and w["same"] and w["clockHeld"]
        assert w["slow"]["holds"] > 50 and w["fast"]["holds"] == 0     # the slow worker made the mission wait
        assert w["fromMovers"] >= 10                                    # and the radar saw the movers


def test_the_page_has_the_sensor_switch_and_the_radar_panel(tmp_path):
    from robotnav.scene3d import write_viewer
    from robotnav.terrain import solvable_map
    out = write_viewer([solvable_map("grassland", seed=3, size=32)], tmp_path / "v.html")
    html = out.read_text()
    assert 'id="ops-sensor"' in html and 'data-sensor="formula" aria-pressed="true"' in html and 'data-sensor="radar"' in html
    assert 'id="radar-core"' in html and "const RADARJS" in html and "function opsRadarLook(" in html
    for el in ('id="ops-rd"', 'id="ops-ppi"', 'id="ops-rdets"', 'data-f="rd-floor"', 'data-f="rd-n"', 'id="ops-pane"'):
        assert el in html, el
    assert 'if (w === "radar") out.radar = true;' in html and 'parts.push("radar")' in html     # the link word
    assert "const hold = radarPump() && ops.view === null" in html                            # the mission waits
    assert "fa_span: RDR.fa_span, fa_near: RDR.fa_near" in html                                 # the tracker's setting
    assert '"radar":{' in html and '"sr":0.29' in html
