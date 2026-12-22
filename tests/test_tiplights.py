"""The drones' rotor tip lights (robotnav/tiplights.js), run under Node (tools/tiplights_check.js) on the page's own
drone: each ring sits on its rotor whatever the nacelles and the drone do, it is dark with the rotors stopped and
closes as they spin up, the ground wash lies on the hills and fades out with height, and the switch takes everything off and puts it back."""
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from robotnav.scene3d import write_viewer
from robotnav.terrain import solvable_map

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "robotnav" / "viewer3d.html").read_text()
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the page's tip lights")


def _drone_numbers():
    """The rotor as the page builds it (buildAirDrone) and flies it (robotnav/dynamics.js)."""
    hub = re.search(r"pivot\.position\.set\(sx \* ([\d.]+), ([\d.]+), ([\d.]+)\)", PAGE)
    disc = re.search(r"disc\.rotation\.x = -Math\.PI / 2; disc\.position\.y = ([\d.]+); pivot\.add\(disc\)", PAGE)
    disc_r = re.search(r"new THREE\.Mesh\(new THREE\.CircleGeometry\(([\d.]+), 40\)", PAGE)
    assert hub and disc and disc_r, "the drone's nacelles or rotor discs are built differently: update this test"
    dyn = (ROOT / "robotnav" / "dynamics.js").read_text()
    R = float(re.search(r"const m = 20, arm = 1\.2, R = ([\d.]+), Whover = (\d+);", dyn).group(1))
    Whover = float(re.search(r"Whover = (\d+);", dyn).group(1))
    assert float(disc_r.group(1)) == R                  # the drawn rotor is the flown one
    return dict(R=R, spins=[1, -1], hub=[float(v) for v in hub.groups()], disc=dict(y=float(disc.group(1)), rx=-math.pi / 2)), Whover


ROTOR, WHOVER = _drone_numbers()


def run(tmp_path, cases):
    f = tmp_path / "cases.json"
    f.write_text(json.dumps({"rotor": ROTOR, "cases": cases}))
    out = subprocess.run(["node", str(ROOT / "tools" / "tiplights_check.js"), str(f)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@needs_node
@pytest.mark.parametrize("nac_deg", [-20, 0, 30, 60, 90])
def test_each_ring_lies_on_its_rotor_at_its_tips(tmp_path, nac_deg):
    """For each nacelle angle (and the two nacelles apart, the drone leaning and turned, the blades anywhere), each
    ring's axis is its rotor's axis, its centre the rotor's hub, its radius the blade tips' radius, and it hangs from
    its own nacelle."""
    a = math.radians(nac_deg)
    cases = [dict(kind="axes", at=[3.0, 12.0, -4.0], lean=lean, nac=[a, a * 0.5 - 0.1], spin=[0.7, -2.1], W=WHOVER, Wref=WHOVER)
             for lean in ([0, 0, 0], [0.25, -1.1, 0.15], [-0.4, 2.6, -0.3])]
    for rotors in run(tmp_path, cases):
        for r in rotors:
            assert r["rigOnNacelle"] and r["spinWithBlades"] and r["full"]
            assert abs(sum(x * y for x, y in zip(r["axis"], r["ringAxis"]))) == pytest.approx(1, abs=1e-9)   # same line
            assert r["centre"] == pytest.approx(r["hub"], abs=1e-9)
            assert r["rMin"] == pytest.approx(ROTOR["R"], abs=1e-6) and r["rMax"] == pytest.approx(ROTOR["R"], abs=1e-6)
            assert r["offPlane"] < 1e-9 and r["tubeErr"] < 1e-6


@needs_node
def test_the_ring_is_dark_with_the_rotors_stopped_and_closes_as_they_spin_up(tmp_path):
    Ws = [0, 10, 30, 60, 75, 90, 105, 120, 150, 200]
    [steps] = run(tmp_path, [dict(kind="spin", W=Ws, Wref=WHOVER)])
    stopped = steps[0]
    assert stopped["strength"] == 0 and stopped["arc"] == 0
    assert stopped["tubeDrawn"] == 0 and stopped["thinDrawn"] == 0 and stopped["thinOpacity"] == 0 and stopped["haloOpacity"] == 0
    assert stopped["dots"] == 2 and stopped["dotOpacity"] > 0.5        # only the two tip dots
    assert stopped["drawn"] == dict(tube=False, thin=False, halo=False, dots=True)
    for a, b in zip(steps, steps[1:]):                                  # arcs grow, never shrink, as the rotor speeds up
        assert b["strength"] >= a["strength"] and b["tubeDrawn"] >= a["tubeDrawn"] and b["haloOpacity"] >= a["haloOpacity"]
    assert 0 < steps[2]["tubeDrawn"] < 1                                 # part-way: arcs behind the tips
    assert steps[2]["tubeDrawn"] == pytest.approx(steps[2]["thinDrawn"], abs=1e-12)
    for s in steps:
        if s["W"] >= 0.7 * WHOVER:
            assert s["tubeDrawn"] == 1 and s["thinDrawn"] == 1          # a full ring
    assert steps[-2]["strength"] == 1 and steps[-1]["strength"] == 1


@needs_node
def test_the_ground_wash_fades_with_height_and_a_storm_glows_more(tmp_path):
    at = [[0, 0, 0.4], [3.27, -4.81, 1.0], [-6.5, 7.5, 2.9], [5.02, 2.49, 5.5], [-9.4, 0.3, 0.6], [8.9, 11.2, 2.0]]
    washes, weathers, hidden, slope = run(tmp_path, [dict(kind="wash", h=[0.4, 1, 2, 3, 4, 5, 5.9, 6, 7, 20], Wref=WHOVER),
                                                     dict(kind="weather", weathers=["calm", "breeze", "windy", "storm"], Wref=WHOVER),
                                                     dict(kind="hidden", Wref=WHOVER), dict(kind="slope", at=at, Wref=WHOVER)])
    for s in slope:                                                    # on a rough hillside it lies on the ground everywhere
        assert s["visible"] and s["covers"] and s["off"] <= 1e-6        # all of the glow, and none of it past the map's edge
        assert s["lo"] == pytest.approx(0.05, abs=1e-3) and s["hi"] == pytest.approx(0.05, abs=1e-3)
        assert s["uvErr"] < 1e-5 and 1.7 < s["r"] < 2.9
    assert hidden == dict(shown=True, after=False, opacity=0)          # a drone put away takes its wash with it
    assert washes[0]["visible"] and washes[0]["opacity"] > 0
    for a, b in zip(washes, washes[1:]):
        assert b["opacity"] <= a["opacity"]
    assert all(not w["visible"] for w in washes if w["h"] >= 6)
    calm, breeze, windy, storm = weathers
    assert calm == dict(breeze, w="calm") == dict(windy, w="calm")
    assert storm["halo"] > calm["halo"] and storm["thin"] > calm["thin"]


@needs_node
def test_the_switch_takes_the_lights_off_and_puts_them_back(tmp_path):
    [r] = run(tmp_path, [dict(kind="switch", Wref=WHOVER)])
    before, off, back = r["before"], r["off"], r["back"]
    assert before["on"] and all(before["rigsOnNacelles"]) and all(before["lightsInScene"]) and before["washInScene"]
    assert not any(before["plainTips"])                                # the plain tip ring gives way to the lights
    assert not off["on"] and not any(off["rigsOnNacelles"]) and not any(off["lightsInScene"])
    assert not off["washInScene"] and not off["washVisible"]
    assert all(off["plainTips"])                                       # off: the rotors as they were
    assert [n - 1 for n in before["nacelleChildren"]] == off["nacelleChildren"]
    assert back == before


def test_the_page_carries_the_lights_and_their_key(tmp_path):
    t = solvable_map("grassland", seed=3, size=48)
    page = write_viewer([t], tmp_path / "docs" / "index.html", scenes=[{"key": "grassland"}]).read_text()
    assert "const TIPLIGHTS = (() =>" in page and "/*__TIPLIGHTS__*/" not in page
    assert page.index("three.min.js") < page.index("const TIPLIGHTS = (() =>")       # after three.js, before the page
    assert "tipLights.addDrone(model, DYNAMICS.DRONE.R, DYNAMICS.DRONE.rotors.map(r => r[2]));" in page
    assert "ground: groundH, half: () => [(C - 1) / 2, (R - 1) / 2] });" in page   # the wash lies on the page's own ground
    assert "tipLights.pose(m, S.W, R.Whover, groundH(S.p[0], S.p[2]), weather.key);" in page            # flying
    assert "tipLights.pose(d, null, DYNAMICS.DRONE.Whover, y - DYNAMICS.DRONE.skid, weather.key);" in page   # parked
    assert '(ev.key === "g" || ev.key === "G")' in page and "tipLights.setOn(!tipLights.on)" in page
    assert "G turns the drones' rotor tip lights off and on" in page
    for bad in ("PointLight", "SpotLight", "EffectComposer", "UnrealBloomPass"):  # no lights, no post-processing
        assert bad not in (ROOT / "robotnav" / "tiplights.js").read_text()
