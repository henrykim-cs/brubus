from robotnav.scene3d import write_viewer
from robotnav.terrain import solvable_map


def _page(tmp_path, **kw):
    t = solvable_map("grassland", seed=3, size=48)
    return write_viewer([t], tmp_path / "docs" / "index.html", scenes=[{"key": "grassland"}], **kw).read_text()


def test_viewer_is_a_full_standards_mode_document(tmp_path):
    page = _page(tmp_path)
    assert page.startswith("<!doctype html>\n")
    assert '<meta charset="utf-8">' in page[:200]               # the page has symbols like × and ⇄
    assert '"key":"grassland"' in page                          # the scene data went in
    assert "og:image" not in page                               # no link-preview tags unless it has a home


def test_hosted_viewer_has_link_previews(tmp_path):
    page = _page(tmp_path, site_url="https://example.github.io/demo/")
    head = page[:2500]
    assert '<meta property="og:image" content="https://example.github.io/demo/social.png">' in head
    assert '<meta name="twitter:card" content="summary_large_image">' in head
    assert '<link rel="canonical" href="https://example.github.io/demo/">' in head


def test_a_browser_without_3d_graphics_gets_the_recorded_demo(tmp_path):
    from main import PAGES_URL, ROOT
    html = write_viewer([solvable_map("grassland", seed=3, size=32)], tmp_path / "v.html").read_text()
    library = html.index('if (typeof THREE === "undefined" || !THREE.OrbitControls) {')     # three.js blocked: caught first
    assert library < html.index("const _n = new THREE.Vector3();")
    graphics = html.index("if (!renderer) {")                                               # WebGL off: caught as it's made
    assert html.index("return new THREE.WebGLRenderer(") < graphics < html.index("renderer.setPixelRatio(")
    for at in (library, graphics):
        block = html[at:html.index("}\n", at)]
        assert "noGraphics(" in block and "return;" in block                                 # and nothing after it runs
    assert f'const SITE = "{PAGES_URL}"' in html
    for name in ("brubus-demo.mp4", "demo-poster.jpg"):
        assert "${SITE}" + name in html and (ROOT / "docs" / name).is_file()


def test_viewer_has_the_console_look(tmp_path):
    page = _page(tmp_path)
    assert "family=Inter" in page and "JetBrains+Mono" in page and "Orbitron" not in page   # words and numbers
    assert 'id="hud-compass-cv"' in page and 'id="hud-alt-cv"' in page               # the drone view's read-outs
    assert "M 155,150 C 155,50 115,30 100,30 85,30 45,50 45,150" in page             # MIL-STD-2525 friendly air frame
    assert "M 100,28 L 172,100 100,172 28,100 Z" in page                              # and the hostile ground one
    assert "UAV-01" in page and "TWR-" in page and "TRACKING" in page                # callsign tags


def test_viewer_has_the_cinematic_look(tmp_path):
    """The Cinematic switch (and the link word): each map's own colours under a natural sky with a filmic tone curve;
    and in both looks the ground's baked ambient occlusion, the cheaper soft shadows, the grass in tiles and the
    leaves' far side lit by the sky alone."""
    page = _page(tmp_path)
    assert 'id="look-btn"' in page and "ACESFilmicToneMapping" in page and 'w === "cinematic"' in page
    assert "const CINE = JSON.parse(JSON.stringify(THEMES));" in page and "uSunDisc" in page
    assert "function bakeAO()" in page and "attribute float aAO;" in page
    assert "if ( s5 == 0.0 || s5 == 5.0 )" in page                         # soft shadows: five texels first
    assert "function instancedTiles(" in page and "if (!gl_FrontFacing) {" in page
    assert "powerPreference" in page and "fastFor" in page                 # the governor steps back up


def test_viewer_has_the_weather_and_the_motion_layer(tmp_path):
    """The Weather switch (button, W key, link words; Breeze adds none), its read-outs, rain and windsocks; and the
    motion layer (robotnav/dynamics.js) inlined and driving Bruce and the drones."""
    page = _page(tmp_path)
    assert 'id="weather-btn"' in page and 'id="wind-read"' in page and 'id="ops-wind"' in page
    for w in ("calm", "breeze", "windy", "storm"):
        assert f'w === "{w}"' in page
    assert 'if (weather.key !== "breeze") parts.push(weather.key);' in page and 'ev.key === "w"' in page
    assert "const RAIN_MAX" in page and "const sockGeo" in page and "uOvercast" in page and "uWet" in page
    assert "const DYNAMICS = (() =>" in page and "/*__DYNAMICS__*/" not in page
    for call in ("DYNAMICS.tankAdvance(", "DYNAMICS.droneAdvance(", "DYNAMICS.flight(", "DYNAMICS.makeWind("):
        assert call in page


def test_viewer_has_the_operator_console(tmp_path):
    page = _page(tmp_path)
    for part in ("ops-ents", "ops-tasks", "ops-tl", "ops-log", "ops-pal", "ops-aar"):   # lists, timeline, log, command bar, report
        assert f'id="{part}"' in page
    assert '{ key: "balanced", name: "Balanced" }' in page and "const OPS_W = [0, 0.5, 1," in page   # three plans from a sweep of weights
    assert '"sense":{"pfa":0.0001,"r50":10.0' in page and "SCENE.sense" in page   # the sensing constants come from Python
    for fn in ("function pdAt(", "const TRACKER = (() =>", "function opsOwner(", "function wilson(", "function opsTrial("):
        assert fn in page                                                        # detection, the tracker, the trials
    assert '"track":{"gate":' in page and "TRACKER.make(opsTrackerSettings())" in page   # the tracker's settings come from Python
    assert 'ops.sensor === "radar" ? Object.assign({}, TRK, { fa_span' in page and ": TRK; }" in page   # (the formula's: TRK as it is)
    for status in ("SENT", "RUNNING", "DONE_OK", "DONE_NOT_OK"):                 # a task's life
        assert f'"{status}"' in page
    assert "re-planned: roadblock at" in page and "getUTCHours" in page          # the log's wording and its UTC clock
    assert 'w === "ops"' in page                                                 # the #ops link


def test_viewer_tasks_several_vehicles(tmp_path):
    page = _page(tmp_path)
    assert "const OPS_DRONES = 3, OPS_SEP = 3, OPS_W_FLEET = 4;" in page          # a tank and three drones, kept 3 m apart
    for fn in ("function hungarian(", "function opsAssign(", "function opsHold(", "function opsSurveyApprove("):
        assert fn in page                                                        # who goes where, and the hold on the ground
    assert 'id="ops-survey-btn"' in page and "Nearest-first happens to give the same here." in page


def test_the_cpp_core_rides_in_the_page_as_webassembly(tmp_path):
    import base64
    from robotnav.scene3d import CORE_WASM
    wasm = CORE_WASM.read_bytes()
    assert wasm[:4] == b"\0asm" and len(wasm) < 400_000                         # a WebAssembly module, small enough to carry
    for name in (b"rn_map_done", b"rn_astar", b"rn_plan", b"rn_trials", b"rn_digest", b"rn_nav_map", b"rn_nav_fly"):
        assert name in wasm                                                     # what the page and the Node test call
    page = _page(tmp_path)
    assert base64.b64encode(wasm).decode() in page and "__CORE_WASM__" not in page
    assert "coreTrials(" in page and "WebAssembly.instantiate(" in page


def test_intro_art_is_inlined(tmp_path):
    page = _page(tmp_path)
    assert "__BACKDROP__" not in page and "__LOGO_URI__" not in page   # both placeholders were filled
    assert page.count('<svg class="intro-back"') == 1                # one backdrop, cropped to fit any screen
    assert 'src="data:image/webp;base64,' in page                  # the badge travels inside the page
    assert '<div class="intro-word">BRUBUS</div>' in page and '"Bruce · unmanned ground vehicle"' in page   # the project, and the tank's name


def test_viewer_carries_bruces_networks_exactly(tmp_path):
    """AI mode's data: each checkpoint network's weights decode to the committed file's doubles, bit for bit, and the
    hidden world's numbers are Python's."""
    import base64
    import json
    import re
    import numpy as np
    from robotnav.learn import speeds as sp
    from robotnav.scene3d import ai_scene, map_scene
    page = _page(tmp_path)
    scene = json.loads(re.search(r"const SCENE = (\{.*?\});\n", page, re.S).group(1))
    assert scene["ai"] == ai_scene()
    ai = scene["ai"]
    assert ai["kinds"] == list(sp.KINDS) and ai["slow"] == [sp.TRUE_SLOW[k] for k in sp.KINDS]
    assert ai["uphill"] == [sp.TRUE_UPHILL[k] for k in sp.KINDS] and (ai["side"], ai["rough"]) == (sp.SIDE, sp.ROUGH)
    card = json.loads(sp.ASSET.with_suffix(".card.json").read_text())
    career = card["careers"][-1]
    assert [n["trips"] for n in ai["nets"]] == [p["trips"] for p in career["curve"]] == [10, 30, 100, 300]
    assert [n["sizes"] for n in ai["nets"]] == [p["network"] for p in career["chosen"]]   # the sizes he chose
    for net in ai["nets"]:
        m = sp.load(sp.ASSET if net["trips"] == 300 else sp.checkpoint_path(net["trips"]))
        want = np.concatenate([m.mean, m.scale] + [np.concatenate([W.ravel(), b]) for W, b in m.layers])
        got = np.frombuffer(base64.b64decode(net["data"]), dtype="<f8")
        assert np.array_equal(got, want)                                          # every weight, exactly
    assert ai["study"][0]["trips"] == 0 and ai["study"][-1]["regret"] < ai["study"][0]["regret"] / 50
    t = solvable_map("island", seed=3, size=48)
    assert [sp.KINDS[k] for k in map_scene(t)["kind"]] == list(t.surface_names)   # each surface's kind of ground


def test_viewer_has_the_ai_mode(tmp_path):
    page = _page(tmp_path)
    assert 'id="ai"' in page and 'data-trips="300"' in page and 'aiBtn.textContent = "◆ AI"' in page   # panel, chips, button
    for fn in ("function aiPerMetre(", "function aiSense(", "function aiTrue(", "function aiRoutes(", "function setAi("):
        assert fn in page                                                         # his network, his senses, the truth
    assert 'w === "ai"' in page and "/^t(\\d{1,3})$/" in page                    # the #ai link, and /t30 for fewer trips


def test_the_tour_stops_at_the_ai_mode(tmp_path):
    page = _page(tmp_path)
    assert '[14, "ai"], [23, "aiTrue"], [34, "air"]' in page                   # on the grassland, before the air route
    assert "ai() {" in page and "aiTrue() {" in page and "setAi(true, true);" in page
    assert "setAir(false, true); setAi(false, true);" in page                  # each map's act starts on the ground


def test_the_tour_stops_at_the_camera_mode(tmp_path):
    page = _page(tmp_path)
    assert '[20, "overview"], [27, "camera"], [40, "cameraDone"], [48, "next"]' in page   # the desert, after the search
    assert "camera() {" in page and "cameraDone() {" in page and "eyesSide(true);" in page   # the panel in the board's place
    assert "setAir(false, true); setAi(false, true); setEyes(false, true);" in page   # each map's act starts on the ground
    assert "if (eyes.on) { eyesSide(false); EY.panel.hidden = false; }" in page     # take over: the panel where it belongs


def test_viewer_carries_bruces_camera_exactly(tmp_path):
    """The camera mode's data (stage 4b): the network's weights decode to the committed 32-bit floats, bit for bit,
    layer by layer; everything else is vision_scene's, and each preset trip has the light the study's recipe draws."""
    import base64
    import json
    import re
    import numpy as np
    from robotnav.learn import camera as cam
    from robotnav.learn import vision as V
    from robotnav.scene3d import LOOKS, page_look, vision_scene
    from robotnav.terrain import THEMES
    page = _page(tmp_path)
    vis = json.loads(re.search(r"const SCENE = (\{.*?\});\n", page, re.S).group(1))["vision"]
    t = solvable_map("grassland", seed=3, size=48)
    assert vis == json.loads(json.dumps(vision_scene([t])))
    a, blob, at = V.arrays_from(), base64.b64decode(vis["net"]["data"]), 0
    for name, shape in vis["net"]["layers"]:
        w = np.asarray(a[f"net.{name}"], dtype="<f4")
        assert list(w.shape) == shape and blob[at:at + w.nbytes] == w.tobytes()
        at += w.nbytes
    assert at == len(blob) and sum(np.prod(s) for _, s in vis["net"]["layers"]) == 61_564   # every weight, nothing else
    looks = vis["looks"]["grassland"]["looks"]
    assert len(looks) == LOOKS == 21                                             # one a preset, one for trips you set
    for i in (0, 20):
        rng = np.random.default_rng([V.TRIP_SALT, THEMES.index("grassland"), 3, i])
        assert looks[i] == json.loads(json.dumps(page_look(cam.random_look(rng))))
    assert len(vis["normal"]["wi"]) == len(vis["normal"]["ki"]) == len(vis["normal"]["fi"]) == 256   # NumPy's ziggurat


def test_viewer_carries_the_turning_camera():
    """Stage 4d's page data: the sixteen headings, each model's rule from the finals, and the numbers the panel quotes,
    from the card (the finals on the validation trips; the test drives as he is now, stage 4c's looking ahead)."""
    import json
    import math
    from robotnav.learn import vision as V
    from robotnav.scene3d import vision_scene
    vis = json.loads(json.dumps(vision_scene([solvable_map("grassland", seed=3, size=48)])))
    assert len(vis["heads"]) == len(V.HEADS) == 16
    for k, (c, s) in enumerate(vis["heads"]):
        assert (c, s) == (math.cos(V.head_angle(k)), math.sin(V.head_angle(k)))
    assert all(h in vis["heads"] for h in vis["headings"])     # his eight moves among them, bit for bit: "ahead" is 4c's
    assert {eye: vis["turns"][eye] for eye in ("net", "pixel")} == {"net": dict(turn="sweep", turn_most=2),
                                                                   "pixel": dict(turn="sweep", turn_most=2)}
    for eye, over in V.CHOSEN.items():                          # turning where chosen, and only there
        assert (over.get("turn", "ahead") != "ahead") == (eye in ("net", "pixel"))
    card = json.loads(V.ASSET.with_suffix(".card.json").read_text())
    finals = {(f["variant"], f["settings"].get("turn", "ahead") != "ahead"): f["mean"] for f in card["turning"]["finals"]}
    for eye in ("truth", "net", "pixel", "colour"):
        assert (finals[eye, True] < finals[eye, False]) == (eye in ("net", "pixel"))   # the lower mean decided
    for eye in ("net", "pixel"):                                # (perfect labels' and colour's switch: stage 4f's rule)
        assert vis["turnStudy"][eye] == dict(trips=90, ahead=finals[eye, False], turn=finals[eye, True])
    test = {s["variant"]: s["mean"] for s in card["turning"]["test"]["drives"] if s["theme"] == "all"}
    ahead = {s["variant"]: s["mean"] for s in card["obstacles"]["test"]["drives"] if s["theme"] == "all"}
    assert vis["study"]["narrow"] == {v: test[v] for v in V.VARIANTS} and vis["study"]["ahead"] == {v: ahead[v] for v in V.VARIANTS}
    assert vis["study"]["narrow"]["net"] < vis["study"]["ahead"]["net"]


def test_viewer_carries_the_wider_lens():
    """Stage 4e's page data: each model's wider lens from the finals, the finals' numbers for the switch, and the
    study's numbers as they stood after it (the lens's test drives where it changed his settings, stage 4d's
    elsewhere; study.shares since stage 4g)."""
    import json
    from robotnav.learn import vision as V
    from robotnav.scene3d import vision_scene
    vis = json.loads(json.dumps(vision_scene([solvable_map("grassland", seed=3, size=48)])))
    assert vis["lenses"] == {v: over["lens"] for v, over in V.LENS_FINALS if over.get("lens", 128) > 128}
    assert set(vis["lenses"]) == {"truth", "net", "pixel", "colour"} and all(w % 4 == 0 for w in vis["lenses"].values())
    card = json.loads(V.ASSET.with_suffix(".card.json").read_text())
    finals = {(f["variant"], f["settings"].get("lens", 128) > 128): f["mean"] for f in card["lens"]["finals"]}
    for eye in vis["lenses"]:
        assert vis["lensStudy"][eye] == dict(trips=90, narrow=finals[eye, False], wide=finals[eye, True])
        wide = V.STAGE4E[eye].get("lens", 128) > 128
        assert wide == (finals[eye, True] < finals[eye, False])                     # the lower mean decided
        assert V.STAGE4E[eye] == {**V.STAGE4D[eye], **({"lens": vis["lenses"][eye]} if wide else {})}
        assert V.CHOSEN[eye].get("lens", 128) == V.STAGE4E[eye].get("lens", 128)    # (and still does)
    now = {s["variant"]: s["mean"] for s in card["lens"]["test"]["drives"] if s["theme"] == "all"}
    assert vis["study"]["shares"] == {v: now[v] for v in V.VARIANTS}


def test_viewer_carries_the_value_rule():
    """Stage 4f's page data: each model's value rule from the finals, and the finals' numbers for the switch. It was
    chosen for none of them, so the models whose camera looks ahead turn by it when asked to (the turning switch),
    the others keep their sweep (the link word "value" swaps it in), and the study's numbers stay stage 4e's."""
    import json
    from robotnav.learn import vision as V
    from robotnav.scene3d import vision_scene
    vis = json.loads(json.dumps(vision_scene([solvable_map("grassland", seed=3, size=48)])))
    rules = {v: {k: x for k, x in over.items() if k.startswith("turn")} for v, over in V.VALUE_FINALS
             if over.get("turn") == "value"}
    assert vis["valueRules"] == rules and set(rules) == {"truth", "net", "pixel", "colour"}
    card = json.loads(V.ASSET.with_suffix(".card.json").read_text())
    finals = {(f["variant"], f["settings"].get("turn") == "value"): f for f in card["value"]["finals"]}
    for eye in rules:
        assert vis["valueStudy"][eye] == dict(trips=90, chosen=finals[eye, False]["mean"], value=finals[eye, True]["mean"])
        assert finals[eye, False]["settings"] == V.STAGE4E[eye]                              # the lower mean decided:
        assert finals[eye, True]["mean"] > finals[eye, False]["mean"]                         # stage 4e's, every time
    for eye in ("truth", "colour"):                             # looking ahead as chosen: the switch turns by the rule
        assert vis["turns"][eye] == rules[eye]
        assert vis["turnStudy"][eye] == dict(trips=90, ahead=finals[eye, False]["mean"], turn=finals[eye, True]["mean"])
    assert card["value"]["chosen"] == {v: V.STAGE4E[v] for v in rules}              # (what CHOSEN was until stage 4g)


def test_viewer_carries_the_guess_from_the_heights():
    """Stage 4g's page data: the three networks as committed (32-bit weights, bit for bit), the cells' shares, which
    kinds of map use their network, and each model's finalist guess: what switching it on and off changes."""
    import base64
    import json

    import numpy as np
    from robotnav.learn import heights as HT
    from robotnav.learn import vision as V
    from robotnav.scene3d import vision_scene
    vis = json.loads(json.dumps(vision_scene([solvable_map("grassland", seed=3, size=48)])))
    h, models = vis["heights"], HT.models_from()
    assert (h["sizes"], h["spreads"], h["step"], h["floor"]) == (list(HT.SIZES), list(HT.SPREADS), HT.STEP, HT.FLOOR)
    for th, m in models.items():
        t = h["themes"][th]
        w = np.frombuffer(base64.b64decode(t["data"]), "<f4")
        flat = np.concatenate([np.asarray(x, np.float32).ravel() for W, b in m.layers for x in (W, b)])
        assert np.array_equal(w, flat) and t["layers"] == [list(W.shape) for W, _ in m.layers]
        assert (t["mu"], t["sd"], t["cells"], t["net"]) == (m.mu.tolist(), m.sd.tolist(), m.cell_log_shares().tolist(),
                                                            m.use_net)
    for v, over in V.PRIOR_FINALS:
        if over.get("ground_prior") == "heights":
            on, off = vis["guesses"][v]["on"], vis["guesses"][v]["off"]
            assert on["ground_prior"] == "heights" and off.get("ground_prior", "pixels") == "pixels"
            assert {**V.STAGE4E[v], **{k: x for k, x in on.items() if x is not None}} == over
    assert set(vis["guesses"]) == {v for v, over in V.PRIOR_FINALS if over.get("ground_prior") == "heights"}
    card = json.loads(V.ASSET.with_suffix(".card.json").read_text())
    finals = {(f["variant"], f["settings"].get("ground_prior") == "heights"): f["mean"] for f in card["prior"]["finals"]}
    for v in vis["guesses"]:                                    # the switch's numbers, and the lower mean decided
        assert vis["guessStudy"][v] == dict(trips=90, on=finals[v, True], off=finals[v, False])
        assert (V.STAGE4G[v].get("ground_prior") == "heights") == (finals[v, True] < finals[v, False])
        assert V.STAGE4G[v] == dict(card["prior"]["chosen"][v]) and vis["guesses"][v]["off"]["ground_prior"] == "pixels"
    then = {s["variant"]: s["mean"] for s in card["prior"]["test"]["drives"] if s["theme"] == "all"}
    assert vis["study"]["guess"] == {v: then[v] for v in V.VARIANTS}         # stage 4g's test


def test_viewer_carries_the_fill_in():
    """Stage 4h's page data: the three fill-in networks as committed (32-bit weights, bit for bit, in the order the
    page reads them), and each model's finalist: what switching it on and off changes, its finals' numbers, the
    lower mean deciding; and the study as he is now (stage 4h's test)."""
    import base64
    import json

    import numpy as np
    from robotnav.learn import fill as FL
    from robotnav.learn import vision as V
    from robotnav.scene3d import vision_scene
    vis = json.loads(json.dumps(vision_scene([solvable_map("grassland", seed=3, size=48)])))
    f, models = vis["fill"], FL.models_from()
    assert (f["widths"], f["step"], f["floor"]) == (list(FL.WIDTHS), FL.STEP, FL.FLOOR)
    for th, m in models.items():
        t = f["themes"][th]
        names = [f"{n}.{part}" for n in FL.CONVS + ("head",) for part in ("w", "b")]
        assert [name for name, _ in t["layers"]] == names and (t["kinds"], t["net"]) == (m.K, m.use_net)
        w = np.frombuffer(base64.b64decode(t["data"]), "<f4")
        flat = np.concatenate([np.asarray(m.layers[n][j], np.float32).ravel() for n in FL.CONVS + ("head",) for j in (0, 1)])
        assert np.array_equal(w, flat)
    card = json.loads(V.ASSET.with_suffix(".card.json").read_text())
    finals = {(x["variant"], x["settings"].get("ground_fill") == "net"): x["mean"] for x in card["fill"]["finals"]}
    assert set(vis["fills"]) == {v for v, over in V.FILL_FINALS if over.get("ground_fill") == "net"} == set(V.VARIANTS) - {"map"}
    for v, over in V.FILL_FINALS:
        if over.get("ground_fill") == "net":
            on, off = vis["fills"][v]["on"], vis["fills"][v]["off"]
            assert on["ground_fill"] == "net" and off["ground_fill"] == "spread"
            assert {**V.STAGE4G[v], **{k: x for k, x in on.items() if k != "fill_reach" or x}} == over
    for v in vis["fills"]:                                      # the switch's numbers, and the lower mean decided
        assert vis["fillStudy"][v] == dict(trips=90, on=finals[v, True], off=finals[v, False])
        assert (V.CHOSEN[v].get("ground_fill") == "net") == (finals[v, True] < finals[v, False])
        assert V.CHOSEN[v] == dict(card["fill"]["chosen"][v])
    assert {v for v in V.VARIANTS if V.CHOSEN.get(v, {}).get("ground_fill") == "net"} == {"colour", "pixel", "blind"}
    now = {s["variant"]: s["mean"] for s in card["fill"]["test"]["drives"] if s["theme"] == "all"}
    assert vis["study"]["mean"] == {v: now[v] for v in V.VARIANTS}           # as he is now: stage 4h's test


def test_viewer_has_the_camera_mode(tmp_path):
    from robotnav.scene3d import eyes_js
    page = _page(tmp_path)
    assert 'id="eyes"' in page and 'data-eye="net"' in page and 'eyesBtn.textContent = "◉ Camera"' in page   # panel, chips, button
    assert 'id="ey-cam"' in page and 'id="ey-lab"' in page and 'id="ey-truth"' in page    # his camera, the labels, the truth
    assert eyes_js() in page and "/*__EYES__*/" not in page    # the camera, models and drive, as tested under Node
    for fn in ("function eyesRoutes(", "function eyesTick(", "function setEyes(", "new Worker(URL.createObjectURL("):
        assert fn in page                                                       # the trip, each frame, the mode, the worker
    assert 'w === "camera"' in page and 'pixel: "classic"' in page             # #desert/p19/camera, /classic for classic ML
    assert 'id="ey-spot"' in page and 'id="ey-obs"' in page and 'w === "sensoronly"' in page   # stage 4c: what it spotted,
    assert "else if (bt.a > 0.3) {" in page and "frame.feet = Int32Array.from(feetAt);" in page   # the toggle, its marks
    assert 'id="ey-turn"' in page and 'id="ey-cam-cap"' in page and 'w === "ahead"' in page   # stage 4d: the camera turns
    assert "rover.look(" in page and "VIS.heads[shown.frame.heading]" in page                # (its head on the tank, its view)
    assert 'id="ey-lens"' in page and 'w === "wide"' in page and 'w === "narrow"' in page   # stage 4e: a wider lens
    assert "c > uEyeCos" in page and "cv.style.aspectRatio" in page                       # (its view, its frames)
    assert 'w === "value"' in page and "function eyesBand(" in page and "if (bt.a > 0.15) {" in page   # stage 4f: the
    assert "width: lens, band: bandOpen };" in page            # value rule (its link word), the band it looks for
    assert 'id="ey-guess"' in page and 'w === "guess"' in page and 'w === "noguess"' in page   # stage 4g: the guess
    assert "function eyesGuess(" in page and "} else if (bt.a > 0.06) {" in page              # (and its tint)


def test_viewer_has_the_motion_limits(tmp_path):
    import json
    from robotnav.scene3d import LIMITS_ROUTES
    page = _page(tmp_path)
    assert '<button class="chip" id="t-lim" aria-pressed="false"' in page          # the switch, off at first
    assert "const lim = { on: false," in page and "/*__LIMITS__*/" not in page
    assert "const LIMITSJS = (() => {" in page                                     # limits.js went in, and the routes it rebuilds
    assert '"moves":"' + json.loads(LIMITS_ROUTES.read_text())["moves"][:60] in page
