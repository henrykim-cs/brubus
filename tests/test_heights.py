"""Stage 4g: what the heights say about the ground (robotnav.learn.heights), and the belief that prices each unseen
cell by its own guess."""
import json
import math

import numpy as np
import pytest

from robotnav.learn import heights as H


def test_the_features_read_the_shape_of_the_land():
    """On a tilted plane every box mean is the cell's own height and the slope is the tilt; on a bump the top stands
    above every mean round it, and the heights vary more the bigger the box (up to the bump's size)."""
    r, c = np.mgrid[0:96, 0:96].astype(float)
    F = H.features(0.3 * r + 0.1 * c)
    assert F.shape == (96 * 96, len(H.FEATURES)) == (9216, 10)
    inner = ((r >= 40) & (r < 56) & (c >= 40) & (c < 56)).ravel()            # far from the edges for every box
    for j in range(1, 1 + len(H.SIZES)):
        assert np.abs(F[inner, j]).max() < 1e-12                               # height - mean: none on a plane
    assert np.allclose(F[inner, -1], math.sqrt(0.3 ** 2 + 0.1 ** 2), rtol=0, atol=1e-12)   # Sobel / 8: the tilt
    bump = np.exp(-((r - 48) ** 2 + (c - 48) ** 2) / 50.0)
    G = H.features(bump)
    top = 48 * 96 + 48
    assert all(G[top, j] > 0 for j in range(1, 1 + len(H.SIZES)))
    assert G[top, 1 + len(H.SIZES)] < G[top, 2 + len(H.SIZES)]               # spread 9x9 < spread 17x17 there


def test_the_committed_guesses():
    """The networks as committed: the grassland's tall grass has nothing to do with the heights, so it keeps the
    training cells' shares (its network didn't beat them on the validation maps); the desert's and the island's
    networks did, by far, and give every cell its own guess, on the 2**-20 grid, above the floor."""
    from robotnav.terrain import WATER, make_map
    models = H.models_from()
    assert {th: m.use_net for th, m in models.items()} == {"grassland": False, "desert": True, "island": True}
    card = json.loads(H.ASSET.with_suffix(".card.json").read_text())
    for th in H.THEMES:
        v = card["val"][th]
        assert models[th].use_net == (v["heights"]["log_loss"] < v["cells"]["log_loss"])   # validation decided
    assert card["val"]["desert"]["heights"]["right"] > 0.8 > 0.55 > card["val"]["desert"]["pixels"]["right"]
    assert card["val"]["desert"]["heights"]["slowdown_mse"] < 0.5 * card["val"]["desert"]["pixels"]["slowdown_mse"]
    t = make_map("island", size=96, seed=3)                                    # (no data set needed: the viewer's)
    a = dict(height=np.asarray(t.height, float), obstacle=np.asarray(t.obstacle))
    lp = models["island"].log_probs(a["height"])
    assert lp.shape == (9216, 3) and np.all(lp >= H.FLOOR) and np.array_equal(lp, np.rint(lp / H.STEP) * H.STEP)
    assert np.abs(np.exp(lp).sum(1) - 1).max() < 3 * math.exp(H.FLOOR)        # (the floor adds a little)
    h, land = a["height"].ravel(), a["obstacle"].ravel() != WATER
    shore = land & (h < 1.5)                                                   # the island's sand: 0.6 to 1.5 m up
    assert shore.sum() > 50 and (lp[shore].argmax(1) == 1).mean() > 0.95 and (lp[land & (h > 2.0)].argmax(1) != 1).all()
    flat = H.prior_for("grassland", a["height"], "heights")                     # (any heights: it doesn't look)
    assert flat.ndim == 1 and np.array_equal(flat, models["grassland"].cell_log_shares())
    with pytest.raises(ValueError):
        H.prior_for("desert", a["height"], "fastest")


def test_a_guess_for_every_cell():
    """GroundBelief with a prior per cell: each unseen cell is priced at its own guess's expected slowdown (its
    probabilities on the 2**-20 grid, summed in order); what the camera sees of a cell and the beliefs spread round
    seen ground start from that cell's own guess; a prior of the wrong shape is refused."""
    from robotnav.learn import vision as V
    from robotnav.terrain import make_map
    t = make_map("desert", size=96, seed=3)
    lp = H.prior_for("desert", t.height, "heights")
    b = V.GroundBelief(t, lp, spread=3)
    p = np.rint(np.exp(lp - lp.max(1, keepdims=True)) * 2.0 ** 20) / 2.0 ** 20
    assert np.array_equal(np.array(b.S), sum(p[:, k] * b.costs[k] for k in range(4)) / p.sum(1))
    assert min(b.S) < 1.05 and max(b.S) > 2.3                                  # sure of firm ground here, soft there
    x = int(np.argmax(b.S))
    q = b.posterior(np.array([x]))[0]
    assert q.argmax() == 1 and np.allclose(q, np.exp(lp[x]) / np.exp(lp[x]).sum())   # soft sand, from its own row
    ev = np.full((1, 4), -30.0)
    ev[0, 0] = 0.0
    b.observe(np.array([x]), ev)                                               # the camera says firm sand
    assert b.slowdown(np.array([x]))[0] < 1.01                                 # and it wins: the floor keeps it possible
    near = x + 1 if not b.seen[x + 1] else x - 1
    before = b.S[near]
    b.neighbourhood()
    assert b.S[near] < before                                                  # the seen firm sand pulls its neighbour
    heavy = V.GroundBelief(t, lp, spread=3, guess_weight=50.0)               # the guess weighs as 50 cells there:
    heavy.observe(np.array([x]), ev)
    heavy.neighbourhood()
    assert before > heavy.S[near] > b.S[near]                                  # pulled less far
    g = make_map("grassland", size=96, seed=3)
    flat = V.GroundBelief(g, H.prior_for("grassland", g.height, "heights"), spread=3, guess_weight=50.0)
    assert flat.guess_weight == 50.0 and flat.p_prior.ndim == 1                # (a flat prior keeps spread_weight)
    with pytest.raises(ValueError):
        V.GroundBelief(t, lp[:100], spread=3)


def test_drives_with_the_guess():
    """see_drive's ground_prior: "pixels" is the prior given (stage 4 to 4f, unchanged), "cells" the training cells'
    shares and "heights" a guess for every cell, the same drives as handing those priors in. Whether the guess makes
    drives quicker is for the validation trips to say (vision.PRIOR_RUNS)."""
    from robotnav.learn import camera as cam
    from robotnav.learn import vision as V
    from robotnav.terrain import make_map
    t = make_map("desert", size=96, seed=3)
    sc = cam.Scene(t)
    pix = json.loads(V.ASSET.with_suffix(".card.json").read_text())["data"]["train_pixels"]   # (as the page has them)
    prior, look = V.kind_prior("desert", pix), cam.random_look(np.random.default_rng(5))
    s, g = (70, 20), (25, 60)
    for see in ("blind", "truth"):
        runs = {k: V.see_drive(t, sc, s, g, see, look, prior, spread=3, max_steps=25, ground_prior=k)
                for k in ("pixels", "cells", "heights")}
        given = {k: V.see_drive(t, sc, s, g, see, look, p, spread=3, max_steps=25)
                 for k, p in (("pixels", prior), ("cells", H.prior_for("desert", t.height, "cells")),
                              ("heights", H.prior_for("desert", t.height, "heights")))}
        for k in runs:
            assert (runs[k]["driven"], runs[k]["work"]) == (given[k]["driven"], given[k]["work"]), (see, k)
        assert runs["heights"]["driven"] != runs["pixels"]["driven"]           # the guess changes his plans
    with pytest.raises(ValueError):
        V.see_drive(t, sc, s, g, "blind", look, prior, ground_prior="hopeful")
