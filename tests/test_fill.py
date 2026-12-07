"""Stage 4h: filling in the ground Bruce hasn't seen from the ground he has seen (robotnav.learn.fill), and the
belief that prices his unseen ground by it."""
import json

import numpy as np
import pytest

from robotnav.learn import fill as F


def _small_net(K: int, seed: int = 0) -> F.FillNet:
    rng = np.random.default_rng(seed)
    c1, c2, c3 = F.WIDTHS
    shapes = {"e1a": (c1, 2 * K + 1), "e1b": (c1, c1), "e2a": (c2, c1), "e2b": (c2, c2), "m_a": (c3, c2),
              "m_b": (c3, c3), "d2": (c2, c2 + c3), "d1": (c1, c1 + c2)}
    layers = {n: (rng.normal(0, 0.3, (o, i, 3, 3)), rng.normal(0, 0.1, o)) for n, (o, i) in shapes.items()}
    layers["head"] = (rng.normal(0, 0.3, (K, c1)), rng.normal(0, 0.1, K))
    return F.FillNet("desert", layers)


def test_a_convolution_adds_in_one_order():
    """conv3 is a 3 x 3 convolution with zero padding (PyTorch's Conv2d, padding=1): the bias, then for each input
    channel the nine products, row by row, added one at a time; the pools and the upsampling are exact."""
    rng = np.random.default_rng(1)
    x, W, b = rng.normal(size=(6, 8, 3)), rng.normal(size=(2, 3, 3, 3)), rng.normal(size=2)
    out = F.conv3(x, W, b)
    xp = np.zeros((8, 10, 3))
    xp[1:-1, 1:-1] = x
    for r in range(6):
        for c in range(8):
            for o in range(2):
                acc = b[o]
                for ci in range(3):
                    for ky in range(3):
                        for kx in range(3):
                            acc = acc + xp[r + ky, c + kx, ci] * W[o, ci, ky, kx]
                assert out[r, c, o] == acc                                      # bit for bit
    y = rng.normal(size=(4, 6, 2))
    assert np.array_equal(F.maxpool2(y)[1, 2], np.maximum(np.maximum(y[2, 4], y[2, 5]), np.maximum(y[3, 4], y[3, 5])))
    assert np.array_equal(F.up2(y)[5, 3], y[2, 1]) and F.up2(y).shape == (8, 12, 2)
    assert np.array_equal(F.pool2(y)[1, 1], (((y[2, 2] + y[2, 3]) + y[3, 2]) + y[3, 3]) * 0.25)


def test_the_network_speaks_on_the_grid():
    """Log-probabilities floored and on the 2**-20 grid, a block's four cells sharing its probabilities (on the grid,
    normalised with sums in order); and the NumPy pass is PyTorch's network (to float32 rounding)."""
    net = _small_net(4)
    rng = np.random.default_rng(2)
    x = rng.random((48, 48, 9))
    lp = net.log_probs(x)
    assert lp.shape == (48 * 48, 4) and np.all(lp >= F.FLOOR) and np.array_equal(lp, np.rint(lp / F.STEP) * F.STEP)
    p = net.cell_probs(x, 96, 96)
    assert p.shape == (9216, 4) and np.abs(p.sum(1) - 1).max() < 1e-12
    assert np.array_equal(p[0], p[1]) and np.array_equal(p[0], p[96]) and np.array_equal(p[0], p[97])
    torch = pytest.importorskip("torch")
    t = F._torch_net(4).double()
    with torch.no_grad():
        for n in F.CONVS:
            getattr(t, n).weight.copy_(torch.tensor(net.layers[n][0]))
            getattr(t, n).bias.copy_(torch.tensor(net.layers[n][1]))
        t.head.weight.copy_(torch.tensor(net.layers["head"][0][:, :, None, None]))
        t.head.bias.copy_(torch.tensor(net.layers["head"][1]))
        z = torch.log_softmax(t(torch.tensor(x.transpose(2, 0, 1)[None])), 1)[0].numpy().transpose(1, 2, 0)
    assert np.abs(np.maximum(z.reshape(-1, 4), F.FLOOR) - lp).max() < 1e-5


def test_a_partial_map_is_like_a_drive():
    """A drive part of the way along a route, the camera's view ahead of it: known cells are open ground he drove over
    (known exactly) or saw (water never: the camera's ground only); every block's targets are the kinds' shares among
    its unknown open cells, and the inputs are pooled 2 x 2."""
    from robotnav.terrain import NONE, make_map
    from robotnav.learn import heights as H
    t = make_map("island", size=96, seed=3)
    lp = H.prior_for("island", t.height.astype(float))
    x, share, count, known, kp = F.partial_map(t.height, t.surface, t.obstacle, lp, np.random.default_rng(4))
    K = 3
    assert x.shape == (48, 48, 2 * K + 1) and share.shape == (48, 48, K) and count.shape == (48, 48)
    open_ = np.asarray(t.obstacle).ravel() == NONE
    assert known.any() and np.all(open_[known])                                # only open ground is known
    assert np.abs(kp[known].sum(1) - 1).max() < 1e-12 and not kp[~known].any()
    assert np.array_equal(x[:, :, 0], F.pool2(known.reshape(96, 96, 1).astype(float))[:, :, 0])
    want = (~known & open_).reshape(96, 96)
    assert np.array_equal(count, F.pool2(want[:, :, None].astype(float))[:, :, 0] * 4)
    has = count > 0
    assert np.abs(share[has].sum(1) - 1).max() < 1e-12 and not share[~has].any()


def test_fresh_maps_are_training_maps():
    """The network learns on maps made fresh by the generator: seeds from 100,000 up whose last digit puts them in
    training, so none is a validation or test map (or one of the viewer's three)."""
    from robotnav.learn import dataset as ds
    seeds = F.fresh_seeds(2000)
    assert len(set(seeds)) == 2000 and min(seeds) >= F.FRESH_FIRST > ds.FIRST_SEED + ds.PER_THEME
    assert all(ds.split_of(s) == "train" for s in seeds) and all(s % 10 < 8 for s in seeds)


def test_the_committed_networks():
    """As committed: on the validation maps' partial maps every kind of map's network beats stage 4g's guess and its
    spread (6 and 10 cells) on log-loss, so all three are used; trained on the data set's own 120 maps instead, it
    learned them by heart and did worse than the guess on the desert and the island (the card keeps that run)."""
    models = F.models_from()
    assert {th: m.use_net for th, m in models.items()} == {"grassland": True, "desert": True, "island": True}
    card = json.loads(F.ASSET.with_suffix(".card.json").read_text())
    for th in F.THEMES:
        v = card["val"][th]
        assert v["network"]["log_loss"] < min(v["guess"]["log_loss"], v["spread 6"]["log_loss"], v["spread 10"]["log_loss"])
        assert v["network"]["right"] > v["guess"]["right"] and v["network"]["slowdown_mse"] < v["spread 6"]["slowdown_mse"]
        assert 20_000 < card["params"][th] < 30_000
    old = card["by_heart"]
    assert old["desert"]["network"]["log_loss"] > card["val"]["desert"]["guess"]["log_loss"] + 0.2


def test_the_belief_fills_in_with_the_network():
    """GroundBelief with `fill`: the network reads his map (known cells; what he felt, or his belief on the grid;
    stage 4g's guess) and prices every cell he doesn't know at the slowdown it expects (added in order); it runs again
    only once `fill_every` more cells are known; cells he knows keep their own price."""
    from robotnav.learn import heights as H
    from robotnav.learn import vision as V
    from robotnav.terrain import make_map
    t = make_map("desert", size=96, seed=3)
    lp = H.prior_for("desert", t.height, "heights")
    net = F.models_from()["desert"]
    b = V.GroundBelief(t, lp, spread=6, guess_weight=50.0, fill=net, fill_every=8)
    x0 = 40 * 96 + 40
    b.feel(x0, 2)
    moved = b.neighbourhood()
    known = b.seen | b.felt
    kp = np.zeros((b.N, 4))
    kp[x0, 2] = 1.0
    p = net.cell_probs(F.inputs(known, kp, F.guess_probs(lp, b.N), 96, 96), 96, 96)
    want = p[:, 0] * b.costs[0] + p[:, 1] * b.costs[1] + p[:, 2] * b.costs[2] + p[:, 3] * b.costs[3]
    unknown = np.nonzero(~known)[0]
    assert len(moved) > 0 and all(b.S[c] == want[c] for c in moved)
    assert b.S[x0] == b.costs[2]                                               # he felt it: rocky ground
    for c in range(1, 8):                                                      # seven more cells: not yet
        b.feel(x0 + c, int(t.surface.ravel()[x0 + c]))
    assert b.neighbourhood() == []
    b.feel(x0 + 8, int(t.surface.ravel()[x0 + 8]))
    assert b.fill_known == 1 and len(b.neighbourhood()) > 0 and b.fill_known == 9   # the eighth: it runs again
    assert unknown.size > 9000
    near = V.GroundBelief(t, lp, fill=net, fill_reach=3)                       # only within 3 cells of what he knows:
    guessed = list(near.S)
    near.feel(x0, 2)
    moved = near.neighbourhood()
    r0, c0 = divmod(x0, 96)
    assert moved and all(max(abs(c // 96 - r0), abs(c % 96 - c0)) <= 3 for c in moved)
    assert all(near.S[c] == guessed[c] for c in range(near.N) if max(abs(c // 96 - r0), abs(c % 96 - c0)) > 3)   # the rest: the guess


def test_drives_with_the_fill():
    """see_drive's ground_fill: "spread" is stage 4g's way, "net" the network's (its drives differ); anything else is
    refused. Whether the network makes drives quicker is for the validation trips to say (vision.FILL_RUNS)."""
    from robotnav.learn import camera as cam
    from robotnav.learn import vision as V
    from robotnav.terrain import make_map
    t = make_map("desert", size=96, seed=3)
    sc = cam.Scene(t)
    pix = json.loads(V.ASSET.with_suffix(".card.json").read_text())["data"]["train_pixels"]
    prior, look = V.kind_prior("desert", pix), cam.random_look(np.random.default_rng(5))
    s, g = (70, 20), (25, 60)
    kw = dict(spread=3, max_steps=25, ground_prior="heights")
    a = V.see_drive(t, sc, s, g, "truth", look, prior, **kw)
    b = V.see_drive(t, sc, s, g, "truth", look, prior, ground_fill="spread", **kw)
    c = V.see_drive(t, sc, s, g, "truth", look, prior, ground_fill="net", **kw)
    assert (a["driven"], a["work"]) == (b["driven"], b["work"])                # the spread: as before
    assert (c["driven"], c["work"]) != (a["driven"], a["work"])                # the network changes his plans
    with pytest.raises(ValueError):
        V.see_drive(t, sc, s, g, "blind", look, prior, ground_fill="hopeful")
