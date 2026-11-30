"""Stage 4g: what the heights say about the ground.

Bruce knows the heights, from the elevation data, and not the kinds of ground: until his camera shows him a cell, he
prices it by what he expects there. Up to stage 4f that was one guess for every cell of a map, from the kinds' shares
of the training frames' pixels. But the maps tie some kinds to the shape of the land (robotnav.terrain): in the
desert soft sand lies on the upper slopes of tall dunes and rocky ground on the broad high ground, and on the island
sand runs along the shore, between 0.6 and 1.5 m above the sea. So a small network learns from the training maps how
likely each kind is at a cell given the heights round it, and every cell gets its own guess. The grassland's tall grass
lies in patches that have nothing to do with the heights: there the network did no better than the kinds' shares on
the validation maps, so the grassland's guess is the shares (`use_net`, decided on those maps' cells by log-loss).

The page computes the same guesses (robotnav/eyes.js): the features come from SciPy's box filter and Sobel, which the
page reproduces exactly, the network sums its products in a fixed order, and the log-probabilities, which need exp and
log, are rounded to a 2**-20 grid, so every platform ends up with the same numbers."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ASSET = Path(__file__).resolve().parents[1] / "assets" / "heights.npz"
THEMES = ("grassland", "desert", "island")
SIZES = (3, 5, 9, 17, 33, 65)               # each cell's height against the mean height of a box this wide round it
SPREADS = (9, 17)                           # how much the heights vary in a box this wide (their standard deviation)
FEATURES = ("height",) + tuple(f"height - mean {s}x{s}" for s in SIZES) + tuple(f"spread {s}x{s}" for s in SPREADS) \
    + ("slope",)
STEP = 2.0 ** -20                           # log-probabilities are rounded to this grid
FLOOR = -10.0                               # and kept above this: the heights never rule a kind out


def features(h: np.ndarray) -> np.ndarray:
    """The heights' features at every cell (rows of FEATURES), from a map's heights in metres."""
    from scipy.ndimage import sobel, uniform_filter
    h = np.asarray(h, float)
    out = [h]
    for s in SIZES:
        out.append(h - uniform_filter(h, size=s, mode="reflect"))
    for s in SPREADS:
        m = uniform_filter(h, size=s, mode="reflect")
        q = uniform_filter(h * h, size=s, mode="reflect")
        out.append(np.sqrt(np.maximum(q - m * m, 0.0)))
    gx = sobel(h, axis=-1, mode="reflect") / 8.0
    gy = sobel(h, axis=-2, mode="reflect") / 8.0
    out.append(np.sqrt(gx * gx + gy * gy))
    return np.stack([x.ravel() for x in out], 1)


class HeightPrior:
    """One kind of map's network: the features standardised, then layers with a ReLU between them, to the
    log-probabilities of the map's kinds of ground (surface order), floored at FLOOR and rounded to STEP."""

    def __init__(self, theme: str, mu: np.ndarray, sd: np.ndarray, layers: list, shares: np.ndarray,
                 use_net: bool = True):
        self.theme, self.mu, self.sd = theme, np.asarray(mu, float), np.asarray(sd, float)
        self.layers = [(np.asarray(W, np.float64), np.asarray(b, np.float64)) for W, b in layers]
        self.shares = np.asarray(shares, float)          # the kinds' shares of the training cells
        self.use_net = bool(use_net)                     # did the network beat the shares on the validation maps?

    def log_probs(self, h: np.ndarray) -> np.ndarray:
        """(cells, kinds) log-probabilities. Every product and sum one at a time in a fixed order, as the page does."""
        x = (features(h) - self.mu) / self.sd
        for j, (W, b) in enumerate(self.layers):
            z = np.empty((x.shape[0], W.shape[0]))
            for o in range(W.shape[0]):
                acc = np.full(x.shape[0], b[o])
                for i in range(W.shape[1]):
                    acc = acc + W[o, i] * x[:, i]
                z[:, o] = acc
            x = np.maximum(z, 0.0) if j < len(self.layers) - 1 else z
        m = x.max(1, keepdims=True)
        e = np.exp(x - m)
        s = e[:, 0]
        for k in range(1, e.shape[1]):
            s = s + e[:, k]
        lp = np.maximum(x - m - np.log(s)[:, None], FLOOR)
        return np.rint(lp / STEP) * STEP

    def cell_log_shares(self) -> np.ndarray:
        """The training cells' shares as a log-prior (the same for every cell), rounded like the network's."""
        return np.rint(np.maximum(np.log(self.shares), FLOOR) / STEP) * STEP


def models_from(path: Path = ASSET) -> dict:
    """The three kinds of map's networks, from their file."""
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    out = {}
    for th in THEMES:
        n = int(a[f"{th}.layers"])
        out[th] = HeightPrior(th, a[f"{th}.mu"], a[f"{th}.sd"],
                              [(a[f"{th}.W{j}"], a[f"{th}.b{j}"]) for j in range(n)], a[f"{th}.shares"],
                              bool(a[f"{th}.use_net"]))
    return out


_CACHE: dict = {}


def prior_for(theme: str, h: np.ndarray, kind: str = "heights", path: Path = ASSET) -> np.ndarray:
    """A map's prior over its kinds of ground: "heights" (a guess for every cell) or "cells" (the training cells'
    shares, the same for every cell)."""
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = models_from(path)
    m = _CACHE[key][theme]
    if kind == "heights" and m.use_net:
        return m.log_probs(h)
    if kind in ("heights", "cells"):
        return m.cell_log_shares()
    raise ValueError("the prior is 'heights' or 'cells'")


def cells_of(theme: str, split: str, terrain_dir=None) -> tuple:
    """Every cell of a split's maps of one kind (water left out: an obstacle either way): features, kinds, map ids."""
    from . import dataset as ds
    from ..terrain import WATER
    terrain_dir = terrain_dir or ds.DEFAULT_DIR
    X, Y, ids = [], [], []
    for e in ds.load_manifest(terrain_dir)["maps"]:
        if e["theme"] != theme or e["split"] != split:
            continue
        a = ds.load(terrain_dir, e)
        keep = a["obstacle"].ravel() != WATER
        X.append(features(a["height"].astype(float))[keep])
        Y.append(a["surface"].ravel().astype(np.int64)[keep])
        ids.append(e["id"])
    return np.concatenate(X), np.concatenate(Y), ids


def fit(theme: str, terrain_dir=None, hidden=(32, 32), steps: int = 3000, batch: int = 8192, seed: int = 0,
        log=print) -> HeightPrior:
    """Train one kind of map's network on its training maps' cells (needs PyTorch): cross-entropy, Adam with a
    one-cycle schedule, batches drawn with a seeded generator."""
    import torch
    torch.manual_seed(seed)
    X, y, ids = cells_of(theme, "train", terrain_dir)
    K = int(y.max()) + 1
    mu, sd = X.mean(0), X.std(0)
    Xt, yt = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor(y)
    layers, d = [], X.shape[1]
    for w in hidden:
        layers += [torch.nn.Linear(d, w), torch.nn.ReLU()]
        d = w
    layers.append(torch.nn.Linear(d, K))
    net = torch.nn.Sequential(*layers)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    g = torch.Generator().manual_seed(seed)
    for step in range(steps):
        idx = torch.randint(0, len(y), (batch,), generator=g)
        loss = torch.nn.functional.cross_entropy(net(Xt[idx]), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log and (step + 1) % 1000 == 0:
            log(f"  {theme}: step {step + 1}, loss {loss.item():.4f}")
    lin = [m for m in net if isinstance(m, torch.nn.Linear)]
    weights = [(m.weight.detach().numpy().astype(np.float32), m.bias.detach().numpy().astype(np.float32)) for m in lin]
    shares = np.bincount(y, minlength=K) / len(y)
    return HeightPrior(theme, mu, sd, weights, shares)


def save(models: dict, path: Path = ASSET) -> None:
    a = {}
    for th, m in models.items():
        a[f"{th}.mu"], a[f"{th}.sd"], a[f"{th}.shares"] = m.mu, m.sd, m.shares
        a[f"{th}.layers"], a[f"{th}.use_net"] = np.array(len(m.layers)), np.array(m.use_net)
        for j, (W, b) in enumerate(m.layers):
            a[f"{th}.W{j}"], a[f"{th}.b{j}"] = W.astype(np.float32), b.astype(np.float32)
    np.savez_compressed(path, **a)


def scores(models: dict, prior_pixels: dict, split: str = "val", terrain_dir=None) -> dict:
    """How well each guess matches the ground of a split's maps, cell by cell (water left out): log-loss, the share
    the likeliest kind gets right, and how far the expected slowdown is off (mean squared), for the network, the
    training cells' shares and the pixel shares the belief used before."""
    from . import dataset as ds
    from ..terrain import WATER
    terrain_dir = terrain_dir or ds.DEFAULT_DIR
    out = {}
    for th in THEMES:
        m = models[th]
        lps = {"heights": [], "cells": [], "pixels": []}
        ys, costs = [], None
        for e in ds.load_manifest(terrain_dir)["maps"]:
            if e["theme"] != th or e["split"] != split:
                continue
            a = ds.load(terrain_dir, e)
            costs = np.asarray(a["surface_costs"], float)
            keep = a["obstacle"].ravel() != WATER
            ys.append(a["surface"].ravel().astype(np.int64)[keep])
            lps["heights"].append(m.log_probs(a["height"].astype(float))[keep])
            lps["cells"].append(np.tile(m.cell_log_shares(), (int(keep.sum()), 1)))
            pp = np.asarray(prior_pixels[th], float)
            lps["pixels"].append(np.tile(pp - np.log(np.exp(pp).sum()), (int(keep.sum()), 1)))
        y = np.concatenate(ys)
        r = {}
        for name, parts in lps.items():
            lp = np.concatenate(parts)
            lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))            # (the floor and rounding leave a tiny gap)
            p = np.exp(lp)
            r[name] = dict(log_loss=round(float(-lp[np.arange(len(y)), y].mean()), 6),
                           right=round(float((lp.argmax(1) == y).mean()), 6),
                           slowdown_mse=round(float(((p @ costs - costs[y]) ** 2).mean()), 6))
        r["count"] = int(len(y))
        out[th] = r
    return out


def card(models: dict, val: dict, hidden=(32, 32), steps: int = 3000) -> dict:
    return dict(name="Stage 4g: what the heights say about the ground", features=list(FEATURES), sizes=list(SIZES),
                spreads=list(SPREADS),
                network=dict(hidden=list(hidden), steps=steps, batch=8192, optimiser="Adam, one-cycle 3e-3"),
                kinds={th: int(len(m.shares)) for th, m in models.items()},
                shares={th: [round(float(v), 6) for v in m.shares] for th, m in models.items()},
                use_net={th: m.use_net for th, m in models.items()}, step=STEP, floor=FLOOR, val=val)


def write_card(c: dict, path: Path = ASSET) -> None:
    path.with_suffix(".card.json").write_text(json.dumps(c, indent=1) + "\n")


def build(prior_pixels: dict, terrain_dir=None, path: Path = ASSET, log=print) -> dict:
    """Train the three networks (fit), keep each only where it beats the training cells' shares on the validation
    maps (log-loss), and write them and their card. Returns the card."""
    models = {th: fit(th, terrain_dir, log=log) for th in THEMES}
    val = scores(models, prior_pixels, "val", terrain_dir)
    for th, m in models.items():
        m.use_net = val[th]["heights"]["log_loss"] < val[th]["cells"]["log_loss"]
    save(models, path)
    c = card(models, val)
    write_card(c, path)
    _CACHE.clear()
    return c


def table(c: dict) -> str:
    """The card's validation scores side by side, a line per kind of map and guess."""
    lines = [f"  {'':<12}{'guess':<34}{'log-loss':>9}{'likeliest right':>17}{'slowdown off (mse)':>20}"]
    say = {"pixels": "the pixels' shares (stages 4 to 4f)", "cells": "the training cells' shares",
           "heights": "the heights round each cell"}
    for th in THEMES:
        for k in ("pixels", "cells", "heights"):
            v = c["val"][th][k]
            used = "  (used)" if (k == "heights") == c["use_net"][th] and k != "pixels" else ""
            lines.append(f"  {th if k == 'pixels' else '':<12}{say[k]:<34}{v['log_loss']:>9.3f}{100 * v['right']:>16.1f}%"
                         f"{v['slowdown_mse']:>20.3f}{used}")
    return "\n".join(lines)
