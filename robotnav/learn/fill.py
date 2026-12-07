"""Stage 4h: filling in the ground Bruce hasn't seen from the ground he has seen.

Stage 4g guesses each unseen cell's kind of ground from the heights round it; where the heights say nothing (the
grassland's tall grass, the island's jungle: patches of smooth noise, robotnav/terrain.py) the guess is how common
each kind is, and the `spread` only averages the beliefs within a few cells. Here a small U-Net reads his whole map
so far, at half resolution (2 x 2 cells a block): which cells he knows, what he believes of them, and stage 4g's guess
for every cell, and says for every block how likely each kind is among the cells he doesn't know. It is trained on
partial maps (a drive part of the way along a random route, the camera's view ahead of it, some of the view lost),
with labels softened or wrong now and then, as a camera's are. The maps are made fresh by the terrain generator, a
few thousand of them, from seeds whose last digit puts them in training (robotnav/learn/dataset.py): trained on the
data set's 120 training maps of a kind, a network this size learns those maps by heart (stage 4g's guess traces
each map's hills, so it can tell which map it is on) and does worse than the guess on maps it hasn't seen.

The page runs the same network on every frame, so the arithmetic is fixed like stage 4g's: each convolution adds its
products one at a time in one order (bias, then input channel, then kernel row and column), max-pools, copies to
upsample, and rounds the log-probabilities to a 2**-20 grid above a floor, so Python and the browser agree to the
last bit. Training needs PyTorch; nothing else does.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import heights as H

ASSET = Path(__file__).resolve().parents[1] / "assets" / "fill.npz"
THEMES = H.THEMES
STEP, FLOOR = H.STEP, H.FLOOR
WIDTHS = (12, 16, 24)                 # channels at 48 x 48, 24 x 24 and 12 x 12 blocks
CONVS = ("e1a", "e1b", "e2a", "e2b", "m_a", "m_b", "d2", "d1")


def grid(p: np.ndarray) -> np.ndarray:
    """Probabilities on a 2**-20 grid (so a last-bit difference in exp between Python and the page vanishes)."""
    return np.rint(np.asarray(p, float) * 2.0 ** 20) / 2.0 ** 20


def guess_probs(log_prior: np.ndarray, N: int) -> np.ndarray:
    """Stage 4g's guess as probabilities for every cell, exactly as GroundBelief holds it (the grid, sums in order)."""
    lp = np.asarray(log_prior, float)
    if lp.ndim == 1:                                  # one prior for every cell (the grassland's: the heights say nothing)
        lp = np.tile(lp, (N, 1))
    p = grid(np.exp(lp - lp.max(axis=1, keepdims=True)))
    ps = p[:, 0]
    for k in range(1, p.shape[1]):
        ps = ps + p[:, k]
    return p / ps[:, None]


def pool2(x: np.ndarray) -> np.ndarray:
    """(R, C, ch) -> (R/2, C/2, ch): the mean of each 2 x 2 block, added in one order."""
    return (((x[0::2, 0::2] + x[0::2, 1::2]) + x[1::2, 0::2]) + x[1::2, 1::2]) * 0.25


def inputs(known: np.ndarray, kp: np.ndarray, guess: np.ndarray, R: int, C: int) -> np.ndarray:
    """The network's input, (R/2, C/2, 2K + 1): the share of each block he knows, the known cells' kinds (their
    probabilities; 0 where unknown), and stage 4g's guess, each a mean over the block."""
    K = kp.shape[1]
    x = np.zeros((R, C, 2 * K + 1))
    x[:, :, 0] = known.reshape(R, C)
    x[:, :, 1:K + 1] = kp.reshape(R, C, K)
    x[:, :, K + 1:] = guess.reshape(R, C, K)
    return pool2(x)


def conv3(x: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A 3 x 3 convolution with zero padding (PyTorch's cross-correlation), (H, W, Ci) -> (H, W, Co): the bias, then
    each product added one at a time, input channel by input channel, kernel row by row, column by column."""
    h, w, ci_n = x.shape
    xp = np.zeros((h + 2, w + 2, ci_n))
    xp[1:-1, 1:-1] = x
    out = np.broadcast_to(b, (h, w, b.shape[0])).copy()
    for ci in range(ci_n):
        for ky in range(3):
            for kx in range(3):
                out = out + xp[ky:ky + h, kx:kx + w, ci][:, :, None] * W[:, ci, ky, kx]
    return out


def maxpool2(x: np.ndarray) -> np.ndarray:
    return np.maximum(np.maximum(x[0::2, 0::2], x[0::2, 1::2]), np.maximum(x[1::2, 0::2], x[1::2, 1::2]))


def up2(x: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(x, 2, axis=0), 2, axis=1)


class FillNet:
    """One kind of map's network; `layers` maps each convolution's name to (W, b), and "head" to the 1 x 1 layer."""

    def __init__(self, theme: str, layers: dict, use_net: bool = True):
        self.theme = theme
        self.layers = {k: (np.asarray(W, np.float64), np.asarray(b, np.float64)) for k, (W, b) in layers.items()}
        self.K = self.layers["head"][0].shape[0]
        self.use_net = bool(use_net)           # did it beat stage 4g's way (the spread) on the validation maps?

    def log_probs(self, x: np.ndarray) -> np.ndarray:
        """(blocks, K) log-probabilities from inputs(...), floored at FLOOR and rounded to STEP."""
        L, relu = self.layers, (lambda z: np.maximum(z, 0.0))
        e1 = relu(conv3(relu(conv3(x, *L["e1a"])), *L["e1b"]))
        e2 = relu(conv3(relu(conv3(maxpool2(e1), *L["e2a"])), *L["e2b"]))
        m = relu(conv3(relu(conv3(maxpool2(e2), *L["m_a"])), *L["m_b"]))
        d2 = relu(conv3(np.concatenate([e2, up2(m)], axis=2), *L["d2"]))
        d1 = relu(conv3(np.concatenate([e1, up2(d2)], axis=2), *L["d1"]))
        Wh, bh = L["head"]
        z = np.broadcast_to(bh, d1.shape[:2] + (bh.shape[0],)).copy()
        for ci in range(d1.shape[2]):
            z = z + d1[:, :, ci][:, :, None] * Wh[:, ci]
        z = z.reshape(-1, self.K)
        mx = z.max(1, keepdims=True)
        e = np.exp(z - mx)
        s = e[:, 0]
        for k in range(1, self.K):
            s = s + e[:, k]
        lp = np.maximum(z - mx - np.log(s)[:, None], FLOOR)
        return np.rint(lp / STEP) * STEP

    def cell_probs(self, x: np.ndarray, R: int, C: int) -> np.ndarray:
        """(cells, K): each block's probabilities (on the grid, normalised with sums in order) for its four cells."""
        p = grid(np.exp(self.log_probs(x)))
        ps = p[:, 0]
        for k in range(1, self.K):
            ps = ps + p[:, k]
        p = (p / ps[:, None]).reshape(R // 2, C // 2, self.K)
        return up2(p).reshape(R * C, self.K)


def models_from(path: Path = ASSET) -> dict:
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    return {th: FillNet(th, {n: (a[f"{th}.{n}.W"], a[f"{th}.{n}.b"]) for n in CONVS + ("head",)},
                        bool(a[f"{th}.use_net"])) for th in THEMES}


def save(models: dict, path: Path = ASSET) -> None:
    a = {}
    for th, m in models.items():
        a[f"{th}.use_net"] = np.array(m.use_net)
        for n, (W, b) in m.layers.items():
            a[f"{th}.{n}.W"], a[f"{th}.{n}.b"] = W.astype(np.float32), b.astype(np.float32)
    np.savez_compressed(path, **a)


_CACHE: dict = {}


def model_for(theme: str, path: Path = ASSET):
    """The kind of map's network, or None where it didn't beat the spread on the validation maps."""
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = models_from(path)
    m = _CACHE[key][theme]
    return m if m.use_net else None


# ---- partial maps to learn from -------------------------------------------------------------------------------------

def partial_map(height, surface, obstacle, log_prior, rng) -> tuple:
    """One partial map like a drive's: a route between two cells 40-70 cells apart (a bend of up to 15 cells),
    driven part of the way; every second cell driven, the camera's view ahead (2 cells out to 8-30, a 90-127 degree
    lens, now and then turned up to 90 degrees off his way); some of the view lost (0-40%, as rises and pixels lose
    it). Seen cells' kinds come softened (up to 40% spread over the kinds) and now and then wrong (up to 8%), as a
    camera's are; cells driven over are known exactly. Returns the input and, for every block, the kinds' shares
    among its unknown open cells and their number."""
    from ..terrain import NONE, WATER
    R, C = surface.shape
    N, K = R * C, int(np.asarray(log_prior).shape[-1])
    open_ = (obstacle == NONE)
    cells = np.argwhere(open_)
    for _ in range(50):
        a, b = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
        if 40 <= math.dist(a, b) <= 70:
            break
    d = (b - a) / max(math.dist(a, b), 1e-9)
    mid = (a + b) / 2 + np.array([-d[1], d[0]]) * rng.uniform(-15, 15)
    pts = []
    for p, q in ((a, mid), (mid, b)):
        n = max(int(math.dist(p, q)), 1)
        for i in range(n):
            pts.append(np.rint(p + (q - p) * i / n).astype(int))
    pts.append(np.asarray(b))
    path = np.clip(np.array(pts), 0, [R - 1, C - 1])
    keep = np.r_[True, np.any(path[1:] != path[:-1], axis=1)]
    path = path[keep]
    driven = path[:max(2, int(rng.uniform(0.05, 1.0) * len(path)))]
    rr, cc = np.mgrid[:R, :C]
    far, half = rng.uniform(8, 30), rng.uniform(math.pi / 4, 1.1)
    seen = np.zeros((R, C), bool)
    for i in range(0, len(driven) - 1, 2):
        (r, c), (r2, c2) = driven[i], driven[min(i + 1, len(driven) - 1)]
        ang = math.atan2(c2 - c, -(r2 - r))
        if rng.random() < 0.5:
            ang += rng.uniform(-math.pi / 2, math.pi / 2)
        dr, dc = rr - r, cc - c
        d2 = dr * dr + dc * dc
        diff = np.abs((np.arctan2(dc, -dr) - ang + math.pi) % (2 * math.pi) - math.pi)
        seen |= (d2 >= 4) & (d2 <= far * far) & (diff <= half)
    seen &= rng.random((R, C)) >= rng.uniform(0.0, 0.4)
    seen &= open_ & (obstacle != WATER)
    felt = np.zeros((R, C), bool)
    felt[driven[:, 0], driven[:, 1]] = True
    felt &= open_
    s = surface.astype(int).ravel()
    kp = np.zeros((N, K))
    sv = np.nonzero(seen.ravel() & ~felt.ravel())[0]
    soft, flip = rng.uniform(0.0, 0.4), rng.uniform(0.0, 0.08)
    lab = s[sv].copy()
    wrong = rng.random(sv.size) < flip
    lab[wrong] = rng.integers(0, K, wrong.sum())
    u = rng.random((sv.size, K))
    u /= u.sum(1, keepdims=True)
    kp[sv] = (1 - soft) * np.eye(K)[lab] + soft * u
    fv = np.nonzero(felt.ravel())[0]
    kp[fv] = np.eye(K)[s[fv]]
    known = seen.ravel() | felt.ravel()
    x = inputs(known, kp, guess_probs(log_prior, N), R, C)
    want = (~known & open_.ravel()).reshape(R, C)
    onehot = np.eye(K)[s].reshape(R, C, K) * want[:, :, None]
    count = pool2(want[:, :, None].astype(float))[:, :, 0] * 4
    share = pool2(onehot) * 4 / np.maximum(count, 1)[:, :, None]
    return x, share, count, known, kp


def _maps(theme: str, split: str, terrain_dir=None):
    """A split's maps of one kind, each with stage 4g's guess for it."""
    from . import dataset as ds
    terrain_dir = terrain_dir or ds.DEFAULT_DIR
    for e in ds.load_manifest(terrain_dir)["maps"]:
        if e["theme"] == theme and e["split"] == split:
            a = ds.load(terrain_dir, e)
            yield e, a, H.prior_for(theme, a["height"].astype(float))


FRESH_FIRST = 100_000                      # fresh training maps: seeds from here up, last digit 0-7 (the training digits)


def fresh_seeds(n: int, first: int = FRESH_FIRST) -> list:
    """The first n seeds from `first` up whose last digit puts a map in training (0-7, never 8 or 9)."""
    from .dataset import split_of
    out, s = [], first
    while len(out) < n:
        if split_of(s) == "train":
            out.append(s)
        s += 1
    return out


def _fresh(theme: str, n: int, first: int = FRESH_FIRST):
    """n maps of one kind made fresh by the terrain generator (training seeds), each with stage 4g's guess for it."""
    from ..terrain import make_map
    from .dataset import SIZE
    for seed in fresh_seeds(n, first):
        t = make_map(theme, size=SIZE, seed=seed)
        a = dict(height=t.height, surface=t.surface, obstacle=t.obstacle)
        yield dict(theme=theme, seed=seed), a, H.prior_for(theme, t.height.astype(float))


def _rng(theme: str, split: str, seed: int):
    return np.random.default_rng([seed, THEMES.index(theme), ("train", "val", "test").index(split)])


def partial_maps(theme: str, split: str, per_map: int, seed: int = 0, terrain_dir=None, maps=None,
                 n_maps: int = None) -> tuple:
    """per_map partial maps for every map of a split and kind (seeded), or of the n_maps `maps` ((entry, arrays,
    guess) for each, read one at a time): inputs (channels first), block shares (kinds first) and counts, float32."""
    rng, X, S, W = _rng(theme, split, seed), None, None, None
    if maps is None:
        maps = list(_maps(theme, split, terrain_dir))
        n_maps = len(maps)
    n = n_maps * per_map
    for m, (_, a, lp) in enumerate(maps):
        for j in range(per_map):
            x, share, count, _, _ = partial_map(a["height"], a["surface"], a["obstacle"], lp, rng)
            if X is None:
                X = np.empty((n,) + x.shape[2:] + x.shape[:2], np.float32)
                S = np.empty((n,) + share.shape[2:] + share.shape[:2], np.float32)
                W = np.empty((n,) + count.shape, np.float32)
            i = m * per_map + j
            X[i], S[i], W[i] = x.transpose(2, 0, 1), share.transpose(2, 0, 1), count
    return X, S, W


# ---- training (PyTorch) and scores ------------------------------------------------------------------------------------

def _torch_net(K: int):
    import torch
    nn = torch.nn
    c1, c2, c3 = WIDTHS

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.e1a, self.e1b = nn.Conv2d(2 * K + 1, c1, 3, padding=1), nn.Conv2d(c1, c1, 3, padding=1)
            self.e2a, self.e2b = nn.Conv2d(c1, c2, 3, padding=1), nn.Conv2d(c2, c2, 3, padding=1)
            self.m_a, self.m_b = nn.Conv2d(c2, c3, 3, padding=1), nn.Conv2d(c3, c3, 3, padding=1)
            self.d2, self.d1 = nn.Conv2d(c2 + c3, c2, 3, padding=1), nn.Conv2d(c1 + c2, c1, 3, padding=1)
            self.head = nn.Conv2d(c1, K, 1)

        def forward(self, x):
            r, mp = torch.relu, torch.nn.functional.max_pool2d
            up = lambda z: torch.nn.functional.interpolate(z, scale_factor=2, mode="nearest")   # noqa: E731
            e1 = r(self.e1b(r(self.e1a(x))))
            e2 = r(self.e2b(r(self.e2a(mp(e1, 2)))))
            m = r(self.m_b(r(self.m_a(mp(e2, 2)))))
            d2 = r(self.d2(torch.cat([e2, up(m)], 1)))
            d1 = r(self.d1(torch.cat([e1, up(d2)], 1)))
            return self.head(d1)
    return Net()


def fit(theme: str, maps: int = 2000, per_map: int = 3, steps: int = 4000, batch: int = 16, seed: int = 0,
        log=print) -> FillNet:
    """Train one kind of map's network on partial maps of `maps` freshly made training maps: cross-entropy against
    each block's shares of the kinds among its unknown open cells, weighted by how many there are."""
    x, share, count = partial_maps(theme, "train", per_map, seed, maps=_fresh(theme, maps), n_maps=maps)
    return _train(theme, x, share, count, steps, batch, seed, log)


def fit_by_heart(theme: str, terrain_dir=None, per_map: int = 16, steps: int = 3000, batch: int = 16, seed: int = 0,
                 log=print) -> FillNet:
    """The first try, kept for the record: the same network trained on partial maps of the data set's 120 training
    maps of a kind (16 each). It learns those maps by heart (stage 4g's guess traces each map's hills, so it can tell
    which map it is on): far better on them than on maps it hasn't seen."""
    x, share, count = partial_maps(theme, "train", per_map, seed, terrain_dir)
    return _train(theme, x, share, count, steps, batch, seed, log)


def _train(theme, x, share, count, steps, batch, seed, log) -> FillNet:
    import torch
    torch.manual_seed(seed)
    K = share.shape[1]
    X, T, Wt = torch.from_numpy(x), torch.from_numpy(share), torch.from_numpy(count)
    net = _torch_net(K)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    g = torch.Generator().manual_seed(seed)
    for step in range(steps):
        idx = torch.randint(0, len(X), (batch,), generator=g)
        lp = torch.log_softmax(net(X[idx]), 1)
        loss = -(T[idx] * lp).sum(1).mul(Wt[idx]).sum() / Wt[idx].sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log and (step + 1) % 1000 == 0:
            log(f"  {theme}: step {step + 1}, loss {loss.item():.4f}")
    layers = {n: (getattr(net, n).weight.detach().numpy().astype(np.float32),
                  getattr(net, n).bias.detach().numpy().astype(np.float32)) for n in CONVS}
    layers["head"] = (net.head.weight.detach().numpy()[:, :, 0, 0].astype(np.float32),
                      net.head.bias.detach().numpy().astype(np.float32))
    return FillNet(theme, layers)


def spread_probs(known, kp, guess, R, C, spread, weight) -> np.ndarray:
    """Stage 4g's way, as GroundBelief.neighbourhood prices it: within `spread` cells of known ground, the beliefs
    round a cell mixed with its own guess (counting as `weight` cells); farther off, the guess."""
    from scipy.ndimage import uniform_filter
    size, K = 2 * spread + 1, kp.shape[1]
    n = uniform_filter(known.reshape(R, C).astype(float), size=size, mode="constant").ravel() * size ** 2
    s = uniform_filter(kp.reshape(R, C, K), size=(size, size, 1), mode="constant").reshape(R * C, K)
    p = guess.copy()
    near = n > 0.5
    p[near] = (weight * guess[near] + s[near] * size ** 2) / (weight + n[near])[:, None]
    return p


def scores(models: dict, split: str = "val", per_map: int = 16, seed: int = 1, terrain_dir=None) -> dict:
    """Cell by cell, on partial maps of a split's maps (the open cells he doesn't know): log-loss, how often the
    likeliest kind is right, and how far the expected slowdown is off (mean square), for stage 4g's guess alone, the
    spread as the network and perfect labels chose it (6 and 10 cells, the guess as 50), and the network."""
    out = {}
    for th in THEMES:
        rng, tot = _rng(th, split, seed), {}
        for _, a, lp in _maps(th, split, terrain_dir):
            R, C = a["surface"].shape
            s, op, costs = a["surface"].ravel().astype(int), a["obstacle"].ravel() == 0, a["surface_costs"]
            guess = guess_probs(lp, R * C)
            for _ in range(per_map):
                x, _, _, known, kp = partial_map(a["height"], a["surface"], a["obstacle"], lp, rng)
                want = ~known & op
                ways = {"guess": guess, "spread 6": spread_probs(known, kp, guess, R, C, 6, 50.0),
                        "spread 10": spread_probs(known, kp, guess, R, C, 10, 50.0)}
                if models is not None:
                    ways["network"] = models[th].cell_probs(x, R, C)
                for name, p in ways.items():
                    q = p[want]
                    t = tot.setdefault(name, [0.0, 0, 0.0, 0])
                    t[0] += float(-np.log(np.maximum(q[np.arange(q.shape[0]), s[want]], 1e-12)).sum())
                    t[1] += int((q.argmax(1) == s[want]).sum())
                    t[2] += float(((q @ costs - costs[s[want]]) ** 2).sum())
                    t[3] += int(want.sum())
        out[th] = {name: dict(log_loss=round(t[0] / t[3], 4), right=round(t[1] / t[3], 4),
                              slowdown_mse=round(t[2] / t[3], 4)) for name, t in tot.items()}
        out[th]["cells"] = tot["guess"][3]
    return out


def near_far(models: dict, split: str = "val", reach: int = 10, per_map: int = 6, seed: int = 7, terrain_dir=None) -> dict:
    """Log-loss on the partial maps' open cells he doesn't know, split by whether they lie within `reach` cells of
    ground he knows (near) or not (far): stage 4g's guess, its spread (10 cells, the guess as 50) and the network."""
    from scipy.ndimage import uniform_filter
    out = {}
    for th in THEMES:
        rng, tot = _rng(th, split, seed), {}
        for _, a, lp in _maps(th, split, terrain_dir):
            R, C = a["surface"].shape
            s, op = a["surface"].ravel().astype(int), a["obstacle"].ravel() == 0
            guess = guess_probs(lp, R * C)
            for _ in range(per_map):
                x, _, _, known, kp = partial_map(a["height"], a["surface"], a["obstacle"], lp, rng)
                size = 2 * reach + 1
                n = uniform_filter(known.reshape(R, C).astype(float), size=size, mode="constant").ravel() * size ** 2
                want = ~known & op
                ways = {"guess": guess, "spread 10": spread_probs(known, kp, guess, R, C, 10, 50.0),
                        "network": models[th].cell_probs(x, R, C)}
                for part, cells in (("near", want & (n > 0.5)), ("far", want & ~(n > 0.5))):
                    idx = np.nonzero(cells)[0]
                    for name, p in ways.items():
                        q = p[idx]
                        t = tot.setdefault((part, name), [0.0, 0])
                        t[0] += float(-np.log(np.maximum(q[np.arange(len(idx)), s[idx]], 1e-12)).sum())
                        t[1] += len(idx)
        out[th] = {part: {name: round(t[0] / max(t[1], 1), 4) for (pt, name), t in tot.items() if pt == part}
                   for part in ("near", "far")}
        out[th]["cells"] = {part: tot[(part, "guess")][1] for part in ("near", "far")}
    return out


def build(terrain_dir=None, path: Path = ASSET, log=print, by_heart: bool = True) -> dict:
    """Train the three networks, score them on the validation maps' partial maps, keep each one only where it beats
    the spread (both settings) on log-loss, save them and their card (with the first try's scores: the networks
    trained on the data set's own training maps, by_heart)."""
    models = {th: fit(th, log=log) for th in THEMES}
    val = scores(models, "val", terrain_dir=terrain_dir)
    heart = None
    if by_heart:
        if log:
            log("  and the first try, on the data set's own training maps:")
        old = {th: fit_by_heart(th, terrain_dir, log=log) for th in THEMES}
        heart = {th: {k: v for k, v in r.items() if k in ("guess", "network")}
                 for th, r in scores(old, "val", terrain_dir=terrain_dir).items()}
    for th, m in models.items():
        m.use_net = val[th]["network"]["log_loss"] < min(val[th]["spread 6"]["log_loss"],
                                                        val[th]["spread 10"]["log_loss"])
    save(models, path)
    c = dict(name="Stage 4h: filling in the ground he hasn't seen", widths=list(WIDTHS), step=STEP, floor=FLOOR,
             use_net={th: m.use_net for th, m in models.items()}, val=val,
             params={th: int(sum(W.size + b.size for W, b in m.layers.values())) for th, m in models.items()},
             trained=("3 partial maps on each of 2,000 freshly made training maps (seeds from 100,000 up, last digit 0-7), "
                      "4,000 steps of 16, Adam one-cycle 3e-3, seed 0"))
    if heart is not None:
        c["by_heart"] = heart
        c["by_heart_trained"] = ("16 partial maps on each of the data set's 120 training maps of a kind, 3,000 steps of 16, "
                                 "Adam one-cycle 3e-3, seed 0")
    path.with_suffix(".card.json").write_text(json.dumps(c, indent=1) + "\n")
    return c


def table(c: dict) -> str:
    rows = ["  map         way          log-loss   likeliest right   slowdown off (mean square)"]
    for th in THEMES:
        for name in ("guess", "spread 6", "spread 10", "network"):
            v = c["val"][th][name]
            used = " (used)" if name == "network" and c["use_net"][th] else ""
            rows.append(f"  {th:10}  {name:11}  {v['log_loss']:8.3f}   {100 * v['right']:14.1f}%   "
                        f"{v['slowdown_mse']:10.4f}{used}")
    return "\n".join(rows)
