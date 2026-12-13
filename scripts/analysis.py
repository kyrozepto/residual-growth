"""Host-paired PPL bootstrap and one-step transfer statistics."""

import numpy as np
from scipy.stats import rankdata

NAMES = [
    "progress",
    "current",
    "product",
    "partial",
    "split",
    "top_progress",
    "top_current",
    "top_product",
]


def paired(diff, hosts):
    rng = np.random.default_rng(901)
    _, idx = np.unique(hosts, return_inverse=True)
    count = idx.max() + 1
    weights = rng.multinomial(count, np.full(count, 1 / count), size=2000)[:, idx]
    samples = diff[rng.integers(3, size=(2000, 3))].mean(1)
    gains = -100 * np.expm1((samples * weights).sum(1) / weights.sum(1))
    return dict(
        gain=-100 * np.expm1(diff.mean()),
        interval=np.percentile(gains, [2.5, 97.5]).tolist(),
        seeds=(-100 * np.expm1(diff.mean(1))).tolist(),
    )


def unit(x):
    x = rankdata(x, axis=-1)
    x -= x.mean(-1, keepdims=True)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def dot(x, y):
    return (x * y).sum(-1)


def metrics(x, y):
    gain = y.mean(-1)
    a, b, c = (unit(x[..., j]) for j in range(3))
    g = unit(gain)
    ag, bg, ab = dot(a, g), dot(b, g), dot(a, b)
    partial = (ag - ab * bg) / np.sqrt((1 - ab**2) * (1 - bg**2))
    split = dot(unit(y[..., :32].mean(-1)), unit(y[..., 32:].mean(-1)))
    top = []
    for j in range(3):
        order = np.argsort(-x[..., j], kind="stable")[..., :32]
        top.append(np.take_along_axis(gain, order, axis=-1).mean(-1) - gain.mean(-1))
    return np.stack([ag, bg, dot(c, g), partial, split, *top], axis=-1)


def analyze(x, y):
    rng = np.random.default_rng(944)
    obs = metrics(x, y)
    draws = []
    for _ in range(40):
        seeds = rng.integers(3, size=(50, 3, 1))
        candidates = rng.integers(96, size=(50, 3, 96))
        # Keep target halves disjoint. All sampled seeds share each host resample.
        hosts = np.concatenate(
            [rng.integers(32, size=(50, 32)) + i for i in (0, 32)], axis=1
        )
        sample = y[seeds[..., None], candidates[..., None], hosts[:, None, None, :]]
        draws.append(metrics(x[seeds, candidates], sample).mean(1))
    ci = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
    report = {
        name: dict(
            seeds=obs[:, i].tolist(), mean=obs[:, i].mean(), interval=ci[:, i].tolist()
        )
        for i, name in enumerate(NAMES)
    }
    report["progress_pass"] = bool(
        obs[:, 0].min() > 0 and ci[0, 0] > 0 and obs[:, 5].min() > 0
    )
    report["poor_reliability"] = bool(np.median(obs[:, 4]) < 0.3)
    return report
