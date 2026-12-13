"""Proposed group probe. Inputs are gains by seed, window, arm and target."""

import numpy as np
from scipy.stats import spearmanr

ARMS = ["random", "high", "residual"]


def analyze(g):
    panels = g.reshape(3, 8, 3, 2, 64).mean(-1)
    centered = panels - panels.mean(2, keepdims=True)

    def rho(pair):
        return float(spearmanr(*pair.reshape(-1, 2).T).statistic)

    agreement = [rho(c) for c in centered]
    out = dict(
        agreement=agreement, contrast_agreement=[rho(p[:, 2] - p[:, 0]) for p in panels]
    )
    ok = np.median(agreement) >= 0.3
    diffs = g[:, :, 2:] - g[:, :, :2]
    rng = np.random.default_rng(997)
    boot = []
    for _ in range(2000):
        seeds = rng.integers(3, size=(3, 1))
        windows = rng.integers(8, size=(3, 8))
        hosts = np.r_[rng.integers(64, size=64), 64 + rng.integers(64, size=64)]
        boot.append(diffs[seeds, windows].mean((0, 1))[:, hosts].mean(-1))
    for j, arm in enumerate(ARMS[:2]):
        d = diffs[:, :, j]
        ci = np.percentile(np.array(boot)[:, j], [2.5, 97.5])
        by_seed = d.mean((1, 2))
        by_panel = d.reshape(3, 8, 2, 64).mean((0, 1, 3))
        by_seed_panel = d.reshape(3, 8, 2, 64).mean((1, 3))
        out[arm] = dict(
            gain=d.mean(),
            seeds=by_seed.tolist(),
            panels=by_panel.tolist(),
            interval=ci.tolist(),
            seed_panel_gain=by_seed_panel.tolist(),
            seed_panel_ppl_pct=(-100 * np.expm1(-by_seed_panel)).tolist(),
            seed_ppl_pct=(-100 * np.expm1(-by_seed)).tolist(),
            panel_ppl_pct=(-100 * np.expm1(-by_panel)).tolist(),
            ppl_pct=-100 * np.expm1(-d.mean()),
            ppl_interval=(-100 * np.expm1(-ci)).tolist(),
            wins=int((d.mean(-1) > 0).sum()),
        )
        ok &= min(by_seed) > 0 and min(by_panel) > 0 and ci[0] > 0
    out["replicate"] = bool(ok)
    out["mean_gain"] = dict(zip(ARMS, g.mean((0, 1, 3)).tolist()))
    return out
