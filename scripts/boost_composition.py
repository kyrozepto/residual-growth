"""Qwen2.5-0.5B composition and selection experiments."""

import math
from time import perf_counter

import numpy as np
import torch

from scripts.common import Adapters, LR, batch, loss

ARMS = dict(
    A=("continuous", "selected", "merge", "boost", "wide"),
    B=("merge", "additive", "joint", "weighted", "average"),
)
SEEDS = dict(A=(78, 79, 80), B=(75, 76, 77))


def weights(sites):
    return [p.weight for pair in sites for p in pair]


@torch.no_grad()
def install(sites, base, delta=None, scale=1.0):
    for j, (w, b) in enumerate(zip(weights(sites), base)):
        w.copy_(b if delta is None else b.float() + scale * delta[j])


@torch.no_grad()
def dense(adapter):
    return [b.b @ b.a for b in adapter.branches]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def loss_bands(scores, source_strata):
    bands = np.empty(len(scores), dtype=np.int64)
    for key in np.unique(source_strata):
        indices = np.flatnonzero(source_strata == key)
        for band, part in enumerate(
            np.array_split(indices[np.argsort(scores[indices], kind="stable")], 3)
        ):
            bands[part] = band
    return bands


def draw(rng, strata, members, scores, used):
    pool = rng.integers(len(strata), size=2)
    explore, positions = rng.random(2), rng.random(2)
    chosen = []
    for i, idx in enumerate(pool):
        key = strata[idx]
        group = members[key]
        if used is not None:
            if used[group].all():
                used[group] = False
            group = group[~used[group]]
        if scores is not None and explore[i] >= 0.25:
            order = np.argsort(-scores[group], kind="stable")
            group = group[order[: math.ceil(len(group) / 3)]]
        elif used is None:
            chosen.append(int(idx))
            continue
        selected = int(group[int(positions[i] * len(group))])
        chosen.append(selected)
        if used is not None:
            used[selected] = True
    return chosen + [int(rng.integers(384)), int(rng.integers(128))]


def gradients(model, adapters, ids):
    """Exact per-row gradients for the B factors at zero B. A gradients vanish."""
    branches = adapters.branches
    branches.zero_grad(set_to_none=True)
    handles = []
    parts = {}

    def capture(j, branch):
        def hook(layer, inputs, output):
            x = torch.nn.functional.linear(
                inputs[1][0].detach().float(), branch.a.detach()
            )

            def save(g):
                parts[j] = torch.bmm(g.float().transpose(1, 2), x).flatten(1)

            output.register_hook(save)

        return hook

    try:
        for j, b in enumerate(branches):
            handles.append(b.register_forward_hook(capture(j, b)))
        losses = loss(model, ids) * 127
        losses.sum().backward()
        g = torch.cat([parts[j] for j in range(len(branches))], 1)
        return losses.detach(), g
    finally:
        for h in handles:
            h.remove()


def score(model, adapters, data, arrays):
    anchors = torch.cat([data["anchor0"], data["anchor1"]])
    ref = sum(gradients(model, adapters, x)[1].sum(0) for x in anchors.split(8)) / len(
        anchors
    )
    values, raw = [], []
    for x in data["pool"].split(8):
        nll, g = gradients(model, adapters, x)
        raw.append(nll)
        values.append(((LR * g / (g.abs() + 1e-8)) * ref).sum(1))
    scores = torch.cat(values).cpu().numpy()
    nll = torch.cat(raw).cpu().numpy()
    assert np.isfinite(scores).all() and scores.std() > 0
    source = arrays["pool_source"]
    counts = dict(zip(*np.unique(source, return_counts=True)))
    keys = np.array(
        [
            f"{s if counts[s] >= 24 else 'other-sources'}|{t}"
            for s, t in zip(source, arrays["pool_topic"])
        ]
    )
    strata = np.array([f"{k}|{v}" for k, v in zip(keys, loss_bands(nll, keys))])
    return scores, strata, nll


def schedule(seed, arm, scores=None, strata=None):
    rng = np.random.default_rng([seed, 717])
    pool = np.random.default_rng([seed, 701])
    epoch = []
    if strata is None:
        strata = np.zeros(1536, int)
    groups = {k: np.flatnonzero(strata == k) for k in np.unique(strata)}
    used = np.zeros(1536, bool) if scores is not None else None
    while True:
        step = draw(rng, strata, groups, scores, used)
        if arm == "shuffle":
            if not epoch:
                epoch = pool.permutation(1536).tolist()
            step[:2] = [epoch.pop(), epoch.pop()]
        yield step


@torch.no_grad()
def evaluate(model, data, steps):
    def rows(role):
        return (
            torch.cat([loss(model, x) for x in data[role].split(8)])
            .cpu()
            .double()
            .numpy()
        )

    return dict(
        steps=steps,
        validation=rows("panel").tolist(),
        general=float(rows("retention").mean()),
    )


def run(model, sites, base, data, arrays, seed, arm, device):
    active, rounds, steps = [], [], []
    opt = total = None
    stream = schedule(seed, "shuffle")
    rng = np.random.default_rng([seed, 717])
    used = np.zeros(1536, bool)
    sequential = arm in ("merge", "boost", "weighted", "average")

    def add(i):
        adapter = Adapters(sites, [4] * 8, seed + 1000 * i)
        active.append(adapter)
        return adapter

    try:
        for r in range(3):
            if arm == "average":
                install(sites, base)
            sync(device)
            start = perf_counter()
            rec = dict(scoring=0.0)
            if arm in ("selected", "boost"):
                for a in active:
                    a.branches.requires_grad_(False)
                probe = Adapters(sites, [4] * 8, seed)
                try:
                    scores, st, nll = score(model, probe, data, arrays)
                finally:
                    probe.close()
                for a in active:
                    a.branches.requires_grad_(True)
                groups = {k: np.flatnonzero(st == k) for k in np.unique(st)}
                sync(device)
                rec.update(
                    scoring=perf_counter() - start,
                    scores=scores.tolist(),
                    strata=st.tolist(),
                    nll=nll.tolist(),
                )
            if r == 0 or sequential or arm == "additive":
                if arm == "additive":
                    for old in active:
                        old.branches.requires_grad_(False)
                add(r)
                if arm == "wide":
                    add(1)
                    add(2)
                opt = torch.optim.AdamW(
                    [
                        p
                        for a in active
                        for p in a.branches.parameters()
                        if p.requires_grad
                    ],
                    lr=LR,
                    weight_decay=0.0,
                )
            elif arm == "joint":
                opt.add_param_group({"params": add(r).branches.parameters()})
            rec["trainable"] = sum(
                p.numel()
                for a in active
                for p in a.branches.parameters()
                if p.requires_grad
            )
            for _ in range(96):
                step = (
                    draw(rng, st, groups, scores, used)
                    if arm in ("selected", "boost")
                    else next(stream)
                )
                opt.zero_grad(set_to_none=True)
                loss(model, batch(data, step, len(steps))).mean().backward()
                opt.step()
                steps.append(step)
            sync(device)
            rec["seconds"] = perf_counter() - start
            if sequential:
                if arm in ("merge", "boost"):
                    rec["before"] = evaluate(model, data, len(steps))
                sync(device)
                t = perf_counter()
                adapter = active.pop()
                delta = dense(adapter)
                adapter.close()
                if arm == "average":
                    total = (
                        delta
                        if total is None
                        else [x + y for x, y in zip(total, delta)]
                    )
                    install(sites, base, total, 1 / (r + 1))
                else:
                    install(
                        sites, weights(sites), delta, 0.5 if arm == "weighted" else 1.0
                    )
                sync(device)
                rec["seconds"] += perf_counter() - t
            rec["after"] = evaluate(model, data, len(steps))
            rounds.append(rec)
            print(seed, arm, r + 1, round(rec["seconds"], 2), flush=True)
        return dict(seed=seed, arm=arm, schedule=steps, rounds=rounds)
    finally:
        for a in active:
            a.close()
        install(sites, base)
        assert all(torch.equal(x, y) for x, y in zip(weights(sites), base))
