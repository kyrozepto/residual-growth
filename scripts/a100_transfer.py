"""Controlled substitution after 32 updates on the frozen A100 pilot model."""

import copy
from pathlib import Path
import numpy as np
import torch
from scripts.common import (
    Adapters,
    LR,
    batch,
    hash_file,
    loss,
    measure,
    tick,
    write_json,
)


def design(pool_hosts, a0, a1):
    order = np.random.default_rng(941).permutation(len(pool_hosts))
    blocked = set(a0) | set(a1)
    targets = []
    for i in order:
        if pool_hosts[i] not in blocked:
            targets.append(int(i))
            blocked.add(pool_hosts[i])
            if len(targets) == 64:
                break
    assert len(targets) == 64
    reserved = set(pool_hosts[targets])
    ids = [int(i) for i in order if pool_hosts[i] not in reserved]
    return targets, [ids[j : j + 161] for j in (0, 161, 322)]


def probe(model, sites, data, dest, seed, ids, targets):
    start = tick()
    active = []
    try:
        for i in range(3):
            active.append(Adapters(sites, [4] * len(sites), seed + 1000 * i))
        opt = torch.optim.AdamW(
            [dict(params=a.branches.parameters()) for a in active],
            lr=LR,
            weight_decay=0.0,
        )
        rng = np.random.default_rng([seed, 717])
        draws = [[int(rng.integers(384)), int(rng.integers(128))] for _ in range(33)]
        candidates = ids[65:]
        panel = data["pool"][targets]

        def step(pair, k):
            opt.zero_grad(set_to_none=True)
            x = loss(model, batch(data, pair + draws[k], k)).mean()
            x.backward()
            opt.step()
            return x.detach()

        prior = measure(model, data["pool"][candidates])
        history = [step(ids[2 * k : 2 * k + 2], k) for k in range(32)]
        current = measure(model, data["pool"][candidates])
        before = measure(model, panel)
        state = copy.deepcopy(
            dict(blocks=[a.branches.state_dict() for a in active], opt=opt.state_dict())
        )
        path = dest / f"{seed}.pt"
        torch.save(state, path)
        after, train = [], []
        for j, candidate in enumerate(candidates + candidates[:1]):
            for a, weights in zip(active, state["blocks"]):
                a.branches.load_state_dict(weights)
            opt.load_state_dict(copy.deepcopy(state["opt"]))
            assert int(opt.state[active[0].branches[0].a]["step"]) == 32
            train.append(step([candidate, ids[64]], 32))
            after.append(measure(model, panel))
            if (j + 1) % 24 == 0:
                print(seed, j + 1, round(tick() - start, 1), flush=True)
        np.testing.assert_allclose(after[0], after[-1], atol=1e-6, rtol=0)
        return dict(
            seed=seed,
            ids=ids,
            targets=targets,
            draws=draws,
            prior=prior.tolist(),
            current=current.tolist(),
            before=before.tolist(),
            after=np.asarray(after).tolist(),
            prefix=torch.stack(history).cpu().tolist(),
            train=torch.stack(train).cpu().tolist(),
            seconds=tick() - start,
            checkpoint=hash_file(path),
        )
    finally:
        for a in active:
            a.close()


def run(model, sites, data, dest):
    with np.load(Path(dest).parent / "pilot.npz") as z:
        targets, blocks = design(
            z["pool_source"], z["anchor0_source"], z["anchor1_source"]
        )
    for seed, ids in zip((94, 95, 96), blocks):
        row = probe(model, sites, data, dest, seed, ids, targets)
        write_json(dest / f"{seed}.json", row)
        print(seed, "saved", round(row["seconds"], 2), flush=True)
