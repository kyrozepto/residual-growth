"""Group transfer after 32 updates on the frozen A100 pilot model."""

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
    blocked = set(a0) | set(a1)
    panels = []
    for seed, size in [(941, 64), (971, 128)]:
        panels = []
        for i in np.random.default_rng(seed).permutation(len(pool_hosts)):
            if pool_hosts[i] not in blocked:
                panels.append(int(i))
                blocked.add(pool_hosts[i])
                if len(panels) == size:
                    break
        assert len(panels) == size
    reserved = set(pool_hosts[panels])
    ids = [
        int(i)
        for i in np.random.default_rng(972).permutation(len(pool_hosts))
        if pool_hosts[i] not in reserved
    ]
    assert len(ids) >= 2496
    return panels, [ids[j : j + 832] for j in (0, 832, 1664)]


def choices(prior, current):
    def rank(values):
        return 1 + np.argsort(np.argsort(values, kind="stable"))

    def top(values):
        return sorted(np.argsort(-values, kind="stable")[:32].tolist())

    return [list(range(32)), top(current), top(rank(current) * rank(prior - current))]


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
        draws = [
            [int(rng.integers(384)), int(rng.integers(128))]
            for _ in range(32 + 16 * ((len(ids) - 64) // 96))
        ]
        candidates = ids[64:]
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
        records = []
        for w in range(len(candidates) // 96):
            sl = slice(96 * w, 96 * w + 96)
            positions = choices(prior[sl], current[sl])
            for arm, indexes in enumerate(
                positions + (positions[:1] if w == 0 else [])
            ):
                for a, weights in zip(active, state["blocks"]):
                    a.branches.load_state_dict(weights)
                opt.load_state_dict(copy.deepcopy(state["opt"]))
                assert int(opt.state[active[0].branches[0].a]["step"]) == 32
                selected = [candidates[96 * w + j] for j in indexes]
                t = tick()
                train = [
                    step(selected[2 * j : 2 * j + 2], 32 + w * 16 + j)
                    for j in range(16)
                ]
                elapsed = tick() - t
                after = measure(model, panel)
                records.append(
                    dict(
                        window=w,
                        arm=arm,
                        selected=selected,
                        seconds=elapsed,
                        train=torch.stack(train).cpu().tolist(),
                        after=after.tolist(),
                    )
                )
                if arm == 3:
                    np.testing.assert_allclose(
                        after, records[0]["after"], atol=1e-6, rtol=0
                    )
            print(seed, w + 1, round(tick() - start, 1), flush=True)
        return dict(
            seed=seed,
            ids=ids,
            targets=targets,
            draws=draws,
            prior=prior.tolist(),
            current=current.tolist(),
            before=before.tolist(),
            records=records,
            prefix=torch.stack(history).cpu().tolist(),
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
    for seed, ids in zip((97, 98, 99), blocks):
        row = probe(model, sites, data, dest, seed, ids, targets)
        write_json(dest / f"{seed}.json", row)
        print(seed, "saved", round(row["seconds"], 2), flush=True)
