"""Paired rank controls. Requires a frozen model, projection sites and prepared tensors."""

import numpy as np
import torch

from scripts.common import (
    Adapters,
    LR,
    batch,
    evaluate,
    hash_file,
    loss,
    tick,
    write_json,
)

ARMS = ("fixed4", "fixed12", "growth")
SEEDS = (88, 89, 90)
SECONDS = 32.0


def schedule(seed):
    pool = np.random.default_rng([seed, 701]).permutation(8192)
    replay = np.random.default_rng([seed, 717])
    steps = []
    for i, window in enumerate(
        (pool[:64], pool[64:1088], pool[1088:2112], pool[2112:3136])
    ):
        ids = np.random.default_rng([seed, i, 812]).permutation(window)[:64]
        for j in range(0, 64, 2):
            steps.append(
                ids[j : j + 2].tolist()
                + [int(replay.integers(384)), int(replay.integers(128))]
            )
    return steps


def fit(model, sites, data, arm, seed, dest):
    torch.cuda.reset_peak_memory_stats()
    start = tick()
    draws = schedule(seed)
    active, ages, times, losses, results = [], [], [], [], {}
    try:
        for k, step in enumerate(draws):
            if k in (0, 32, 64):
                count = (
                    3 if arm == "fixed12" else 1 + (k // 32 if arm == "growth" else 0)
                )
                while len(active) < count:
                    a = Adapters(sites, [4] * len(sites), seed + 1000 * len(active))
                    active.append(a)
                    if len(active) == 1:
                        opt = torch.optim.AdamW(
                            a.branches.parameters(), lr=LR, weight_decay=0.0
                        )
                    else:
                        opt.add_param_group({"params": a.branches.parameters()})
                ages.append(
                    [
                        int(opt.state.get(a.branches[0].a, {}).get("step", 0))
                        for a in active
                    ]
                )
            opt.zero_grad(set_to_none=True)
            x = loss(model, batch(data, step, k)).mean()
            x.backward()
            opt.step()
            losses.append(x.detach())
            now = tick()
            times.append(now - start)
            horizons = []
            if times[-1] >= SECONDS and "timed" not in results:
                horizons.append("timed")
            if k == 95:
                horizons.append("fixed")
            for h in horizons:
                m = evaluate(model, data, k + 1)
                path = dest / f"{seed}-{arm}-{h}.pt"
                torch.save([a.branches.state_dict() for a in active], path)
                results[h] = dict(measure=m, sha256=hash_file(path), seconds=times[-1])
            if len(results) == 2:
                break
            if horizons:
                start += tick() - now
        assert len(results) == 2
        return dict(
            seed=seed,
            arm=arm,
            schedule=draws[: len(times)],
            times=times,
            ages=ages,
            losses=torch.stack(losses).cpu().tolist(),
            peak=torch.cuda.max_memory_allocated(),
            results=results,
        )
    finally:
        for a in active:
            a.close()


def run(model, sites, data, dest):
    for i, seed in enumerate(SEEDS):
        for arm in ARMS[i:] + ARMS[:i]:
            row = fit(model, sites, data, arm, seed, dest)
            name = f"{seed}-{arm}"
            write_json(dest / (name + ".json"), row)
            print(
                name,
                "saved",
                round(row["times"][95], 2),
                row["results"]["timed"]["measure"]["steps"],
                flush=True,
            )
