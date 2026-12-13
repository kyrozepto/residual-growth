"""Fixed-rank selection. Requires a frozen model, projection sites and prepared tensors."""

import numpy as np
import torch

from scripts.common import (
    Adapters,
    LR,
    batch,
    evaluate,
    hash_file,
    loss,
    measure,
    tick,
    write_json,
)

ARMS = ("shuffle", "high", "residual")
SEEDS = (91, 92, 93)
SECONDS = 48.0


def choose(seed, candidates, scores):
    remaining = np.ones(len(candidates), dtype=bool)
    order = None if scores is None else np.argsort(-scores, kind="stable")
    selected = []
    for explore, pos in np.random.default_rng([seed, 812]).random((128, 2)):
        options = np.flatnonzero(remaining)
        if order is not None and explore >= 0.25:
            options = order[remaining[order]][: (len(options) + 2) // 3]
        j = options[int(pos * len(options))]
        remaining[j] = False
        selected.append(candidates[j])
    return selected


def rank(x):
    return 1 + np.argsort(np.argsort(x, kind="stable"))


def fit(model, sites, data, arm, seed, dest):
    torch.cuda.reset_peak_memory_stats()
    start = tick()
    pool = np.random.default_rng([seed, 701]).permutation(8192)
    candidates = pool[64:256]
    ids = pool[:64].tolist()
    stream = np.random.default_rng([seed, 717])
    draws, active, times, losses, results, info = [], [], [], [], {}, {}
    scoring = 0.0
    try:
        for i in range(3):
            active.append(Adapters(sites, [4] * len(sites), seed + 1000 * i))
        opt = torch.optim.AdamW(
            [dict(params=a.branches.parameters()) for a in active],
            lr=LR,
            weight_decay=0.0,
        )
        if arm == "residual":
            t = tick()
            prior = measure(model, data["pool"][candidates])
            info["prior"] = prior.tolist()
            scoring += tick() - t
        for k in range(160):
            if k == 32:
                t = tick()
                scores = None
                if arm != "shuffle":
                    current = measure(model, data["pool"][candidates])
                    info["current"] = current.tolist()
                    scores = (
                        current
                        if arm == "high"
                        else rank(current) * rank(prior - current)
                    )
                    info["scores"] = scores.tolist()
                ids.extend(choose(seed, candidates, scores))
                ids.extend(pool[256:384])
                scoring += tick() - t
            step = [int(x) for x in ids[2 * k : 2 * k + 2]] + [
                int(stream.integers(384)),
                int(stream.integers(128)),
            ]
            draws.append(step)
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
            scoring=scoring,
            info=info,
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
