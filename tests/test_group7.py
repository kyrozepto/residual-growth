import runpy
import numpy as np
import torch
from scripts import a100_group as t


def test_restore(tmp_path, monkeypatch):
    monkeypatch.setattr(t, "tick", lambda: 0.0)
    torch.manual_seed(91)
    model = runpy.run_path("tests/test_boost_composition.py")["Tiny"]().requires_grad_(
        False
    )
    data = {
        k: torch.randint(16, (n, 9))
        for k, n in dict(pool=8192, anchor0=128, anchor1=128, replay=384).items()
    }
    targets, blocks = t.design(np.arange(8192), [1], [2])
    assert len(set(targets + sum(blocks, []))) == 128 + 3 * 832
    row = t.probe(
        model, [(model.q, model.v)], data, tmp_path, 97, blocks[0][:160], targets[:8]
    )
    r = row["records"]
    assert len(r) == 4 and r[0]["after"] == r[3]["after"]
    assert r[0]["selected"] != r[1]["selected"] and r[0]["after"] != r[1]["after"]
    assert all(len(set(x["selected"])) == 32 and len(x["train"]) == 16 for x in r)
    assert not model.q._forward_hooks
