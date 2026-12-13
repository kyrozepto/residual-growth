import runpy
import numpy as np
import torch
from scripts import a100_transfer as t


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
    assert len(set(targets + sum(blocks, []))) == 64 + 3 * 161
    row = t.probe(
        model, [(model.q, model.v)], data, tmp_path, 94, blocks[0][:73], targets[:8]
    )
    assert row["after"][0] == row["after"][-1]
    assert row["after"][0] != row["after"][1]
    assert not model.q._forward_hooks
