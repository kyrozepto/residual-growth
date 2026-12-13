import runpy
import torch
import numpy as np
from scripts import a100_selection as g


def test_control(tmp_path, monkeypatch):
    model = runpy.run_path("tests/test_boost_composition.py")["Tiny"]().requires_grad_(
        False
    )
    data = {
        k: torch.randint(16, (n, 9))
        for k, n in dict(
            pool=8192, anchor0=128, anchor1=128, replay=384, panel=8, retention=8
        ).items()
    }
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    for seconds in (84, 99):
        monkeypatch.setattr(g, "SECONDS", seconds)
        clock = iter(range(1000))
        monkeypatch.setattr(g, "tick", lambda: next(clock))
        rows = {
            a: g.fit(model, [(model.q, model.v)], data, a, 91, tmp_path) for a in g.ARMS
        }
        for arm, row in rows.items():
            assert row["results"]["fixed"]["measure"]["steps"] == 96
            assert row["results"]["timed"]["seconds"] == seconds
            assert row["schedule"][:32] == rows["shuffle"]["schedule"][:32]
            np.testing.assert_array_equal(
                row["losses"][:32], rows["shuffle"]["losses"][:32]
            )
            ids = [i for step in row["schedule"] for i in step[:2]]
            assert len(ids) == len(set(ids))
        assert rows["high"]["info"]["current"] == rows["residual"]["info"]["current"]
        assert rows["high"]["schedule"] != rows["residual"]["schedule"]
        assert not model.q._forward_hooks
