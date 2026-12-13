import runpy
import torch
import numpy as np
from scripts import a100_growth as g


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
            a: g.fit(model, [(model.q, model.v)], data, a, 88, tmp_path) for a in g.ARMS
        }
        assert rows["growth"]["ages"][-1] == [64, 32, 0]
        assert rows["fixed12"]["ages"][-1] == [64] * 3
        np.testing.assert_array_equal(
            rows["growth"]["losses"][:32], rows["fixed4"]["losses"][:32]
        )
        for row in rows.values():
            assert row["results"]["fixed"]["seconds"] == 96
            assert row["results"]["timed"]["measure"]["steps"] == seconds
            assert row["schedule"] == rows["growth"]["schedule"]
        assert not model.q._forward_hooks
