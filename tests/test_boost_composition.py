from types import SimpleNamespace
import torch
from torch import nn
from scripts.boost_composition import ARMS, run, weights, install


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(16, 8)
        self.q = nn.Linear(8, 8)
        self.v = nn.Linear(8, 4)
        self.head = nn.Linear(4, 16)

    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(logits=self.head(self.v(self.q(self.emb(input_ids)))))


def test_all_paths():
    torch.manual_seed(111)
    model = Tiny().requires_grad_(False)
    sites = [(model.q, model.v)]
    base = [x.clone() for x in weights(sites)]
    data = {
        k: torch.randint(16, (n, 10))
        for k, n in dict(
            pool=1536, anchor0=128, anchor1=128, replay=384, panel=8, retention=8
        ).items()
    }
    arrays = dict(pool_source=["x"] * 1536, pool_topic=["y"] * 1536)
    rows = {}
    for arm in sorted(set(ARMS["A"] + ARMS["B"])):
        rows[arm] = run(model, sites, base, data, arrays, 78, arm, torch.device("cpu"))
        assert not model.q._forward_hooks and not model.v._forward_hooks
        assert all(torch.equal(x, y) for x, y in zip(base, weights(sites)))
    for arm, row in rows.items():
        assert [x[2:] for x in row["schedule"]] == [
            x[2:] for x in rows["merge"]["schedule"]
        ]
        assert len(row["schedule"]) == 288
        if arm in ("joint", "additive", "continuous"):
            assert row["rounds"][0]["after"] == rows["merge"]["rounds"][0]["before"]
    assert rows["boost"]["schedule"][:96] == rows["selected"]["schedule"][:96]
    assert rows["merge"]["rounds"][0]["after"] == rows["average"]["rounds"][0]["after"]
    assert rows["boost"]["rounds"][0]["scores"] != rows["boost"]["rounds"][1]["scores"]


def test_dense_merge():
    m = Tiny().requires_grad_(False)
    sites = [(m.q, m.v)]
    base = [x.clone() for x in weights(sites)]
    d = [torch.ones_like(x) for x in base]
    install(sites, weights(sites), d, 0.5)
    for x, y in zip(weights(sites), base):
        torch.testing.assert_close(x, y + 0.5)
