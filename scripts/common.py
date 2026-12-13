"""Shared low-rank layers, loss, timing and output helpers."""

import hashlib
import json
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

LR = 1e-4


class Branch(nn.Module):
    def __init__(self, layer, rank, seed):
        super().__init__()
        gen = torch.Generator(device=layer.weight.device).manual_seed(seed)
        init = torch.randn(
            6, layer.in_features, device=layer.weight.device, generator=gen
        )
        self.a = nn.Parameter(init[:rank].clone() / layer.in_features**0.5)
        self.b = nn.Parameter(
            torch.zeros(layer.out_features, rank, device=layer.weight.device)
        )

    def forward(self, module, inputs, output):
        delta = F.linear(F.linear(inputs[0].float(), self.a), self.b)
        return output + delta.to(output.dtype)


class Adapters:
    def __init__(self, sites, allocation, seed):
        self.branches = nn.ModuleList()
        self.handles = []
        for i, projections in enumerate(sites):
            for j, layer in enumerate(projections):
                branch = Branch(layer, allocation[i], seed * 100 + 2 * i + j)
                self.branches.append(branch)
                self.handles.append(layer.register_forward_hook(branch))

    def close(self):
        for handle in self.handles:
            handle.remove()


def loss(model, ids):
    logits = model(input_ids=ids[:, :-1], use_cache=False).logits.float()
    return (
        F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].reshape(-1), reduction="none")
        .reshape(len(ids), -1)
        .mean(1)
    )


def batch(data, step, k):
    return torch.cat(
        (
            data["pool"][step[:2]],
            data["replay"][step[2:3]],
            data[f"anchor{k % 2}"][step[3:]],
        )
    )


@torch.no_grad()
def evaluate(model, data, steps):
    def rows(role):
        return (
            torch.cat([loss(model, x) for x in data[role].split(4)])
            .cpu()
            .double()
            .numpy()
        )

    return dict(
        steps=steps,
        validation=rows("panel").tolist(),
        general=float(rows("retention").mean()),
    )


def tick():
    torch.cuda.synchronize()
    return perf_counter()


@torch.no_grad()
def measure(model, tokens):
    return torch.cat([loss(model, x) for x in tokens.split(4)]).cpu().double().numpy()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def hash_file(path):
    with path.open("rb") as stream:
        return (
            hashlib.file_digest(stream, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else digest(stream.read())
        )


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
