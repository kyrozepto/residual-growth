import numpy as np
from scripts.analysis import paired, metrics


def test_paired_constant_loss_difference():
    result = paired(np.full((3, 128), -0.01), np.arange(128))
    np.testing.assert_allclose(result["interval"], 100 * (1 - np.exp(-0.01)))


def test_target_halves_agree():
    rng = np.random.default_rng(94)
    scores = rng.normal(size=(3, 96, 3))
    transfer = np.repeat(scores[:, :, :1], 64, axis=-1)
    values = metrics(scores, transfer)
    np.testing.assert_allclose(values[:, [0, 4]], 1)
