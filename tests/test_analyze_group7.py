import numpy as np

from scripts.analyze_group7 import analyze


def test_group_contrasts_and_replication_gate():
    # Shared window effects should cancel, including in paired resamples.
    rng = np.random.default_rng(8)
    g = np.zeros((3, 8, 3, 128))
    g += rng.normal(size=(3, 8, 1, 128))
    effect = rng.uniform(0.001, 0.002, size=(3, 8, 1))
    g[:, :, 1] += effect
    g[:, :, 2] += 2 * effect
    g[:, :, 2, 64:] += 0.0001
    report = analyze(g)
    assert report["replicate"]
    for arm, multiplier in (("random", 2), ("high", 1)):
        expected = multiplier * effect.mean(1) + [0, 0.0001]
        np.testing.assert_allclose(report[arm]["seed_panel_gain"], expected)
        np.testing.assert_allclose(
            report[arm]["seed_panel_ppl_pct"], 100 * (1 - np.exp(-expected))
        )
        assert report[arm]["interval"][0] > 0

    # Beating random alone is insufficient.
    swapped = analyze(g[:, :, [0, 2, 1]])
    assert swapped["random"]["interval"][0] > 0
    assert swapped["high"]["interval"][1] < 0
    assert not swapped["replicate"]
