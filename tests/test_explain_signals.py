"""The test that decides whether a signal is made of the transits of another one."""
import numpy as np

from explain_signals import _near, gone, left_over


def test_half_the_period_is_gone_without_the_known_transits_and_another_planet_is_not():
    t = np.arange(0, 100, 10 / 1440)
    noise = np.random.default_rng(0).normal(0, 2e-4, len(t))
    known = _near(t, 10.0, 3.0, 0.06)
    y = 1 + noise - 1e-3 * known
    binned = t, y, np.full(len(t), 2e-4)
    cut = _near(t, 10.0, 3.0, 0.12)
    assert gone(left_over(binned, (5.0, 3.0, 0.12), cut))
    y -= 1e-3 * _near(t, 7.3, 1.0, 0.06)
    assert not gone(left_over(binned, (7.3, 1.0, 0.12), cut))
    assert _near(t, np.nan, 50.0, 0.06).sum() < 20  # without a period there is a single transit
