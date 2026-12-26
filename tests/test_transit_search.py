"""The transit search on synthetic two-sector stars."""
import numpy as np
import pandas as pd

from detection.evaluate_search import _transit, expected_snr
from detection.transit_search import MIN_SNR, search_lightcurve

NOISE = 1e-3


def _star(*planets, second_sector=1060.0, width=0.1):
    rng = np.random.default_rng(0)
    parts = []
    for sector, start in ((1, 1000.0), (2, second_sector)):
        time = start + np.arange(0, 26, 2 / 1440)
        time = time[np.abs(time - start - 13) > 0.6]  # mid-sector downlink gap
        flux = 1 + rng.normal(0, NOISE, time.size)
        for period, t0, depth in planets:
            flux[np.abs((time - t0 + period / 2) % period - period / 2) < width / 2] -= depth
        parts.append(pd.DataFrame({"SECTOR": sector, "TIME": time, "DETRENDED_FLUX": flux}))
    return pd.concat(parts, ignore_index=True)


def test_finds_both_planets_highest_snr_first():
    signals = search_lightcurve(_star((3.2, 1001.3, 0.003), (7.9, 1003.3, 0.002)))
    assert np.allclose(signals.period, [3.2, 7.9], rtol=1e-3), signals
    assert np.allclose(signals.depth, [0.003, 0.002], rtol=0.2), signals
    assert (signals.snr > MIN_SNR).all() and signals.snr.is_monotonic_decreasing
    assert not signals.repeat.any()


def test_short_transit_stays_aligned_over_years():
    # five years apart: the coarse period grid alone smears a transit this short
    for period in (3.69, 5.12, 6.17):
        signal = search_lightcurve(_star((period, 1001.3, 0.005), second_sector=2830.0, width=0.0575)).iloc[0]
        drift = abs(signal.period - period) * 1830 / period
        assert drift < 0.15 * 0.0575, (period, drift)
        assert abs(signal.depth / 0.005 - 1) < 0.1, (period, signal.depth)


def test_secondary_eclipse_is_marked():
    signals = search_lightcurve(_star((3.2, 1001.3, 0.02), (3.2, 1002.9, 0.003)))
    assert signals.repeat.tolist() == [False, True], signals


def test_noise_and_a_single_dip_are_not_detections():
    assert search_lightcurve(_star()).snr.max() < MIN_SNR
    assert search_lightcurve(_star((1000.0, 1005.0, 0.02))).snr.max() < MIN_SNR


def test_expected_snr_matches_white_noise():
    star, period, t0, duration, depth = _star(), 3.2, 1001.3, 0.1, 0.002
    points = (np.abs((star.TIME - t0 + period / 2) % period - period / 2) < duration / 2).sum()
    snr, transits = expected_snr(star, period, t0, duration, lambda t: depth * _transit(t, period, t0, duration, 0.0))
    assert transits == 16
    # 0.912: mean depth of a central transit over its deepest point, for limb darkening 0.3 and 0.25
    assert abs(snr / (0.912 * depth / NOISE * np.sqrt(points)) - 1) < 0.05, snr


def test_too_little_data_gives_an_empty_table():
    star = _star()
    assert search_lightcurve(star.iloc[:300]).empty
    assert search_lightcurve(star.iloc[:0]).empty
