"""The vetting features on synthetic two-sector stars: a planet, and binaries that differ in one way each."""
import numpy as np
import pandas as pd
import pytest

from features.transit_features import light_curve_features, locate
from fitting.transit_fit import in_transit

PERIOD, T0, DURATION, DEPTH = 2.3, 1001.1, 0.12, 0.01


def _star(even=1.0, second=0.0, missing=0, v_shaped=False, source=None, sectors=2, bump=0.0):
    """even: depth of every other transit. source: pixels from the light centre to the star that dips."""
    rng = np.random.default_rng(0)
    parts = []
    for sector in range(sectors):
        time = 1000 + 60 * sector + np.arange(0, 26, 2 / 1440)
        time = time[np.abs(time - time[0] - 13) > 0.6]
        cycle = np.round((time - T0) / PERIOD)
        x = np.abs(time - T0 - cycle * PERIOD) / (DURATION / 2)
        dip = DEPTH * (np.clip(1 - x, 0, 1) if v_shaped else (x < 1) * 1.0) * np.where(cycle % 2 == 0, even, 1.0)
        if missing:
            dip[cycle % missing == 0] = 0
        phase = (time - T0) % PERIOD
        eclipse = second * (np.abs(phase - 0.4 * PERIOD) < DURATION / 2)
        glitch = bump * (np.abs(time - T0 - 1.3) < DURATION / 2)
        flux = (1 - dip - eclipse - glitch) * (1 + 0.004 * np.sin(2 * np.pi * time / 7)) + rng.normal(0, 1e-3, time.size)
        drift = 0.01 * (time - time[0]) / 26
        move = 0 if source is None else -source * dip
        parts.append(pd.DataFrame({
            "SECTOR": sector, "TIME": time, "FLUX": flux,
            "MOM_CENTR1": 100 + drift + move * np.cos(sector) + rng.normal(0, 1e-3, time.size),
            "MOM_CENTR2": 200 - drift + move * np.sin(sector) + rng.normal(0, 1e-3, time.size)}))
    return pd.concat(parts, ignore_index=True)


def _features(crowdsap=1.0, **options):
    return light_curve_features(_star(**options), (PERIOD, T0, DURATION), crowdsap)


def test_a_planet_shows_no_sign_of_a_binary():
    planet = _features()
    assert planet["odd_even"] == planet["missing_dips"] == 0
    assert planet["secondary"] < 0.03
    assert planet["centroid_offset"] < 0.03
    assert planet["shape"] > 0.9
    assert planet["duty_cycle"] == pytest.approx(DURATION / PERIOD)
    white = 1e-3 / np.sqrt(DURATION * 720)
    assert 0.6 * DEPTH / white < planet["transit_snr"] < DEPTH / white


@pytest.mark.parametrize("name, options, low, high", [
    ("odd_even", {"even": 0.6}, 0.4, 0.55),  # 0.4 of the deeper dip is 0.5 of the average one
    ("secondary", {"second": 0.003}, 0.2, 0.32),  # not half an orbit after the main dip
    ("shape", {"v_shaped": True}, 0.25, 0.45),
    ("centroid_offset", {"source": 2.0}, 1.8, 2.2),
    ("centroid_offset", {"source": 2.0, "crowdsap": 0.5}, 3.6, 4.4),
    ("missing_dips", {"missing": 3}, 0.25, 0.42),
])
def test_each_feature_measures_its_sign(name, options, low, high):
    assert low < _features(**options)[name] < high


def test_a_single_glitch_is_not_a_secondary():
    assert _features(bump=0.01)["secondary"] < 0.03


def test_one_transit_gives_no_blanks():
    star = _star(sectors=1)
    first = np.abs(star.TIME - T0) < 1
    alone = star[first | ~in_transit(star.TIME, (PERIOD, T0, DURATION))]
    features = light_curve_features(alone, (40.0, T0, DURATION), 1.0)
    assert features["transits"] == 1
    assert features["odd_even"] == features["secondary"] == 0
    assert np.isfinite(list(features.values())).all()


def test_a_signal_is_located_by_its_period_alone():
    period, t0, duration = locate(_star(), PERIOD * 1.0005, reach=1e-3)
    assert period == pytest.approx(PERIOD, abs=2e-3)
    assert abs((t0 - T0 + PERIOD / 2) % PERIOD - PERIOD / 2) < 0.02
    assert duration == pytest.approx(DURATION, rel=0.25)
