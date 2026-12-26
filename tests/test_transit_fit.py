"""The transit fit on synthetic two-sector stars."""
import batman
import numpy as np
import pandas as pd

from fitting import transit_fit
from fitting.transit_fit import batman_parameters, fit_transit, in_transit, noise_factor, summarise, transit_duration
from preprocessing.preprocess_lightcurve import _detrend_dataframe

LIMB = 0.3, 0.25
# period, t0 and shape: radius ratio, impact, log density, limb darkening
SHORT = 3.2, 1001.3, (0.1, 0.4, 0.0, *LIMB)
LONG = 9.0, 1003.0, (0.07, 0.3, -0.6, *LIMB)  # 0.25 d, the kind detrending eats into
GRAZING = 3.2, 1001.3, (0.15, 1.05, 0.0, *LIMB)


def _star(period, t0, shape):
    """A star that varies by 0.5% every 7 days, with one planet and white noise."""
    rng = np.random.default_rng(0)
    params = batman_parameters(period, shape)
    parts = []
    for sector, start in ((1, 1000.0), (2, 1060.0)):
        time = start + np.arange(0, 26, 2 / 1440)
        time = time[np.abs(time - start - 13) > 0.6]  # mid-sector downlink gap
        flux = batman.TransitModel(params, time - t0).light_curve(params)
        flux = flux * (1 + 0.005 * np.sin(2 * np.pi * time / 7)) + rng.normal(0, 1e-3, time.size)
        parts.append(pd.DataFrame({"SECTOR": sector, "TIME": time, "FLUX": flux}))
    return pd.concat(parts, ignore_index=True)


def _fit(star, signal, shape):
    return summarise(fit_transit(star, signal, (shape[2], 0.2), live_points=200))


def test_mask_keeps_a_long_transit():
    period, t0, shape = LONG
    star, duration = _star(*LONG), transit_duration(period, shape)
    centre = in_transit(star.TIME, (period, t0, duration / 4))

    def depth(mask):
        return 1 - _detrend_dataframe(star, mask).DETRENDED_FLUX[centre].mean()

    params = batman_parameters(period, shape)
    true_depth = 1 - batman.TransitModel(params, np.zeros(1)).light_curve(params)[0]
    assert abs(depth(in_transit(star.TIME, (period, t0, duration))) / true_depth - 1) < 0.05
    assert depth(None) / true_depth < 0.85  # what step 2 saw


def test_fit_recovers_a_long_transit_from_a_rough_start():
    period, t0, shape = LONG
    duration = transit_duration(period, shape)
    fit = _fit(_star(*LONG), (period + 0.003, t0 - 0.02, 0.8 * duration), shape)  # errors like those of the search
    middle = t0 + np.round((fit["t0"] - t0) / period) * period
    params = batman_parameters(period, shape)
    truth = {"period": period, "t0": middle, "radius_ratio": shape[0], "impact": shape[1], "axis_ratio": params.a,
             "inclination": params.inc, "duration": duration}
    for name, value in truth.items():
        low, high = fit[name + "_low"], fit[name + "_high"]
        assert low - (high - low) < value < high + (high - low), (name, value, low, high)
    assert fit["radius_ratio_low"] < shape[0] < fit["radius_ratio_high"]  # without the mask all of it is too low
    assert fit["radius_ratio_high"] - fit["radius_ratio_low"] < 0.003
    assert fit["period_high"] - fit["period_low"] < 0.001


def test_red_noise_widens_the_depth_but_not_the_timing(monkeypatch):
    period, t0, shape = SHORT
    star, signal = _star(*SHORT), (period, t0, transit_duration(period, shape))
    steps = np.random.default_rng(1).normal(0, 1e-4, len(star))
    red = np.convolve(steps, 0.985 ** np.arange(400))[:len(star)]  # wanders over about 0.1 d
    assert 0.8 < noise_factor(star, signal) < 1.2 < noise_factor(star.assign(FLUX=star.FLUX + red), signal)

    widths = []
    for factor in (1.0, 3.0):
        monkeypatch.setattr(transit_fit, "noise_factor", lambda *_: factor)
        fit = _fit(star, signal, shape)
        widths.append([fit[name + "_high"] - fit[name + "_low"] for name in ("depth", "t0")])
    (depth, timing), (depth_red, timing_red) = widths
    assert depth_red > 1.5 * depth
    assert timing_red < 1.5 * timing


def test_grazing_transit_gets_a_wide_interval():
    period, t0, shape = GRAZING
    fit = _fit(_star(*GRAZING), (period, t0, transit_duration(period, shape)), shape)
    assert fit["impact_low"] > 0.9
    assert fit["radius_ratio_low"] < shape[0] < fit["radius_ratio_high"]
    assert fit["radius_ratio_high"] > 1.5 * fit["radius_ratio_low"]


def test_prior_keeps_the_density_finite():
    # u this close to 1 is where a dip far too short for its star drives the fit; infinity crashes dynesty
    assert np.isclose(transit_fit.shape_prior(np.array([0.5, 0.5, 1.0, 0.5, 0.5]), (0.0, 0.2))[2], 1.2, atol=0.01)


def test_fit_survives_without_a_noise_measurement(monkeypatch):
    monkeypatch.setattr(transit_fit, "noise_factor", lambda *_: np.nan)
    period, t0, shape = SHORT
    fit = _fit(_star(*SHORT), (period, t0, transit_duration(period, shape)), shape)
    assert abs(fit["radius_ratio"] / shape[0] - 1) < 0.05
