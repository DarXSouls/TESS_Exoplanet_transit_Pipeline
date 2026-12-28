"""Stage 4, first half: turn one signal into the numbers that tell a planet from a false positive.

More transits make every measurement more precise, and good candidates get more transits because they are
observed again. So odd-even, secondary, centroid and missing-dip features count only what noise cannot
explain, and are 0 (never blank) when there is too little data to tell: a blank would give away the number of
transits.
"""
import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares

from detection.transit_search import SUN_DURATION, _prepare, bin_width, star_bin_width, time_bins
from fitting.transit_fit import BASELINE_DAYS, _Windows, in_transit, transit_duration
from preprocessing.preprocess_lightcurve import _detrend_dataframe

FEATURES = ["odd_even", "secondary", "shape", "duration_ratio", "transit_snr", "centroid_offset", "crowdsap",
            "planet_radius", "impact", "duty_cycle", "missing_dips"]
PERIOD_REACH = 1e-3  # 3 sigma of the catalogue period for 95% of the training TOIs
WIDTHS = np.geomspace(0.25, 4, 13)  # trial durations over the one of a Sun-like star
MAX_DUTY = 1 / 3
EARTH_RADII = 109.1  # in one solar radius


def _box(binned, period, reach):
    """Best box within reach of the period: period, t0 and duration."""
    t, y, dy = binned
    durations = SUN_DURATION * period ** (1 / 3) * WIDTHS
    durations = durations[(durations > bin_width(t)) & (durations < MAX_DUTY * period * (1 - reach))]
    # over the whole light curve a step moves a transit by at most half the shortest duration
    step = 0.5 * durations[0] * period / max(t[-1] - t[0], period)
    periods = period + step * np.arange(-np.ceil(reach * period / step), np.ceil(reach * period / step) + 1)
    result = BoxLeastSquares(t, y, dy).power(periods, durations, objective="snr")
    best = np.nanargmax(result.power)
    return float(result.period[best]), float(result.transit_time[best]), float(result.duration[best])


def locate(lightcurve, period, reach=0.0):
    """Measure t0 and duration from the data alone, with the transits masked while detrending."""
    signal = _box(_prepare(_detrend_dataframe(lightcurve)), period, reach)
    for _ in range(3):  # a long dip shows its full length only once the mask covers it
        previous = signal
        signal = _box(_prepare(_detrend_dataframe(lightcurve, in_transit(lightcurve.TIME, signal))), signal[0], 0.0)
        if signal[2] <= previous[2]:
            break
    return signal


def _dips(binned, signal):
    """Epoch and depth of every fully observed transit, each against its own straight baseline."""
    windows = _Windows(binned, signal)
    size = windows.depths(windows.without_line((np.abs(windows.x) < signal[2] / 2) * 1.0))
    full = windows.complete
    return np.unique(windows.epoch)[full], windows.depths(windows.dip)[full] / size[full]


def _between(binned, signal, shift=0.0):
    """The same measurement at times between the transits: position in the orbit and depth."""
    period, t0, duration = signal
    places = max(1, int(period // (2 * (duration + BASELINE_DAYS))))
    outside = ~in_transit(binned[0], signal)
    step = period / places
    epoch, depth = _dips([column[outside] for column in binned], (step, t0 + step * (0.5 + shift), duration))
    return epoch % places, depth


def _scatter(values):
    return 1.4826 * np.median(np.abs(values - np.median(values)))


def _secondary(binned, signal, noise):
    """Deepest other dip of the orbit, beyond 3 sigma. Its best event does not count: it could be a glitch."""
    deepest = 0.0
    shifts = int(np.ceil(signal[0] / max(1, signal[0] // (2 * (signal[2] + BASELINE_DAYS))) / (signal[2] / 2)))
    for shift in np.arange(shifts) / shifts:
        place, depth = _between(binned, signal, shift)
        table = pd.Series(depth).groupby(place).agg(["sum", "max", "size"])
        table = table[table["size"] >= 2]
        rest = table["size"] - 1
        beyond = (table["sum"] - table["max"]) / rest - 3 * noise / np.sqrt(rest)
        deepest = max(deepest, beyond.max() if len(beyond) else 0.0)
    return deepest


def _centroid_shift(lightcurve, signal):
    """How far the light moves during the dips, in TESS pixels, beyond 2 sigma of noise."""
    size = weight = 0.0
    width = star_bin_width(lightcurve)
    for _, sector in lightcurve.dropna(subset=["MOM_CENTR1", "MOM_CENTR2"]).groupby("SECTOR"):
        table = sector.groupby(time_bins(sector.TIME.to_numpy(float), width))[["TIME", "MOM_CENTR1", "MOM_CENTR2"]].mean()
        moves, variances = [], []
        for column in ("MOM_CENTR1", "MOM_CENTR2"):
            binned = table.TIME.to_numpy(), 1 - table[column].to_numpy(), np.ones(len(table))
            _, move = _dips(binned, signal)
            _, quiet = _between(binned, signal)
            if len(move) == 0 or len(quiet) < 5:
                break
            moves.append(np.median(move))
            variances.append(max(_scatter(quiet), 1e-6) ** 2 / len(move))
        if len(moves) < 2:
            continue
        # squared, because the camera is turned between sectors; noise alone averages to 0
        sector_weight = 1 / (2 * np.sum(np.square(variances)))
        size += sector_weight * (np.sum(np.square(moves)) - np.sum(variances))
        weight += sector_weight
    return np.sqrt(max(size / weight - 2 / np.sqrt(weight), 0.0)) if weight else 0.0


def light_curve_features(lightcurve, signal, crowdsap):
    """The features that need no star or fit. Other signals must be cut from the table first."""
    period, _, duration = signal
    binned = _prepare(_detrend_dataframe(lightcurve, in_transit(lightcurve.TIME, signal)))
    epoch, depth = _dips(binned, signal)
    _, quiet = _between(binned, signal)
    if len(depth) == 0 or len(quiet) < 5:
        raise ValueError("no transit was fully observed" if len(depth) == 0 else "too little data between the transits")
    noise = _scatter(quiet)
    mean = max(depth.mean(), noise / np.sqrt(len(depth)))  # a dip that is not there must not blow up the ratios

    odd = epoch % 2 == 1
    odd_even = 0.0
    if odd.any() and not odd.all():
        error = noise * np.sqrt(1 / odd.sum() + 1 / (~odd).sum())
        odd_even = max(abs(np.median(depth[odd]) - np.median(depth[~odd])) - 2 * error, 0.0) / mean

    windows = _Windows(binned, signal)
    distance = np.abs(windows.x) / duration
    middle, side, beside = distance < 0.25, (distance >= 0.25) & (distance < 0.5), distance > 0.75
    level = np.average(windows.dip[beside], weights=windows.weight[beside]) if beside.any() else 0.0
    centre = np.average(windows.dip[middle], weights=windows.weight[middle]) - level
    edge = np.average(windows.dip[side], weights=windows.weight[side]) - level
    return {
        "odd_even": odd_even,
        "secondary": _secondary(binned, signal, noise) / mean,
        "shape": np.clip(edge / centre, 0, 1.5) if centre > 0 else 1.5,  # 1 is a box, 0.33 a V
        "transit_snr": depth.mean() / noise,
        # the dip pulls the light away from its source: distance from the source to the centre of the light
        "centroid_offset": _centroid_shift(lightcurve, signal) / (mean * crowdsap),
        "crowdsap": crowdsap,
        "duty_cycle": duration / period,
        "missing_dips": np.mean(depth < mean / 2 - 2 * noise),
        "transits": len(depth),  # for the leak check, not a feature
    }


def star_features(signal, fit, density, radius):
    """The features that need the star and the transit fit."""
    period, _, duration = signal
    return {"duration_ratio": duration / transit_duration(period, (0.0, 0.0, density, 0.3, 0.25)),
            "planet_radius": fit["radius_ratio"] * radius * EARTH_RADII, "impact": fit["impact"]}
