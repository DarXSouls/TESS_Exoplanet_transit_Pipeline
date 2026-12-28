"""Stage 2: find periodic transits in a preprocessed light curve.

All sectors are searched together. Each signal found is masked and the search is repeated.
"""

import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares

BIN_DAYS = 10 / 1440  # or the cadence of the data, if that is longer
MAX_CADENCE = 31 / 1440  # the shortest transits that are searched last about as long
EDGE_DAYS = 0.3  # detrending is unreliable this close to a gap
GAP_DAYS = 0.5
MIN_PERIOD = 0.3  # days
MAX_PERIOD = 13.0  # shortcut: the baseline's limit, raise it to look for longer periods
MIN_SNR = 7.1  # Kepler and TESS mission threshold
MAX_SIGNALS = 5
SUN_DURATION = 0.076  # days, central transit of the Sun at P = 1 d; grows as P^(1/3)
DURATION_FACTORS = np.array([0.4, 0.7, 1.1, 1.8])  # M dwarfs to subgiants
PERIOD_BANDS = np.array([MIN_PERIOD, 1.0, 3.5, MAX_PERIOD])
PEAKS_PER_BAND = 10


def _spacing(time):
    # the lower quartile: gaps and cut-out transits must not count
    return np.percentile(np.diff(time), 25) if len(time) > 1 else 0.0


def bin_width(time):
    """Width of the time bins in days, from the times of one sector or of the bins themselves."""
    spacing = _spacing(time)
    return BIN_DAYS if spacing < 1.1 * BIN_DAYS else spacing


def star_bin_width(lightcurve):
    """One width for the whole star: that of the sector with the slowest cadence."""
    sectors = [sector.TIME.to_numpy(float) for _, sector in lightcurve.groupby("SECTOR")]
    # a scrap of a sector says little about the cadence
    width = max(map(bin_width, [time for time in sectors if len(time) >= 50] or sectors), default=BIN_DAYS)
    if width > MAX_CADENCE:
        raise ValueError(f"unsupported cadence: one point every {width * 1440:.0f} minutes, the search needs 30 or less")
    return width


def time_bins(time, width):
    """The bin of every point."""
    spacing = _spacing(time)
    if spacing > 0.9 * width:
        return np.arange(len(time))  # one point per bin: rounding would join some points and leave other bins empty
    # half a cadence earlier, so that no point falls on an edge. Not for 2-minute data: it was trained without
    start = time[0] - (spacing / 2 if spacing > 0.25 * width else 0)
    return np.floor((time - start) / width)


def _prepare(lightcurve):
    """Bin in time, drop segment edges and flares. Return time, flux and per-sector noise."""
    parts = [np.empty((3, 0))]
    width = star_bin_width(lightcurve)
    for _, sector in lightcurve.groupby("SECTOR"):
        time = sector.TIME.to_numpy(float)
        table = pd.DataFrame({"t": time, "y": sector.DETRENDED_FLUX.to_numpy(float)}).groupby(time_bins(time, width)).mean()
        t, y = table.t.to_numpy(), table.y.to_numpy()
        breaks = np.flatnonzero(np.diff(t) > GAP_DAYS)
        starts, ends = t[np.r_[0, breaks + 1]], t[np.r_[breaks, t.size - 1]]
        segment = np.searchsorted(starts, t, side="right") - 1
        inside = (t - starts[segment] > EDGE_DAYS) & (ends[segment] - t > EDGE_DAYS)
        noise = 1.4826 * np.median(np.abs(y - np.median(y)))
        keep = inside & (y < 1 + 4 * noise)  # clip flares, never dips
        parts.append((t[keep], y[keep], np.full(keep.sum(), noise)))
    return [np.concatenate(column) for column in zip(*parts)]


def noise_variance(t, y, dy, outside, duration):
    """Variance per bin in units of dy^2, from transit-long averages so that red noise counts.

    1 is white noise, inf means too little data to tell.
    """
    window = np.round((t - t[0]) / duration)[outside]
    _, window = np.unique(window, return_inverse=True)
    count = np.bincount(window)
    average = np.bincount(window, ((1 - y) / dy)[outside]) / count
    full = count >= 0.7 * duration / bin_width(t)
    if full.sum() < 10:
        return np.inf
    average, count = average[full], np.median(count[full])
    scatter = 1.4826 * np.median(np.abs(average - np.median(average)))
    return max(scatter ** 2 * count, 1.0)


def _score(t, y, dy, period, t0, duration):
    """Signal-to-noise from the separate transits, so one bad dip cannot make a detection."""
    cycle = np.round((t - t0) / period)
    inside = np.abs(t - t0 - cycle * period) < duration / 2
    transits, transit = np.unique(cycle[inside], return_inverse=True)
    if transits.size < 2:
        return 0.0
    variance = noise_variance(t, y, dy, ~inside, duration)
    if not np.isfinite(variance):
        return 0.0
    point_weight = 1 / (variance * dy[inside] ** 2)
    weight = np.bincount(transit, point_weight)
    signal = np.bincount(transit, point_weight * (1 - y[inside]))
    best = np.argmax(signal / np.sqrt(weight))
    rest = np.delete(weight, best).sum()
    without_best = (signal.sum() - signal[best]) / np.sqrt(rest) * np.sqrt(weight.sum() / rest)
    return min(signal.sum() / np.sqrt(weight.sum()), without_best)


def _signal_at(result, i, t, y, dy):
    period, t0, duration = result.period[i], result.transit_time[i], result.duration[i]
    return {"period": period, "t0": t0, "duration": duration, "depth": result.depth[i],
            "snr": _score(t, y, dy, period, t0, duration)}


def _best_signal(t, y, dy):
    """Return the strongest repeating box signal as a dict."""
    span = t[-1] - t[0]
    # uniform in frequency^(1/3): transits drift by at most 0.7 of a Sun-like duration per step
    step = 0.7 * SUN_DURATION / (3 * span)
    periods = np.arange(MAX_PERIOD ** (-1 / 3), MIN_PERIOD ** (-1 / 3), step) ** -3.0
    model = BoxLeastSquares(t, y, dy)
    best = {"snr": 0.0}
    for low, high in zip(PERIOD_BANDS[:-1], PERIOD_BANDS[1:]):
        grid = periods[(periods >= low) & (periods <= high)]
        durations = SUN_DURATION * (low * high) ** (1 / 6) * DURATION_FACTORS
        result = model.power(grid, durations, objective="snr")
        power = np.where(np.isfinite(result.power), result.power, -np.inf)
        for _ in range(PEAKS_PER_BAND):
            i = np.argmax(power)
            if not power[i] > 0:
                break
            signal = _signal_at(result, i, t, y, dy)
            if signal["snr"] > best["snr"]:
                best = signal
            power[np.abs(grid / grid[i] - 1) < 0.01] = -np.inf
    if best["snr"] == 0:
        return best

    # the grid suits Sun-like durations: over a long span it smears a shorter transit, and a
    # smeared transit prefers a box that is too wide, so refine the period and duration together
    sun_like = SUN_DURATION * best["period"] ** (1 / 3)
    width = 1.5 * 0.7 * sun_like * best["period"] / span
    grid = np.linspace(best["period"] - width, best["period"] + width, 241)
    durations = sun_like * np.geomspace(DURATION_FACTORS[0], DURATION_FACTORS[-1], 8)
    result = model.power(grid, durations, objective="snr")
    fine = _signal_at(result, np.argmax(result.power), t, y, dy)
    return fine if fine["snr"] > best["snr"] else best


def search_lightcurve(lightcurve, enough=lambda periods: False):
    """Search a table from stage 1. Return one row per signal, highest snr first.

    If nothing reaches MIN_SNR, the best weak signal is returned alone, so check the snr column.
    repeat marks a signal at the period of one found before it, or half of that: usually the
    secondary eclipse of a binary, not another planet. The table is empty if too little data is left.
    The search ends early once enough(periods found so far) is true: every pass takes as long as the first.
    """
    t, y, dy = _prepare(lightcurve)
    signals = []
    for _ in range(MAX_SIGNALS):
        if t.size == 0 or t[-1] - t[0] < MIN_PERIOD:
            break
        signal = _best_signal(t, y, dy)
        if signal["snr"] < MIN_SNR and (signals or signal["snr"] == 0):
            break
        ratios = np.array([signal["period"] / earlier["period"] for earlier in signals])
        signal["repeat"] = bool(np.any((np.abs(ratios - 1) < 0.01) | (np.abs(ratios - 0.5) < 0.005)))
        signals.append(signal)
        if signal["snr"] < MIN_SNR or enough([earlier["period"] for earlier in signals]):
            break
        phase = (t - signal["t0"] + signal["period"] / 2) % signal["period"] - signal["period"] / 2
        outside = np.abs(phase) > signal["duration"]
        t, y, dy = t[outside], y[outside], dy[outside]
    table = pd.DataFrame(signals, columns=["period", "t0", "duration", "depth", "snr", "repeat"])
    return table.sort_values("snr", ascending=False, ignore_index=True)
