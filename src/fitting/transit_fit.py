"""Stage 3: measure a transit signal that the search found.

The transits are masked and the star is detrended again, so that the trend cannot remove part of them.
Then a limb-darkened transit on a circular orbit is fitted to all transits together by nested sampling.
"""

import batman
import numpy as np
import pandas as pd
from dynesty import NestedSampler
from scipy.special import ndtri

from detection.transit_search import _prepare, bin_width
from preprocessing.preprocess_lightcurve import _detrend_dataframe

SUN_AXIS = 4.21  # orbit size over star radius for the Sun at P = 1 d; grows as (density P^2)^(1/3)
RATIO_LIMITS = 0.005, 0.5  # planet-to-star radius ratio, uniform in its logarithm
DENSITY_SIGMA = 0.2  # dex: catalogue errors, and orbits that are not quite circular
UNKNOWN_DENSITY_SIGMA = 0.5  # dex, for stars without a catalogue gravity or radius
TAIL = 1e-9  # no density above 6 sigma: further out all points round to one value and dynesty crashes
LIMB_LIMITS = np.array([[0.1, 0.5], [0.05, 0.45]])  # quadratic law, covers 3000 to 7000 K in the TESS band
BASELINE_DAYS = 0.1  # fitted on each side of a transit, beyond one search duration
NOISE_WINDOWS = 80
MINUTES_PER_DAY = 1440
PARAMETERS = ["period", "t0", "radius_ratio", "impact", "axis_ratio", "inclination", "duration", "depth"]


def bin_average(width):
    """Weights that average a 1-minute grid over one time bin, the same number of minutes on both sides."""
    minutes = round(width * MINUTES_PER_DAY, 6)
    side = int(np.ceil((minutes - 1) / 2))
    return np.clip((minutes + 1) / 2 - np.abs(np.arange(-side, side + 1)), 0, 1) / minutes


def in_transit(time, signal):
    """True within one search duration of mid-transit: twice as wide as the transit, to be safe."""
    period, t0, duration = signal
    return np.abs((time - t0 + period / 2) % period - period / 2) < min(duration, period / 5)


def star_density(gravity, radius):
    """log10 of the density in solar units, and its uncertainty in dex. NaN means unknown."""
    sigma = DENSITY_SIGMA if np.isfinite(gravity + radius) else UNKNOWN_DENSITY_SIGMA
    radius = radius if np.isfinite(radius) else 1.0
    gravity = gravity if np.isfinite(gravity) else 4.438 - 2 * np.log10(radius)  # one solar mass
    return gravity - 4.438 - np.log10(radius), sigma


def shape_prior(u, density):
    """Turn five uniform numbers into radius ratio, impact parameter, log density and limb darkening."""
    ratio = RATIO_LIMITS[0] * (RATIO_LIMITS[1] / RATIO_LIMITS[0]) ** u[0]
    limb = LIMB_LIMITS[:, 0] + (LIMB_LIMITS[:, 1] - LIMB_LIMITS[:, 0]) * u[3:5]
    # up to 1 + ratio: every orbit that touches the star, grazing ones included
    return np.array([ratio, u[1] * (1 + ratio), density[0] + density[1] * ndtri(min(u[2], 1 - TAIL)), *limb])


def batman_parameters(period, shape):
    ratio, impact, log_density, *limb = shape
    params = batman.TransitParams()
    params.t0, params.per, params.rp, params.ecc, params.w = 0.0, period, ratio, 0.0, 90.0
    params.a = SUN_AXIS * (10 ** log_density * period ** 2) ** (1 / 3)
    params.inc = np.degrees(np.arccos(min(impact / params.a, 1.0)))
    params.limb_dark, params.u = "quadratic", limb
    return params


def transit_duration(period, shape):
    """First to last contact, in days."""
    params = batman_parameters(period, shape)
    chord = np.sqrt((1 + params.rp) ** 2 - shape[1] ** 2) / (params.a * np.sin(np.radians(params.inc)))
    return period / np.pi * np.arcsin(min(chord, 1.0))


class _Windows:
    """The bins around each transit, with the best straight line taken out of every window."""

    def __init__(self, binned, signal):
        period, t0, duration = signal
        t, y, dy = binned
        epoch = np.round((t - t0) / period)
        x = t - t0 - epoch * period
        near = np.abs(x) < min(duration + BASELINE_DAYS, period / 2)
        _, window, bins = np.unique(epoch[near], return_inverse=True, return_counts=True)
        enough = bins[window] >= 5
        self.x, self.epoch, self.weight = (column[near][enough] for column in (x, epoch, dy ** -2.0))
        _, self.window = np.unique(self.epoch, return_inverse=True)
        self.total = np.bincount(self.window, self.weight)
        self.dx = self.x - (np.bincount(self.window, self.weight * self.x) / self.total)[self.window]
        self.spread = np.bincount(self.window, self.weight * self.dx ** 2)
        self.dip = self.without_line(1 - y[near][enough])
        inside = (np.abs(self.x) < duration / 2) * 1.0
        box = self.without_line(inside)
        strength = np.bincount(self.window, self.weight * box ** 2)
        self.box = box / np.sqrt(np.maximum(strength, 1e-9))[self.window]
        covered = np.bincount(self.window, inside) > 0.7 * duration / bin_width(t)
        self.complete = covered & (strength > 0.3 * np.bincount(self.window, self.weight * inside))

    def without_line(self, values):
        weighted = self.weight * values
        level = np.bincount(self.window, weighted) / self.total
        slope = np.bincount(self.window, weighted * self.dx) / self.spread
        return values - level[self.window] - slope[self.window] * self.dx

    def depths(self, values):
        """Depth of every transit in units of its white-noise error."""
        return np.bincount(self.window, self.weight * self.box * values)


def noise_factor(lightcurve, signal):
    """How much more the depth of a transit scatters than white noise predicts.

    Measured by treating times between the transits as transits: same mask, same detrending, same line.
    """
    period, t0, duration = signal
    quiet = lightcurve[~in_transit(lightcurve.TIME, signal)]
    observed = np.unique(np.round((quiet.TIME - t0) / period)).size
    room = max(period - 3 * duration, 0)
    shifts = int(np.clip(np.ceil(NOISE_WINDOWS / observed), 1, max(room / duration, 1)))
    scores = []
    for shift in period / 2 + room * ((np.arange(shifts) + 0.5) / shifts - 0.5):
        fake = period, t0 + shift, duration
        windows = _Windows(_prepare(_detrend_dataframe(quiet, in_transit(quiet.TIME, fake))), fake)
        scores.append(windows.depths(windows.dip)[windows.complete])
    return np.std(np.concatenate(scores))


def fit_transit(lightcurve, signal, density, live_points=500, seed=0):
    """Fit one signal (period, t0, duration) of a table from stage 1. Return the posterior samples.

    Other signals must be cut from the table first. density comes from star_density. In the result, t0 is the
    transit nearest the middle of the data, duration runs from first to last contact, depth is at mid-transit.
    """
    period, t0, duration = signal
    t, y, dy = _prepare(_detrend_dataframe(lightcurve, in_transit(lightcurve.TIME, signal)))
    outside = ~in_transit(t, signal)
    dy *= 1.4826 * np.median(np.abs(y - 1)[outside] / dy[outside])  # _prepare counts the dips as scatter too
    data = _Windows((t, y, dy), signal)
    # red noise moves the depth of a whole transit; its timing and shape scatter like white noise
    factor = noise_factor(lightcurve, signal)
    red = 1 - factor ** -2.0 if factor > 0 else 0.0  # NaN or 0: no quiet stretch long enough to measure it
    middle = np.round(data.epoch.mean())  # there the errors of t0 and period are independent
    epoch = data.epoch - middle
    drift = duration / max(np.abs(epoch).max(), 1)
    centre = t0 + middle * period

    reach = np.abs(data.x).max() + 1.5 * duration  # the prior lets a transit move this far
    average = bin_average(bin_width(t))
    side = len(average) // 2
    grid = np.arange(-float(side), reach * MINUTES_PER_DAY + side + 3) / MINUTES_PER_DAY
    model = batman.TransitModel(batman_parameters(period, np.array([0.1, 0, 0, 0, 0])), grid)

    def prior(u):
        # the search fixes the period to one duration of drift over the data, and t0 to half a duration
        return np.r_[period + drift * (2 * u[0] - 1), centre + duration * (u[1] - 0.5), shape_prior(u[2:], density)]

    def log_likelihood(theta):
        params = batman_parameters(theta[0], theta[2:])
        if params.a < 1 + params.rp:  # an orbit inside the star
            return -1e10 * (2 + params.rp - params.a)
        profile = np.convolve(1 - model.light_curve(params), average, "valid")
        minute = np.abs(data.x - (theta[1] - centre) - epoch * (theta[0] - period)) * MINUTES_PER_DAY
        cell = minute.astype(int)
        dip = profile[cell] + (minute - cell) * (profile[cell + 1] - profile[cell])
        rest = data.dip - data.without_line(dip)
        return -0.5 * (np.sum(data.weight * rest ** 2) - red * np.sum(data.depths(rest) ** 2))

    random = np.random.default_rng(seed)
    # random walks: uniform sampling stalls on the thin ridge between impact parameter and density
    sampler = NestedSampler(log_likelihood, prior, 7, nlive=live_points, sample="rwalk", rstate=random)
    sampler.run_nested(print_progress=False)

    rows = []
    for period, t0, *shape in sampler.results.samples_equal(rstate=random):
        params = batman_parameters(period, shape)
        depth = 1 - batman.TransitModel(params, np.zeros(1)).light_curve(params)[0]
        rows.append([period, t0, shape[0], shape[1], params.a, params.inc, transit_duration(period, shape), depth])
    return pd.DataFrame(rows, columns=PARAMETERS)


def summarise(samples):
    """Median and 68% interval of every parameter, as one flat row."""
    table = samples.quantile([0.5, 0.16, 0.84]).set_axis(["", "_low", "_high"])
    return {name + suffix: table.loc[suffix, name] for name in table for suffix in table.index}
