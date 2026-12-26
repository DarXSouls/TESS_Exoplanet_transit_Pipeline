"""Measure the transit fit. Uses the output of evaluate_search.py benchmark, and inject that of measure_signals.py.

python src/fitting/evaluate_fit.py inject      are the intervals honest? fake transits in training stars, measured
                                               like the real signals -> handoff/fit_injections.csv
python src/fitting/evaluate_fit.py stars       fit the benchmark stars -> handoff/fit_stars.csv
python src/fitting/evaluate_fit.py published   compare those fits with handoff/published_ratios.csv
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one process per core already; set before numpy loads
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import batman
import numpy as np
import pandas as pd

from config import PROJECT_ROOT
from detection.evaluate_search import BENCHMARK, expected_snr, load_processed, load_toi, same_period
from detection.transit_search import search_lightcurve
from features.transit_features import PERIOD_REACH, light_curve_features, locate
from fitting.transit_fit import (PARAMETERS, batman_parameters, fit_transit, in_transit, shape_prior, star_density,
                                 summarise, transit_duration)
from preprocessing.preprocess_lightcurve import _detrend_dataframe

INJECTIONS = PROJECT_ROOT / "handoff/fit_injections.csv"
SEARCH = PROJECT_ROOT / "handoff/training_search.csv"
SIGNALS = PROJECT_ROOT / "handoff/training_signals.csv"
STARS = PROJECT_ROOT / "handoff/fit_stars.csv"
# from the ps table of the NASA Exoplanet Archive, 25 December 2026: the archive's default paper if it
# gives a radius ratio with errors, otherwise the newest paper that does
PUBLISHED = PROJECT_ROOT / "handoff/published_ratios.csv"

SIGNAL = ["period", "t0", "duration"]
HOSTS = 1000  # one fake transit in each
MIN_HOST_DENSITY = -1.0  # log10, solar units: around a giant hardly any orbit up to 13 days fits outside the star
INJECTED_PERIODS = 0.5, 13.0  # days, uniform in the logarithm
MIN_EXPECTED_SNR = 10
WORKERS = os.cpu_count() // 2  # one per physical core; each needs about 200 MB


def _density(toi, tic, period):
    known = toi[toi.tid == tic]
    star = known.iloc[np.argmin(np.abs(period / known.pl_orbper - 1))]
    return star_density(star.st_logg, star.st_rad)


def _inject_one(job):
    """Draw a transit from the priors of the fit, add it to a real star, then search and fit."""
    seed, folder, tic, own_signals, density = job
    rng = np.random.default_rng(seed)
    star = load_processed(folder, tic)
    for signal in own_signals:
        star = star[~in_transit(star.TIME, signal)]
    snr = transits = 0
    while snr <= MIN_EXPECTED_SNR or transits < 2:  # the search needs two transits
        period = np.exp(rng.uniform(*np.log(INJECTED_PERIODS)))
        shape = shape_prior(rng.uniform(size=5), density)
        params = batman_parameters(period, shape)
        if params.a < 1 + params.rp:  # an orbit inside the star
            continue
        t0 = star.TIME.min() + rng.uniform(0, period)
        duration = transit_duration(period, shape)

        def dip(time):  # averaged over the 2-minute exposures
            return 1 - batman.TransitModel(params, time - t0, supersample_factor=5, exp_time=2 / 1440).light_curve(params)

        snr, transits = expected_snr(star, period, t0, duration, dip)

    injected = star.assign(FLUX=star.FLUX * (1 - dip(star.TIME.to_numpy())))
    signals = search_lightcurve(_detrend_dataframe(injected), lambda periods: same_period(np.array(periods), period).any())
    signals = signals[same_period(signals.period, period)]
    # a transit the search misses is measured at its known period, so that no draw is left out
    signal = locate(injected, signals.period.iloc[0]) if len(signals) else locate(injected, period, PERIOD_REACH)
    try:
        measured = light_curve_features(injected, signal, 1.0)
    except ValueError:  # too few whole transits: a real signal like this is not measured either
        measured = {"transit_snr": np.nan, "transits": 0}
    fit = summarise(fit_transit(injected, signal, density, seed=seed))
    truth = {"period": period, "t0": t0 + np.round((fit["t0"] - t0) / period) * period, "radius_ratio": shape[0],
             "impact": shape[1], "axis_ratio": params.a, "inclination": params.inc, "duration": duration,
             "depth": 1 - batman.TransitModel(params, np.zeros(1)).light_curve(params)[0]}
    return {"class": folder, "tic": tic, "expected_snr": snr, "n_transits": transits, "found": len(signals) > 0,
            "transit_snr": measured["transit_snr"], "transits": measured["transits"],
            **{"true_" + name: value for name, value in truth.items()}, **fit}


def coverage(table, name="radius_ratio"):
    """Percent of rows whose 68% interval holds the true value."""
    truth = table["true_" + name]
    return round(100 * float(((table[name + "_low"] <= truth) & (truth <= table[name + "_high"])).mean()), 1)


def inject():
    signals, found = pd.read_csv(SIGNALS), pd.read_csv(SEARCH)
    signals = signals[(signals.set == "training") & signals.complete]
    # hosts: stars whose own signals were found, so that they can be cut out
    hosts = signals[signals.groupby("tic").found.transform("all")].drop_duplicates("tic")
    density = np.array([star_density(*star)[0] for star in zip(hosts.logg, hosts.radius)])
    hosts = hosts[density > MIN_HOST_DENSITY].sample(HOSTS, random_state=0)
    jobs = [(seed, host["class"], host["tic"], found.loc[found.tic == host["tic"], SIGNAL].to_numpy(),
             star_density(host["logg"], host["radius"])) for seed, host in enumerate(hosts.to_dict("records"))]
    with ProcessPoolExecutor(WORKERS) as pool:
        table = pd.DataFrame(pool.map(_inject_one, jobs))
    table.to_csv(INJECTIONS, index=False)

    print(f"{len(table)} fake transits in {len(hosts)} stars; percent of 68% intervals that hold the true value")
    print("radius ratio, all:", coverage(table))
    grazing = table.true_impact > 0.8
    for label, group in (("impact up to 0.8", ~grazing), ("impact above 0.8", grazing),
                         ("found by the search", table.found), ("missed by the search", ~table.found)):
        print(f"radius ratio, {label}: {coverage(table[group])} of {group.sum()}")
    for limits, group in table.groupby(pd.cut(table.expected_snr, [10, 20, 50, 200, np.inf])):
        print(f"radius ratio, expected SNR {limits}: {coverage(group)} of {len(group)}")
    print("every parameter:", {name: coverage(table, name) for name in PARAMETERS})


def _fit_star(job):
    folder, tic, signal, others, density = job
    star = load_processed(folder, tic)
    for other in others:
        star = star[~in_transit(star.TIME, other) | in_transit(star.TIME, signal)]
    return {"class": folder, "tic": tic, "status": "fitted", **summarise(fit_transit(star, signal, density))}


def stars():
    signals = pd.read_csv(BENCHMARK)
    toi = load_toi()
    first = signals[signals["rank"] == 1]
    jobs = [(star["class"], star["tic"], tuple(star[name] for name in SIGNAL),
             signals.loc[(signals.tic == star["tic"]) & (signals["rank"] > 1), SIGNAL].to_numpy(),
             _density(toi, star["tic"], star["period"])) for star in first[first.found].to_dict("records")]
    with ProcessPoolExecutor(WORKERS) as pool:
        fits = pd.DataFrame(pool.map(_fit_star, jobs))
    skipped = first.loc[~first.found, ["class", "tic"]].assign(status="skipped: the search has the wrong period")
    table = pd.concat([fits, skipped]).merge(first[["tic", "snr", "period_catalogue"]], on="tic")
    table.to_csv(STARS, index=False)
    print(table.status.value_counts().to_string())
    print("skipped:", skipped.tic.tolist())


def published():
    table = pd.read_csv(STARS).merge(pd.read_csv(PUBLISHED), on="tic").dropna(subset="radius_ratio")
    low, ratio, high = table.radius_ratio_low, table.radius_ratio, table.radius_ratio_high
    larger = table.published_ratio > ratio
    error = np.hypot(np.where(larger, high - ratio, ratio - low),
                     np.where(larger, table.published_error_down, table.published_error_up))
    table["sigma"] = (ratio - table.published_ratio) / error  # above 0: the fit is larger than the paper
    inside = (low <= table.published_ratio) & (table.published_ratio <= high)
    print(f"{inside.sum()} of {len(table)} published radius ratios fall inside the 68% interval of the fit")
    print(f"allowing for the error of the paper too: {(table.sigma.abs() <= 1).sum()} within 1 sigma, "
          f"{(table.sigma.abs() <= 2).sum()} within 2 sigma; median fit / published {(ratio / table.published_ratio).median():.3f}")
    columns = ["planet", "tic", "radius_ratio", "radius_ratio_low", "radius_ratio_high", "impact", "published_ratio",
               "published_error_up", "published_error_down", "published_impact", "sigma", "reference"]
    print(table.loc[table.sigma.abs().sort_values(ascending=False).index, columns].round(4).to_string(index=False))


if __name__ == "__main__":
    {"inject": inject, "stars": stars, "published": published}[sys.argv[1]]()
