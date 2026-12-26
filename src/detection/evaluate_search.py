"""Measure the transit search.

python src/detection/evaluate_search.py benchmark   the 125 baseline stars -> handoff/search_benchmark.csv
python src/detection/evaluate_search.py inject      recovery by depth and period -> handoff/search_injections.csv
                                                    (uses the output of benchmark)
python src/detection/evaluate_search.py flip        every star upside down -> handoff/search_flipped.csv
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one process per core already; set before astropy loads
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from config import PROCESSED_DIR, PROJECT_ROOT, RAW_CATALOGS_DIR
from detection.transit_search import MIN_SNR, SUN_DURATION, _prepare, _score, noise_variance, search_lightcurve
from preprocessing.preprocess_lightcurve import _detrend_dataframe

BASELINE = PROJECT_ROOT / "handoff/baseline_search.csv"
BENCHMARK = PROJECT_ROOT / "handoff/search_benchmark.csv"
INJECTIONS = PROJECT_ROOT / "handoff/search_injections.csv"
FLIPPED = PROJECT_ROOT / "handoff/search_flipped.csv"

DEPTHS_PPM = [200, 500, 1000, 2000, 5000]
PERIOD_EDGES = [0.5, 1, 3, 6, 13]  # days
INJECTIONS_PER_CELL = 40
EXPECTED_SNR_EDGES = [0, 5, 7.1, 10, 15, 20, 50, np.inf]


def load_processed(folder, tic):
    return pd.read_parquet(PROCESSED_DIR / folder / "parquet" / f"TIC_{tic}" / "lightcurve.parquet")


def load_toi():
    toi = pd.read_csv(RAW_CATALOGS_DIR / "toi_catalog.csv", comment="#", low_memory=False)
    return toi[toi.pl_orbper > 0]


def same_period(period, reference):
    return np.abs(period / reference - 1) < 0.01  # the baseline's rule


def _benchmark_star(star):
    folder, tic = star
    signals = search_lightcurve(load_processed(folder, tic))
    return signals.assign(**{"class": folder, "tic": tic, "rank": range(1, len(signals) + 1)})


def benchmark():
    baseline = pd.read_csv(BASELINE)
    toi = load_toi()
    with ProcessPoolExecutor() as pool:
        signals = pd.concat(pool.map(_benchmark_star, zip(baseline["class"], baseline.tic)))
    known = [toi[toi.tid == tic] for tic in signals.tic]
    nearest = pd.DataFrame([k.iloc[np.argmin(np.abs(p / k.pl_orbper - 1))] for p, k in zip(signals.period, known)])
    signals["period_catalogue"] = nearest.pl_orbper.to_numpy()
    signals["depth_catalogue_ppm"] = nearest.pl_trandep.to_numpy()
    signals["found"] = same_period(signals.period, signals.period_catalogue)
    signals.to_csv(BENCHMARK, index=False)

    # like for like: only the signal with the highest snr counts, as in the baseline
    first = signals[signals["rank"] == 1].merge(baseline, on=["class", "tic"], suffixes=("", "_baseline"))
    assert len(first) == len(baseline), "a star without any signal must count as wrong, not vanish"
    depth_group = pd.cut(first.depth_catalogue_ppm, [0, 999.99, 3000, np.inf], labels=["<0.1%", "0.1-0.3%", ">0.3%"])
    for group in (first["class"], depth_group):
        print(first.groupby(group, observed=True).agg(
            baseline=("found_baseline", "sum"), search=("found", "sum"), stars=("found", "size")))
    print("total", first.found_baseline.sum(), "->", first.found.sum(), "of", len(first))
    print("found at any rank:", signals.groupby("tic").found.any().sum())
    print("newly right:", first.tic[first.found & ~first.found_baseline].tolist())
    print("newly wrong:", first.tic[~first.found & first.found_baseline].tolist())
    columns = ["class", "tic", "period", "period_catalogue", "depth_catalogue_ppm", "snr", "found_baseline"]
    print(first.loc[~first.found, columns].to_string(index=False))


def _transit(time, period, t0, duration, impact):
    """Dip of a small planet crossing a limb-darkened Sun-like star, 1 at mid-transit."""
    x = 2 * ((time - t0 + period / 2) % period - period / 2) / duration
    mu = np.sqrt(np.clip((1 - impact ** 2) * (1 - x ** 2), 0, None))
    brightness = 1 - 0.3 * (1 - mu) - 0.25 * (1 - mu) ** 2
    middle = np.sqrt(1 - impact ** 2)
    return np.where(np.abs(x) < 1, brightness / (1 - 0.3 * (1 - middle) - 0.25 * (1 - middle) ** 2), 0)


def expected_snr(star, period, t0, duration, dip):
    """SNR a fake planet should reach, from the star's own noise and the transits that fall on data.

    dip is a function that gives the depth of the planet's transits at any time.
    """
    t, y, dy = _prepare(star)  # before the planet is added
    depth = dip(t)
    inside = depth > 0
    weight = 1 / (noise_variance(t, y, dy, ~inside, duration) * dy[inside] ** 2)
    transits = np.unique(np.round((t[inside] - t0) / period)).size
    snr = (depth[inside] * weight).sum() / np.sqrt(weight.sum()) if weight.sum() > 0 else 0.0
    return snr, transits


def _inject_one(job):
    """Add one transit signal to a real star before detrending, then detrend and search."""
    seed, folder, tic, density, own_signals, depth_ppm, low, high = job
    rng = np.random.default_rng(seed)
    star = load_processed(folder, tic)
    for period, t0, duration in own_signals:
        phase = (star.TIME - t0 + period / 2) % period - period / 2
        star = star[phase.abs() > duration]
    period = np.exp(rng.uniform(np.log(low), np.log(high)))
    impact = rng.uniform(0, 0.9)
    duration = SUN_DURATION * (period / density) ** (1 / 3) * np.sqrt(1 - impact ** 2)
    t0 = star.TIME.min() + rng.uniform(0, period)

    def dip(time):
        return depth_ppm * 1e-6 * _transit(time, period, t0, duration, impact)

    expected, transits = expected_snr(star, period, t0, duration, dip)
    injected = _detrend_dataframe(star.assign(FLUX=star.FLUX * (1 - dip(star.TIME.to_numpy()))))
    signals = search_lightcurve(injected)
    match = (signals.snr >= MIN_SNR) & same_period(signals.period, period)
    return {"class": folder, "tic": tic, "depth_ppm": depth_ppm, "period_low": low, "period_high": high,
            "period": period, "t0": t0, "duration": duration, "impact": impact, "n_transits": transits,
            "expected_snr": expected, "snr_at_truth": _score(*_prepare(injected), period, t0, duration),
            "n_signals": int((signals.snr >= MIN_SNR).sum()), "first_period": np.nan if signals.empty else signals.period[0],
            "first_snr": 0.0 if signals.empty else signals.snr[0],
            "rank": int(np.argmax(match)) + 1 if match.any() else 0}


def inject():
    signals = pd.read_csv(BENCHMARK)
    toi = load_toi().drop_duplicates("tid").set_index("tid")
    # hosts: stars whose own signal was found, so that it can be masked
    hosts = signals[(signals["rank"] == 1) & signals.found & (signals.snr >= MIN_SNR)]
    pick = np.random.default_rng(0)
    jobs = []
    for depth in DEPTHS_PPM:
        for low, high in zip(PERIOD_EDGES[:-1], PERIOD_EDGES[1:]):
            for host in hosts.iloc[pick.choice(len(hosts), INJECTIONS_PER_CELL, replace=False)].itertuples():
                own = signals.loc[signals.tic == host.tic, ["period", "t0", "duration"]].to_numpy()
                info = toi.loc[host.tic]
                density = 10 ** (info.st_logg - 4.438) / info.st_rad  # in solar units
                density = density if density > 0 else 1.0
                jobs.append((len(jobs), hosts.loc[host.Index, "class"], host.tic, density, own, depth, low, high))
    with ProcessPoolExecutor() as pool:
        table = pd.DataFrame(pool.map(_inject_one, jobs))
    table.to_csv(INJECTIONS, index=False)
    print(f"{len(hosts)} host stars, {INJECTIONS_PER_CELL} injections per cell; percent recovered")
    for name, hit in (("listed at any rank", table["rank"] > 0), ("listed first", table["rank"] == 1)):
        rate = (100 * hit).groupby([table.depth_ppm, table.period_low]).mean().unstack().round(0)
        print(name, rate.astype(int), sep="\n")
    recovered = table["rank"] > 0
    print(recovered.groupby(pd.cut(table.expected_snr, EXPECTED_SNR_EDGES, right=False), observed=True)
          .agg(planets="size", recovered="sum", percent=lambda hit: round(100 * hit.mean())))
    print("missed with expected snr above 10:", (~recovered & (table.expected_snr > 10)).sum())


def _flip_star(star):
    """Search a star upside down, where a planet cannot make a dip.

    Not every signal is a false alarm. Bumps that detrending leaves beside the star's own transits,
    flares (clipped only the right way up) and real variability also count. HANDOFF.md sorts the hits.
    """
    folder, tic = star
    lightcurve = load_processed(folder, tic)
    signals = search_lightcurve(_detrend_dataframe(lightcurve.assign(FLUX=2 - lightcurve.FLUX)))
    return signals.assign(**{"class": folder, "tic": tic, "rank": range(1, len(signals) + 1)})


def flip():
    stars = [(path.parts[-4], int(path.parts[-2][4:])) for path in sorted(PROCESSED_DIR.glob("*/parquet/TIC_*/lightcurve.parquet"))]
    with ProcessPoolExecutor() as pool:
        signals = pd.concat(pool.map(_flip_star, stars))
    signals["in_benchmark"] = signals.tic.isin(pd.read_csv(BASELINE).tic)
    signals.to_csv(FLIPPED, index=False)
    first = signals[signals["rank"] == 1]
    print((first.snr >= MIN_SNR).groupby([first["class"], first.in_benchmark]).agg(stars="size", above_limit="sum"))


if __name__ == "__main__":
    {"benchmark": benchmark, "inject": inject, "flip": flip}[sys.argv[1]]()
