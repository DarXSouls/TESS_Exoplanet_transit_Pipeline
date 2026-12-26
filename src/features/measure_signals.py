"""Search, fit and measure the signals of the training set, and of the catalogued binaries on disk.

python src/features/measure_signals.py stars     star values missing from the TOI table -> handoff/tic_stars.csv
python src/features/measure_signals.py search    -> handoff/training_search.csv
python src/features/measure_signals.py measure   -> handoff/training_signals.csv

With "forward" after the command it does the same for the forward test, into handoff/forward_*.csv, and needs the
frozen models of ml/confidence.py. "process forward" comes first: it preprocesses those light curves again.
Everything else is filtered out in load_signals, before any light curve is opened.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one process per core already; set before numpy loads
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from tqdm import tqdm

from catalogs.label_tois import BINARY_LABELS, TOI_LABELS
from config import MASTER_CATALOG, PROCESSED_DIR, PROJECT_ROOT
from detection.evaluate_search import load_processed, same_period
from detection.transit_search import search_lightcurve
from features.transit_features import PERIOD_REACH, light_curve_features, locate, star_features
from fitting.transit_fit import SUN_AXIS, fit_transit, in_transit, star_density, summarise
from ingestion.download_stars import CROWDSAP, ask_archive
from preprocessing.batch_preprocessor import preprocess_dataset

TIC_STARS = PROJECT_ROOT / "handoff/tic_stars.csv"
SEARCH = PROJECT_ROOT / "handoff/training_search.csv"
SIGNALS = PROJECT_ROOT / "handoff/training_signals.csv"
FROZEN = PROJECT_ROOT / "handoff/frozen_models.joblib"
FORWARD_LOG = PROJECT_ROOT / "data/logs/preprocess_forward.csv"
MEASURED = PROJECT_ROOT / "data/features/signals"  # one file per star, so that a crash loses only that star
WORKERS = os.cpu_count() // 2
MIN_AXIS = 1.5  # orbit size over star radius: a planet of half the star's size still fits outside it


def _file(path, forward):
    return path.with_name("forward_" + path.name.removeprefix("training_")) if forward else path


def load_signals(forward=False):
    """The training TOIs, and the binaries that are not TOIs, whose stars are on disk. Or the forward test."""
    tois, binaries = pd.read_csv(TOI_LABELS), pd.read_csv(BINARY_LABELS)
    if forward:
        signals = tois[tois.set == "forward_test"].copy()
    else:
        signals = pd.concat([tois[tois.set == "training"], binaries[binaries.set == "binary_test"].assign(label="EB")])
    folders = {int(path.name[4:]): path.parts[-3] for path in PROCESSED_DIR.glob("*/parquet/TIC_*")}
    signals["class"] = signals.tic.map(folders)
    columns = ["tic", "toi", "group", "set", "label", "class", "period", "logg", "radius"] + ["headline", "note"] * forward
    return signals.loc[signals["class"].notna(), columns].reset_index(drop=True)


def process(forward):
    """Preprocess again the stars that were processed before a sector whose trend reaches zero was dropped."""
    assert forward, "the training stars are done"
    master = pd.read_csv(MASTER_CATALOG, low_memory=False)
    chosen = FORWARD_LOG.with_name("forward_master.csv")
    master[master.TICID.isin(load_signals(forward).tic)].to_csv(chosen, index=False)
    _, log = preprocess_dataset(chosen, FORWARD_LOG, overwrite=True)
    print(log.status.value_counts().to_string())
    print(log.loc[log.message != "Completed", ["tic_id", "status", "message"]].to_string(index=False))


def star_values(tics):
    """From the TESS Input Catalog: radius and gravity, and for the output also temperature and errors."""
    names = {"ID": "tic", "rad": "radius", "logg": "logg", "Teff": "teff", "e_rad": "radius_error", "e_Teff": "teff_error"}
    rows = ask_archive("Mast.Catalogs.Filtered.Tic", ",".join(names), {"ID": [str(tic) for tic in tics]})
    return pd.DataFrame(rows, columns=list(names)).rename(columns=names)


def stars(forward):
    tics = load_signals(forward).tic.unique()
    table = star_values(tics)[["tic", "radius", "logg"]]
    assert set(table.tic) == set(tics), "incomplete answer from the archive"
    table.sort_values("tic").to_csv(_file(TIC_STARS, forward), index=False)
    print(len(table), "stars;", table.isna().sum().to_dict(), "missing in the TESS Input Catalog")


def _search_star(star):
    folder, tic, wanted = star
    return search_lightcurve(load_processed(folder, tic), lambda periods: all(
        same_period(np.array(periods), period).any() for period in wanted)).assign(tic=tic)


def search(forward):
    jobs = [(folder, tic, periods[periods.notna()].tolist())
            for (folder, tic), periods in load_signals(forward).groupby(["class", "tic"]).period]
    with ProcessPoolExecutor(WORKERS) as pool:
        table = pd.concat(tqdm(pool.map(_search_star, jobs), total=len(jobs), mininterval=30))
    table.to_csv(_file(SEARCH, forward), index=False)
    print(len(table), "signals in", table.tic.nunique(), "of", len(jobs), "stars")


def match(signals, found):
    """The row of the search table with the period of each signal, the strongest if several, or -1."""
    rows = []
    for tic, period in zip(signals.tic, signals.period):
        same = found[(found.tic == tic) & same_period(found.period, period)]
        rows.append(same.snr.idxmax() if len(same) else -1)
    return rows


def measure_signal(alone, place, crowdsap, logg, radius):
    """Features and transit fit of one signal. The transits of other signals must be cut out first."""
    density = star_density(logg, radius)
    row = light_curve_features(alone, place, crowdsap)
    # the catalogue can put the orbit inside the star, and without any possible orbit dynesty crashes
    possible = 3 * np.log10(MIN_AXIS / SUN_AXIS) - 2 * np.log10(place[0])
    fit = summarise(fit_transit(alone, place, (max(density[0], possible), density[1])))
    row |= star_features(place, fit, density[0], radius)
    return row | {"box_duration": place[2], **{name: value for name, value in fit.items() if name != "impact"}}


def _measure_star(job):
    """Every signal of one star. The transits of its other known signals are cut out first."""
    folder, tic, signals, found, crowdsap = job
    done = MEASURED / f"TIC_{tic}.parquet"
    if done.exists():
        return pd.read_parquet(done)
    star = load_processed(folder, tic)
    crowdsap = crowdsap[star.SECTOR.unique()].median()
    rows = []
    for signal in signals:
        row = {**signal, "sectors": star.SECTOR.nunique(), "status": "measured"}
        rows.append(row)
        if not signal["period_catalogue"] > 0:
            row["status"] = "no period in the TOI table"
            continue
        try:
            alone = star
            for other in {other["row"] for other in signals} - {signal["row"], -1}:
                alone = alone[~in_transit(alone.TIME, found.loc[other, ["period", "t0", "duration"]])]
            if signal["row"] >= 0:
                place = locate(alone, found.period[signal["row"]])
            else:
                place = locate(alone, signal["period_catalogue"], PERIOD_REACH)
            row |= measure_signal(alone, place, crowdsap, signal["logg"], signal["radius"])
        except Exception as error:  # one bad signal must not stop the others; the reason goes to the table
            row["status"] = f"{type(error).__name__}: {error}"
    table = pd.DataFrame(rows)
    part = done.with_suffix(".part")
    table.to_parquet(part)
    os.replace(part, done)
    return table


def _jobs(forward=False):
    signals = load_signals(forward).rename(columns={"period": "period_catalogue"})
    found, tic_stars = pd.read_csv(_file(SEARCH, forward)), pd.read_csv(_file(TIC_STARS, forward)).set_index("tic")
    for name in ("logg", "radius"):
        signals[name] = signals[name].fillna(signals.tic.map(tic_stars[name]))
    signals["complete"] = signals[["logg", "radius"]].notna().all(axis=1)
    signals["row"] = match(signals.rename(columns={"period_catalogue": "period"}), found)
    crowdsap = pd.read_csv(CROWDSAP).set_index(["tic", "sector"]).crowdsap
    return [(rows["class"].iloc[0], tic, rows.to_dict("records"), found[found.tic == tic], crowdsap[tic])
            for tic, rows in signals.groupby("tic")]


def measure(forward):
    """Stars that are in MEASURED already are not measured again: empty it after a change of the code."""
    MEASURED.mkdir(parents=True, exist_ok=True)
    jobs = _jobs(forward)
    with ProcessPoolExecutor(WORKERS) as pool:
        table = pd.concat(tqdm(pool.map(_measure_star, jobs), total=len(jobs), mininterval=30))
    table.insert(6, "found", table.pop("row") >= 0)
    table.to_csv(_file(SIGNALS, forward), index=False)
    print(pd.crosstab(table.status, table.label).to_string())
    print(pd.crosstab(table.label, table.found).to_string())


if __name__ == "__main__":
    forward = sys.argv[2:] == ["forward"]
    assert not forward or FROZEN.exists(), "the forward test stays closed until the models are frozen"
    {"process": process, "stars": stars, "search": search, "measure": measure}[sys.argv[1]](forward)
