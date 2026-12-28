"""All stages for one star, from its catalogue number to a verdict on every signal.

python -m src.run_star 307210830          one star, TESS 2-minute data
python -m src.run_star FFI 307210830      the same star, TESS full-frame images
python -m src.run_star KIC 11446443       a Kepler star
python -m src.run_star EPIC 201367065     a K2 star
python -m src.run_star EVEREST 201367065  the same star, light curve of EVEREST 2.0
python -m src.run_star --list stars.txt   one star per line, written as above; finished stars are kept

Results are in data/results/run_star: per star TIC_<number>/signals.csv (or FFI_, KIC_, EPIC_, EVEREST_) and one plot page
per signal, and for a list also <list>_stars.csv and <list>_signals.csv. A star on disk is not downloaded again:
delete its folders in data/raw and data/processed to get newer sectors.
"""
import argparse
import functools
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one process per core already; set before numpy loads
sys.path.insert(0, str(Path(__file__).resolve().parent))

import batman
import joblib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from tqdm import tqdm

from config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR
from detection.transit_search import MAX_PERIOD, MIN_SNR, _prepare, bin_width, search_lightcurve
from features.measure_signals import FROZEN, WORKERS, measure_signal
from features.transit_features import EARTH_RADII, locate
from fitting.transit_fit import MINUTES_PER_DAY, bin_average, in_transit
from ingestion.download_stars import _read_sector, fetch_star
from ingestion.other_data import NO_DATA, crowdsap, find_files, kepler_files, parse_star, read_file, split, star_values
from ml.confidence import RULES, _apply, rescale
from preprocessing.preprocess_lightcurve import _detrend_dataframe, preprocess_target
from preprocessing.preprocessing_models.input_models import PreprocessInput

RESULTS = RESULTS_DIR / "run_star"
NOTE = ("The score assumes a signal like the TESS Objects of Interest it was trained on. It is not the chance that a new "
        f"signal is a planet. The search stops at periods of {MAX_PERIOD:.0f} days.")
VERDICTS = {"planet": "planet-like", "not planet": "not planet-like", "uncertain": "uncertain"}
TOO_WEAK = "no verdict: signal too weak"  # the models never learned what noise looks like
SOLAR_RADIUS_AU = 0.00465047
FITTED = {"period_days": ("period", 1), "t0_btjd": ("t0", 1), "depth_ppm": ("depth", 1e6), "duration_hours": ("duration", 24),
          "impact": ("impact", 1), "orbit_star_radii": ("axis_ratio", 1)}
COLUMNS = ["tic", "star", "signal", "status", "verdict", "score", "warnings", "snr", "repeat", "sectors", "transits",
           *(name + end for name in ["period_days", "t0_btjd", "depth_ppm", "duration_hours", "radius_ratio", "radius_earth",
                                     "impact", "orbit_star_radii", "orbit_au", "temperature_k"] for end in ("", "_low", "_high")), "note"]
STATE = ["tic", "star", "status", "sectors", "signals", "planet_like", "seconds"]
INK, MUTED, POINTS, BLUE, ORANGE = "#191919", "#666666", "#b8b8b8", "#257de0", "#f47230"


@functools.cache
def _frozen():
    return joblib.load(FROZEN), json.loads(RULES.read_text())


def load_star(name, files):
    """The clean light curve of a star, and its CROWDSAP by sector. Downloads what is not on disk."""
    kind, number = split(name)
    raw = next(RAW_DIR.glob(f"*/parquet/{name}/lightcurve.parquet"), None)
    if raw is None:
        error = fetch_star(name, "science_sector", kepler_files(number) if kind == "KIC" else files, lambda path: _read_sector(path, number) if kind == "TIC" else read_file(path, name))
        if error:
            raise RuntimeError(f"download failed, {error}")
        raw = RAW_DIR / f"science_sector/parquet/{name}/lightcurve.parquet"
    clean = next(PROCESSED_DIR.glob(f"*/parquet/{name}/lightcurve.parquet"), None)
    if clean is None:
        clean = preprocess_target(PreprocessInput(number, None, "run_star", raw, name)).parquet_file
    files = [path for path in RAW_DIR.glob(f"*/fits/{name}/*.fits") if "everest" not in path.name]  # those have no CROWDSAP
    return pd.read_parquet(clean), pd.Series(dict(map(crowdsap, files)), dtype=float)


def cut_others(lightcurve, found, i):
    """Cut out the transits of the other signals, as in training. Two exceptions, because here nobody has checked
    the others: a signal at the same, half or double period can be the secondary eclipse of this one and is
    evidence, and the transits of the signal itself always stay."""
    own = found.loc[i, ["period", "t0", "duration"]]
    cut = np.zeros(len(lightcurve), bool)
    for _, other in found[(found.snr >= MIN_SNR) & (found.index != i)].iterrows():
        if min(abs(own.period / other.period / times - 1) for times in (0.5, 1, 2)) > 0.01:
            cut |= in_transit(lightcurve.TIME, other[["period", "t0", "duration"]]).to_numpy()
    return lightcurve[~cut | in_transit(lightcurve.TIME, own).to_numpy()]


def _interval(value, low, high, *errors):
    """Add relative errors of the star to both sides of an interval."""
    error = np.sqrt(sum(np.square(error) for error in errors))
    return value - np.hypot(value - low, value * error), value + np.hypot(high - value, value * error)


def finish(table, star):
    """Score the measured signals and add everything that needs the star. One row per signal, in COLUMNS."""
    frozen, rules = _frozen()
    done = table.status == "measured"
    if done.any():
        scored = _apply(table[done], frozen["models"], frozen["baseline"], rules)
        scored["radius_ratio_low"], scored["radius_ratio_high"] = rescale(scored, rules["radius_ratio_scale"]["scale"])
        scored["verdict"] = scored.verdict_3.map(VERDICTS)
        for name, (column, unit) in FITTED.items():
            for end in ("", "_low", "_high"):
                scored[name + end] = unit * scored[column + end]
        radius_error, teff_error = np.nan_to_num([star.radius_error / star.radius, star.teff_error / star.teff])
        size = star.radius * EARTH_RADII
        scored["radius_earth"] = scored.radius_ratio * size
        scored["radius_earth_low"], scored["radius_earth_high"] = _interval(
            scored.radius_earth, scored.radius_ratio_low * size, scored.radius_ratio_high * size, radius_error)
        size = star.radius * SOLAR_RADIUS_AU
        scored["orbit_au"] = scored.axis_ratio * size
        scored["orbit_au_low"], scored["orbit_au_high"] = _interval(
            scored.orbit_au, scored.axis_ratio_low * size, scored.axis_ratio_high * size, radius_error)
        warmth = [star.teff / np.sqrt(2 * scored["axis_ratio" + end]) for end in ("", "_high", "_low")]  # black planet, heat spread evenly
        scored["temperature_k"] = warmth[0]
        scored["temperature_k_low"], scored["temperature_k_high"] = _interval(*warmth, teff_error)
        table = pd.concat([scored, table[~done]]).sort_index()
    missing = [name for name, value in {"radius": star.radius, "radius error": star.radius_error, "gravity": star.logg,
                                        "temperature": star.teff}.items() if not np.isfinite(value)]
    table = table.reindex(columns=[*dict.fromkeys([*COLUMNS, *table, "crowdsap"])])
    table["verdict"] = table.verdict.astype(object).mask(table.snr < MIN_SNR, TOO_WEAK)
    table["note"] = NOTE
    table["warnings"] = ["; ".join(text for text, applies in {
        "above 8 Earth radii, needs a mass measurement": row.radius_earth > 8,
        "grazing": row.impact > 0.8,
        "crowded": row.crowdsap < 0.8,
        "missing star values: " + ", ".join(missing): bool(missing),
        "judge was trained on TESS data only": str(row.star).startswith(("KIC", "EPIC", "EVEREST")),
        f"SNR below {MIN_SNR}": row.snr < MIN_SNR}.items() if applies) for row in table.itertuples()]
    return table


def plot_page(path, row, lightcurve, place):
    """The whole light curve, the folded transit with the fit, and the numbers."""
    flat = _detrend_dataframe(lightcurve, in_transit(lightcurve.TIME, place))
    t, y, _ = _prepare(flat)
    low, high = np.percentile(y, [0.5, 99.5])
    inside = in_transit(t, (row.period, row.t0, row.duration / 2))
    if inside.any():
        low = min(low, np.percentile(y[inside], 2))
    room = 0.15 * (high - low)

    page = Figure(figsize=(11.7, 8.3), facecolor="white", layout="constrained")
    top, bottom = page.subfigures(2, 1, height_ratios=[1, 1.35])
    whole = top.subplots()
    gaps = np.diff(t, prepend=t[0])
    day = np.cumsum(np.where(gaps > 1, 1, gaps))  # gaps of months would squeeze the data into slivers
    whole.plot(day, y, ",", color=MUTED, rasterized=True)
    centres = row.t0 + row.period * np.arange(np.ceil((t[0] - row.t0) / row.period), (t[-1] - row.t0) / row.period)
    nearest = np.searchsorted(t, centres).clip(1, len(t) - 1)
    seen = np.minimum(abs(t[nearest] - centres), abs(t[nearest - 1] - centres)) < row.duration / 2
    whole.plot(day[nearest[seen]], np.full(seen.sum(), low - 0.6 * room), "^", ms=5, color=ORANGE, label="transit")
    whole.set(xlabel="Days of data, longer gaps cut to one day", ylabel="Flux", ylim=(low - room, high + room), xlim=(day[0], day[-1]))
    whole.legend(loc="upper right", frameon=False)
    whole.set_title(f"{row.star}, signal {row.signal}: {row.verdict}", loc="left", color=INK, fontsize=14)

    folded, words = bottom.subplots(1, 2, width_ratios=[1.5, 1])
    hours = 24 * ((t - row.t0 + row.period / 2) % row.period - row.period / 2)
    reach = 24 * min(1.5 * row.duration, row.period / 2)
    near = np.abs(hours) < reach
    folded.plot(hours[near], y[near], ".", ms=3, color=POINTS, rasterized=True, label=f"{MINUTES_PER_DAY * bin_width(t):.0f}-minute bins")
    edges = np.linspace(-reach, reach, 31)
    average = pd.Series(y[near]).groupby(np.digitize(hours[near], edges)).mean()
    folded.plot((edges[average.index - 1] + edges[average.index]) / 2, average, "o", ms=6, color=BLUE, mec="white", label="average")
    params = batman.TransitParams()
    params.t0, params.per, params.rp, params.a, params.ecc, params.w = 0.0, row.period, row.radius_ratio, row.axis_ratio, 0.0, 90.0
    params.inc = np.degrees(np.arccos(min(row.impact / row.axis_ratio, 1.0)))
    params.limb_dark, params.u = "quadratic", [0.3, 0.25]  # the middle of the range the fit allows
    weights = bin_average(bin_width(t))
    side = len(weights) // 2
    minutes = np.arange(-60 * reach - side, 60 * reach + side + 1)
    model = np.convolve(batman.TransitModel(params, minutes / MINUTES_PER_DAY).light_curve(params), weights, "valid")
    folded.plot(minutes[side:-side] / 60, model, "-", lw=2, color=ORANGE, label="fit")
    folded.set(xlabel="Hours from mid-transit", ylabel="Flux", xlim=(-reach, reach))
    folded.legend(loc="lower right", frameon=False)
    for axis in (whole, folded):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(colors=MUTED)
        axis.ticklabel_format(useOffset=False)

    def number(name, digits):
        return "unknown" if not np.isfinite(row[name]) else f"{row[name]:.{digits}f}  ({row[name + '_low']:.{digits}f} to {row[name + '_high']:.{digits}f})"

    lines = [("Period, days", number("period_days", 5)), ("Transit time, BTJD", number("t0_btjd", 4)), ("Depth, ppm", number("depth_ppm", 0)),
             ("Duration, hours", number("duration_hours", 2)), ("Radius ratio", number("radius_ratio", 4)),
             ("Radius, Earth", number("radius_earth", 2)), ("Impact parameter", number("impact", 2)),
             ("Orbit, star radii", number("orbit_star_radii", 2)), ("Orbit, AU", number("orbit_au", 4)),
             ("Temperature, K", number("temperature_k", 0)), ("Search SNR", f"{row.snr:.1f}"), ("Transits, sectors", f"{row.transits:.0f}, {row.sectors}"),
             ("Score", f"{row.score:.2f}")]
    words.axis("off")
    for place_, (name, value) in enumerate(lines):
        words.text(0, 1 - 0.062 * place_, name, color=MUTED, va="top", transform=words.transAxes)
        words.text(0.38, 1 - 0.062 * place_, value, color=INK, va="top", transform=words.transAxes)
    notes = [f"Warning: {text}" for text in row.warnings.split("; ") if text]
    words.text(0, 1 - 0.062 * len(lines) - 0.02, "\n".join(notes), color=INK, va="top", weight="bold", fontsize=9, transform=words.transAxes)
    page.supxlabel(NOTE, fontsize=8, color=MUTED)
    page.savefig(path, dpi=110)


def run_star(name, files, star):
    """Everything for one star. Returns its state; the signals are in its folder."""
    start = time.monotonic()
    folder = RESULTS / name
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    kind, number = split(name)
    tic = number if kind in ("TIC", "FFI") else int(star.tic) if np.isfinite(star.tic) else None
    state = {"tic": tic, "star": name.replace("_", " "), "status": "done", "sectors": 0, "signals": 0, "planet_like": 0}
    table = pd.DataFrame(columns=COLUMNS)
    try:
        if files is None:
            state["status"] = NO_DATA[kind]
        else:
            lightcurve, crowdsap = load_star(name, files)
            state["sectors"] = lightcurve.SECTOR.nunique()
            found = search_lightcurve(lightcurve)
            if found.empty:
                state["status"] = "no signal"
            else:
                table = _measure({"tic": tic, "star": state["star"]}, lightcurve, crowdsap, found, star, folder)
                strong = table.snr >= MIN_SNR
                state |= {"signals": int(strong.sum()), "planet_like": int((strong & (table.verdict == "planet-like")).sum())}
                if not strong.any():
                    state["status"] = f"no signal above SNR {MIN_SNR}"
    except Exception as error:  # one bad star must not stop a list; the reason is in the output
        state["status"] = f"failed: {type(error).__name__}: {error}"
    table[COLUMNS].to_csv(folder / "signals.csv", index=False)
    state["seconds"] = round(time.monotonic() - start, 1)
    part = folder / "star.part"
    part.write_text(json.dumps(state))
    part.replace(folder / "star.json")  # last, and complete at once: it marks the star as finished
    return state


def _measure(names, lightcurve, crowdsap, found, star, folder):
    crowdsap = crowdsap.reindex(lightcurve.SECTOR.unique()).median()
    rows, inputs = [], []
    for i, signal in found.iterrows():
        row = {**names, "signal": i + 1, "status": "measured", "snr": signal.snr, "repeat": signal["repeat"],
               "sectors": lightcurve.SECTOR.nunique(), "crowdsap": crowdsap}
        alone, place = cut_others(lightcurve, found, i), None
        try:
            place = locate(alone, signal.period)
            row |= measure_signal(alone, place, crowdsap, star.logg, star.radius)
        except Exception as error:  # the other signals can still be good
            row |= {"status": f"{type(error).__name__}: {error}", "period_days": signal.period, "t0_btjd": signal.t0}
        rows.append(row)
        inputs.append((alone, place))
    table = finish(pd.DataFrame(rows), star)
    for (_, row), (alone, place) in zip(table.iterrows(), inputs):
        if row.status == "measured":
            plot_page(folder / f"signal_{row.signal}.png", row, alone, place)
    return table


def _finished(name):
    path = RESULTS / name / "star.json"
    state = json.loads(path.read_text()) if path.exists() else {"status": "failed"}
    return None if state["status"].startswith("failed") else state


def run_list(names, keep=True):
    """Run many stars at once. Returns their states and signals."""
    states = {name: state for name in names if keep and (state := _finished(name))}
    todo = [name for name in names if name not in states]
    on_disk = {path.parent.name for path in RAW_DIR.glob("*/parquet/*/lightcurve.parquet")}
    archive = find_files([name for name in todo if name not in on_disk])
    values = star_values(todo)
    with ProcessPoolExecutor(min(WORKERS, max(len(todo), 1))) as pool:
        jobs = {pool.submit(run_star, name, [] if name in on_disk else archive.get(name), values.loc[name]): name for name in todo}
        for job in tqdm(as_completed(jobs), total=len(jobs), mininterval=30, disable=len(jobs) < 2):
            states[jobs[job]] = job.result()
    signals = [table for name in names if len(table := pd.read_csv(RESULTS / name / "signals.csv"))]
    tables = pd.DataFrame([states[name] for name in names], columns=STATE), pd.concat(signals) if signals else pd.DataFrame(columns=COLUMNS)
    return tuple(table.astype({"tic": "Int64"}) for table in tables)  # blank for a Kepler or K2 star without a TIC number


def read_list(path):
    """The stars of a list, each once, and the lines that are no star. Blank lines are skipped."""
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines() if line.strip()]
    names = {line: parse_star(line) for line in lines}
    return list(dict.fromkeys(name for name in names.values() if name)), [line for line, name in names.items() if not name]


def main():
    parser = argparse.ArgumentParser(description="Search a star for transits and judge every signal.", epilog=NOTE)
    parser.add_argument("star", nargs="*", help="TIC number, or FFI, KIC, EPIC or EVEREST and the number")
    parser.add_argument("--list", type=Path, help="text file with one star per line")
    options = parser.parse_args()
    if bool(options.star) == bool(options.list):
        parser.error("give one star, or a list")
    RESULTS.mkdir(parents=True, exist_ok=True)
    if options.list:
        names, wrong = read_list(options.list)
        for line in wrong:
            print(f"skipped, not a star: {line!r}")
        states, signals = run_list(names)
        states = pd.concat([states, pd.DataFrame({"star": wrong, "status": "skipped: not a star"})], ignore_index=True)
        states = states.astype(dict.fromkeys(["sectors", "signals", "planet_like"], "Int64"))
        states.to_csv(RESULTS / f"{options.list.stem}_stars.csv", index=False)
        signals.to_csv(RESULTS / f"{options.list.stem}_signals.csv", index=False)
        print(states.status.str.partition(":")[0].value_counts().to_string(header=False))
    else:
        name = parse_star(" ".join(options.star))
        if not name:
            parser.error(f"not a star: {' '.join(options.star)}")
        states, signals = run_list([name], keep=False)
        print(f"{states.star[0]}: {states.status[0]}, {states.sectors[0]} sectors")
    if len(signals):
        print(signals[["star", "signal", "verdict", "score", "snr", "period_days", "radius_earth", "warnings", "status"]].round(4).fillna("").to_string(index=False))
    print(f"\n{NOTE}\nResults: {RESULTS}")


if __name__ == "__main__":
    main()
