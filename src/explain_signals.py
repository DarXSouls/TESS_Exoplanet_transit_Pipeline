"""Sort the planet-like signals of the forward-test stars that are at the period of no TOI by their cause.

python src/explain_signals.py   -> handoff/end_to_end_extra_signals.csv, and the plots of the reported and unexplained ones

Needs the results of run_star on handoff/end_to_end_forward.txt. The causes are tried in this order:
known        a published planet has this period
alias        a multiple or fraction of a known period: without the known transits the dip is gone
leftover     the dip is gone when the transits of the stronger signals of the star are cut out more widely
variability  the light curve has bumps as strong as the dip at this period, or the star rotates with it
unexplained  none of these. That does not make it a planet.
The rules were fixed before the first run. The 12 signals they left over were then checked one by one: BY_HAND has the
4 that turned out to be explained and the 3 that others had reported before, and WHAT_IS_SEEN what the data show for
the other 5. None of them is claimed as a discovery.
A dip is gone if SNR 7.1 is not reached any more, and less than half of its depth or fewer than 2 transits are left.
"""
import io
import shutil
import sys
import urllib.parse
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from astropy.timeseries import LombScargle

from catalogs.label_tois import TOI_LABELS
from config import PROCESSED_DIR, PROJECT_ROOT
from detection.evaluate_search import same_period
from detection.transit_search import MIN_SNR, _prepare, _score
from features.measure_signals import WORKERS
from fitting.transit_fit import in_transit
from ingestion.download_stars import _read_url
from preprocessing.preprocess_lightcurve import _detrend_dataframe
from run_star import RESULTS

EXTRA = PROJECT_ROOT / "handoff/end_to_end_extra_signals.csv"
PLOTS = PROJECT_ROOT / "handoff/end_to_end_extra_plots"
ARCHIVE = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
USUAL_DURATION = 0.15  # days, where the catalogue has none
CREDIT = "github.com/eumemic/exoplanets (October 2026)"
BY_HAND = {
    (258804746, 2): ("alias", "2 times TOI-2431 b, every other transit; the cut left part of them, its published times are slightly off"),
    (347332255, 1): ("alias", "three of its dips are transits of HD 110067 b and d"),
    (63898957, 2): ("known", "TOI 261.02: same depth and duration, and ExoFOP calls its listed period of 13.04 days ambiguous"),
    (30499203, 2): ("leftover", "3 times TOI 4294.01, just beside its masked dips"),
    (124573851, 2): ("already reported", f"9.529 days, {CREDIT}"),
    (72668830, 3): ("already reported", f"2.001 days, {CREDIT}"),
    (39516274, 2): ("half of a reported 14.216-day signal", f"{CREDIT}; alternate dips are 353 +- 28 and 61 +- 38 ppm deep")}
WHAT_IS_SEEN = {
    (9989136, 3): "2 full dips, the other times show none; variable star",
    (164767175, 3): "22 shallow dips, close to the threshold; the star has two planets at 10.75 and 19.61 days",
    (189013222, 1): "depths differ by more than 10 times from dip to dip, close to the threshold; variable star",
    (317597583, 2): f"53 very shallow dips; two stars in the pixel; same period in a follow-up table of {CREDIT}, where a star 10 arcsec away could cause it",
    (359271092, 2): "65 very shallow dips, close to the threshold; crowded field"}


def published(tics):
    """Planets of the NASA Exoplanet Archive: tic, name, period, t0 and duration in days, t0 as BJD - 2457000."""
    query = ("select tic_id,pl_name,pl_orbper,pl_tranmid,pl_trandur,default_flag from ps where tic_id in ("
             + ",".join(f"'TIC {tic}'" for tic in tics) + ")")
    table = pd.read_csv(io.BytesIO(_read_url(ARCHIVE + urllib.parse.urlencode({"query": query, "format": "csv"}))))
    table = table.sort_values("default_flag", ascending=False).groupby(["tic_id", "pl_name"], as_index=False).first()  # fills gaps from other papers
    return pd.DataFrame({"tic": table.tic_id.str[4:].astype(int), "name": table.pl_name, "period": table.pl_orbper,
                         "t0": table.pl_tranmid - 2457000, "duration": table.pl_trandur / 24})


def _near(time, period, t0, reach):
    """Within reach of a transit. Without a period there is one transit only."""
    away = time - t0 if not period > 0 else (time - t0 + period / 2) % period - period / 2
    return np.abs(away) < reach


def left_over(binned, signal, cut):
    """SNR, share of the depth and number of transits of a signal without the points in cut."""
    t, y, dy = binned
    period, t0, duration = signal
    inside = _near(t, period, t0, duration / 2)
    rest = inside & ~cut
    if not rest.any():
        return 0.0, 0.0, 0
    kept = [column[~cut] for column in binned]
    return _score(*kept, period, t0, duration), (1 - y[rest]).mean() / (1 - y[inside]).mean(), len(np.unique(np.round((t[rest] - t0) / period)))


def gone(left):
    snr, depth, transits = left
    return snr < MIN_SNR and (depth < 0.5 or transits < 2)


def bumps(binned, signal):
    """SNR of the strongest upward bump at the same period, over the SNR of the dip."""
    t, y, dy = binned
    period, t0, duration = signal
    shifts = np.arange(duration, period - duration, duration / 2)
    return max((_score(t, 2 - y, dy, period, t0 + shift, duration) for shift in shifts), default=0.0) / max(_score(t, y, dy, period, t0, duration), 1e-9)


def rotation(lightcurve):
    """Period and power of the strongest slow variation, before detrending."""
    flux = lightcurve.DETRENDED_FLUX * lightcurve.TREND
    table = pd.DataFrame({"t": lightcurve.TIME, "y": flux}).groupby(np.floor(lightcurve.TIME * 24)).median()
    frequency = np.arange(1 / 14, 1 / 0.3, 0.2 / (table.t.iloc[-1] - table.t.iloc[0]))
    power = LombScargle(table.t.to_numpy(), table.y.to_numpy()).power(frequency)
    return 1 / frequency[np.argmax(power)], power.max()


def explain(job):
    signal, known, stronger = job
    lightcurve = pd.read_parquet(next(PROCESSED_DIR.glob(f"*/parquet/TIC_{signal.tic}/lightcurve.parquet")))
    place = signal.period_days, signal.t0_btjd, signal.duration_hours / 24
    binned = _prepare(_detrend_dataframe(lightcurve, in_transit(lightcurve.TIME, place)))
    t = binned[0]
    row = {"tic": signal.tic, "signal": signal.signal, "cause": "unexplained", "because": ""}

    same = known[same_period(known.period, signal.period_days)]
    if len(same):
        row |= {"cause": "known", "because": same.name.iloc[0]}
    reaches = known.duration.fillna(USUAL_DURATION)
    cuts = [_near(t, *planet, reach) for planet, reach in zip(known[["period", "t0"]].to_numpy(), reaches)]
    left = left_over(binned, place, np.any(cuts, axis=0))
    row |= dict(zip(["known_cut_snr", "known_cut_depth", "known_cut_transits"], left))
    if row["cause"] == "unexplained" and gone(left):
        alone = [left_over(binned, place, cut) for cut in cuts]
        main = int(np.argmin([depth if transits > 1 else 0 for _, depth, transits in alone]))
        ratio = signal.period_days / known.period.iloc[main]
        simple = Fraction(ratio).limit_denominator(5) if ratio > 0 else 0  # larger fractions fit any period
        text = f"{simple} of " if simple and abs(ratio / float(simple) - 1) < 0.002 else "some transits of "
        row |= {"cause": "alias", "because": (text if gone(alone[main]) else "several of the known, most of all ") + known.name.iloc[main]}

    cut = np.zeros(len(t), bool)
    for other in stronger.itertuples():
        cut |= _near(t, other.period_days, other.t0_btjd, 2 * other.duration_hours / 24)
    left = left_over(binned, place, cut)
    row |= dict(zip(["wide_cut_snr", "wide_cut_depth", "wide_cut_transits"], left))
    if row["cause"] == "unexplained" and len(stronger) and gone(left):
        row |= {"cause": "leftover", "because": "signal " + ", ".join(map(str, stronger.signal))}

    row["bumps"] = bumps(binned, place)
    row["rotation_days"], row["rotation_power"] = rotation(lightcurve)
    turns = min(abs(signal.period_days / row["rotation_days"] / times - 1) for times in (0.5, 1, 2)) < 0.05 and row["rotation_power"] > 0.1
    if row["cause"] == "unexplained" and (row["bumps"] > 0.7 or turns):
        row |= {"cause": "variability", "because": "bumps as strong as the dip" if row["bumps"] > 0.7 else "rotation period of the star"}
    row["by_hand"] = row["cause"] == "unexplained" and (signal.tic, signal.signal) in BY_HAND
    if row["by_hand"]:
        row["cause"], row["because"] = BY_HAND[signal.tic, signal.signal]
    elif row["cause"] == "unexplained":
        row["because"] = WHAT_IS_SEEN.get((signal.tic, signal.signal), "")
    return row


def main():
    signals = pd.read_csv(RESULTS / "end_to_end_forward_signals.csv")
    strong = signals[signals.snr >= MIN_SNR]
    tois = pd.read_csv(TOI_LABELS, low_memory=False)[["tic", "toi", "period", "t0", "duration"]]
    tois["name"] = "TOI " + tois.toi.map("{:.2f}".format)
    at_toi = [same_period(tois.period[tois.tic == row.tic], row.period_days).any() for row in strong.itertuples()]
    extra = strong[(strong.verdict == "planet-like") & ~np.array(at_toi)]
    known = pd.concat([published(extra.tic.unique()), tois[tois.tic.isin(extra.tic)].drop(columns="toi")])
    jobs = [(row, known[(known.tic == row.tic) & known.t0.notna() | (known.tic == row.tic) & same_period(known.period, row.period_days)]
             .reset_index(drop=True), strong[(strong.tic == row.tic) & (strong.snr > row.snr)]) for _, row in extra.iterrows()]
    with ProcessPoolExecutor(WORKERS) as pool:
        causes = pd.DataFrame(pool.map(explain, jobs))
    columns = ["tic", "signal", "score", "snr", "period_days", "t0_btjd", "depth_ppm", "duration_hours", "radius_earth", "transits", "sectors", "repeat", "warnings"]
    table = causes.merge(extra[columns], on=["tic", "signal"], validate="1:1").sort_values(["cause", "tic", "signal"])
    table.to_csv(EXTRA, index=False)
    print(len(table), "signals on", table.tic.nunique(), "stars\n" + table.cause.value_counts().to_string())
    print("None of these signals is claimed as a discovery.")
    print(table[["tic", "signal", "cause", "by_hand", "period_days", "snr", "depth_ppm", "because"]].round(3).to_string(index=False))
    PLOTS.mkdir(exist_ok=True)
    for row in table[~table.cause.isin(["known", "alias", "leftover", "variability"])].itertuples():
        shutil.copy(RESULTS / f"TIC_{row.tic}" / f"signal_{row.signal}.png", PLOTS / f"TIC_{row.tic}_signal_{row.signal}.png")


if __name__ == "__main__":
    main()
