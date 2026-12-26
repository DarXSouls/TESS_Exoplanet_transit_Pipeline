"""Measure the whole pipeline, from TIC number to verdict. The rules are in handoff/PLAN_END_TO_END.md.

python src/evaluate_run_star.py pick      -> handoff/end_to_end_forward.txt and end_to_end_random.txt, the stars of both tests
python -m src.run_star --list <each of them>
python src/evaluate_run_star.py forward   -> handoff/end_to_end_forward.csv, one row per TOI
python src/evaluate_run_star.py random    -> handoff/end_to_end_random.csv, the signals above SNR 7.1
"""
import re
import sys
import urllib.error
from itertools import count
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from catalogs.label_tois import BINARIES, NOW, PLANET, THEN, TOI_LABELS
from config import PROJECT_ROOT
from detection.evaluate_search import same_period
from detection.transit_search import MAX_PERIOD, MIN_SNR
from ingestion.download_stars import _read_url
from ml.confidence import _cell
from run_star import RESULTS

FORWARD, RANDOM = PROJECT_ROOT / "handoff/end_to_end_forward.txt", PROJECT_ROOT / "handoff/end_to_end_random.txt"
SECTOR_LIST = "https://archive.stsci.edu/missions/tess/download_scripts/sector/tesscurl_sector_{}_lc.sh"
RANDOM_STARS = 200


def pick():
    tois = pd.read_csv(TOI_LABELS, low_memory=False)
    FORWARD.write_text("\n".join(map(str, sorted(tois.tic[tois.set == "forward_test"].unique()))) + "\n")

    stars = set()
    for sector in count(1):
        try:
            names = _read_url(SECTOR_LIST.format(sector)).decode()
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            break
        stars.update(map(int, re.findall(r"-o tess\d+-s\d{4}-(\d{16})-\d{4}-s_lc\.fits", names)))
    known = set(pd.read_csv(NOW, low_memory=False).tid) | set(pd.read_csv(THEN).tid) | set(pd.read_csv(BINARIES, low_memory=False).tess_id)
    others = np.array(sorted(stars - known))
    print(f"{sector - 1} sectors, {len(stars)} stars with 2-minute data, {len(others)} are neither TOI nor catalogued binary")
    RANDOM.write_text("\n".join(map(str, np.random.default_rng(0).choice(others, RANDOM_STARS, replace=False))) + "\n")


def _results(path):
    return (pd.read_csv(RESULTS / f"{path.stem}_{name}.csv") for name in ("stars", "signals"))


def judge(tois, signals):
    """For each TOI: the signal at its period, if the search found one, and what became of it."""
    rows = []
    for toi in tois.itertuples():
        star = signals[signals.tic == toi.tic]
        same = star[same_period(star.period_days, toi.period)]
        strong = same[same.snr >= MIN_SNR]
        row = {"found": len(strong) > 0, "weak": len(same) > len(strong) == 0,
               "multiple": len(same) == 0 and any(same_period(star.period_days * times, toi.period).any() for times in (1 / 3, 1 / 2, 2, 3))}
        if len(strong):
            best = strong.loc[strong.snr.idxmax()]
            right = "planet-like" if toi.label in PLANET else "not planet-like"
            row |= {name: best[name] for name in ("signal", "snr", "verdict", "score", "radius_earth", "warnings")}
            row["result"] = ("not measured" if best.status != "measured" else "uncertain" if best.verdict == "uncertain"
                             else "right" if best.verdict == right else "wrong")
        else:
            row["result"] = "not found"
        rows.append(row)
    return tois.join(pd.DataFrame(rows, index=tois.index))


def forward():
    states, signals = _results(FORWARD)
    print("stars:", states.status.str.partition(":")[0].value_counts().to_dict())
    print(states[states.status.str.startswith("failed")].to_string(index=False))
    tois = pd.read_csv(TOI_LABELS, low_memory=False)
    tois = tois[tois.set == "forward_test"]
    tois = tois[["tic", "toi", "group", "label", "period", "headline", "note"]].reset_index(drop=True)
    no_data = tois.tic.isin(states.tic[states.status == "no SPOC 2-minute data"])
    short = tois.period < MAX_PERIOD
    print(f"{len(tois)} TOIs: {no_data.sum()} without 2-minute data, {(~no_data & ~short).sum()} at {MAX_PERIOD:.0f} days or more, or "
          f"without a period, {(~no_data & short).sum()} to find")
    table = judge(tois[~no_data & short].reset_index(drop=True), signals)
    table.to_csv(FORWARD.with_suffix(".csv"), index=False)
    planet = table.label.isin(PLANET)
    parts = {"headline, all": table.headline, "headline, planets": table.headline & planet, "headline, FP + FA": table.headline & ~planet,
             "headline, FP": table.headline & (table.label == "FP"), "headline, FA": table.headline & (table.label == "FA"),
             "used in steps 2, 3": table.note == "its star was used in steps 2 and 3",
             "label older": ~table.headline & (table.note != "its star was used in steps 2 and 3")}
    print(f"\n{'TOIs under 13 days':<22}{'n':>5}{'found':>7}{'right':>7}{'unc.':>6}{'wrong':>7}{'no fit':>7}   "
          f"{'found, percent':<24}{'right, of found':<24}right, of all")
    for name, rows in parts.items():
        part, found = table[rows], table[rows & table.found]
        counts = [len(part), len(found)] + [(part.result == result).sum() for result in ("right", "uncertain", "wrong", "not measured")]
        print(f"{name:<22}" + "".join(f"{value:>{width}}" for value, width in zip(counts, (5, 7, 7, 6, 7, 7))) + "   "
              + f"{_cell(part.found, part.group):<24}{_cell(found.result == 'right', found.group):<24}{_cell(part.result == 'right', part.group)}")
    missed = table[table.headline & ~table.found]
    print(f"\nnot found in the headline: {len(missed)}, of these {missed.weak.sum()} at the right period below SNR {MIN_SNR}, "
          f"{missed.multiple.sum()} at 1/3, 1/2, 2 or 3 times the period")
    strong = signals[signals.snr >= MIN_SNR]
    print(f"signals above SNR {MIN_SNR} per star with data: {len(strong) / (states.status != 'no SPOC 2-minute data').sum():.2f}")


def random():
    states, signals = _results(RANDOM)
    print("stars:", states.status.str.partition(":")[0].value_counts().to_dict())
    print(states[states.status.str.startswith("failed")].to_string(index=False))
    states = states[~states.status.str.startswith("failed") & (states.status != "no SPOC 2-minute data")]
    strong = signals[signals.snr >= MIN_SNR]
    per_star = states.tic.map(strong.groupby("tic").size()).fillna(0)
    print(f"\n{len(states)} stars searched, median {states.sectors.median():.0f} sectors")
    print(f"signals above SNR {MIN_SNR}: {len(strong)}, {per_star.mean():.2f} per star, {strong.repeat.sum()} of them at the period of a stronger one or half of it")
    print("stars by number of signals:", per_star.astype(int).value_counts().sort_index().to_dict())
    print("percent of stars with a signal:", _cell(per_star > 0, states.tic))
    print("verdicts:", strong.verdict.fillna("not measured").value_counts().to_dict())
    print("percent of stars with a planet-like signal:", _cell(states.planet_like > 0, states.tic))
    weak = signals[signals.snr < MIN_SNR]
    print(f"best signal below SNR {MIN_SNR}, not counted above: {len(weak)} stars, verdicts {weak.verdict.fillna('not measured').value_counts().to_dict()}")
    strong.drop(columns="note").to_csv(RANDOM.with_suffix(".csv"), index=False)
    columns = ["tic", "signal", "score", "snr", "period_days", "depth_ppm", "duration_hours", "radius_earth", "impact", "transits", "sectors", "repeat", "warnings"]
    print("\nplanet-like, to check by eye\n" + strong[strong.verdict == "planet-like"][columns].round(3).fillna("").to_string(index=False))


if __name__ == "__main__":
    {"pick": pick, "forward": forward, "random": random}[sys.argv[1]]()
