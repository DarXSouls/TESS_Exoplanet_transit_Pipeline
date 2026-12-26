"""Step 7: our frozen model against ExoMiner++ on the forward test. The rules are in handoff/PLAN_EXOMINER.md.

python src/ml/exominer.py match     -> handoff/exominer_matches.csv, reads no score of ExoMiner++
python src/ml/exominer.py compare   both models on the matched signals -> handoff/exominer_scores.csv

data/catalogs/exominer holds the two tables of https://doi.org/10.5281/zenodo.15466293 as labeled_tces.csv
(what ExoMiner++ was trained on) and unlabeled_tces.csv (the vetting catalogue).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from catalogs.label_tois import PLANET, THEN, TOI_LABELS
from config import PROJECT_ROOT
from detection.evaluate_search import same_period
from features.measure_signals import SIGNALS, _file
from ingestion.download_stars import CROWDSAP
from ml.confidence import ENOUGH, FORWARD_SCORES, GROUPS, _cell
from ml.vetting_model import _show, auc

CATALOGUE = PROJECT_ROOT / "data/catalogs/exominer"
MATCHES = PROJECT_ROOT / "handoff/exominer_matches.csv"
COMPARISON = PROJECT_ROOT / "handoff/exominer_scores.csv"
LAST_SECTOR = 67
UNLABELLED = {"TCE ID": "uid", "TIC ID": "tic", "Sector Run": "run", "Orbital Period [day]": "period", "MES": "mes"}
LABELLED = {"uid": "uid", "target_id": "tic", "label": "label", "tce_period": "period", "tce_max_mult_ev": "mes"}


def load_tces():
    """Every event of both tables, without the scores."""
    unlabelled = pd.read_csv(CATALOGUE / "unlabeled_tces.csv", usecols=list(UNLABELLED), dtype={"Sector Run": str})
    labelled = pd.read_csv(CATALOGUE / "labeled_tces.csv", usecols=list(LABELLED))
    tces = pd.concat([unlabelled.rename(columns=UNLABELLED), labelled.rename(columns=LABELLED)], ignore_index=True)
    ends = tces.uid.str.extract(r"-S(\d+)(?:-S?(\d+))?$").astype(float)
    return tces.assign(length=ends[1].fillna(ends[0]) - ends[0] + 1)


def match(signals, tces):
    """For each signal: its event in the longest sector run (then the highest MES), and how it was or was not found."""
    stars = dict(list(tces.groupby("tic")))
    rows = []
    for tic, period in zip(signals.tic, signals.period_catalogue):
        star = stars.get(tic)
        if star is None:
            rows.append({"match": "star not in the catalogue"})
            continue
        same = star[same_period(star.period, period)]
        if len(same) == 0:
            multiple = any(same_period(star.period * times, period).any() for times in (1 / 3, 1 / 2, 2, 3))
            rows.append({"match": "only at 1/3, 1/2, 2 or 3 times the period" if multiple else "star only at other periods"})
            continue
        best = same.sort_values(["length", "mes"]).iloc[-1]
        labels = same.label.dropna()
        rows.append({"match": "in the training table" if len(labels) else "matched", "uid": best.uid, "run_length": best.length,
                     "training_label": " ".join(sorted(set(labels)))})
    return pd.DataFrame(rows, index=signals.index).reindex(columns=["match", "uid", "run_length", "training_label"])


def headline():
    """The scored headline signals of step 6 with our probability."""
    scores, signals = pd.read_csv(FORWARD_SCORES), pd.read_csv(_file(SIGNALS, True))
    assert (scores.toi == signals.toi).all()
    table = scores.join(signals[[name for name in signals if name not in scores]])
    return table[table.part == "headline"].reset_index(drop=True)


def calibration_size(tces):
    """TOIs open in January 2024 and settled in August 2024: no TOI label at ExoMiner++, and a row updated since."""
    then, tois = pd.read_csv(THEN), pd.read_csv(TOI_LABELS)
    tois = tois[tois.set == "training"].rename(columns={"period": "period_catalogue"}).reset_index(drop=True)
    unlabelled = (match(tois, tces).match == "matched").to_numpy()
    since = tois.toi.map(then.set_index("toi").rowupdate).ge("2024-02-01").to_numpy()
    planet = tois.label.isin(PLANET).to_numpy()
    for name, rows in {"updated since February 2024": unlabelled & since, "at any time (upper limit)": unlabelled}.items():
        print(f"  {name}: {(rows & planet).sum()} planets, {(rows & ~planet).sum()} non-planets")


def main_match():
    tces, table = load_tces(), headline()
    table = table.join(match(table, tces))
    first = pd.read_csv(CROWDSAP).groupby("tic").sector.min()
    late = (table.match == "star not in the catalogue") & (table.tic.map(first) > LAST_SECTOR)
    table.loc[late, "match"] = f"star first observed after sector {LAST_SECTOR}"
    labelled = tces[tces.label.notna()]
    table["star_in_training"] = table.tic.isin(labelled.tic)
    planet, matched = table.label.isin(PLANET), table.match == "matched"
    print(pd.crosstab(table.match, planet.map({True: "planets", False: "non-planets"})).to_string())
    print("labels of those in the training table:", table.training_label.replace("", np.nan).dropna().value_counts().to_dict())
    print("matched signals whose star has another event in the training table:", (matched & table.star_in_training).sum())

    print("\nmatched, of all")
    for name in ["all", *GROUPS]:
        rows = table[name] if name != "all" else planet | True
        print(f"  {name:<9}" + "".join(f"  {kind} {(rows & k & matched).sum():>3} of {(rows & k).sum():<3}"
                                      for kind, k in {"planets": planet, "non-planets": ~planet}.items()))
    print(f"\n{'median':<18}{'class':<13}{'matched':>10}{'unmatched':>11}   p (rank test)")
    for name in ["period_catalogue", "transit_snr", "transits", "sectors", "planet_radius", "depth", "probability"]:
        for kind, k in {"planets": planet, "non-planets": ~planet}.items():
            a, b = table[k & matched][name], table[k & ~matched][name]
            print(f"{name:<18}{kind:<13}{a.median():>10.4g}{b.median():>11.4g}   {mannwhitneyu(a, b).pvalue:.3f}")
    for name, rows in {"matched": matched, "unmatched": ~matched}.items():
        print(f"our AUC, {name}: {auc(planet[rows].to_numpy(), table[rows].probability.to_numpy()):.3f}")
    print("\nsettled between January and August 2024, for the conformal test")
    calibration_size(tces)
    table[["tic", "toi", "group", "label", *GROUPS, "match", "uid", "run_length", "training_label", "star_in_training"]].to_csv(MATCHES, index=False)


def compare_models(table):
    """table: label, group, large, ours (probability) and exominer (score)."""
    table = table.assign(score=table.ours, baseline=table.exominer).reset_index(drop=True)
    planet, large = table.label.isin(PLANET).to_numpy(), table.large.to_numpy(bool)
    parts = {"all": np.full(len(table), True), "large": large, "other": ~large}
    small = {name: " (inconclusive)" * bool(min((planet & r).sum(), (~planet & r).sum()) < ENOUGH) for name, r in parts.items()}
    print(f"{'AUC (95% interval)':<28}{'plan.':>5}{'FP+FA':>6}  {'ours':<26}{'ExoMiner++':<26}ours - ExoMiner++")
    for name, r in parts.items():
        _show(name + small[name], r, planet, table)
    print(f"\n{'called correctly, percent':<40}{'n':>4}  {'ours':<24}{'ExoMiner++':<24}ours - ExoMiner++")
    for name, r in parts.items():
        for kind, k in {"planets": planet, "FP + FA": ~planet}.items():
            part = table[r & k]
            ours, theirs = ((part[model] > 0.5) == (kind == "planets") for model in ("ours", "exominer"))
            cells = [_cell(flag, part.group) for flag in (ours, theirs, ours.astype(float) - theirs)]
            print(f"{name + ' ' + kind + small[name]:<40}{len(part):>4}  {cells[0]:<24}{cells[1]:<24}{cells[2]}")


def main_compare():
    table = headline().merge(pd.read_csv(MATCHES)[["toi", "match", "uid", "star_in_training"]], on="toi", validate="1:1")
    scores = pd.concat([pd.read_csv(CATALOGUE / "unlabeled_tces.csv", usecols=["TCE ID", "ExoMiner Score"]).set_axis(["uid", "score"], axis=1),
                        pd.read_csv(CATALOGUE / "labeled_tces.csv", usecols=["uid", "score"])])
    table = table.assign(ours=table.probability, exominer=table.uid.map(scores.set_index("uid").score))
    matched = table.match == "matched"
    assert table.exominer[matched].notna().all()
    table[["tic", "toi", "group", "label", "large", "match", "uid", "ours", "exominer"]].to_csv(COMPARISON, index=False)
    compare_models(table[matched])
    print("\n--- also with the signals of the training table"), compare_models(table[table.exominer.notna()])
    print("\n--- only stars without any event in the training table"), compare_models(table[matched & ~table.star_in_training])
    both = table[matched & table.large & ~table.label.isin(PLANET)]
    wrong = pd.crosstab(both.ours > 0.5, both.exominer > 0.5)
    print("\nlarge non-planets called planet (rows: ours, columns: ExoMiner++)\n" + wrong.to_string())
    print(both[(both.ours > 0.5) & (both.exominer > 0.5)][["tic", "toi", "label", "planet_radius", "ours", "exominer"]].round(3).to_string(index=False))


if __name__ == "__main__":
    {"match": main_match, "compare": main_compare}[sys.argv[1]]()
