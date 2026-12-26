"""Stage 4, second half: planet or false positive? Uses the output of features/measure_signals.py.

python src/ml/vetting_model.py   -> handoff/vetting_scores.csv

Every score comes from models that never saw the star or its group. It is the average over SEEDS ways to cut
the training set into folds. The forward test is not in the input.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from catalogs.label_tois import PLANET
from config import PROJECT_ROOT
from features.measure_signals import SIGNALS
from features.transit_features import FEATURES

SCORES = PROJECT_ROOT / "handoff/vetting_scores.csv"
BASELINE = ["period", "depth"]
FOLDS, SEEDS, RESAMPLES = 10, 5, 2000
SECTOR_GROUPS = {"1-3 sectors": (1, 3), "4-8 sectors": (4, 8), "9+ sectors": (9, 999)}
KEPT = 0.9  # share of planets kept when a yes or no is needed


def new_model(seed=0):
    # small trees and slow learning, for about 1,700 examples; set once, not tuned
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=8, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=seed)


def out_of_fold(table, features, shuffled=(), seeds=SEEDS, keep=None):
    """Score every row. Models learn from the rows with complete star values only.

    shuffled: features to scramble in the rows that are scored. Returns one more column for each.
    keep: a list that receives the trained models.
    """
    planet = table.label.isin(PLANET).to_numpy()
    complete = table.complete.to_numpy(bool)
    x = table[features].to_numpy(float)
    scores = np.zeros((len(table), 1 + len(shuffled)))
    for seed in range(seeds):
        random = np.random.default_rng(seed)
        folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        for train, test in folds.split(x, planet, table.group):
            train = train[complete[train]]
            model = new_model(seed).fit(x[train], planet[train])
            if keep is not None:
                keep.append(model)
            scores[test, 0] += model.predict_proba(x[test])[:, 1] / seeds
            for column, name in enumerate(shuffled, 1):
                scrambled = x[test].copy()
                scrambled[:, features.index(name)] = random.permutation(scrambled[:, features.index(name)])
                scores[test, column] += model.predict_proba(scrambled)[:, 1] / seeds
    return scores


def auc(planet, score):
    """Chance that a planet scores higher than a false positive."""
    n = planet.sum()
    if n in (0, len(planet)):
        return np.nan
    return (rankdata(score)[planet].sum() - n * (n + 1) / 2) / (n * (len(planet) - n))


def intervals(planet, groups, *scores):
    """AUC of every score, and of the first minus the second: value and 95% interval, resampling whole groups."""
    random = np.random.default_rng(0)
    members = list(pd.Series(np.arange(len(planet))).groupby(np.asarray(groups)).indices.values())

    def values(rows):
        found = [auc(planet[rows], score[rows]) for score in scores]
        return found + [found[0] - found[1]] if len(scores) > 1 else found

    draws = [values(np.concatenate([members[i] for i in random.integers(0, len(members), len(members))]))
             for _ in range(RESAMPLES)]
    return list(zip(values(np.arange(len(planet))), *np.nanpercentile(draws, [2.5, 97.5], axis=0)))


def _show(name, rows, planet, table):
    p, t = planet[rows], table[rows]
    if min(p.sum(), (~p).sum()) < 5:
        print(f"{name:<28}{p.sum():>5}{(~p).sum():>5}   too few to score")
        return
    cells = [f"{value:.3f} ({low:.3f} to {high:.3f})" for value, low, high in
             intervals(p, t.group, t.score.to_numpy(), t.baseline.to_numpy())]
    print(f"{name:<28}{p.sum():>5}{(~p).sum():>5}   " + "   ".join(cells))


def main():
    everything = pd.read_csv(SIGNALS)
    assert set(everything.set) == {"training", "binary_test"}
    training = everything[everything.set == "training"].reset_index(drop=True)
    kind = training.label.where(~training.label.isin(PLANET), "planet")
    measured = training.status == "measured"
    print("signals by class\n" + pd.DataFrame({
        "all": kind.value_counts(), "not measured": kind[~measured].value_counts(),
        "no star values": kind[measured & ~training.complete].value_counts(),
        "main result": kind[measured & training.complete].value_counts()}).fillna(0).astype(int).to_string())

    table = training[measured].reset_index(drop=True)
    scores = out_of_fold(table, FEATURES, shuffled=FEATURES)
    table["score"], table["baseline"] = scores[:, 0], out_of_fold(table, BASELINE)[:, 0]
    training.merge(table[["toi", "score", "baseline"]], on="toi", how="left")[
        ["tic", "toi", "group", "label", "status", "complete", "sectors", "score", "baseline"]].to_csv(SCORES, index=False)

    main_result = table.complete.to_numpy(bool)
    planet = table.label.isin(PLANET).to_numpy()
    print(f"\n{'AUC (95% interval)':<28}{'plan.':>5}{'FP+FA':>6}  {'full model':<26}{'period and depth':<26}difference")
    _show("all", main_result, planet, table)
    groups = {name: table.sectors.between(*limits) for name, limits in SECTOR_GROUPS.items()}
    groups |= {"grazing (impact > 0.8)": table.impact > 0.8, "crowded (CROWDSAP < 0.8)": table.crowdsap < 0.8,
               "large (> 8 Earth radii)": table.planet_radius > 8, "planets against FP": table.label != "FA",
               "planets against FA": table.label != "FP"}
    for name, rows in groups.items():
        _show(name, main_result & rows.to_numpy(), planet, table)
    _show("without star values", ~main_result, planet, table)

    print("\nleak check: AUC of the number of sectors alone")
    for name, rows in {"all": table.sectors > 0, **{name: groups[name] for name in SECTOR_GROUPS}}.items():
        rows = main_result & rows.to_numpy()
        print(f"  {name:<14}" + "{:.3f} ({:.3f} to {:.3f})".format(
            *intervals(planet[rows], table.group[rows], table.sectors[rows].to_numpy(float))[0]))

    print("\nimportance: AUC lost when one feature is scrambled")
    lost = pd.Series({name: auc(planet[main_result], scores[main_result, 0]) - auc(planet[main_result], scores[main_result, i])
                      for i, name in enumerate(FEATURES, 1)}).sort_values(ascending=False)
    print(lost.round(4).to_string())

    learn = table[main_result]
    model = new_model().fit(learn[FEATURES].to_numpy(float), planet[main_result])
    binaries = everything[(everything.set == "binary_test") & (everything.status == "measured")]
    usable = binaries[binaries.complete]
    score = model.predict_proba(usable[FEATURES].to_numpy(float))[:, 1]
    planets = learn.score[planet[main_result]].to_numpy()
    limit = np.quantile(planets, 1 - KEPT)
    print(f"\nat the score that keeps {KEPT:.0%} of the planets, rejected:")
    for name in ("FP", "FA"):
        print(f"  {name}: {np.mean(learn.score[learn.label == name] < limit):.0%} of {(learn.label == name).sum()}")
    print(f"  catalogued binaries that are not TOIs: {np.mean(score < limit):.0%} of {len(usable)} "
          f"({(everything.set == 'binary_test').sum() - len(binaries)} not measured, {len(binaries) - len(usable)} without star "
          f"values); AUC against planets {auc(np.r_[planets > -1, score < -1], np.r_[planets, score]):.3f}")


if __name__ == "__main__":
    main()
