"""Stage 5: a calibrated planet probability, and a verdict of planet, not planet or uncertain.

python src/ml/confidence.py rehearse   the whole method on held-out training stars
python src/ml/confidence.py freeze     -> handoff/frozen_models.joblib and handoff/frozen_rules.json
python src/ml/confidence.py sizes      group sizes of the forward test, before it is scored
python src/ml/confidence.py score      the forward test, once -> handoff/forward_scores.csv

handoff/PLAN.md has the rules. Nothing here may change once the forward test is scored.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from catalogs.label_tois import PLANET
from config import PROJECT_ROOT
from features.measure_signals import FROZEN, SIGNALS, _file
from features.transit_features import FEATURES
from fitting.evaluate_fit import INJECTIONS
from ml.vetting_model import BASELINE, FOLDS, RESAMPLES, SCORES, _show, auc, out_of_fold

RULES = PROJECT_ROOT / "handoff/frozen_rules.json"
FORWARD_SCORES = PROJECT_ROOT / "handoff/forward_scores.csv"
COVERAGE = 0.9
ENOUGH = 50  # planets, and non-planets: a group with fewer is inconclusive
GROUPS = ["grazing", "crowded", "large", "rest"]
VERSIONS = {"verdict_1": "1 one threshold", "verdict_2": "2 by class", "verdict_3": "3 by class and group"}
SNR_EDGES = [0, 20, 50, 200, np.inf]  # measured SNR of all transits together
ONE_SIGMA = 0.6827


# ---- radius ratio intervals

def _pull(table):
    """Distance from the fitted radius ratio to the true one, in half-widths of the 68% interval on that side."""
    miss = table.true_radius_ratio - table.radius_ratio
    side = np.where(miss > 0, table.radius_ratio_high - table.radius_ratio, table.radius_ratio - table.radius_ratio_low)
    return miss.abs() / side


def _quantile(values, share):
    """The conformal quantile: a new value stays below it with at least this probability."""
    rank = int(np.ceil((len(values) + 1) * share))
    return float(np.sort(values)[rank - 1]) if rank <= len(values) else np.inf


def _snr_bin(table):
    return pd.cut(table.transit_snr.clip(lower=0) * np.sqrt(table.transits), SNR_EDGES, labels=False, include_lowest=True)


def radius_scales(injections):
    """By how much the 68% interval must be stretched in every SNR range."""
    ranges = _snr_bin(injections)
    return [_quantile(_pull(injections[ranges == i]), ONE_SIGMA) for i in range(len(SNR_EDGES) - 1)]


def rescale(table, scales):
    """The stretched lower and upper end."""
    scale = _snr_bin(table).map(dict(enumerate(scales)))
    ratio = table.radius_ratio
    return ratio - scale * (ratio - table.radius_ratio_low), ratio + scale * (table.radius_ratio_high - ratio)


def check_intervals(injections):
    """Coverage before and after, every fake transit rescaled without its own fold of stars."""
    random = np.random.default_rng(0)
    fold = random.permutation(len(injections)) % FOLDS  # every star holds one fake transit
    parts = [rescale(injections[fold == i], radius_scales(injections[fold != i])) for i in range(FOLDS)]
    low, high = (pd.concat(side).sort_index() for side in zip(*parts))
    truth = injections.true_radius_ratio
    before = truth.between(injections.radius_ratio_low, injections.radius_ratio_high)
    after = truth.between(low, high)
    scales = radius_scales(injections)
    print(f"{'measured SNR':<14}{'n':>5}  {'68% interval holds the truth':<30}{'rescaled, cross-validated':<27}scale")
    for i in [None, *range(len(scales))]:
        rows = np.full(len(injections), True) if i is None else (_snr_bin(injections) == i).to_numpy()
        name = "all" if i is None else f"{SNR_EDGES[i]} to {SNR_EDGES[i + 1]}"
        stars = np.arange(rows.sum())
        print(f"{name:<14}{rows.sum():>5}  {_cell(before[rows], stars):<30}{_cell(after[rows], stars):<27}"
              + ("" if i is None else f"{scales[i]:.2f}"))


# ---- probability and verdicts

def signal_groups(table):
    """A signal can be in several groups. Without a star radius it can be large or not, so both count."""
    groups = pd.DataFrame({"grazing": table.impact > 0.8, "crowded": table.crowdsap < 0.8,
                           "large": ~(table.planet_radius <= 8)})
    return groups.assign(rest=~(groups.grazing | groups.crowded | (table.planet_radius > 8)))


def make_rules(score, planet, groups):
    """Calibration curve and thresholds, from scores of models that did not see the signal."""
    curve = LogisticRegression(C=np.inf).fit(logit(score)[:, None], planet)
    rules = {"slope": float(curve.coef_[0, 0]), "intercept": float(curve.intercept_[0])}
    p = probability(score, rules)

    def by_class(rows):  # how improbable the true class may look before it is ruled out
        return {"planet": _quantile(1 - p[rows & planet], COVERAGE), "not planet": _quantile(p[rows & ~planet], COVERAGE)}

    one = _quantile(np.where(planet, 1 - p, p), COVERAGE)
    return rules | {"one": {"planet": one, "not planet": one}, "class": by_class(np.full(len(p), True)),
                    "group": {name: by_class(groups[name].to_numpy()) for name in GROUPS}}


def probability(score, rules):
    return expit(rules["slope"] * logit(score) + rules["intercept"])


def _verdict(p, limits):
    """Uncertain when both classes are possible, and also when neither is."""
    planet, other = 1 - p <= limits["planet"], p <= limits["not planet"]
    return np.where(planet & ~other, "planet", np.where(other & ~planet, "not planet", "uncertain"))


def verdicts(p, groups, rules):
    by_group = [np.where(groups[name], _verdict(p, rules["group"][name]), "") for name in GROUPS]
    same = [set(found) - {""} for found in zip(*by_group)]
    return {"verdict_1": _verdict(p, rules["one"]), "verdict_2": _verdict(p, rules["class"]),
            "verdict_3": [found.pop() if len(found) == 1 else "uncertain" for found in same]}


def average_score(models, table, features):
    x = table[features].to_numpy(float)
    return np.mean([model.predict_proba(x)[:, 1] for model in models], axis=0)


# ---- report

def _draws(stars):
    """How often every row counts in each resampling of whole stars."""
    star, names = pd.factorize(np.asarray(stars))
    random = np.random.default_rng(0)
    for _ in range(RESAMPLES):
        yield np.bincount(random.integers(0, len(names), len(names)), minlength=len(names))[star]


def _cell(flag, stars):
    """Share in percent, with its 95% interval."""
    flag = np.asarray(flag, float)
    if len(flag) == 0:
        return "-"
    draws = [100 * np.sum(weight * flag) / weight.sum() for weight in _draws(stars) if weight.sum()]
    return "{:.1f} ({:.1f} to {:.1f})".format(100 * flag.mean(), *np.percentile(draws, [2.5, 97.5]))


def report(table):
    """table: label, group, score, baseline, probability, verdicts and the columns that define the groups."""
    table = table.reset_index(drop=True)
    planet, groups = table.label.isin(PLANET).to_numpy(), signal_groups(table)
    rows = {"all": np.full(len(table), True), **{name: groups[name].to_numpy() for name in GROUPS}}
    small = {name: bool(min((planet & r).sum(), (~planet & r).sum()) < ENOUGH) for name, r in rows.items()}

    print(f"\n{'AUC (95% interval)':<28}{'plan.':>5}{'FP+FA':>6}  {'full model':<26}{'period and depth':<26}difference")
    for name, r in rows.items():
        _show(name + " (inconclusive)" * small[name], r, planet, table)
    _show("planets against FP", (table.label != "FA").to_numpy(), planet, table)

    p = table.probability.to_numpy()

    def quality(weight):
        curve = LogisticRegression(C=np.inf).fit(logit(p)[:, None], planet, sample_weight=weight)
        return [np.average((p - planet) ** 2, weights=weight), np.average(p, weights=weight),
                np.average(planet, weights=weight), curve.coef_[0, 0]]

    draws = np.percentile([quality(weight) for weight in _draws(table.group)], [2.5, 97.5], axis=0)
    print("\ncalibration")
    for name, value, low, high in zip(["Brier score", "mean probability", "share of planets", "slope (1 is right)"],
                                      quality(np.ones(len(p))), *draws):
        print(f"  {name:<20}{value:.3f} ({low:.3f} to {high:.3f})")
    print(f"  {'probability':<14}{'n':>5}{'mean':>7}  planets, percent")
    for limits, part in table.assign(planet=planet).groupby(pd.cut(p, [0, .1, .3, .5, .7, .9, 1]), observed=True):
        print(f"  {str(limits):<14}{len(part):>5}{100 * part.probability.mean():>7.1f}  {_cell(part.planet, part.group)}")

    print(f"\n{'percent (95% interval)':<24}{'signals':<14}{'n':>5}  {'not given the wrong verdict':<30}uncertain")
    kinds = {"planets": planet, "FP + FA": ~planet, "FP": (table.label == "FP").to_numpy(), "FA": (table.label == "FA").to_numpy()}
    for column, title in VERSIONS.items():
        for name, r in rows.items():
            for kind, k in kinds.items():
                if kind in ("FP", "FA") and name != "all":
                    continue
                part = table[r & k]
                wrong = "not planet" if kind == "planets" else "planet"
                print(f"{title:<24}{name + ' ' + kind:<14}".ljust(38) + f"{len(part):>5}  {_cell(part[column] != wrong, part.group):<30}"
                      f"{_cell(part[column] == 'uncertain', part.group)}" + "  inconclusive" * small[name])


# ---- commands

def _training():
    table = pd.read_csv(SIGNALS)
    return table[(table.set == "training") & (table.status == "measured")].reset_index(drop=True)


def _calibrated(table, features):
    """The models of the folds, and the rules from their out-of-fold scores."""
    models = []
    score = out_of_fold(table, features, keep=models)[:, 0]
    rows = table.complete.to_numpy(bool)
    rules = make_rules(score[rows], table.label.isin(PLANET).to_numpy()[rows], signal_groups(table[rows]))
    return models, rules, score


def _apply(table, models, baseline, rules):
    table = table.assign(score=average_score(models, table, FEATURES), baseline=average_score(baseline, table, BASELINE))
    table["probability"] = probability(table.score.to_numpy(), rules)
    return table.assign(**signal_groups(table), **verdicts(table.probability.to_numpy(), signal_groups(table), rules))


def rehearse():
    check_intervals(pd.read_csv(INJECTIONS).dropna(subset="transit_snr").reset_index(drop=True))
    table = _training()
    planet = table.label.isin(PLANET)
    parts = []
    for train, test in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=99).split(table, planet, table.group):
        inside = table.iloc[train].reset_index(drop=True)
        models, rules, _ = _calibrated(inside, FEATURES)
        baseline = []
        out_of_fold(inside, BASELINE, keep=baseline)
        parts.append(_apply(table.iloc[test], models, baseline, rules))
    done = pd.concat(parts)
    report(done[done.complete])
    print("\nwithout star values:\n", pd.crosstab(done.label[~done.complete], done.verdict_3[~done.complete]).to_string())


def freeze():
    assert not FORWARD_SCORES.exists(), "the forward test is scored: nothing may change any more"
    table = _training()
    models, rules, score = _calibrated(table, FEATURES)
    baseline = []
    out_of_fold(table, BASELINE, keep=baseline)
    committed = table[["toi"]].merge(pd.read_csv(SCORES), on="toi").score
    assert np.allclose(score, committed, atol=1e-6), "these are not the models behind the committed scores"
    rules["radius_ratio_scale"] = {"snr_edges": SNR_EDGES[:-1], "scale": radius_scales(pd.read_csv(INJECTIONS).dropna(subset="transit_snr"))}
    rules["scikit_learn"] = sklearn.__version__
    joblib.dump({"features": FEATURES, "models": models, "baseline_features": BASELINE, "baseline": baseline}, FROZEN, compress=3)
    RULES.write_text(json.dumps(rules, indent=2) + "\n")
    print(json.dumps(rules, indent=2), f"\n{len(models)} + {len(baseline)} models, {FROZEN.stat().st_size / 1e6:.1f} MB")


def _forward():
    """The forward test in the parts that are reported on their own."""
    table = pd.read_csv(_file(SIGNALS, True))
    table["part"] = np.select(
        [table.status != "measured", table.note == "its star was used in steps 2 and 3", ~table.headline.astype(bool), ~table.complete],
        ["not measured", "used in steps 2 and 3", "label older than the test", "no star values"], "headline")
    return table


def sizes():
    table = _forward()
    print(pd.crosstab(table.part, table.label).to_string())
    print(table[table.part == "not measured"].status.value_counts().to_string())
    headline = table[table.part == "headline"]
    planet, groups = headline.label.isin(PLANET), signal_groups(headline)
    print(f"\nheadline{'':<12}planets  FP + FA")
    for name in ["all", *GROUPS]:
        rows = groups[name] if name != "all" else groups.rest | True
        counts = (planet & rows).sum(), (~planet & rows).sum()
        print(f"{name:<20}{counts[0]:>7}{counts[1]:>9}" + "   inconclusive" * bool(min(counts) < ENOUGH))


def score():
    assert not FORWARD_SCORES.exists(), "the forward test is scored once, and that has happened"
    frozen, rules = joblib.load(FROZEN), json.loads(RULES.read_text())
    assert frozen["features"] == FEATURES and rules["scikit_learn"] == sklearn.__version__
    everything = _forward()
    table = _apply(everything[everything.part != "not measured"], frozen["models"], frozen["baseline"], rules)
    table["radius_ratio_low"], table["radius_ratio_high"] = rescale(table, rules["radius_ratio_scale"]["scale"])
    columns = ["score", "baseline", "probability", *GROUPS, *VERSIONS, "radius_ratio", "radius_ratio_low", "radius_ratio_high"]
    everything[["tic", "toi", "group", "part", "label", "status"]].join(table[columns]).to_csv(FORWARD_SCORES, index=False)

    report(table[table.part == "headline"])
    for part, rows in table[table.part != "headline"].groupby("part"):
        planet = rows.label.isin(PLANET).to_numpy()
        print(f"\n{part}: AUC {auc(planet, rows.score.to_numpy()):.3f}, period and depth {auc(planet, rows.baseline.to_numpy()):.3f}")
        for column, title in VERSIONS.items():
            print(pd.crosstab(rows.label, rows[column].rename(title)).to_string())


if __name__ == "__main__":
    {"rehearse": rehearse, "freeze": freeze, "sizes": sizes, "score": score}[sys.argv[1]]()
