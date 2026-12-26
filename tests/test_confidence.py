"""Probability, verdicts and interval scales on made-up signals, and the frozen files."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from features.measure_signals import FROZEN, load_signals
from features.transit_features import FEATURES
from ml.confidence import (GROUPS, RULES, _training, _quantile, average_score, make_rules, probability, radius_scales, rescale,
                           signal_groups, verdicts)


def _signals(rows, seed):
    random = np.random.default_rng(seed)
    planet = random.random(rows) < 0.5
    crowded = random.random(rows) < 0.3  # there the two classes are much harder to tell apart
    table = pd.DataFrame({"impact": 0.1, "crowdsap": np.where(crowded, 0.5, 1.0), "planet_radius": 2.0})
    true = np.where(crowded, 0.7, 3.0) * np.where(planet, 1, -1) + random.normal(0, 1.5, rows)
    return table, planet, 1 / (1 + np.exp(-3 * true))  # far too sure of itself


def test_verdicts_cover_every_class_and_group():
    table, planet, score = _signals(4000, 0)
    rules = make_rules(score, planet, signal_groups(table))
    table, planet, score = _signals(4000, 1)
    p = probability(score, rules)
    for low, high in ((0.1, 0.3), (0.4, 0.6), (0.7, 0.9)):
        rows = (p > low) & (p < high)
        assert planet[rows].mean() == pytest.approx(p[rows].mean(), abs=0.12)
    groups = signal_groups(table)
    found = {name: np.asarray(values) for name, values in verdicts(p, groups, rules).items()}
    right = {name: np.where(planet, values != "not planet", values != "planet") for name, values in found.items()}
    for name in ("crowded", "rest"):
        for kind in (planet, ~planet):
            assert right["verdict_3"][groups[name] & kind].mean() > 0.86
    assert right["verdict_2"][groups.crowded].mean() < 0.86  # what the groups are for


def test_the_most_cautious_group_decides():
    def limits(planet, other):
        return {"planet": planet, "not planet": other}

    sure, unsure = limits(0.5, 0.4), limits(0.9, 0.9)
    rules = {"one": sure, "class": sure, "group": {"grazing": sure, "crowded": unsure, "large": sure, "rest": sure}}
    table = pd.DataFrame({"impact": [0.9, 0.9, 0.1, 0.1], "crowdsap": [1, 0.5, 1, 1], "planet_radius": [2, 2, 2, np.nan]})
    groups = signal_groups(table)
    assert groups[GROUPS].to_numpy().tolist() == [[True, False, False, False], [True, True, False, False],
                                                  [False, False, False, True], [False, False, True, True]]
    assert verdicts(np.full(4, 0.8), groups, rules)["verdict_3"] == ["planet", "uncertain", "planet", "planet"]
    assert verdicts(np.full(4, 0.45), groups, rules)["verdict_3"] == ["uncertain"] * 4  # neither class is possible


def test_quantile_counts_the_new_value():
    assert _quantile(np.arange(1.0, 10.0), 0.9) == 9.0  # 9 values: one in ten new ones lies beyond the largest
    assert _quantile(np.arange(1.0, 9.0), 0.9) == np.inf


def test_too_narrow_intervals_are_stretched_where_they_are_too_narrow():
    random = np.random.default_rng(0)
    snr = np.where(np.arange(4000) % 2, 10.0, 100.0)
    table = pd.DataFrame({"true_radius_ratio": 0.1, "radius_ratio": 0.1 + random.normal(0, 0.01, 4000),
                          "transit_snr": snr, "transits": 1})
    half = np.where(snr < 20, 0.005, 0.01)
    table["radius_ratio_low"], table["radius_ratio_high"] = table.radius_ratio - half, table.radius_ratio + half
    scales = [radius_scales(pd.concat([table, table.assign(transit_snr=other)]))[i] for i, other in ((0, 30.0), (2, 300.0))]
    assert scales == pytest.approx([2, 1], rel=0.08)
    low, high = rescale(table, [scales[0], 1, scales[1], 1])
    assert ((low < 0.1) & (0.1 < high)).mean() == pytest.approx(0.683, abs=0.02)


def test_the_forward_test_shares_no_star_with_the_training_set():
    forward, training = load_signals(forward=True), load_signals()
    assert not forward.tic.isin(training.tic).any() and not forward.group.isin(training.group).any()


def test_the_frozen_models_are_those_of_the_plan():
    frozen, rules = joblib.load(FROZEN), json.loads(RULES.read_text())
    assert frozen["features"] == FEATURES and len(frozen["models"]) == len(frozen["baseline"]) == 50
    table = _training().head(50)
    p = probability(average_score(frozen["models"], table, FEATURES), rules)
    assert ((p > 0) & (p < 1)).all()
