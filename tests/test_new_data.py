"""How the test on new data draws its targets and counts what became of them."""
import numpy as np
import pandas as pd

from evaluate_new_data import SAMPLES, TARGETS, agree, causes, results, spread, summary


def test_rare_targets_are_drawn_as_often_as_common_ones():
    pool = pd.DataFrame({"sample": "kepler", "star": [f"KIC_{i // 2}" for i in range(440)], "depth": [500] * 400 + [50000] * 40,
                         "period": 3.0, "mag": 14.0, "teff": 5500.0})
    drawn = spread(pool, 30, np.random.default_rng(0))
    assert (drawn.depth > 10000).sum() == 15 and drawn.star.is_unique
    assert len(spread(pool, 60, np.random.default_rng(0)).query("depth > 10000")) == 20  # all there are


def test_committed_samples():
    table = pd.read_csv(TARGETS)
    assert table.groupby("sample").size().reindex(SAMPLES).tolist() == [200, 138, 300, 150]
    assert table.star.is_unique and table.period.between(0.5, 13).all()


def test_shares_are_of_all_targets_and_small_groups_get_no_auc():
    targets = pd.DataFrame({"star": ["KIC_1", "KIC_2", "KIC_3"], "label": ["CP", "FP", "CP"], "period": [3.0, 4.0, 5.0], "ratio": 0.01,
                            "ratio_up": 0.001, "ratio_down": 0.001})
    signals = pd.DataFrame({"star": ["KIC 1", "KIC 2"], "signal": 1, "status": "measured", "snr": 9.0, "score": 0.5, "radius_earth": 1.0, "warnings": "",
                            "period_days": [3.0, 4.0], "verdict": ["planet-like", "uncertain"], "radius_ratio": 0.01, "radius_ratio_low": 0.0,
                            "radius_ratio_high": 0.02, "sectors": 1})
    table = results(targets, pd.DataFrame({"star": ["KIC 1", "KIC 2", "KIC 3"], "status": "done"}), signals)
    assert table.result.tolist() == ["right", "uncertain", "not found"]
    line = summary(table)
    assert line["right"].startswith("33.3") and line["right_planets"].startswith("50.0") and line["right"].endswith("*") and line["auc"] == line["ratio_median"] == "too few"


def test_both_errors_count_on_the_side_of_the_other_value():
    table = pd.DataFrame({"radius_ratio": 0.10, "radius_ratio_low": 0.07, "radius_ratio_high": 0.11, "ratio": [0.114, 0.116, 0.052, 0.04],
                          "ratio_up": 0.04, "ratio_down": 0.01})
    assert agree(table).tolist() == [True, False, True, False]  # room above: hypot(0.01, 0.01), below: hypot(0.03, 0.04)


def test_every_miss_has_one_cause():
    table = pd.DataFrame({"star": ["EPIC_1", "EPIC_2", "EPIC_3", "EPIC_4", "EPIC_5"], "period": [3.0, 4.0, 5.0, 6.0, 7.0], "found": [False] * 4 + [True]})
    signals = pd.DataFrame({"star": ["EPIC 1", "EPIC 1", "EPIC 2", "EPIC 3", "EPIC 4"], "snr": [20, 9, 7.0, 9, 9],
                            "period_days": [2 * 0.2452 + 0.009, 1.5, 2.0, 10.0, 4.55]})
    cause, chance, alone = causes(table, signals)
    assert cause.tolist() == ["roll", "no signal", "multiple", "other"] and alone == {"roll": 1, "multiple": 2}
    assert round(chance["roll"], 3) == round(3 * 0.02 / 0.2452, 3)
