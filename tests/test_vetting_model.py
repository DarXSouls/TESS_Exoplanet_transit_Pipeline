"""The vetting model on made-up signals, and the committed tables of step 5."""
import numpy as np
import pandas as pd
import pytest

from catalogs.label_tois import TOI_LABELS
from config import PROCESSED_DIR
from features.measure_signals import SIGNALS, load_signals, match
from features.transit_features import FEATURES
from ml.vetting_model import SCORES, auc, intervals, out_of_fold


def _table(rows=400):
    random = np.random.default_rng(0)
    planet = random.random(rows // 2) < 0.5
    group = np.arange(rows // 2)
    table = pd.DataFrame({"group": np.tile(group, 2), "label": np.tile(np.where(planet, "CP", "FP"), 2),
                          "complete": random.random(rows) < 0.9})
    # says nothing about the label, but both rows of a group share it: only a model that saw the group can use it
    table["fingerprint"] = np.tile(random.random(rows // 2), 2)
    table["useful"] = np.tile(planet, 2) + random.normal(0, 1, rows)
    return table


def test_a_score_never_comes_from_a_model_that_saw_the_group():
    table = _table()
    planet = (table.label == "CP").to_numpy()
    assert 0.35 < auc(planet, out_of_fold(table, ["fingerprint"])[:, 0]) < 0.6
    scores = out_of_fold(table, ["useful", "fingerprint"], shuffled=["useful", "fingerprint"])
    assert (scores > 0).all()  # rows without star values are scored too
    assert auc(planet, scores[:, 0]) > 0.65 > auc(planet, scores[:, 1])


def test_auc_and_its_interval():
    planet = np.array([True, False, True, False] * 50)
    score = np.tile([4.0, 1.0, 2.0, 2.0], 50)
    assert auc(planet, score) == pytest.approx(7 / 8)  # three pairs right, one tie
    (value, low, high), _, (gain, gain_low, _) = intervals(planet, np.arange(200), score, np.zeros(200))
    assert low < value < high
    assert gain == pytest.approx(3 / 8) and gain_low > 0


def test_signals_are_matched_by_period():
    signals = pd.DataFrame({"tic": [1, 1, 2, 2], "period": [3.0, 6.0, 3.0, np.nan]})
    found = pd.DataFrame({"tic": [1, 1, 1, 3], "period": [3.01, 2.99, 5.0, 3.0], "snr": [8.0, 20.0, 9.0, 50.0]})
    assert match(signals, found) == [1, -1, -1, -1]


def test_only_training_stars_are_opened_and_no_leak_is_a_feature():
    signals = load_signals()
    labels = pd.read_csv(TOI_LABELS)
    other = labels[labels.set != "training"]
    assert not signals.toi.dropna().isin(other.toi).any()
    assert not signals.tic.isin(other.tic[other.locked]).any()
    assert not set(FEATURES) & {"snr", "sectors", "transits", "tmag", "toi", "t0", "found", "period", "depth"}


@pytest.mark.skipif(not (PROCESSED_DIR / "planets").exists(), reason="needs the training light curves, which are not in git")
def test_every_training_signal_has_a_score_or_a_reason():
    scores, signals = pd.read_csv(SCORES), pd.read_csv(SIGNALS)
    training = load_signals().query("set == 'training'")
    assert sorted(scores.toi) == sorted(training.toi) == sorted(signals.toi.dropna())
    assert (scores.score.notna() == (scores.status == "measured")).all()
