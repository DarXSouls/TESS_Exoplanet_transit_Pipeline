"""Matching with the ExoMiner++ catalogue on made-up events."""
import pandas as pd

from ml.exominer import match


def test_the_longest_run_wins_and_training_events_are_marked():
    tces = pd.DataFrame([(1, "1-1-S5", 3.0, 90.0, 1, None), (1, "1-1-S1-S39", 3.001, 20.0, 39, None), (1, "1-2-S1-S39", 3.001, 9.0, 39, None),
                         (2, "2-1-S5", 4.0, 50.0, 1, None), (2, "2-1-S6", 4.0, 60.0, 1, "NTP"), (3, "3-1-S5", 5.0, 50.0, 1, None)],
                        columns=["tic", "uid", "period", "mes", "length", "label"])
    signals = pd.DataFrame({"tic": [1, 1, 2, 3, 3, 4], "period_catalogue": [3.0, 6.0, 4.0, 5.1, 5.0, 1.0]})
    found = match(signals, tces)
    assert found.uid.tolist()[0] == "1-1-S1-S39" and found.uid.tolist()[4] == "3-1-S5"
    assert found.match.tolist() == ["matched", "only at 1/3, 1/2, 2 or 3 times the period", "in the training table",
                                    "star only at other periods", "matched", "star not in the catalogue"]
