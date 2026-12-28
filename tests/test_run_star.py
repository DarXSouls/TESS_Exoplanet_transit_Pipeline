"""The parts of the one-command run that are not covered by the tests of the stages."""
import numpy as np
import pandas as pd
import pytest

import run_star
from evaluate_run_star import judge
from features.transit_features import FEATURES


def test_other_signals_are_cut_but_not_the_signal_or_its_secondary():
    time = np.arange(0, 60, 0.02)
    lightcurve = pd.DataFrame({"TIME": time})
    found = pd.DataFrame([(6.0, 1.0, 0.2, 50.0), (6.0, 4.0, 0.2, 20.0), (7.0, 1.0, 0.2, 10.0), (5.0, 2.5, 0.2, 6.0)],
                         columns=["period", "t0", "duration", "snr"])
    kept = run_star.cut_others(lightcurve, found, 0).TIME.to_numpy()

    def share(centre):
        return (abs(kept - centre) < 0.15).sum() / (abs(time - centre) < 0.15).sum()

    assert share(1.0) == 1  # its own transit, although the third signal has one at the same time
    assert share(4.0) == 1  # same period: the secondary eclipse is evidence
    assert share(8.0) == 0  # the third signal
    assert share(2.5) == 1  # below the threshold: probably noise


def _star(**values):
    return pd.Series({"tic": 1.0, "radius": 1.0, "logg": 4.4, "teff": 5800.0, "radius_error": 0.05, "teff_error": 100.0} | values)


def _signal(**values):
    row = dict.fromkeys(FEATURES, 0.0) | {"tic": 1, "star": "TIC 1", "signal": 1, "status": "measured", "snr": 20.0, "repeat": False, "sectors": 2,
        "crowdsap": 0.99, "transit_snr": 5.0, "transits": 9, "planet_radius": 10.9, "impact": 0.2, "impact_low": 0.1, "impact_high": 0.3}
    for name, value in {"period": 3.0, "t0": 1000.0, "radius_ratio": 0.1, "axis_ratio": 8.0, "duration": 0.1, "depth": 0.01}.items():
        row |= {name: value, name + "_low": 0.99 * value, name + "_high": 1.01 * value}
    return row | values


def test_units_star_errors_and_warnings():
    row = run_star.finish(pd.DataFrame([_signal()]), _star()).iloc[0]
    assert row.radius_earth == pytest.approx(10.91) and row.depth_ppm == pytest.approx(10000) and row.duration_hours == pytest.approx(2.4)
    assert row.temperature_k == pytest.approx(1450) and row.orbit_au == pytest.approx(0.0372, abs=1e-4)
    # 1% from the fit, times the factor for this SNR, and 5% from the star
    scale = run_star._frozen()[1]["radius_ratio_scale"]["scale"][0]
    assert row.radius_ratio_high == pytest.approx(0.1 + 0.001 * scale)
    assert row.radius_earth_high / row.radius_earth - 1 == pytest.approx(np.hypot(0.01 * scale, 0.05))
    assert row.warnings == "above 8 Earth radii, needs a mass measurement" and row.verdict in run_star.VERDICTS.values() and row.note == run_star.NOTE

    unknown = run_star.finish(pd.DataFrame([_signal(planet_radius=np.nan, impact=0.9, crowdsap=0.5, snr=6.0), _signal(status="ValueError: x")]),
                              _star(radius=np.nan, radius_error=np.nan))
    assert unknown.warnings[0] == "grazing; crowded; missing star values: radius, radius error; SNR below 7.1"
    assert np.isnan(unknown.radius_earth[0]) and unknown.verdict[0] == run_star.TOO_WEAK and pd.isna(unknown.verdict[1])
    assert unknown.loc[1, ["tic", "signal", "status", "snr"]].tolist() == [1, 1, "ValueError: x", 20.0]  # not measured, but not lost


def test_stars_without_data_or_signal(tmp_path, monkeypatch):
    monkeypatch.setattr(run_star, "RESULTS", tmp_path)
    assert run_star.run_star("TIC_1", None, _star())["status"] == "no SPOC 2-minute data"
    empty = pd.DataFrame({"TIME": [], "SECTOR": [], "DETRENDED_FLUX": []})
    monkeypatch.setattr(run_star, "load_star", lambda name, files: (empty, pd.Series(dtype=float)))
    assert run_star.run_star("TIC_2", [], _star())["status"] == "no signal"
    monkeypatch.setattr(run_star, "load_star", lambda name, files: 1 / 0)
    assert run_star.run_star("TIC_3", [], _star())["status"].startswith("failed: ZeroDivisionError")
    assert run_star._finished("TIC_1") and run_star._finished("TIC_3") is None  # a failed star is tried again
    assert len(pd.read_csv(tmp_path / "TIC_2/signals.csv")) == 0


def test_a_toi_counts_only_at_its_own_period():
    tois = pd.DataFrame({"tic": [1, 1, 2, 3, 4], "label": ["CP", "CP", "FP", "FP", "KP"], "period": [3.0, 5.0, 2.0, 4.0, 6.0]})
    signals = pd.DataFrame({"tic": [1, 2, 3, 4], "signal": 1, "status": "measured", "snr": [9.0, 9.0, 9.0, 5.0], "score": 0.5, "radius_earth": 1.0,
                            "warnings": "", "period_days": [3.001, 2.0, 2.0, 6.0], "verdict": ["planet-like", "planet-like", "uncertain", "planet-like"]})
    table = judge(tois, signals)
    assert table.result.tolist() == ["right", "not found", "wrong", "not found", "not found"]
    assert table.multiple.tolist() == [False, False, False, True, False] and table.weak.tolist() == [False] * 4 + [True]
