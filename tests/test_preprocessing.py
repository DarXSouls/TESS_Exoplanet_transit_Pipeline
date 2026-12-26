"""Run the batch preprocessor on one synthetic two-sector star."""
import json

import numpy as np
import pandas as pd
import pytest

from preprocessing import batch_preprocessor, preprocess_lightcurve
from utils.project_constants import RAW_DATASET_COLUMNS

TIC = 42


def _raw_lightcurve():
    rng = np.random.default_rng(0)
    sectors = []
    for sector, start, level in ((1, 1000.0, 5000.0), (2, 1100.0, 9000.0)):
        time = start + np.arange(0, 25, 2 / 1440)
        flux = level * (1 + rng.normal(0, 5e-4, time.size))
        flux[np.abs((time - 1001.0 + 2) % 4 - 2) < 0.05] *= 0.99  # 4-day, 1% transit
        table = pd.DataFrame(0.0, index=range(time.size), columns=RAW_DATASET_COLUMNS)
        table["TICID"], table["SECTOR"], table["TIME"] = TIC, sector, time
        table["PDCSAP_FLUX"], table["PDCSAP_FLUX_ERR"] = flux, level * 5e-4
        table["SAP_FLUX"], table["SAP_FLUX_ERR"] = 3 * level, 1.0
        table["QUALITY"] = 0
        # flagged cadence: SAP has a value, PDCSAP is blank, as in SPOC files
        table.loc[100, ["QUALITY", "PDCSAP_FLUX"]] = [128, np.nan]
        table.loc[200, "PDCSAP_FLUX"] = np.nan
        sectors.append(table)
    return pd.concat(sectors, ignore_index=True).astype({"QUALITY": int})


def test_preprocess_dataset(tmp_path, monkeypatch):
    raw = tmp_path / "raw/planets/parquet" / f"TIC_{TIC}"
    raw.mkdir(parents=True)
    raw_table = _raw_lightcurve()
    raw_table.to_parquet(raw / "lightcurve.parquet")
    catalog = tmp_path / "catalog.csv"
    pd.DataFrame({
        "TICID": [TIC, 43], "SOURCE": "TOI", "FINAL_CLASS": "Planet",
        "DOWNLOADED": [True, False], "PREPROCESSED": False,
    }).to_csv(catalog, index=False)
    monkeypatch.setattr(batch_preprocessor, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setitem(preprocess_lightcurve.PROCESSED_PARQUET_DIRS, "Planet", tmp_path / "out")
    monkeypatch.setitem(preprocess_lightcurve.PROCESSED_METADATA_DIRS, "Planet", tmp_path / "meta")

    master, log = batch_preprocessor.preprocess_dataset(catalog, tmp_path / "log.csv", overwrite=True)

    assert log.status.tolist() == ["COMPLETED"], log.message.tolist()
    assert master.PREPROCESSED.tolist() == [True, False]
    assert pd.read_csv(catalog).PREPROCESSED.tolist() == [True, False]

    out = pd.read_parquet(tmp_path / "out" / f"TIC_{TIC}" / "lightcurve.parquet")
    assert len(out) == len(raw_table) - 4  # flagged and blank cadences dropped in both sectors
    assert np.allclose(out.groupby("SECTOR").FLUX.median(), 1, atol=1e-6)  # each sector by its own median
    in_transit = np.abs((out.TIME - 1001.0 + 2) % 4 - 2) < 0.045
    assert abs(1 - out.DETRENDED_FLUX[in_transit].median() - 0.01) < 5e-4  # detrending keeps the depth

    meta = json.loads((tmp_path / "meta" / f"TIC_{TIC}" / "metadata.json").read_text())
    assert meta["flux_selection"]["selected_flux"] == "PDCSAP"


def test_only_the_bad_sector_is_dropped():
    table = _raw_lightcurve().rename(columns={"PDCSAP_FLUX": "FLUX", "PDCSAP_FLUX_ERR": "FLUX_ERR"}).dropna(subset="FLUX")
    table.loc[table.SECTOR == 2, "FLUX"] *= -1  # background removed twice, as in TIC 33692729
    result = preprocess_lightcurve._normalize_flux(preprocess_lightcurve.PreprocessResult(input=None, dataframe=table))
    assert result.dataframe.SECTOR.unique().tolist() == [1]
    assert result.metadata["normalization"]["dropped_sectors"] == [2]
    assert abs(result.dataframe.FLUX.median() - 1) < 1e-6

    only_bad = preprocess_lightcurve.PreprocessResult(input=None, dataframe=table[table.SECTOR == 2])
    with pytest.raises(ValueError, match="must be positive"):
        preprocess_lightcurve._normalize_flux(only_bad)


def test_a_sector_whose_trend_reaches_zero_is_dropped():
    table = _raw_lightcurve().rename(columns={"PDCSAP_FLUX": "FLUX", "PDCSAP_FLUX_ERR": "FLUX_ERR"}).dropna(subset="FLUX")
    result = preprocess_lightcurve._normalize_flux(preprocess_lightcurve.PreprocessResult(input=None, dataframe=table))
    second = result.dataframe.SECTOR == 2
    swing = np.sin(2 * np.pi * result.dataframe.TIME / 10)
    result.dataframe.loc[second, "FLUX"] += 2 * swing[second]  # the median stays positive, as in TIC 298666530
    only_bad = result.dataframe[second]
    result = preprocess_lightcurve._detrend(result)
    assert result.dataframe.SECTOR.unique().tolist() == [1]
    assert result.metadata["detrending"]["dropped_sectors"] == [2]
    with pytest.raises(ValueError, match="reaches zero in every sector"):
        preprocess_lightcurve._detrend_dataframe(only_bad)
