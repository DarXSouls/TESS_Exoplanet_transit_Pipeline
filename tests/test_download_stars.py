"""The downloader against a made-up archive."""
import io
import json
import urllib.error
import urllib.parse

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from ingestion import download_stars
from utils.project_constants import DOWNLOAD_RETRIES, RAW_DATASET_COLUMNS

NAME = "mast:TESS/product/tess2020-s{:04d}-0000000000000042-0100-s_lc.fits"


def _light_curve(sector):
    """Five cadences: a good one, one without a time, one with a serious flag, one with a harmless flag, a good one."""
    values = {name: np.arange(5, dtype=">f4") + sector for name in RAW_DATASET_COLUMNS[2:]}
    values["TIME"] = np.array([0, np.nan, 2, 3, 4], ">f8") + 100 * sector
    values["QUALITY"] = np.array([0, 0, 128, 2048, 0], ">i4")
    columns = [fits.Column(name, value.dtype.str[1:].upper().replace("F4", "E").replace("F8", "D").replace("I4", "J"),
                           array=value) for name, value in values.items()]
    table = fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")
    table.header["CROWDSAP"] = sector / 10
    primary = fits.PrimaryHDU()
    primary.header["SECTOR"] = sector
    content = io.BytesIO()
    fits.HDUList([primary, table]).writeto(content)
    return content.getvalue()


class _Archive:
    def __init__(self):
        self.failures = {}  # uri: how many more times it fails
        self.requests = []

    def open(self, url, data=None, timeout=None):
        uri = url.split("uri=")[1]
        self.requests.append(uri)
        if self.failures.get(uri, 0) > 0:
            self.failures[uri] -= 1
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return io.BytesIO(_light_curve(int(uri.split("-s")[1][:4])))


@pytest.fixture
def archive(tmp_path, monkeypatch):
    archive = _Archive()
    monkeypatch.setattr(download_stars, "RAW_DIR", tmp_path)
    monkeypatch.setattr(download_stars.urllib.request, "urlopen", archive.open)
    monkeypatch.setattr(download_stars.time, "sleep", lambda seconds: None)
    return archive


def test_retry_resume_and_reuse(archive, tmp_path):
    first, second = NAME.format(1), NAME.format(2)
    job = 42, "planets", [[2, second], [1, first]]
    parquet = tmp_path / "planets/parquet/TIC_42/lightcurve.parquet"

    archive.failures = {second: 1, first: DOWNLOAD_RETRIES}  # one error, then an archive that stays down
    assert "404" in download_stars.download_star(job)
    assert archive.requests == [second] * 2 + [first] * DOWNLOAD_RETRIES
    assert not parquet.exists()

    archive.requests.clear()
    assert download_stars.download_star(job) == ""
    assert archive.requests == [first]  # sector 2 was kept
    table = pd.read_parquet(parquet)
    assert table.columns.tolist() == RAW_DATASET_COLUMNS
    assert table.TICID.eq(42).all()
    assert table.SECTOR.tolist() == [1, 1, 1, 2, 2, 2]
    assert table.TIME.tolist() == [100, 103, 104, 200, 203, 204]  # in time order, useless cadences gone
    assert table.PDCSAP_FLUX.tolist() == [1, 4, 5, 2, 5, 6]

    archive.requests.clear()  # a finished star stays as it is, even when a new sector appears
    assert download_stars.download_star((42, "planets", [*job[2], [3, NAME.format(3)]])) == ""
    assert archive.requests == []
    assert download_stars._crowdsap(tmp_path / "planets/fits/TIC_42/sector0002_120s.fits") == (42, 2, 0.2)


def test_only_complete_lists_count(monkeypatch):
    rows = [{"target_name": "42", "sequence_number": 1, "dataURL": NAME.format(1)},
            {"target_name": "42", "sequence_number": 1, "dataURL": "mast:TESS/product/x-a_fast-lc.fits"},
            {"target_name": "42", "sequence_number": 9, "dataURL": "mast:TESS/product/x_dvt.fits"}]
    answer = {"status": "COMPLETE", "data": rows, "paging": {"rowsTotal": 3}}
    asked = []

    def read(url, data):
        asked.append(json.loads(urllib.parse.parse_qs(data.decode())["request"][0])["params"]["filters"][-1]["values"])
        return json.dumps(answer)

    monkeypatch.setattr(download_stars, "_read_url", read)
    found = download_stars.find_lightcurves(list(range(1, 602)))
    assert [len(tics) for tics in asked] == [500, 101]
    assert found[["tic", "sector", "uri"]].to_numpy().tolist() == [[42, 1, NAME.format(1)]]

    monkeypatch.setattr(download_stars.time, "sleep", lambda seconds: None)
    answer["paging"]["rowsTotal"] = 4  # one row is missing: a star could wrongly count as having no data
    with pytest.raises(RuntimeError, match="incomplete"):
        download_stars.find_lightcurves([42])
    answer |= {"data": [], "paging": {"rowsTotal": 0}}
    assert len(download_stars.find_lightcurves([42])) == 0  # a star without data is no error
