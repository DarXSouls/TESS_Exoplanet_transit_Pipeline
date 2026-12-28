"""Data other than TESS 2-minute: input step, time bins, and what a list of stars may contain."""
import batman
import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

import run_star
from detection.transit_search import BIN_DAYS, _prepare, bin_width, search_lightcurve, star_bin_width, time_bins
from fitting.transit_fit import bin_average, batman_parameters
from ingestion.other_data import PIXELS, crowdsap, parse_star, read_file

KEPLER = 29.4244 / 1440


def _lightcurve(cadence, days=60, sector=1, start=0.0, period=5.3, depth=2e-3):
    time = start + np.arange(0, days, cadence)
    dip = np.abs((time - 1 + period / 2) % period - period / 2) < 0.06
    flux = 1 - depth * dip + np.random.default_rng(sector).normal(0, 3e-4, len(time))
    return pd.DataFrame({"SECTOR": sector, "TIME": time, "DETRENDED_FLUX": flux})


def test_two_minute_data_is_binned_as_in_training():
    time = np.delete(1500 + np.arange(20000) / 720, np.s_[3000:5000:7])
    assert star_bin_width(pd.DataFrame({"SECTOR": 1, "TIME": time})) == BIN_DAYS == bin_width(time)
    assert (time_bins(time, BIN_DAYS) == np.floor((time - time[0]) / (10 / 1440))).all()
    assert (bin_average(BIN_DAYS) == np.r_[0.5, np.ones(9), 0.5] / 10).all()
    assert bin_width(_prepare(_lightcurve(2 / 1440))[0]) == BIN_DAYS


@pytest.mark.parametrize("cadence", [10 / 1440, KEPLER, 30 / 1440])
def test_slow_data_keeps_every_point_and_the_signal_is_found(cadence):
    table = _lightcurve(cadence)
    assert len(_prepare(table)[0]) > 0.98 * (len(table) - 0.6 / cadence)  # only the edges are gone
    assert bin_width(_prepare(table)[0]) == pytest.approx(max(cadence, BIN_DAYS))
    found = search_lightcurve(table).iloc[0]
    assert found.period == pytest.approx(5.3, rel=2e-3) and found.snr > 20


def test_a_star_with_two_cadences_gets_the_slower_bins():
    both = pd.concat([_lightcurve(30 / 1440, 25), _lightcurve(10 / 1440, 25, 2, 700)], ignore_index=True)
    assert star_bin_width(both) == pytest.approx(30 / 1440)
    t = _prepare(both)[0]
    assert np.median(np.diff(t[t > 700])) == pytest.approx(30 / 1440, rel=1e-3)


def test_the_fit_averages_over_the_bin():
    params, minutes = batman_parameters(3.0, [0.1, 0.3, 0.0, 0.3, 0.25]), np.arange(-200.0, 201)
    model = np.convolve(batman.TransitModel(params, minutes / 1440).light_curve(params), bin_average(KEPLER), "valid")
    exposed = batman.TransitModel(params, minutes[15:-15] / 1440, supersample_factor=99, exp_time=KEPLER).light_curve(params)
    assert np.abs(model - exposed).max() < 1e-4  # of a dip of 1e-2


def test_unsupported_cadence_is_an_error_and_not_no_signal(tmp_path, monkeypatch):
    monkeypatch.setattr(run_star, "RESULTS", tmp_path)
    monkeypatch.setattr(run_star, "load_star", lambda name, files: (_lightcurve(1 / 24), pd.Series(dtype=float)))
    assert "unsupported cadence: one point every 60 minutes" in run_star.run_star("KIC_1", [], pd.Series({"tic": np.nan}))["status"]


def test_a_kepler_file_becomes_a_table_like_tess(tmp_path):
    names = ["TIME", "SAP_FLUX", "SAP_FLUX_ERR", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "PSF_CENTR1", "PSF_CENTR2", "MOM_CENTR1", "MOM_CENTR2"]
    columns = [fits.Column(name, "D", array=np.array([100.0, 101.0, 102.0, np.nan])) for name in names]
    columns[3] = fits.Column("PDCSAP_FLUX", "D", array=np.array([100.0, 0.0, 102.0, np.nan]))
    columns.append(fits.Column("SAP_QUALITY", "J", array=np.array([0, 128, 65536, 0])))  # good, cosmic ray, no data
    primary, table = fits.PrimaryHDU(), fits.BinTableHDU.from_columns(columns, name="LIGHTCURVE")
    primary.header["QUARTER"], table.header["CROWDSAP"] = 7, 0.9
    path = tmp_path / "kplr.fits"
    fits.HDUList([primary, table]).writeto(path)
    result = read_file(path, "KIC_5")
    assert result.PDCSAP_FLUX.isna().tolist() == [False, True]  # 0 means no data
    assert result.TIME.tolist() == [100 + 2454833 - 2457000, 101 + 2454833 - 2457000]
    assert result.MOM_CENTR1.tolist() == pytest.approx([100 * PIXELS, 101 * PIXELS]) and PIXELS == pytest.approx(0.19, abs=0.001)
    assert set(result.SECTOR) == {7} and set(result.QUALITY) == {0} and crowdsap(path) == (7, 0.9)


def test_everest_flux_loses_the_light_of_neighbours_and_takes_centroids_by_cadence(tmp_path):
    def write(name, extension, columns):
        primary = fits.PrimaryHDU()
        primary.header["CAMPAIGN"] = 5
        table = fits.BinTableHDU.from_columns([fits.Column(key, "K" if key in ("QUALITY", "CADN", "CADENCENO") else "D", array=np.array(values))
                                               for key, values in columns.items()], name=extension)
        fits.HDUList([primary, table]).writeto(tmp_path / name)

    write("hlsp_everest_k2_llc_000000007-c05_kepler_v2.0_lc.fits", "ARRAYS", {
        "CADN": [10, 11, 12, 13, 14], "TIME": [100.0, 101, 102, 103, 104], "FRAW": [1.0] * 5, "FRAW_ERR": [1.0] * 5,
        "FCOR": [300.0, 300, 250, 999, 999], "QUALITY": [0, 1 << 20, 1 << 24 | 1 << 26, 1 << 22, 1 << 23]})  # thruster, outlier and transit stay
    write("ktwo000000007-c05_llc.fits", "LIGHTCURVE", {
        "CADENCENO": [12, 11, 10, 13, *range(20, 25)], "PDCSAP_FLUX": [50.0, 100, 100, 100] + [0.0] * 5,  # 0 is no data
        **{f"{kind}_CENTR{i}": [3.0, 2, 1, 4] + [9.0] * 5 for kind in ("PSF", "MOM") for i in (1, 2)}})
    path = tmp_path / "hlsp_everest_k2_llc_000000007-c05_kepler_v2.0_lc.fits"
    result = read_file(path, "EVEREST_7")
    assert result.PDCSAP_FLUX.tolist() == [100, 100, 50]  # the star has 100, its neighbours 200
    assert result.MOM_CENTR1.tolist() == pytest.approx([PIXELS, 2 * PIXELS, 3 * PIXELS])
    assert result.TIME[0] == 100 + 2454833 - 2457000 and set(result.SECTOR) == {5} and set(result.QUALITY) == {0}
    assert read_file(tmp_path / "ktwo000000007-c05_llc.fits", "EVEREST_7") is None


def test_lines_of_a_list(tmp_path):
    path = tmp_path / "stars.txt"
    path.write_text("\ufeff307210830\n\nTIC 307210830\nhello world\nkic 11446443\nEPIC201367065\n  FFI 5 \n12.5\n-3\n", encoding="utf-8")
    assert run_star.read_list(path) == (["TIC_307210830", "KIC_11446443", "EPIC_201367065", "FFI_5"], ["hello world", "12.5", "-3"])
    assert parse_star("0042") == "TIC_42"


def test_the_judge_warns_about_other_telescopes():
    from test_run_star import _signal, _star
    warnings = [run_star.finish(pd.DataFrame([_signal(star=star)]), _star()).warnings[0] for star in ("KIC 1", "EPIC 1", "EVEREST 1", "FFI 1", "TIC 1")]
    assert ["trained on TESS data only" in text for text in warnings] == [True, True, True, False, False]
