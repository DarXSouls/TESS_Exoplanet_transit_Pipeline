"""Baseline to beat: clean -> detrend -> box search -> radius, on the TOIs already downloaded.

python handoff/baseline_search.py          run on data/raw, write handoff/baseline_search.csv
python handoff/baseline_search.py --check  self-check on a synthetic transit
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares
from wotan import flatten

ROOT = Path(__file__).resolve().parent.parent
R_SUN_IN_R_EARTH = 109.1
# shortcut: one sector, 0.5-13 d only; combine sectors for longer periods and shallower transits
PERIODS = 1 / np.arange(1 / 13, 1 / 0.5, 2e-4)
DURATIONS = [0.06, 0.10, 0.16, 0.24]  # days


def search(time, flux):
    """Return period [d] and depth [fraction] of the strongest box signal in one sector."""
    binned = pd.DataFrame({"b": np.floor((time - time[0]) * 144), "t": time, "y": flux / np.median(flux)})
    binned = binned.groupby("b").mean()  # 10-minute bins
    t, y = binned.t.values, binned.y.values
    flat = flatten(t, y, method="biweight", window_length=0.75, break_tolerance=0.5, edge_cutoff=0.3)
    scatter = 1.4826 * np.nanmedian(np.abs(flat - np.nanmedian(flat)))
    keep = np.isfinite(flat) & (flat < 1 + 4 * scatter)  # clip flares, never dips
    result = BoxLeastSquares(t[keep], flat[keep]).power(PERIODS, DURATIONS, objective="snr")
    best = np.argmax(result.power)
    return PERIODS[best], result.depth[best]


def run():
    toi = pd.read_csv(ROOT / "data/catalogs/raw/toi_catalog.csv", comment="#", low_memory=False)
    rows = []
    for cls in ("planets", "false_positives", "candidates"):
        for path in sorted((ROOT / "data/raw" / cls / "parquet").glob("TIC_*/lightcurve.parquet")):
            tic = int(path.parent.name[4:])
            known = toi[(toi.tid == tic) & (toi.pl_orbper > 0)]
            lc = pd.read_parquet(path, columns=["SECTOR", "TIME", "PDCSAP_FLUX", "QUALITY"])
            lc = lc[(lc.QUALITY == 0) & lc.PDCSAP_FLUX.notna()]
            if known.empty or known.pl_orbper.min() >= 13 or lc.empty:
                continue
            lc = lc[lc.SECTOR == lc.groupby("SECTOR").size().idxmax()]
            period, depth = search(lc.TIME.to_numpy(float), lc.PDCSAP_FLUX.to_numpy(float))
            match = known.iloc[np.argmin(np.abs(period / known.pl_orbper - 1))]
            rows.append({
                "class": cls, "tic": tic, "period": period, "period_catalogue": match.pl_orbper,
                "found": abs(period / match.pl_orbper - 1) < 0.01, "depth_ppm": depth * 1e6,
                "radius": np.sqrt(max(depth, 0)) * match.st_rad * R_SUN_IN_R_EARTH,
                "radius_catalogue": match.pl_rade,
            })
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "handoff/baseline_search.csv", index=False)
    print(out.groupby("class").found.agg(["sum", "size"]))
    ratio = (out.radius / out.radius_catalogue)[out.found]
    print("radius / catalogue, quartiles:", ratio.quantile([0.25, 0.5, 0.75]).round(2).tolist())


def check():
    rng = np.random.default_rng(0)
    t = np.arange(0, 26, 2 / 1440)
    y = 1 + 0.003 * np.sin(2 * np.pi * t / 9) + rng.normal(0, 1e-3, t.size)
    y[np.abs((t - 1.3 + 1.6) % 3.2 - 1.6) < 0.05] -= 0.005
    period, depth = search(t, y)
    assert abs(period / 3.2 - 1) < 0.01 and abs(depth / 0.005 - 1) < 0.15, (period, depth)
    print("ok", round(period, 3), round(depth * 1e6))


if __name__ == "__main__":
    check() if "--check" in sys.argv else run()
