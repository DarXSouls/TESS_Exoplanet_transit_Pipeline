"""Label every TOI and every catalogued binary, and give each star one set.

python src/catalogs/label_tois.py   -> handoff/toi_labels.csv and handoff/binary_labels.csv

training       settled (CP, KP, FP or FA) in the August 2024 table, with the label of that time
forward_test   open in August 2024 (PC, APC or blank) and settled now.
               Locked: never for training, tuning or choosing features. Only rows with headline = True count
               in the headline score; note says why the others do not, and they are reported separately
binary_test    catalogued binaries that are not TOIs
set_aside      contradictory labels, see note
unused         still open, or announced after August 2024

Rows with the same group are one star, or neighbours that show the same signal: never split a group.
All values except label_2024 are those of the current table. Period, t0 and duration are in days, t0 is
BJD - 2457000 like the light curves, and every depth is in ppm.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord, search_around_sky
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from config import PROJECT_ROOT, RAW_CATALOGS_DIR

THEN = RAW_CATALOGS_DIR / "toi_catalog.csv"  # August 2024: the forward test is only fair while this never changes
# https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+toi&format=csv, saved with
# fetch_catalogs.download_catalog on the day in its name
NOW = RAW_CATALOGS_DIR / "toi_catalog_2026-12-25.csv"
BINARIES = RAW_CATALOGS_DIR / "tess_eb_catalog.csv"
USED = PROJECT_ROOT / "handoff/search_flipped.csv"  # every star that steps 2 and 3 were checked on
TOI_LABELS = PROJECT_ROOT / "handoff/toi_labels.csv"
BINARY_LABELS = PROJECT_ROOT / "handoff/binary_labels.csv"

PLANET = ["CP", "KP"]
SETTLED = [*PLANET, "FP", "FA"]
COLUMNS = {"tid": "tic", "toi": "toi", "pl_orbper": "period", "pl_tranmid": "t0", "pl_trandurh": "duration",
           "pl_trandep": "depth_ppm", "st_tmag": "tmag", "st_teff": "teff", "st_logg": "logg", "st_rad": "radius",
           "ra": "ra", "dec": "dec"}


def star_groups(signals):
    """The lowest TIC number of the group each row belongs to."""
    star, tics = pd.factorize(signals.tic)
    sky = SkyCoord(signals.ra, signals.dec, unit="deg")
    a, b, _, _ = search_around_sky(sky, sky, 1 * u.arcmin)  # 3 pixels: both stars share light
    ratio = signals.period.to_numpy()[a] / signals.period.to_numpy()[b]
    # binaries are often listed at twice the period of the dips
    same = np.min([np.abs(ratio / times - 1) for times in (0.5, 1, 2)], axis=0) < 0.003
    links = coo_array((np.ones(same.sum()), (star[a[same]], star[b[same]])), shape=(tics.size, tics.size))
    _, group = connected_components(links, directed=False)
    return signals.tic.groupby(group[star]).transform("min").to_numpy()


def _binary_depth(binaries, eclipse):
    """In ppm. On signals that are also TOIs the two-gaussian depth agrees, the polynomial one is a quarter too low."""
    depth = binaries[f"{eclipse}_depth_2g"].fillna(binaries[f"{eclipse}_depth_pf"])
    return 1e6 * depth.where(depth <= 1)  # deeper than the star itself: a failed fit


def _own_transit(tois, binaries):
    """Planets that the binary catalogue lists for their own transit, at 1, 2 or 3 times the period."""
    listed = tois.tic.map(binaries.drop_duplicates("tess_id").set_index("tess_id").period)
    error = pd.Series(np.min([np.abs(listed / tois.period / times - 1) for times in (1, 2, 3)], axis=0), tois.index)
    # of two planets near a resonance the entry is the closer one: 216.01 at 34.5 d, not 216.02 at 17.4 d
    return (error < 0.02) & (error == error.groupby(tois.tic).transform("min"))


def label_tois(then, now, binaries, used):
    """One row per TOI, and one row per signal of the binaries that are not TOIs.

    used: the stars that earlier steps have already looked at.
    """
    assert then.toi.isin(now.toi).all(), "a TOI of August 2024 is missing from the current table"
    tois = now[[*COLUMNS]].rename(columns=COLUMNS)
    tois["t0"] = (tois.t0 - 2457000).round(7)
    tois["duration"] /= 24
    tois["label_2024"] = now.toi.map(then.set_index("toi").tfopwg_disp.fillna("blank")).fillna("not announced")
    tois["label_now"] = now.tfopwg_disp.fillna("blank")

    others = binaries[~binaries.tess_id.isin(now.tid)]
    others = pd.DataFrame({
        "tic": others.tess_id, "period": others.period, "t0": others.bjd0, "depth_ppm": _binary_depth(others, "prim"),
        "secondary_depth_ppm": _binary_depth(others, "sec"), "morph_coeff": others.morph_coeff, "tmag": others.Tmag,
        "ra": others.ra, "dec": others.dec})
    group = star_groups(pd.concat([tois, others], ignore_index=True))
    tois["group"], others["group"] = np.split(group, [len(tois)])

    old = tois.label_2024.isin(SETTLED)
    new = tois.label_2024.isin(["PC", "APC", "blank"]) & tois.label_now.isin(SETTLED)
    label = tois.label_2024.where(old, tois.label_now)
    rules = [  # the first that fits
        (old & (tois.label_2024 != tois.label_now), "set_aside", "label changed after August 2024"),
        ((old | new) & label.isin(PLANET) & tois.tic.isin(binaries.tess_id) & ~_own_transit(tois, binaries),
         "set_aside", "its star is in the binary catalogue for another signal"),
        (new, "forward_test", ""),
        (old, "training", ""),
        (tois.label_2024 == "not announced", "unused", "announced after August 2024"),
    ]
    fits, sets, notes = zip(*rules)
    tois["set"] = np.select(fits, sets, "unused")
    tois["note"] = np.select(fits, notes, "still open")
    moved = (tois.set == "training") & tois.group.isin(tois.group[tois.set == "forward_test"])
    tois.loc[moved, "set"] = "forward_test"
    tois.loc[moved, "note"] = "settled in August 2024, but its star is in the forward test"
    tois["locked"] = tois.set == "forward_test"
    seen = tois.locked & tois.group.isin(tois.group[tois.tic.isin(used)])
    tois.loc[seen, "note"] = "its star was used in steps 2 and 3"
    tois["headline"] = tois.locked & (tois.note == "")
    tois["label"] = label.where(tois.set.isin(["training", "forward_test"]))

    next_door = others.group.isin(tois.group)
    others["set"] = np.where(next_door, "set_aside", "binary_test")
    others["note"] = np.where(next_door, "same signal as a TOI next to it", "")
    first = ["tic", "toi", "group", "set", "locked", "headline", "label", "label_2024", "label_now", "note"]
    return (tois[first + [name for name in tois if name not in first]],
            others[["tic", "group", "set", "note"] + [name for name in others if name not in ("tic", "group", "set", "note")]])


def print_counts(tois):
    known = tois[tois.set.isin(["training", "forward_test"])].fillna({"note": ""})
    print(known.groupby(["set", "note", "label"]).agg(tois=("toi", "size"), stars=("tic", "nunique")).to_string())
    print("stars:", known.groupby("set").tic.nunique().to_dict())


def main():
    then = pd.read_csv(THEN)
    assert then.rowupdate.max() < "2024-09", f"{THEN} is no longer the August 2024 table"
    tois, binaries = label_tois(then, pd.read_csv(NOW, low_memory=False), pd.read_csv(BINARIES), pd.read_csv(USED).tic)
    tois.to_csv(TOI_LABELS, index=False)
    binaries.to_csv(BINARY_LABELS, index=False)
    print_counts(tois)
    print(tois[~tois.set.isin(["training", "forward_test"])].groupby(["set", "note"]).size().to_string())
    print(binaries.groupby("set").agg(signals=("tic", "size"), stars=("tic", "nunique")).to_string())


if __name__ == "__main__":
    main()
