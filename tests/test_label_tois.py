"""The label rules on a small made-up catalogue, and the committed tables themselves."""
import numpy as np
import pandas as pd

from catalogs.label_tois import BINARY_LABELS, SETTLED, TOI_LABELS, USED, label_tois

# toi, star, label in August 2024 (None: not announced), label now, expected set, expected label
CASES = [
    (1.01, 1, "CP", "CP", "training", "CP"),
    (2.01, 2, "FA", "FA", "training", "FA"),  # stays apart from FP
    (3.01, 3, "PC", "CP", "forward_test", "CP"),
    (4.01, 4, "", "FP", "forward_test", "FP"),
    (5.01, 5, "KP", "KP", "forward_test", "KP"),  # its star has a TOI in both sets
    (5.02, 5, "APC", "FP", "forward_test", "FP"),
    (6.01, 6, "CP", "PC", "set_aside", None),  # settled, then changed
    (7.01, 7, "KP", "KP", "training", "KP"),  # the binary catalogue lists it for its own transit
    (8.01, 8, "PC", "CP", "forward_test", "CP"),  # the same at 3 times the period, settled later
    (9.01, 9, "FP", "FP", "training", "FP"),  # a false positive may be a binary
    (10.01, 10, "PC", "PC", "unused", None),
    (11.01, 11, None, "CP", "unused", None),  # announced after August 2024
    (12.01, 12, "FP", "FP", "forward_test", "FP"),  # the neighbour of star 3 shows the signal of star 3
    (13.01, 13, "FP", "FP", "training", "FP"),  # a neighbour of star 3 with its own signal
    (14.01, 14, "CP", "CP", "set_aside", None),  # the binary catalogue lists its star for another signal
    (15.01, 15, "CP", "CP", "training", "CP"),  # the catalogue lists this transit ...
    (15.02, 15, "CP", "CP", "set_aside", None),  # ... which has almost twice the period of its sister planet
    (16.01, 16, "PC", "FP", "forward_test", "FP"),  # used in earlier steps
]


def _catalogues():
    toi, star, then, now, _, _ = map(list, zip(*CASES))
    ra = np.array([{12: 3, 13: 3}.get(s, s) for s in star], float)  # one degree apart, but 12 and 13 sit next to 3
    ra += np.where(np.isin(star, [12, 13]), 0.005, 0)
    table = pd.DataFrame({
        "toi": toi, "tid": star, "tfopwg_disp": now, "ra": ra, "dec": 0.0, "pl_orbper": [1.7 ** s for s in star],
        "pl_tranmid": 2458000.0, "pl_trandurh": 2.4, "pl_trandep": 1000.0, "st_tmag": 10.0, "st_teff": 5000.0,
        "st_logg": 4.4, "st_rad": 1.0})
    table.loc[table.tid == 12, "pl_orbper"] = 1.7 ** 3
    table.loc[table.toi == 15.02, "pl_orbper"] = 1.7 ** 15 / 2.02
    then = table.assign(tfopwg_disp=then)[[label is not None for label in then]].replace({"tfopwg_disp": {"": np.nan}})
    binaries = pd.DataFrame(
        [(7, 7, 1.7 ** 7, 0.1), (8, 8, 3 * 1.7 ** 8, 0.1), (9, 9, 1.7 ** 9, 0.1), (14, 14, 1.3 * 1.7 ** 14, 0.1),
         (15, 15, 1.7 ** 15, 0.1), (20, 20, 3.0, np.nan), (21, 1.005, 2 * 1.7, 5.0)],
        columns=["tess_id", "ra", "period", "prim_depth_2g"]).assign(
        dec=0.0, bjd0=1500.0, Tmag=10.0, morph_coeff=0.1, prim_depth_pf=0.02, sec_depth_2g=np.nan, sec_depth_pf=np.nan)
    return then, table, binaries


def test_every_rule():
    then, now, binaries = _catalogues()
    tois, others = label_tois(then, now, binaries, used=[1, 16])
    expected = pd.DataFrame(CASES, columns=["toi", "star", "then", "now", "set", "label"])
    assert dict(zip(tois.toi, tois.set)) == dict(zip(expected.toi, expected.set))
    assert tois.label.where(tois.label.notna(), None).tolist() == expected.label.tolist()
    assert (tois.locked == (tois.set == "forward_test")).all()
    assert tois.toi[tois.headline].tolist() == [3.01, 4.01, 5.02, 8.01]  # settled later, on a star not used before
    assert np.allclose(tois[["t0", "duration", "depth_ppm"]], [1000, 0.1, 1000])

    # star 20 is a binary that is not a TOI; 21 is the neighbour of star 1 and shows its planet at twice the period
    assert dict(zip(others.tic, others.set)) == {20: "binary_test", 21: "set_aside"}
    assert others.depth_ppm.iloc[0] == 20000
    assert np.isnan(others.depth_ppm.iloc[1])  # deeper than the star


def test_no_star_is_in_two_sets():
    """On the committed tables. A group also holds neighbours that show the same signal."""
    tois = pd.read_csv(TOI_LABELS)
    binaries = pd.read_csv(BINARY_LABELS)
    used = pd.concat([tois[tois.set.isin(["training", "forward_test"])], binaries[binaries.set == "binary_test"]])
    assert set(used.set) == {"training", "forward_test", "binary_test"}
    for name in ("tic", "group"):
        assert used.groupby(name).set.nunique().max() == 1, name
    assert not binaries.tic.isin(tois.tic).any()

    assert tois.toi.is_unique
    assert (tois.locked == (tois.set == "forward_test")).all()
    headline = tois[tois.headline]
    assert headline.locked.all() and not headline.label_2024.isin(SETTLED).any()
    assert not headline.tic.isin(pd.read_csv(USED).tic).any()
    training = tois[tois.set == "training"]
    assert (training.label == training.label_2024).all() and training.label.isin(SETTLED).all()
    settled_later = ~tois.label_2024.isin(SETTLED) & (tois.label_2024 != "not announced") & tois.label_now.isin(SETTLED)
    assert not (settled_later & (tois.set == "training")).any()
