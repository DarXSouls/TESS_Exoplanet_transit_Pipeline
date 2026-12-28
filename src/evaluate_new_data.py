"""Test the frozen pipeline on data it was not made for. The rules are in handoff/PLAN_NEW_DATA.md.

python src/evaluate_new_data.py pick     -> handoff/new_data_targets.csv, and one star list per sample in handoff/
python -m src.run_star --list handoff/new_data_<sample>.txt
python src/evaluate_new_data.py score    -> handoff/new_data_results.csv and new_data_groups.csv, and prints the report
python src/evaluate_new_data.py everest  -> handoff/new_data_everest.csv, and prints the K2 stars with EVEREST beside mission light curves
"""
import io
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits

from catalogs.label_tois import PLANET, TOI_LABELS
from config import PROJECT_ROOT, RAW_DIR
from detection.evaluate_search import same_period
from detection.transit_search import MIN_SNR
from evaluate_run_star import judge
from ingestion.download_stars import STARS, _read_url
from fitting.transit_fit import in_transit
from ingestion.other_data import BKJD_TO_BTJD, EVEREST_USELESS, NO_DATA, find_files
from ml.confidence import _cell, _draws
from ml.vetting_model import intervals
from run_star import RESULTS

HANDOFF = PROJECT_ROOT / "handoff"
TARGETS, SCORED, GROUPS = (HANDOFF / f"new_data_{name}.csv" for name in ("targets", "results", "groups"))
TWO_MINUTE = RESULTS / "end_to_end_forward_signals.csv"  # step 8, the same stars
ARCHIVE = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
SEED = 20261228
PERIODS = 0.5, 13.0
ENOUGH = 20
ROLL, CLOSE = 0.2452, 0.01  # days: the roll of the K2 spacecraft, and how near a period must be to a multiple of it
K2_FLAGS = sum(1 << bit - 1 for bit in [*range(1, 10), *range(11, 15), 16, 17])  # those EVEREST takes for bad cadences
SAMPLES = ["tess_both", "tess_ffi_only", "kepler", "k2"]
CRASH_TEST = 5  # stars per telescope
EDGES = {"depth": ([0, 1000, 10000, np.inf], ["below 0.1%", "0.1 to 1%", "above 1%"]),
         "period": ([0, 2, 5, np.inf], ["0.5 to 2 d", "2 to 5 d", "5 to 13 d"]),
         "teff": ([0, 3900, 5200, 6000, np.inf], ["M", "K", "G", "F and hotter"])}
BRIGHTNESS = {"tess_both": (10, 12), "tess_ffi_only": (10, 12), "kepler": (13, 15), "k2": (11, 13)}  # TESS or Kepler magnitude


def _ask(query):
    return pd.read_csv(io.BytesIO(_read_url(ARCHIVE + urllib.parse.urlencode({"query": query, "format": "csv"}))), low_memory=False)


def group_names(table):
    """The depth, period, brightness and star type group of every target."""
    names = pd.DataFrame({kind: pd.cut(table[kind], edges, labels=labels, right=False).astype(object) for kind, (edges, labels) in EDGES.items()})
    names["mag"] = "unknown"
    for sample, (bright, faint) in BRIGHTNESS.items():
        rows = table["sample"] == sample
        names.loc[rows, "mag"] = pd.cut(table.mag[rows], [-np.inf, bright, faint, np.inf], right=False,
                                        labels=[f"below {bright}", f"{bright} to {faint}", f"above {faint}"]).astype(object)
    return names.fillna("unknown")


def spread(pool, size, random):
    """Draw stars evenly over the combinations of groups: one from each in turn, until there are enough."""
    pool = pool.sample(frac=1, random_state=random).drop_duplicates("star")  # one signal per star, at random
    cell = group_names(pool).agg("|".join, axis=1)
    turn = pool.groupby(cell).cumcount()
    return pool.loc[turn.sort_values(kind="stable").index[:size]]


def _tois():
    labels, stars = pd.read_csv(TOI_LABELS, low_memory=False), pd.read_csv(STARS)
    labels["status"] = labels.tic.map(stars.set_index("tic").status)
    table = labels.rename(columns={"depth_ppm": "depth", "tmag": "mag"}).assign(star="FFI_" + labels.tic.astype(str), target="TOI " + labels.toi.map("{:.2f}".format))
    both = table[(table.set == "forward_test") & table.headline & (table.status == "usable")]
    only = table[table.set.isin(["training", "forward_test"]) & (table.status == "no 2-minute data")]  # never opened, so never trained on
    return both.assign(sample="tess_both"), only.assign(sample="tess_ffi_only")


def _kois():
    table = _ask("select kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_depth,koi_ror,koi_ror_err1,koi_ror_err2,koi_kepmag,koi_steff,"
                 "koi_fpflag_nt,ra,dec from cumulative where koi_disposition in ('CONFIRMED','FALSE POSITIVE')")
    return pd.DataFrame({"sample": "kepler", "star": "KIC_" + table.kepid.astype(str), "target": table.kepoi_name,
                         "label": np.where(table.koi_disposition == "CONFIRMED", "CP", "FP"), "period": table.koi_period, "depth": table.koi_depth,
                         "mag": table.koi_kepmag, "teff": table.koi_steff, "ra": table.ra, "dec": table.dec, "ratio": table.koi_ror,
                         "ratio_up": table.koi_ror_err1, "ratio_down": -table.koi_ror_err2, "not_transit_like": table.koi_fpflag_nt == 1})


def _k2():
    table = _ask("select epic_hostname,pl_name,disposition,default_flag,pl_orbper,pl_trandep,pl_ratror,pl_ratrorerr1,pl_ratrorerr2,sy_kepmag,st_teff,ra,dec "
                 "from k2pandc where disposition in ('CONFIRMED','FALSE POSITIVE')")
    table = table[table.epic_hostname.notna()].sort_values("default_flag", ascending=False, kind="stable")
    ratios = table.dropna(subset="pl_ratror").groupby("pl_name").first()[["pl_ratror", "pl_ratrorerr1", "pl_ratrorerr2"]]  # value and errors of one paper
    table = table.groupby("pl_name", as_index=False).first().drop(columns=list(ratios)).join(ratios, on="pl_name")
    return pd.DataFrame({"sample": "k2", "star": "EPIC_" + table.epic_hostname.str.extract(r"(\d+)")[0], "target": table.pl_name,
                         "label": np.where(table.disposition == "CONFIRMED", "CP", "FP"), "period": table.pl_orbper,
                         "depth": (1e4 * table.pl_trandep).fillna(1e6 * table.pl_ratror ** 2), "mag": table.sy_kepmag, "teff": table.st_teff,
                         "ra": table.ra, "dec": table.dec, "ratio": table.pl_ratror, "ratio_up": table.pl_ratrorerr1, "ratio_down": -table.pl_ratrorerr2})


def _toi_ratios(table):
    """Published radius ratios of the TOIs that are planets, value and errors of one paper."""
    tics = table.star[table.label.isin(PLANET)].str[4:]
    known = _ask("select tic_id,pl_orbper,pl_ratror,pl_ratrorerr1,pl_ratrorerr2,default_flag from ps where pl_ratror is not null and tic_id in ("
                 + ",".join(f"'TIC {tic}'" for tic in tics) + ")").sort_values("default_flag", ascending=False, kind="stable")
    for i, row in table[table.label.isin(PLANET)].iterrows():
        same = known[(known.tic_id == "TIC " + row.star[4:]) & same_period(known.pl_orbper, row.period)]
        if len(same):
            table.loc[i, ["ratio", "ratio_up", "ratio_down"]] = same.iloc[0][["pl_ratror", "pl_ratrorerr1", "pl_ratrorerr2"]].to_numpy(float) * [1, 1, -1]
    return table


def pick():
    labels = pd.read_csv(TOI_LABELS, low_memory=False)
    # within 3 TESS pixels a star shares the light of its neighbour, and with it the signal
    closed = labels[(labels.set == "training") & labels.tic.isin(pd.read_csv(STARS).query("status == 'usable'").tic)
                    | (labels.note == "announced after August 2024")]
    closed = SkyCoord(closed.ra, closed.dec, unit="deg")
    chosen, tests = [], []
    for i, pool in enumerate([*_tois(), _kois(), _k2()]):
        name = pool["sample"].iloc[0]
        random = np.random.default_rng([SEED, i])
        pool = pool[pool.period.between(*PERIODS)].dropna(subset=["ra", "dec"]).reset_index(drop=True)
        apart = SkyCoord(pool.ra, pool.dec, unit="deg").match_to_catalog_sky(closed)[1] > 1 * u.arcmin
        stars = pool.star[apart].nunique()
        pool = pool[apart]
        if name != "kepler":  # every KOI star has long-cadence data
            pool = pool[pool.star.isin(find_files(pool.star.unique().tolist()))]
        planet = pool.label.isin(PLANET)
        print(f"{name}: {(~apart).sum()} targets near a training star or a new TOI, {stars} stars left, {pool.star.nunique()} with data, "
              f"{pool.star[planet].nunique()} with a planet, {pool.star[~planet].nunique()} with a false positive")
        if name == "tess_ffi_only":
            drawn = spread(pool, len(pool), random)
        else:
            size = {"tess_both": 100, "kepler": 150, "k2": 75}[name]
            planets = spread(pool[planet], size, random)
            drawn = pd.concat([planets, spread(pool[~planet & ~pool.star.isin(planets.star)], size, random)])
        chosen.append(drawn)
        if name != "tess_ffi_only":  # the same telescope as tess_both
            tests.append(pool[~pool.star.isin(drawn.star)].drop_duplicates("star").sample(CRASH_TEST, random_state=random).star)
    table = pd.concat(chosen, ignore_index=True)
    table = _toi_ratios(table)
    columns = ["sample", "star", "target", "label", "period", "depth", "mag", "teff", "ratio", "ratio_up", "ratio_down", "not_transit_like"]
    table[columns].to_csv(TARGETS, index=False)
    for name in SAMPLES:
        _write(name, table.star[table["sample"] == name])
    _write("crash_test", pd.concat(tests))
    print(pd.concat([table[["sample"]], group_names(table)], axis=1).melt("sample").groupby(["sample", "variable", "value"]).size().to_string())


def _write(name, stars):
    (HANDOFF / f"new_data_{name}.txt").write_text("\n".join(stars.str.replace("_", " ")) + "\n")


def results(targets, states, signals):
    """What became of every target. The rules for found and right are those of step 8."""
    status = states.drop_duplicates("star").set_index("star").status
    table = judge(targets.assign(tic=targets.star.str.replace("_", " ")), signals.assign(tic=signals.star))
    table["status"] = table.tic.map(status)
    fit = signals.drop_duplicates(["star", "signal"]).set_index(["star", "signal"])[["radius_ratio", "radius_ratio_low", "radius_ratio_high", "sectors"]]
    return table.join(fit, on=["tic", "signal"]).drop(columns="tic")


def agree(table):
    """Whether fit and published radius ratio agree within both errors, each on the side that faces the other value."""
    above = table.ratio > table.radius_ratio
    ours = np.where(above, table.radius_ratio_high - table.radius_ratio, table.radius_ratio - table.radius_ratio_low)
    return (table.ratio - table.radius_ratio).abs() < np.hypot(ours, np.where(above, table.ratio_down, table.ratio_up))


def _percent(flag, stars):
    return _cell(flag, stars) + " *" * (len(flag) < ENOUGH) if len(flag) else ""


def summary(table):
    """One line of the report. Shares are of all targets with data, the score and the ratio are of what was found."""
    planet = table.label.isin(PLANET)
    judged = table[table.score.notna()]
    truth = judged.label.isin(PLANET).to_numpy()
    fitted = table[planet & table.radius_ratio.notna() & table.ratio.gt(0)]
    relative = fitted.radius_ratio / fitted.ratio
    row = {"planets": planet.sum(), "false_positives": (~planet).sum(), "found": _percent(table.found, table.star),
           "found_planets": _percent(table.found[planet], table.star[planet]), "found_fp": _percent(table.found[~planet], table.star[~planet])}
    for result in ("right", "uncertain", "wrong"):
        row[result] = _percent(table.result == result, table.star)
    row |= {"right_planets": _percent(table.result[planet] == "right", table.star[planet]), "right_fp": _percent(table.result[~planet] == "right", table.star[~planet])}
    of_found = table[table.found]
    row["right_of_found"] = _percent(of_found.result == "right", of_found.star)
    row["auc"], row["auc_planets"], row["auc_fp"] = "too few", truth.sum(), (~truth).sum()
    if min(truth.sum(), (~truth).sum()) >= ENOUGH:
        row["auc"] = "{:.3f} ({:.3f} to {:.3f})".format(*intervals(truth, judged.star, judged.score.to_numpy())[0])
    row["ratios"], row["ratio_median"], row["ratio_within_10_percent"] = len(fitted), "too few", "too few"
    if len(fitted) >= ENOUGH:
        middle = [relative.sample(frac=1, replace=True, random_state=i).median() for i in range(2000)]
        row["ratio_median"] = "{:.3f} ({:.3f} to {:.3f})".format(relative.median(), *np.percentile(middle, [2.5, 97.5]))
        row["ratio_within_10_percent"] = _percent((relative - 1).abs() < 0.1, fitted.star)
        row["ratio_in_68_interval"] = _percent((fitted.radius_ratio_low <= fitted.ratio) & (fitted.ratio <= fitted.radius_ratio_high), fitted.star)
    known = fitted[(fitted.ratio_up > 0) & (fitted.ratio_down > 0)]
    row["ratios_with_error"], row["ratio_agrees_within_both_errors"] = len(known), _percent(agree(known), known.star) if len(known) >= ENOUGH else "too few"
    return row


def _files(name):
    return (pd.read_csv(RESULTS / f"{name}_{part}.csv") for part in ("stars", "signals"))


def _paired(name, table, old="2-minute", new="full-frame", sides=("_2min", "_ffi")):
    """The same targets with both kinds of data. Differences are new minus old, in percent points."""
    print(f"\n{name}: {len(table)} targets")
    for label in ("found", "right", "uncertain", "wrong"):
        two, ffi = (table["found" + side] if label == "found" else table["result" + side] == label for side in sides)
        change = 100 * (ffi.astype(float) - two.astype(float)).to_numpy()
        draws = [np.sum(weight * change) / weight.sum() for weight in _draws(table.star)]
        print(f"  {label:<10} {old} {_cell(two, table.star):<24} {new} {_cell(ffi, table.star):<24} "
              f"difference {change.mean():+.1f} ({np.percentile(draws, 2.5):+.1f} to {np.percentile(draws, 97.5):+.1f})")
    both = table[table["score" + sides[0]].notna() & table["score" + sides[1]].notna()]
    truth = both.label.isin(PLANET).to_numpy()
    if min(truth.sum(), (~truth).sum()) >= ENOUGH:
        for label, cell in zip((f"AUC {new}", f"AUC {old}", "difference"), intervals(truth, both.star, *(both["score" + side].to_numpy() for side in sides[::-1]))):
            print(f"  {label:<15}" + "{:.3f} ({:.3f} to {:.3f})".format(*cell))
    ratio = both["radius_ratio" + sides[1]] / both["radius_ratio" + sides[0]]
    print(f"  measured with both: {len(both)}; the same verdict {(both['verdict' + sides[0]] == both['verdict' + sides[1]]).sum()}; "
          f"radius ratio {new} / {old}: median {ratio.median():.3f}, middle 68% {ratio.quantile(0.16):.3f} to {ratio.quantile(0.84):.3f}")


def score():
    targets, scored, rows = pd.read_csv(TARGETS, dtype={"not_transit_like": object}), [], []
    for name in SAMPLES:
        states, signals = _files(f"new_data_{name}")
        table = results(targets[targets["sample"] == name].reset_index(drop=True), states, signals)
        scored.append(table)
        strong = signals[signals.snr >= MIN_SNR]
        print(f"\n{name}: {len(states)} stars, {states.status.str.partition(':')[0].value_counts().to_dict()}, median {states.sectors.median():.0f} sectors, "
              f"{len(strong) / max(states.sectors.gt(0).sum(), 1):.2f} signals above SNR {MIN_SNR} per star")
        print(states[states.status.str.startswith("failed")][["star", "status"]].to_string(index=False, header=False) if states.status.str.startswith("failed").any() else "no star failed")
        usable = table[~table.status.fillna("no data").str.startswith("no ") | table.status.fillna("").str.startswith("no signal")]
        parts = {("all", "all"): usable}
        if name == "kepler":
            parts["all", "without the not transit-like"] = usable[usable.not_transit_like.astype(str) != "True"]
        names = group_names(usable)
        for kind in ("depth", "period", "mag", "teff"):
            order = EDGES[kind][1] if kind in EDGES else sorted(names.mag.unique(), key=lambda text: ("below" not in text, "above" in text))
            parts |= {(kind, group): usable[names[kind] == group] for group in [*order, "unknown"] if (names[kind] == group).any()}
        for (kind, group), part in parts.items():
            rows.append({"sample": name, "split": kind, "group": group, "targets": len(part), "note": "" if len(part) >= ENOUGH else "too small to judge"} | summary(part))
    table = pd.concat(scored, ignore_index=True)
    table.to_csv(SCORED, index=False)
    groups = pd.DataFrame(rows)
    groups.to_csv(GROUPS, index=False)
    for columns in (["found", "right", "uncertain", "wrong", "right_of_found"], ["planets", "found_planets", "right_planets", "false_positives", "found_fp", "right_fp"],
                    ["auc", "ratios", "ratio_median", "ratio_within_10_percent", "ratio_in_68_interval",
                     "ratios_with_error", "ratio_agrees_within_both_errors"]):
        print("\n" + groups[["sample", "group", "targets", *columns, "note"]].fillna("").to_string(index=False))
    print(f"\n* a share of fewer than {ENOUGH} targets, too small to judge")
    print("\nwhat became of the targets:", table.groupby(["sample", "result"]).size().unstack(fill_value=0).to_string())
    missed = table[~table.found]
    print("\nnot found:", missed.groupby("sample").agg(targets=("star", "size"), weak=("weak", "sum"), multiple=("multiple", "sum")).to_string())

    ffi = table[table["sample"] == "tess_both"]
    old = pd.read_csv(TWO_MINUTE)
    old = old.assign(star="FFI " + old.tic.astype(str))
    two = results(ffi[targets.columns].reset_index(drop=True), pd.DataFrame({"star": [], "status": []}), old)
    pair = ffi.merge(two, on=list(targets.columns.difference(["not_transit_like"])), suffixes=("_ffi", "_2min"), validate="1:1")
    _paired("The same TESS stars with both kinds of data", pair)
    files = find_files([*pair.star, *pair.star.str.replace("FFI", "TIC")])
    sectors = {name: {part_ for file, _ in found for part_ in [int(file.split("-s")[-1][:4]) if "tess-spoc" in file else int(file[6:10])]} for name, found in files.items()}
    _paired("Only those with exactly the same sectors", pair[[sectors.get(star) == sectors.get(star.replace("FFI", "TIC")) for star in pair.star]])


def causes(table, signals):
    """Why the missed targets were missed: the first cause that fits. And how many of them two causes would hit by chance."""
    missed = table[~table.found]
    strong = dict(list(signals[signals.snr >= MIN_SNR].groupby(signals.star.str.replace(" ", "_"))))

    def multiple(star, period):
        return any(same_period(strong[star].period_days * times, period).any() for times in (1 / 3, 1 / 2, 2, 3))

    cause, seen = [], missed[missed.star.isin(strong)]
    top = {star: strong[star].period_days[strong[star].snr.idxmax()] for star in seen.star}
    roll = {star: abs(period - ROLL * round(period / ROLL)) < CLOSE for star, period in top.items()}
    times = {row.star: multiple(row.star, row.period) for row in seen.itertuples()}
    for star in missed.star:
        cause.append("no signal" if star not in top else "roll" if roll[star] else "multiple" if times[star] else "other")
    chance = {"roll": 2 * CLOSE / ROLL * len(seen),
              "multiple": sum(np.mean([multiple(row.star, period) for period in missed.period[missed.star != row.star]]) for row in seen.itertuples())}
    return pd.Series(cause, missed.index), chance, {"roll": sum(roll.values()), "multiple": sum(times.values())}


def _show_causes(name, table, signals):
    cause, chance, alone = causes(table, signals)
    print(f"\n{name}: {len(cause)} of {len(table)} targets missed, {(cause != 'no signal').sum()} of them with another signal above SNR {MIN_SNR}")
    for label, text in {"roll": f"strongest signal within {CLOSE} d of a multiple of {ROLL} d", "no signal": f"no signal above SNR {MIN_SNR}",
                        "multiple": "a third, half, double or triple of the period", "other": "other"}.items():
        extra = f"   by chance {chance[label]:.1f}; {alone[label]} if the other causes are ignored" if label in chance else ""
        print(f"  {text:<58}{(cause == label).sum():>4}{extra}")


def _everest_files(table):
    """Share of the star in the light of the EVEREST aperture, and share of the transits lost to a flag that only EVEREST sets."""
    for row in table.itertuples():
        light, inside, lost = [], 0, 0
        for path in RAW_DIR.glob(f"*/fits/{row.star.replace('EPIC', 'EVEREST')}/hlsp*.fits"):
            data = fits.getdata(path, 1)
            mission = fits.getdata(next(path.parent.glob(f"ktwo*{path.name.split('_')[4][9:]}_llc.fits")), 1)
            light.append(np.nanmedian(mission["PDCSAP_FLUX"]) / np.median(data["FCOR"][data["QUALITY"] & EVEREST_USELESS == 0]))
            if row.found:
                dips = in_transit(data["TIME"] + BKJD_TO_BTJD, (row.found_period, row.t0_btjd, row.duration_hours / 48))  # it marks twice the transit
                inside += dips.sum()
                lost += (dips & (data["QUALITY"] & 1 << 22 > 0) & (data["QUALITY"] & K2_FLAGS == 0)).sum()
        yield np.median(light) if light else np.nan, lost / inside if inside else np.nan


def everest():
    targets = pd.read_csv(TARGETS, dtype={"not_transit_like": object}).query("sample == 'k2'").reset_index(drop=True)
    data = {"mission": tuple(_files("new_data_k2")), "EVEREST": tuple(_files("new_data_k2_everest"))}
    for part in data["EVEREST"]:
        part["star"] = part.star.str.replace("EVEREST", "EPIC")
    states = data["EVEREST"][0]
    without = states.star[states.status == NO_DATA["EVEREST"]]
    print(f"stars without EVEREST data: {', '.join(without)}\nstatus with EVEREST: {states.status.str.partition(':')[0].value_counts().to_dict()}")
    print(states[states.status.str.startswith("failed")][["star", "status"]].to_string(index=False, header=False))
    stars = targets[~targets.star.str.replace("_", " ").isin(without)].reset_index(drop=True)
    mission, new = (results(stars, *data[name]) for name in data)
    pair = mission.join(new[new.columns.difference(targets.columns)], lsuffix="_mission", rsuffix="_everest")
    pair.to_csv(HANDOFF / "new_data_everest.csv", index=False)

    print("\nEach version by itself, the same stars. * marks a share of fewer than 20 targets\n",
          pd.DataFrame({"mission": summary(mission), "EVEREST": summary(new)}).to_string())
    planet = pair.label.isin(PLANET)
    for name, rows in {"All targets": pair, "Planets": pair[planet], "False positives": pair[~planet]}.items():
        _paired(name, rows, "mission", "EVEREST", ("_mission", "_everest"))

    known = pair[planet & pair.radius_ratio_mission.notna() & pair.radius_ratio_everest.notna() & pair.ratio.gt(0)]
    print(f"\nRadius ratio, fit over published, {len(known)} planets measured with both")
    relative = known[["radius_ratio_mission", "radius_ratio_everest"]].div(known.ratio, axis=0).set_axis(["mission", "EVEREST"], axis=1)
    draws = [relative.sample(frac=1, replace=True, random_state=i) for i in range(2000)]
    for label, measure in {"median": lambda table: table.median(), "within 10%, %": lambda table: 100 * ((table - 1).abs() < 0.1).mean()}.items():
        value = measure(relative)
        change = [np.subtract(*measure(draw)[["EVEREST", "mission"]]) for draw in draws]
        print(f"  {label:<15} mission {value.mission:.3f}   EVEREST {value.EVEREST:.3f}   difference {value.EVEREST - value.mission:+.3f} "
              "({:+.3f} to {:+.3f})".format(*np.percentile(change, [2.5, 97.5])))

    _show_causes("Mission light curves, all 150 targets", results(targets, *data["mission"]), data["mission"][1])
    _show_causes("Mission light curves, the stars with both versions", mission, data["mission"][1])
    _show_causes("EVEREST light curves", new, data["EVEREST"][1])

    fit = data["mission"][1].assign(tic=lambda table: table.star).set_index(["star", "signal"])[["period_days", "t0_btjd", "duration_hours"]]
    seen = mission.assign(key=mission.star.str.replace("_", " ")).join(fit.rename(columns={"period_days": "found_period"}), on=["key", "signal"])
    seen["found"] &= seen.t0_btjd.notna()
    light, lost = np.array(list(_everest_files(seen))).T
    print(f"\nless than 80% of the light in the EVEREST aperture comes from the star: {(light < 0.8).sum()} of {np.isfinite(light).sum()} stars, below 10%: {(light < 0.1).sum()}")
    cut = lost > 0.5
    print(f"targets measured with mission data that lose more than half of their transit cadences to a flag 23 without a K2 flag: {cut.sum()} of {np.isfinite(lost).sum()}")
    print(pair[cut][["star", "label", "depth", "result_mission", "result_everest"]].to_string(index=False))


if __name__ == "__main__":
    {"pick": pick, "score": score, "everest": everest}[sys.argv[1]]()
