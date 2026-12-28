"""Input step: light curves of other data in the table format of the TESS 2-minute data.

The name of a star says which data to use:
TIC_123    TESS 2-minute data (download_stars.py)
FFI_123    TESS full-frame images, cut out by the TESS-SPOC team; 123 is the TIC number too
KIC_123    Kepler long cadence
EPIC_123   K2 long cadence
EVEREST_123  the same K2 star, light curve of EVEREST 2.0, which takes out the roll of the spacecraft

A Kepler quarter or K2 campaign becomes a sector, times become BTJD, and centroids are counted in TESS pixels.
"""
import re

import numpy as np
import pandas as pd
from astropy.io import fits

from ingestion.download_stars import USELESS, _read_url, ask_archive, ask_service, find_lightcurves
from utils.project_constants import RAW_DATASET_COLUMNS

NO_DATA = {"TIC": "no SPOC 2-minute data", "FFI": "no TESS-SPOC full-frame data", "KIC": "no Kepler long-cadence data",
           "EPIC": "no K2 long-cadence data", "EVEREST": "no EVEREST data"}
LISTED = {"FFI": ("HLSP", "TESS-SPOC", "{}"), "KIC": ("Kepler", "Kepler", "kplr{:09d}"), "EPIC": ("K2", "K2", "ktwo{:09d}"),
          "EVEREST": ("HLSP", "EVEREST", "ktwo{:09d}")}
KEPLER_FOLDER = "missions/kepler/lightcurves/{}/{:09d}/"
KEPLER_USELESS = 1130799  # the flags that lightkurve drops; the others mark small events in cadences that are still good
PIXELS = 3.98 / 21  # arc seconds: a Kepler pixel in TESS pixels
EVEREST_USELESS = 1 << 22 | 1 << 23  # its flags 23, bad in the pixel file, and 24, missing. Flag 25, outlier, also marks transits
BKJD_TO_BTJD = 2454833 - 2457000
CONE = 0.002  # degrees, 7 arc seconds
STAR = {"ID": "tic", "rad": "radius", "logg": "logg", "Teff": "teff", "e_rad": "radius_error", "e_Teff": "teff_error"}


def parse_star(line):
    """The name of the star in one line of a list. A number alone is a TIC number. None if it is not a star."""
    match = re.fullmatch(r"(?:(TIC|FFI|KIC|EPIC|EVEREST)[ _]*)?(\d{1,12})", line.strip(), re.IGNORECASE)
    return f"{(match[1] or 'TIC').upper()}_{int(match[2])}" if match else None


def split(name):
    kind, number = name.split("_")
    return kind, int(number)


def kepler_files(kic):
    """The files of all quarters, as (file name, uri)."""
    folder = KEPLER_FOLDER.format(f"{kic:09d}"[:4], kic)
    names = re.findall(r'href="(kplr\d+-\d+_llc\.fits)"', _read_url(f"https://archive.stsci.edu/{folder}").decode())
    return [(name, f"mast:Kepler/url/{folder}{name}") for name in names]


def find_files(names):
    """The light curve files in the archive by star, as (file name, uri). Stars without data are left out.
    The archive has one entry for all quarters of a Kepler star: kepler_files lists them, star by star."""
    files = {}
    two_minute = [split(name)[1] for name in names if split(name)[0] == "TIC"]
    if two_minute:
        for tic, rows in find_lightcurves(two_minute).groupby("tic"):
            files[f"TIC_{tic}"] = [(f"sector{sector:04d}_120s.fits", uri) for sector, uri in zip(rows.sector, rows.uri)]
    for kind, (collection, source, target) in LISTED.items():
        numbers = [split(name)[1] for name in names if split(name)[0] == kind]
        for start in range(0, len(numbers), 200):
            by_target = {target.format(number): f"{kind}_{number}" for number in numbers[start:start + 200]}
            rows = ask_archive("Mast.Caom.Filtered", "target_name,dataURL", {
                "obs_collection": [collection], "provenance_name": [source], "target_name": list(by_target)})
            for row in rows:
                uri = row["dataURL"] or ""
                if uri.endswith(("_llc.fits", "tess_v1_lc.fits", "v2.0_lc.fits")) or kind == "KIC" and "_lc_" in uri:
                    files.setdefault(by_target[row["target_name"]], []).append((uri.rsplit("/")[-1], uri))
    everest = [name for name in files if name.startswith("EVEREST")]
    mission = find_files([name.replace("EVEREST", "EPIC") for name in everest]) if everest else {}
    for name in everest:  # centroids and CROWDSAP are in the file of the mission, so a campaign needs both
        own, other = ({_campaign(pair[0]): pair for pair in found} for found in (files.pop(name), mission.get(name.replace("EVEREST", "EPIC"), [])))
        if both := own.keys() & other.keys():
            files[name] = [pairs[campaign] for pairs in (own, other) for campaign in both]
    return {name: sorted(found) for name, found in files.items()}


def _campaign(file):
    return re.search(r"-c(\d+)_", file)[1]


def _table(data, columns):
    return pd.DataFrame({column: data[column].astype(data[column].dtype.newbyteorder("=")) for column in columns})


def _read_everest(path, number):
    """EVEREST flux and flags, with the centroids of the mission, joined by cadence number."""
    with fits.open(path) as hdus:
        table = _table(hdus[1].data, ["CADN", "TIME", "FRAW", "FRAW_ERR", "FCOR", "QUALITY"])
    with fits.open(path.parent / f"ktwo{number:09d}-c{_campaign(path.name)}_llc.fits") as hdus:
        mission = _table(hdus["LIGHTCURVE"].data, ["CADENCENO", "PDCSAP_FLUX", "PSF_CENTR1", "PSF_CENTR2", "MOM_CENTR1", "MOM_CENTR2"])
        sector = part(hdus[0].header)
    star = mission.PDCSAP_FLUX[mission.PDCSAP_FLUX != 0].median()  # the light of the star alone; 0 means no data, as in read_file
    table = table[table.TIME.notna() & (table.QUALITY & EVEREST_USELESS == 0)]
    table = table.merge(mission.drop(columns="PDCSAP_FLUX"), how="left", left_on="CADN", right_on="CADENCENO", validate="1:1")
    neighbours = np.fmax(table.FCOR.median() - star, 0)  # EVEREST leaves their light in, PDCSAP does not
    table[["MOM_CENTR1", "MOM_CENTR2", "PSF_CENTR1", "PSF_CENTR2"]] *= PIXELS
    return table.assign(TICID=number, SECTOR=sector, TIME=table.TIME + BKJD_TO_BTJD, SAP_FLUX=table.FRAW, SAP_FLUX_ERR=table.FRAW_ERR,
                        PDCSAP_FLUX=table.FCOR - neighbours, PDCSAP_FLUX_ERR=table.FRAW_ERR, QUALITY=0)[RAW_DATASET_COLUMNS]


def read_file(path, name):
    """One light curve file as a table like _read_sector of download_stars.py makes it."""
    kind, number = split(name)
    if kind == "EVEREST":  # the file of the mission is read with its partner; pd.concat leaves out the None
        return None if path.name.startswith("ktwo") else _read_everest(path, number)
    kepler = kind in ("KIC", "EPIC")
    with fits.open(path) as hdus:
        data = hdus["LIGHTCURVE"].data
        columns = {column: data["SAP_QUALITY" if kepler and column == "QUALITY" else column] for column in RAW_DATASET_COLUMNS[2:]}
        columns = {column: values.astype(values.dtype.newbyteorder("=")) for column, values in columns.items()}
        table = pd.DataFrame({"TICID": number, "SECTOR": part(hdus[0].header), **columns})
    if kepler:
        table["TIME"] += BKJD_TO_BTJD
        table[["MOM_CENTR1", "MOM_CENTR2", "PSF_CENTR1", "PSF_CENTR2"]] *= PIXELS
        table["QUALITY"] &= KEPLER_USELESS  # cleaning drops every flagged cadence
        flux = ["SAP_FLUX", "PDCSAP_FLUX"]
        table[flux] = table[flux].mask(table[flux] == 0)  # the end of K2 campaign 19, without fuel, is stored as 0
    return table[table.TIME.notna() & (table.QUALITY & (KEPLER_USELESS if kepler else USELESS) == 0)]


def part(header):
    """Sector, quarter or campaign."""
    return next(header[key] for key in ("SECTOR", "QUARTER", "CAMPAIGN") if header.get(key) is not None)


def crowdsap(path):
    """Sector, and the share of the light in the aperture that comes from the star itself."""
    return part(fits.getheader(path)), fits.getheader(path, "LIGHTCURVE").get("CROWDSAP")


def _nearest(place):
    """The star of the TESS Input Catalog at a position."""
    rows = ask_service("Mast.Catalogs.Tic.Cone", {"ra": place[0], "dec": place[1], "radius": CONE})
    return min(rows, key=lambda row: row["dstArcSec"], default={})


def star_values(names):
    """Radius, gravity, temperature and errors from the TESS Input Catalog, by star name. Unknown stars are blank."""
    rows = {}
    tics = {split(name)[1] for name in names if split(name)[0] in ("TIC", "FFI")}
    if tics:
        found = {int(row["ID"]): row for row in ask_archive("Mast.Catalogs.Filtered.Tic", ",".join(STAR), {"ID": [str(tic) for tic in tics]})}
        rows |= {name: found.get(split(name)[1]) for name in names if split(name)[0] in ("TIC", "FFI")}
    kics = [split(name)[1] for name in names if split(name)[0] == "KIC"]
    if kics:
        answer = ask_archive("Mast.Catalogs.Filtered.Tic", "KIC,Tmag," + ",".join(STAR), {"KIC": [str(kic) for kic in kics]})
        # brightest last: the catalogue can split a star into several entries
        rows |= {f"KIC_{row['KIC']}": row for row in sorted(answer, key=lambda row: -(row["Tmag"] or 99))}
    epics = sorted({split(name)[1] for name in names if split(name)[0] in ("EPIC", "EVEREST")})
    for start in range(0, len(epics), 200):
        answer = ask_archive("Mast.Caom.Filtered", "target_name,s_ra,s_dec", {
            "obs_collection": ["K2"], "target_name": [f"ktwo{epic:09d}" for epic in epics[start:start + 200]]})
        places = {row["target_name"]: (row["s_ra"], row["s_dec"]) for row in answer}
        # one at a time: the archive refuses many of these at once (error 429)
        found = {int(target[4:]): _nearest(place) for target, place in places.items()}
        rows |= {f"{kind}_{epic}": row for epic, row in found.items() for kind in ("EPIC", "EVEREST")}
    table = pd.DataFrame([{ours: (rows.get(name) or {}).get(theirs) for theirs, ours in STAR.items()} for name in names],
                         index=names, columns=list(STAR.values()))
    return table.astype(float)
