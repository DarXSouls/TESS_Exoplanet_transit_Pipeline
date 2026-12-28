"""Download and preprocess the stars of the training set and the forward test.

python src/ingestion/download_stars.py   -> handoff/stars.csv and handoff/crowdsap.csv

Uses the output of label_tois.py. Safe to run again after a crash or an archive error: a star with a raw
parquet file is kept as it is, everything else is tried again.
"""
import http.client
import json
import os
import shutil
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from astropy.io import fits
from tqdm import tqdm

from catalogs.label_tois import PLANET, TOI_LABELS, print_counts
from config import MASTER_CATALOG, PREPROCESS_LOG_FILE, PROJECT_ROOT, RAW_DIR
from preprocessing.batch_preprocessor import preprocess_dataset
from utils.project_constants import (CLASS_DIRECTORY, DOWNLOAD_RETRIES, DOWNLOAD_RETRY_DELAY, INITIAL_PIPELINE_STATUS,
                                     RAW_DATASET_COLUMNS)

STARS = PROJECT_ROOT / "handoff/stars.csv"
CROWDSAP = PROJECT_ROOT / "handoff/crowdsap.csv"
ARCHIVE = "https://mast.stsci.edu/api"
MIN_FREE_GB = 40
CONNECTIONS = 32
USELESS = 17087  # quality flags that lightkurve drops; the stars of July were saved with it
ONE_AT_A_TIME = threading.Lock()  # a star can have 44 sectors in memory


def _read_url(url, data=None):
    """Any archive error is tried again, a 404 too: files that were missing in July are there now."""
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        try:
            with urllib.request.urlopen(url, data, timeout=120) as reply:
                return reply.read()
        except (OSError, http.client.HTTPException):
            if attempt == DOWNLOAD_RETRIES:
                raise
            time.sleep(DOWNLOAD_RETRY_DELAY * attempt)


def ask_archive(service, columns, filters):
    """The rows of an archive table."""
    return ask_service(service, {"columns": columns, "filters": [{"paramName": name, "values": values} for name, values in filters.items()]})


def ask_service(service, params):
    """Now and then the archive answers with an error and is right the next time."""
    request = {"service": service, "format": "json", "pagesize": 50000, "page": 1, "params": params}
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        answer = json.loads(_read_url(f"{ARCHIVE}/v0/invoke", urllib.parse.urlencode({"request": json.dumps(request)}).encode()))
        # a cut-off answer would turn stars with data into stars without
        if answer["status"] == "COMPLETE" and answer["paging"]["rowsTotal"] == len(answer["data"]):
            return answer["data"]
        if attempt < DOWNLOAD_RETRIES:
            time.sleep(DOWNLOAD_RETRY_DELAY * attempt)
    raise RuntimeError(f"incomplete answer from the archive: {answer['status']} {answer.get('msg')}")


def find_lightcurves(tics):
    """The SPOC 2-minute light curves in the archive: tic, sector and uri."""
    rows = []
    for start in range(0, len(tics), 500):
        filters = {"obs_collection": ["TESS"], "provenance_name": ["SPOC"], "dataproduct_type": ["timeseries"],
                   "target_name": [str(tic) for tic in tics[start:start + 500]]}
        rows += ask_archive("Mast.Caom.Filtered", "target_name,sequence_number,dataURL", filters)
    table = pd.DataFrame(rows, columns=["target_name", "sequence_number", "dataURL"]).set_axis(["tic", "sector", "uri"], axis=1)
    table = table[table.uri.str.endswith("s_lc.fits")].astype({"tic": int, "sector": int})  # not 20-second data or validation files
    return table.sort_values("uri").drop_duplicates(["tic", "sector"], keep="last")


def _save(path, content):
    """Under its final name only when complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(content)
    os.replace(part, path)


def _read_sector(path, tic):
    with fits.open(path) as hdus:
        data = hdus["LIGHTCURVE"].data
        columns = {name: data[name].astype(data[name].dtype.newbyteorder("=")) for name in RAW_DATASET_COLUMNS[2:]}
        table = pd.DataFrame({"TICID": tic, "SECTOR": hdus[0].header["SECTOR"], **columns})
    return table[table.TIME.notna() & (table.QUALITY & USELESS == 0)]


def download_star(job):
    """Fetch the missing sectors of a star and join them into its raw parquet file. Return the error, if any."""
    tic, folder, lightcurves = job
    return fetch_star(f"TIC_{tic}", folder, [(f"sector{sector:04d}_120s.fits", uri) for sector, uri in lightcurves],
                      lambda path: _read_sector(path, tic))


def fetch_star(name, folder, files, read):
    parquet = RAW_DIR / folder / "parquet" / name / "lightcurve.parquet"
    if parquet.exists():
        return ""
    try:
        paths = []
        for file, uri in files:
            path = RAW_DIR / folder / "fits" / name / file
            if not path.exists():
                _save(path, _read_url(f"{ARCHIVE}/v0.1/Download/file?uri={uri}"))
            paths.append(path)
        with ONE_AT_A_TIME:
            table = pd.concat([read(path) for path in paths])
            _save(parquet, table.sort_values("TIME").to_parquet(index=False))
    except Exception as error:  # one bad star must not stop the others; the reason goes to the log
        return f"{type(error).__name__}: {error}"
    return ""


def _crowdsap(path):
    """Share of the light in the aperture that comes from the star itself."""
    return int(path.parent.name[4:]), int(path.name[6:10]), fits.getheader(path, "LIGHTCURVE").get("CROWDSAP")


def main():
    labels = pd.read_csv(TOI_LABELS)
    labels = labels[labels.set.isin(["training", "forward_test"])]
    print_counts(labels)
    free = shutil.disk_usage(RAW_DIR).free / 1e9
    print(f"free disk space: {free:.0f} GB")
    if free < MIN_FREE_GB:
        sys.exit(f"stopped: at least {MIN_FREE_GB} GB must be free")

    stars = labels[["tic", "set"]].drop_duplicates().sort_values("tic", ignore_index=True)
    master = pd.read_csv(MASTER_CATALOG, low_memory=False)
    left_out = stars.tic[~stars.tic.isin(master.TICID)]  # TOIs with a blank label never got into it
    master = pd.concat([master, pd.DataFrame({
        "TICID": left_out, "SOURCE": "TOI", "FINAL_CLASS": "Candidate", "LABEL_STATUS": "Clean", "IS_CONFLICT": False,
        **INITIAL_PIPELINE_STATUS})], ignore_index=True)
    stars["class"] = stars.tic.map(master.set_index("TICID").FINAL_CLASS.map(CLASS_DIRECTORY))  # folder, not label

    lightcurves = find_lightcurves(stars.tic.tolist()).groupby("tic")
    jobs = [(tic, folder, lightcurves.get_group(tic)[["sector", "uri"]].to_numpy().tolist())
            for tic, folder in zip(stars.tic, stars["class"]) if tic in lightcurves.groups]
    print(f"{len(jobs)} of {len(stars)} stars have SPOC 2-minute data, {sum(len(job[2]) for job in jobs)} light curves")
    with ThreadPoolExecutor(CONNECTIONS) as pool:
        errors = dict(zip([job[0] for job in jobs], tqdm(pool.map(download_star, jobs), total=len(jobs), mininterval=30)))

    downloaded = [tic for tic, error in errors.items() if not error]
    master.loc[master.TICID.isin(downloaded), "DOWNLOADED"] = True
    master.to_csv(MASTER_CATALOG, index=False)
    master, log = preprocess_dataset(MASTER_CATALOG, PREPROCESS_LOG_FILE)
    errors |= dict(zip(log.tic_id, log.message.where(log.status == "FAILED", ""))) if len(log) else {}

    processed = set(master.TICID[master.PREPROCESSED == True])  # noqa: E712  (the column can hold text)
    stars["status"] = ["no 2-minute data" if tic not in errors else "usable" if tic in processed
                       else "preprocessing failed" if tic in downloaded else "download failed" for tic in stars.tic]
    stars["reason"] = stars.tic.map(errors).fillna("no SPOC 2-minute light curve in the archive")
    with ThreadPoolExecutor() as pool:
        crowdsap = pd.DataFrame(pool.map(_crowdsap, sorted(RAW_DIR.glob("*/fits/TIC_*/*.fits"))), columns=["tic", "sector", "crowdsap"])
    crowdsap.to_csv(CROWDSAP, index=False)
    stars["sectors"] = stars.tic.map(crowdsap.groupby("tic").size()).fillna(0).astype(int)
    stars.to_csv(STARS, index=False)

    kind = labels.label.where(~labels.label.isin(PLANET), "planet")
    table = labels.assign(kind=kind, note=labels.note.fillna("")).drop_duplicates(["tic", "kind", "note"])
    table = table.merge(stars[["tic", "status"]], on="tic")
    print("stars by set and class (a star with two kinds of TOI counts in both)")
    print(pd.crosstab([table.set, table.note, table.kind], table.status).to_string())
    print(pd.crosstab(stars.set, stars.status, margins=True).to_string())
    print(stars[~stars.status.isin(["usable", "no 2-minute data"])].to_string(index=False))


if __name__ == "__main__":
    main()
