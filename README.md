# TESS transit pipeline

Give it the TIC number of a star. It downloads the TESS 2-minute data, searches for repeating dips, fits a transit to each one and says whether it looks like a planet.

```
python -m src.run_star 307210830
python -m src.run_star --list stars.txt
```

`stars.txt` has one TIC number per line. A list can be stopped and started again: finished stars are kept, failed ones are tried again. Run it from the project folder.

## What it does

1. **Download** the SPOC 2-minute light curves of all sectors from MAST. A star on disk is not downloaded again: delete its folders in `data/raw` and `data/processed` to get newer sectors.
2. **Clean**: good cadences only, each sector divided by its median, slow trends removed.
3. **Search** for up to 5 signals with periods from 0.3 to 13 days.
4. **Fit** a transit model to each signal by nested sampling.
5. **Judge** it with 50 gradient-boosted models trained on 1,687 known planets and false positives, and give a verdict.

## Output

In `data/results/run_star/TIC_<number>/`:

- `signals.csv`: one row per signal. Period, transit time (BJD - 2457000), depth, duration, radius ratio, planet radius, impact parameter, orbit size and temperature, each with a 68% interval (`_low`, `_high`), then score, verdict and warnings.
- `signal_<n>.png`: the light curve, the folded transit with the fit, and the numbers.
- `star.json`: `done`, `no SPOC 2-minute data`, `no signal`, `no signal above SNR 7.1`, or the reason of a failure.

A list also gives `<list>_stars.csv` and `<list>_signals.csv` in `data/results/run_star/`.

| Verdict | Meaning |
|---|---|
| planet-like | Looks like the known planets in training, not like the false positives |
| not planet-like | The other way round |
| uncertain | Looks like both, or like neither |
| no verdict: signal too weak | SNR below 7.1. The models never learned what noise looks like, so they cannot judge it |

A signal that could not be measured has no verdict; `status` says why.

| Warning | Meaning |
|---|---|
| above 8 Earth radii | Small stars and brown dwarfs are as large as Jupiter. Only a mass measurement can tell |
| grazing | Impact parameter above 0.8: the radius is poorly known |
| crowded | Less than 80% of the light in the aperture comes from the star |
| missing star values | The TESS Input Catalog lacks a value. Without a radius there is no planet radius |
| SNR below 7.1 | Probably noise. Shown only if the star has nothing stronger |

## What it cannot do

- **The score is not the chance that a new signal is a planet.** It assumes a signal like the TESS Objects of Interest it was trained on, and those were checked by people first. Among unchecked signals far more are false alarms.
- The search stops at 13 days and needs at least two transits.
- It gives candidates, never confirmed planets.
- **No signal in this repository is claimed as a discovery.** In the tests, 8 planet-like signals matched no known planet or TOI. [github.com/eumemic/exoplanets](https://github.com/eumemic/exoplanets) (October 2026) had already reported TIC 124573851 (9.529 days), TIC 72668830 (2.001 days) and TIC 39516274 (14.216 days, of which we found half), and has the period of TIC 317597583 in a follow-up table. That one and the other 4 are unexplained. The table is in [HANDOFF.md](handoff/HANDOFF.md).

## How well it works

Tested from the TIC number to the verdict, with the rules fixed before (`handoff/PLAN_END_TO_END.md`):

| Test | Result |
|---|---|
| 483 TOIs with periods below 13 days | 90% found at the right period |
| Right verdict from start to finish | 84% of 263 planets, 56% of 220 false positives, 71% together |
| 197 random stars that are no known TOIs or binaries | 0.23 signals above SNR 7.1 per star, one of the 46 called planet-like |

- False positives are the weak spot: 41 of the 193 found were called planet-like, most of them larger than 8 Earth radii.
- Below SNR 7.1 there is no verdict. In the test the models called such noise planet-like in 35 of 170 stars.
- On 368 signals that both have judged, no difference from NASA's ExoMiner++ was found: AUC 0.935 against 0.947, difference -0.012 (95% interval -0.037 to 0.012).

## Install

Python 3.11 or later (tested with 3.12), for example with [uv](https://docs.astral.sh/uv/):

```
uv venv --python 3.12
uv pip install -r requirements.txt
python -m pytest
```

One test is skipped without the training light curves.

## What is where

- `src/run_star.py`: the command. It joins `ingestion` (download), `preprocessing` (clean), `detection` (search), `fitting`, `features` and `ml` (model, probability, verdict).
- `handoff/`: label tables, result tables, the frozen models and the documents. [HANDOFF.md](handoff/HANDOFF.md) has the design, every step and its results. The `PLAN*.md` files were committed in the working repository before the tests they describe.
- `tests/`: one file per step.
- Not used by the command: the plugin framework in `src/preprocessing` (everything except `preprocess_lightcurve.py`, `batch_preprocessor.py` and the input models), which is unfinished, and the older downloaders in `src/ingestion`, which need lightkurve.
- Light curves and the full catalogues are not included. The command downloads what it needs into `data/`. Making the label tables or the training results again needs the catalogues named in `src/catalogs` and about 60 GB of light curves.

## Sources

- TESS light curves (SPOC) and the TESS Input Catalog: [MAST](https://mast.stsci.edu).
- TOI table and published planets: [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu). Follow-up notes: [ExoFOP](https://exofop.ipac.caltech.edu/tess/).
- Binaries: TESS Eclipsing Binary Catalog (Prsa et al. 2022).
- `handoff/exominer_*.csv` hold scores and labels from the ExoMiner++ catalogue (Valizadegan et al. 2025, [Zenodo](https://doi.org/10.5281/zenodo.15466293), CC BY 4.0), matched to our signals.

## Licence

MIT for the code in this repository, see [LICENSE](LICENSE). The transit model comes from `batman-package`, which is installed separately and is under the GPLv3: that matters if you ship both together.
