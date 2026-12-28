# TESS transit pipeline

Give it the number of a star. It downloads the light curves, searches for repeating dips, fits a transit to each one and says whether it looks like a planet. It was made for TESS 2-minute data and also reads TESS full-frame, Kepler and K2 light curves.

```
python -m src.run_star 307210830
python -m src.run_star FFI 307210830
python -m src.run_star KIC 9958962
python -m src.run_star EPIC 201338508
python -m src.run_star EVEREST 201338508
python -m src.run_star --list stars.txt
```

| Name | Data |
|---|---|
| `307210830` or `TIC 307210830` | TESS, 2-minute (SPOC) |
| `FFI 307210830` | TESS, full-frame images, by TIC number (TESS-SPOC) |
| `KIC 9958962` | Kepler, long cadence |
| `EPIC 201338508` | K2, long cadence, light curve of the mission |
| `EVEREST 201338508` | The same K2 star, light curve of EVEREST 2.0. It has none for campaign 19 |

`stars.txt` has one star per line, and the kinds can be mixed. Blank lines are left out, a star listed twice is run once, and a line that is no star is reported as `skipped: not a star`. One bad line or star does not stop the list. A list can be stopped and started again: finished stars are kept, failed ones are tried again. Run it from the project folder.

## What it does

1. **Download** the light curves of all sectors, quarters or campaigns from MAST. A star on disk is not downloaded again: delete its folders in `data/raw` and `data/processed` to get newer sectors.
2. **Clean**: good cadences only, each sector divided by its median, slow trends removed.
3. **Search** for up to 5 signals with periods from 0.3 to 13 days, in time bins of 10 minutes, or of the cadence of the data if that is longer.
4. **Fit** a transit model to each signal by nested sampling.
5. **Judge** it with 50 gradient-boosted models trained on 1,687 known planets and false positives, and give a verdict.

## Output

In `data/results/run_star/TIC_<number>/` (or `FFI_`, `KIC_`, `EPIC_`, `EVEREST_`):

- `signals.csv`: one row per signal. Period, transit time (BJD - 2457000), depth, duration, radius ratio, planet radius, impact parameter, orbit size and temperature, each with a 68% interval (`_low`, `_high`), then score, verdict and warnings.
- `signal_<n>.png`: the light curve, the folded transit with the fit, and the numbers.
- `star.json`: `done`, `no SPOC 2-minute data` (or the same for the other kinds), `no signal`, `no signal above SNR 7.1`, or the reason of a failure. Data slower than one point every 30 minutes give `unsupported cadence`, never `no signal`.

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
| judge was trained on TESS data only | On every Kepler and K2 signal |
| SNR below 7.1 | Probably noise. Shown only if the star has nothing stronger |

## What it cannot do

- **The score is not the chance that a new signal is a planet.** It assumes a signal like the TESS Objects of Interest it was trained on, and those were checked by people first. Among unchecked signals far more are false alarms.
- The search stops at 13 days and needs at least two transits.
- **K2 with the light curves of the mission: it misses 45% of the known signals.** In 26 of the 68 misses the strongest signal is at a multiple of the 6-hour roll of the spacecraft (4 expected by chance). With EVEREST light curves it finds far more planets, but loses many deep eclipses, because EVEREST flags them as bad data. So EVEREST is better for finding planets and worse for recognising eclipsing binaries.
- EVEREST uses large apertures. The light of neighbouring stars is subtracted, but a neighbour's own dips stay in, and the "crowded" warning does not know about it.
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

On other data, with the same frozen models and rules (`handoff/PLAN_NEW_DATA.md`). Periods from 0.5 to 13 days, 95% intervals in brackets:

| Data | Planets, false positives | Found at the right period, % | Right verdict from start to finish, % | Uncertain, % | Wrong, % | AUC |
|---|---|---|---|---|---|---|
| TESS full-frame, stars that also have 2-minute data | 100, 100 | 93 (90 to 97) | 68 (61 to 74) | 13 (9 to 18) | 12 (8 to 17) | 0.896 (0.847 to 0.938) |
| TESS full-frame, stars without 2-minute data | 1, 137 | 86 (80 to 91) | 80 (73 to 86) | 2 (0 to 5) | 2 (0 to 4) | too few planets |
| Kepler | 150, 150 | 88 (84 to 91) | 75 (70 to 80) | 5 (3 to 8) | 5 (3 to 8) | 0.972 (0.954 to 0.987) |
| K2 | 75, 75 | 55 (46 to 63) | 47 (39 to 54) | 5 (2 to 9) | 2 (0 to 5) | 0.972 (0.938 to 0.997) |

- The samples were spread evenly over depth, period, brightness and star type, and the false positives differ between telescopes. So the rows cannot be ranked against each other.
- The AUC only counts signals that were found and measured. For K2 that is 81 of 150.
- The same 200 TESS stars with 2-minute data: 92% found, 68.5% right. No difference was found, except that full-frame data give "uncertain" a little more often.
- Fitted radius ratios agree with the published ones: median ratio 1.00 for TESS full-frame and Kepler, 1.03 for K2. The published value lies in our 68% interval in 60%, 47% and 50% of the cases. This cannot show whether our intervals are right, because the published values have errors too and often come from the same data. With both errors combined, 74%, 81% and 69% agree, where 68% is expected for independent errors.
- **K2 again with EVEREST 2.0 light curves**, decided after seeing the K2 result above, which stays the main one. The 148 stars that have both versions, 74 planets and 74 false positives:

| | Mission | EVEREST | Difference, points |
|---|---|---|---|
| Found at the right period, % | 55 (47 to 64) | 76 (70 to 82) | +21 (+13 to +30) |
| Right verdict from start to finish, % | 47 (39 to 55) | 55 (47 to 63) | +8 (-2 to +18) |
| Planets: right, % | 41 (30 to 51) | 85 (76 to 93) | +45 (+32 to +57) |
| False positives: right, % | 54 (43 to 65) | 26 (16 to 37) | -28 (-41 to -16) |
| Uncertain, % | 5 (2 to 10) | 5 (2 to 10) | 0 (-4 to +4) |
| Wrong, % | 2 (0 to 5) | 5 (2 to 9) | +3 (0 to +7) |

- The splits by depth, period, brightness and star type are in `handoff/new_data_groups.csv`.

Speed on a laptop with 6 processes and the data on disk: 100 stars took 14 minutes (8.7 seconds per star) and 6.4 GB of memory in all. A single star takes 40 seconds at the median, and up to 10 minutes. Kepler stars take about 3.5 minutes each.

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
- `src/evaluate_new_data.py`: the test on full-frame, Kepler and K2 data.
- Light curves and the full catalogues are not included. The command downloads what it needs into `data/`. Making the label tables or the training results again needs the catalogues named in `src/catalogs` and about 60 GB of light curves.

## Sources

- TESS light curves (SPOC and TESS-SPOC), Kepler and K2 light curves, EVEREST 2.0 light curves (Luger et al. 2018) and the TESS Input Catalog: [MAST](https://mast.stsci.edu).
- TOI table, Kepler KOI table, K2 table and published planets: [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu). Follow-up notes: [ExoFOP](https://exofop.ipac.caltech.edu/tess/).
- Binaries: TESS Eclipsing Binary Catalog (Prsa et al. 2022).
- `handoff/exominer_*.csv` hold scores and labels from the ExoMiner++ catalogue (Valizadegan et al. 2025, [Zenodo](https://doi.org/10.5281/zenodo.15466293), CC BY 4.0), matched to our signals.

## Licence

MIT for the code in this repository, see [LICENSE](LICENSE). The transit model comes from `batman-package`, which is installed separately and is under the GPLv3: that matters if you ship both together.
