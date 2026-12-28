# TESS transit pipeline: design and build plan

Goal: give the pipeline TESS data for a star and get back a list of transit candidates, each with a period, size, other parameters, uncertainties and a planet or false-positive verdict.

## Decision

Keep the ingestion, catalogue and raw data. Finish preprocessing with the simple V1 steps. Park the V2 plugin framework. Do not build one AI model for everything: each stage uses the kind of model that suits it.

| Stage | Method | Why |
|---|---|---|
| 1. Clean | V1 steps: PDCSAP flux, quality 0, median normalise per sector, biweight detrend per sector | Already written, except that V1 chose SAP flux for 227 of the 232 stars; corrected to PDCSAP in step 1 |
| 2. Search | Box or transit least squares (mathematical) | No training data, gives the period directly |
| 3. Measure | Transit model fit: `batman` with MCMC or nested sampling (mathematical) | Gives physical parameters with uncertainties |
| 4. Judge | Gradient-boosted trees on physical features (AI) | Suits about 2,000 labelled examples |
| 5. Confidence | Calibration, with an "uncertain" answer allowed | This is the research contribution |

A neural network can replace stage 2 or 4 later, but only if it beats these on the same test set.

## State of the code (28 December 2026)

- Steps 1 to 9 of the build order are done, and `python -m src.run_star <star>` runs all stages on one star (`README.md` explains it), but step 6 missed one of its targets: read it before using the verdicts. `src/catalogs/label_tois.py` makes the labels, `src/ingestion/download_stars.py` downloads and preprocesses the stars, `src/detection` holds the search, `src/fitting` the transit fit, `src/features` the features, `src/ml` the planet or false-positive model (`vetting_model.py`) and its probability and verdicts (`confidence.py`) and the comparison with ExoMiner++ (`exominer.py`), `src/run_star.py` joins them, `src/evaluate_run_star.py` tests the whole, `src/explain_signals.py` sorts its extra signals by cause, and `src/ingestion/other_data.py` reads TESS full-frame, Kepler, K2 and EVEREST light curves, `src/evaluate_new_data.py` tests the pipeline on them, and `tests` has the tests of all nine steps. `deep_learning` and `visualization` are empty.
- Packages: numpy, pandas, pyarrow, scipy, astropy, wotan (2.1.2 has the `mask` option the fit needs) and pytest. The fit adds batman-package, dynesty and setuptools (batman still imports `distutils`, which Python 3.12 dropped). The model adds scikit-learn (1.10.0).
- Every result in this file comes from code in this repository. Earlier validation notes, from code that was never part of it, are not included and should not be used.
- `preprocess_target` in `src/preprocessing/preprocess_lightcurve.py` does the cleaning.
- Commit numbers in this file and in the plans belong to the working repository. The public copy has everything in one commit on top of its older history.
- The V2 pipeline fails on every target tried. `PipelineConfig()` needs `pipeline_name`, `MissingValueCleaner` indexes with tuples, `SimpleSelector` omits `FluxData` fields, and `GlobalMedianTransform` omits `Representation` fields.
- Python 3.11 or later is needed (`StrEnum`), and `requirements.txt` has the exact versions.
- Step 9 added 803 stars of the other kinds to `data/` (`FFI_`, `KIC_`, `EPIC_` folders), and EVEREST versions of 153 of the K2 stars (`EVEREST_`). Before it, 2,517 stars were on disk (57 GB, not in git): the 2,341 usable stars of step 4, and 176 older ones that are in neither set (open candidates and catalogued binaries). The old downloader (`batch_downloader.py`) needs lightkurve, which is not installed. Use `download_stars.py`: it can be run again at any time, and its reader rebuilds the 232 older light curves exactly.

## Baseline to beat

`handoff/baseline_search.py` cleans, detrends and box-searches one sector per star, then estimates the radius. On the 125 downloaded TOI stars with a known period under 13 days:

| Group | Correct period |
|---|---|
| Planets | 21 of 24 |
| Candidates | 71 of 85 |
| False positives | 11 of 16 |
| Transits shallower than 0.1% | 13 of 23 |
| Transits deeper than 0.3% | 75 of 81 |

Radii came out at a median 0.97 of the catalogue value, with half between 0.89 and 1.03. These stars are known TOIs, so the search is easier than a blind one.

The search finds false positives too, as it should. Finding a dip does not say whether it is a planet, so stage 4 is where AI is needed.

## Build order

Do one stage at a time. Do not start the next until the "done when" line is met.

1. **Preprocessing. Done** (commit `789393c`): `preprocess_dataset` ran over all 232 downloaded targets with no failures. The patch restored the V1 steps. `_normalize_flux` now divides each sector by its own median: in 149 of the 232 targets the sectors differ by more than 1% in PDCSAP flux (an earlier count of 161 was for SAP flux). `_select_flux` now uses PDCSAP whenever the star has any. V1 compared the number of valid points, and PDCSAP is always blank on flagged cadences, so SAP won for 227 stars.
2. **Search. Done** (commit `32a5c13`): the signal with the highest SNR has the right period for 115 of the 125 baseline stars, against 103. All sectors are combined, and each signal found is masked before searching again. `search_injections.csv` holds the recovery of 800 fake planets by depth and period.
   - Known limitation, not fixed: the search picks its winner on a coarse pass and refines only that one. Four of the 800 fake planets (TIC 9166136, 10593553, 9830791 and 8348911) were lost this way, although the true period scores higher once refined. Refining the best few peaks before choosing would fix it.
   - Upside down, 39 of the 125 stars still give a signal above 7.1, but that is not a false alarm rate. 27 come from bumps that detrending leaves beside the star's own transits, 3 from flares, 5 from real variability (TIC 7439480, 7439481, 7624182, 9858404, 4070275) and 4 are unexplained (TIC 307210830, 8677530, 9989136, 10792081).
3. **Measure. Done.** The transits are masked, the star is detrended again, and a `batman` transit is fitted by nested sampling. `fit_stars.csv` holds the median and 68% interval of 8 parameters for the 115 stars with the right period, and lists the other 10 as skipped. PDCSAP is already corrected for crowding, so CROWDSAP is not applied again.
   - Target: over at least 200 fake transits with expected SNR above 10, drawn from the priors of the fit, the 68% interval holds the true radius ratio 61 to 75% of the time. Result: 69.4% of 330 (table in git, commit `4300048`; `fit_injections.csv` now holds the rerun of step 6). Impact parameter above 0.8: 70.4% of 81. Up to 0.8: 69.1% of 249.
   - Known limitation: that is an average. It is 60% for expected SNR 10 to 50 (132 transits) and 76% above 50 (198). 86 of the 115 real stars have a search SNR below 50, so their intervals are probably a little too narrow. Step 6 measured this again on 1,000 training stars and corrects it by SNR. The cause is not known: no link was found to the search's starting values, the noise factor or one-sided windows.
   - Against published radius ratios (29 planets, `published_ratios.csv`) the median of fit / published is 1.004, and 13 fall inside the 68% interval. About 16 are expected once the errors of the papers count too, so the earlier target of this step (68% inside) could not be met by a perfect fit either. Six are more than 2 sigma off: WASP-77 A b, KELT-17 b, TIC 9344899 b, XO-5 b, TOI-2114 b and HAT-P-58 b.
   - Red noise moves the depth of a whole transit, but timing and shape scatter like white noise. This was measured between the transits of all 115 stars, and the fit uses it.
   - Choices: circular orbit. Star density from the catalogue within 0.2 dex, or 0.5 dex for the 7 stars without a catalogue gravity. Radius ratio uniform in its logarithm from 0.005 to 0.5. Impact parameter uniform from 0 to 1 + radius ratio, so grazing transits are allowed. The same limb darkening range for every star.
   - For step 5: the dips of TIC 1133072, 3680800 and 4294779 last 16 to 48% of the orbit, far too long for a planet of the catalogue star. Every third dip of TIC 9033144 is missing, which fits a binary on an eccentric 14.1 d orbit.
4. **Labels and downloads. Done.** `toi_labels.csv` has one row per TOI, `binary_labels.csv` one row per signal of the catalogued binaries that are not TOIs, `stars.csv` the status of every star, and `crowdsap.csv` the CROWDSAP of every sector on disk. The docstring of `label_tois.py` explains the sets and units (depths are in ppm). Every star is processed, or logged as having no SPOC 2-minute data:

   | Set | Class | Stars | No 2-minute data | Usable |
   |---|---|---|---|---|
   | Training | planet (CP, KP) | 895 | 2 | 893 |
   | Training | FP | 1,037 | 220 | 817 |
   | Training | FA | 89 | 6 | 83 |
   | Forward test, headline | planet | 301 | 3 | 298 |
   | Forward test, headline | FP | 245 | 15 | 230 |
   | Forward test, headline | FA | 6 | 0 | 6 |
   | Forward test, used in steps 2 and 3 | planet / FP / FA | 7 / 5 / 1 | 0 | 7 / 5 / 1 |

   - The forward test was opened and scored once, in step 6. It is used up: never use it for training, tuning or choosing features, and do not score a changed method on it as if it were new. Only rows with `headline = True` count in the headline score (593 TOIs, 552 stars). Report the 13 stars that were used in steps 2 and 3 separately. Another 8 TOIs were settled in August 2024 already and are locked only because of their star.
   - The August 2024 table must stay as it is (`toi_catalog.csv`, SHA-256 starts with `4af99450`). Today's table is `toi_catalog_2026-12-25.csv`.
   - Never split a `group`. Neighbouring stars can show the same signal under different TIC numbers, sometimes with opposite labels. Four such pairs would have been in both sets.
   - Set aside: 8 TOIs whose settled label changed, and 10 planets whose star is in the binary catalogue for another signal. The 98 planets that the catalogue lists for their own transit are used as planets.
   - In no set, and still locked: 151 settled TOIs that were announced after August 2024. They are the only unseen test left. The binary test set (4,305 stars) is a table only: 89 of its stars are on disk.
   - Preprocessing now drops a sector with a negative median flux instead of the whole star (one sector each of TIC 33692729, 162689341, 300038935 and 447061717).
   - Limits: the stars reused from July lack 20 newer sectors, so that steps 2 and 3 stay reproducible. TIC 298666530 (FP) counts as usable but is almost pure noise.
5. **Judge. Done.** `measure_signals.py` (commands `stars`, `search`, `measure`) writes `training_signals.csv`, and `vetting_model.py` writes `vetting_scores.csv`, the out-of-fold score of every training signal for step 6. The docstrings of `src/features` and `src/ml` explain the features and the folds.
   - Target met at the first attempt, with settings chosen once and not tuned: the interval of the difference is above zero overall and for 1 to 3 sectors. AUC with 95% intervals (whole groups resampled):

   | Signals | Planets | FP + FA | Full model | Period and depth only | Difference |
   |---|---|---|---|---|---|
   | All | 953 | 734 | 0.954 (0.943 to 0.963) | 0.763 (0.740 to 0.786) | 0.191 (0.167 to 0.215) |
   | 1 to 3 sectors | 244 | 449 | 0.960 (0.945 to 0.972) | 0.807 (0.772 to 0.842) | 0.153 (0.116 to 0.190) |
   | 4 to 8 sectors | 537 | 166 | 0.955 (0.935 to 0.974) | 0.740 (0.695 to 0.785) | 0.215 (0.171 to 0.260) |
   | 9 or more sectors | 172 | 119 | 0.951 (0.925 to 0.975) | 0.712 (0.651 to 0.776) | 0.239 (0.174 to 0.303) |
   | Grazing (impact above 0.8) | 127 | 338 | 0.946 (0.923 to 0.965) | 0.743 (0.691 to 0.791) | 0.203 (0.152 to 0.258) |
   | Crowded (CROWDSAP below 0.8) | 135 | 184 | 0.921 (0.890 to 0.949) | 0.742 (0.687 to 0.799) | 0.178 (0.123 to 0.236) |
   | Large (above 8 Earth radii) | 572 | 380 | 0.944 (0.928 to 0.959) | 0.766 (0.732 to 0.797) | 0.178 (0.146 to 0.212) |
   | Planets against FP | 953 | 675 | 0.958 (0.948 to 0.968) | 0.761 (0.738 to 0.786) | 0.197 (0.173 to 0.221) |
   | Planets against FA | 953 | 59 | 0.899 (0.844 to 0.945) | 0.779 (0.708 to 0.844) | 0.120 (0.045 to 0.192) |

   - Left out of the table: 162 signals without star values even after the TESS Input Catalog (14 planets, 128 FP, 20 FA; scored all the same, AUC 0.917), and 34 not measured (13 planets, 16 FP, 5 FA): 17 have no period in the TOI table, 17 have too few whole transits or too little data between them.
   - At the score that keeps 90% of the planets, 90% of the FP, 78% of the FA and all 70 usable binaries on disk are rejected. FA are the weak spot.
   - Leak checks: the number of sectors alone scores 0.691 (0.663 to 0.718) overall, and 0.685, 0.593 and 0.409 in the three sector groups. Within a class the score does not rise with the number of sectors. TESS Input Catalog values for all stars instead of those of the TOI table give the same AUC (0.956 and 0.956 on the same 1,648 signals), and shuffled labels give 0.524 (0.496 to 0.551).
   - Most important (AUC lost when scrambled): centroid shift 0.061, planet radius 0.033, secondary eclipse 0.015, CROWDSAP 0.013, duration ratio 0.013, duty cycle 0.012, single-transit SNR 0.007. Impact, shape, odd-even and missing dips add less than 0.005 each. Without the centroid shift the AUC is 0.937, without radius, duration ratio and impact 0.925.
   - The search found the period of 88% of the signals under 13 days and of 1 of the 256 longer ones, because it stops at 13 days. The others were measured at the TOI period. So the scores judge known signals. They do not say how the whole pipeline does on a new star.
   - Sectors whose trend reaches zero are now dropped and logged. Of the 1,879 stars used here that changed only TIC 298666530 (FP): 9 of its 36 sectors.
   - The fit crashed on dips far too short or too long for their star. It now allows no density above 6 sigma, uses white noise when no quiet stretch is long enough to measure red noise, and `measure_signals.py` moves the expected density up when the catalogue puts the orbit inside the star. Fits that worked before are unchanged.
   - `measure` keeps one file per star in `data/features/signals` and skips the stars that are there. Empty that folder after changing the code that measures.
6. **Confidence. Done, target missed for non-planets.** `PLAN.md` fixed the method, groups, exclusions and targets before the forward test was opened (commit `5d3f578`); the measurements were committed before the score (`f2f19a0`). `forward_report.txt` is the full output, `forward_scores.csv` has every score, probability and verdict. Scored once, no rerun, nothing changed afterwards.

   | Target set in `PLAN.md` | Result on the headline (325 planets, 201 non-planets) | Met |
   |---|---|---|
   | a. Better than period and depth | AUC 0.930 (0.906 to 0.952) against 0.595 (0.543 to 0.646), difference 0.335 (0.282 to 0.386) | yes |
   | b. Version 3 covers 90% of each class, overall and in every conclusive group | planets 95.4 (92.9 to 97.6), large planets 93.6 (87.2 to 98.7), **non-planets 82.6 (77.0 to 87.6), large non-planets 80.6 (73.9 to 86.9)** | **no** |
   | c. Calibrated | slope 0.96 (0.82 to 1.16), mean probability 0.648 (0.616 to 0.683) against 0.618 (0.575 to 0.661) planets, Brier score 0.102 (0.084 to 0.122) | yes |

   Percent of signals not given the wrong verdict (uncertain counts as covered), and percent uncertain, with 95% intervals:

   | Version | Planets covered | Non-planets covered | Planets uncertain | Non-planets uncertain |
   |---|---|---|---|---|
   | 1, one threshold | 93.5 (90.9 to 96.2) | 75.6 (69.8 to 81.4) | 0.9 (0.0 to 2.1) | 3.5 (1.5 to 6.0) |
   | 2, by class | 91.1 (87.8 to 94.1) | 80.6 (75.0 to 85.7) | 1.8 (0.6 to 3.4) | 2.0 (0.5 to 4.0) |
   | **3, by class and group (main)** | 95.4 (92.9 to 97.6) | 82.6 (77.0 to 87.6) | 5.8 (3.4 to 8.4) | 14.9 (9.9 to 20.2) |

   | Group, version 3 | Planets | Non-planets | Planets covered | Non-planets covered | AUC |
   |---|---|---|---|---|---|
   | Large | 78 | 144 | 93.6 (87.2 to 98.7) | 80.6 (73.9 to 86.9) | 0.899 (0.857 to 0.936) |
   | Grazing, inconclusive | 33 | 98 | 93.9 (84.8 to 100.0) | 91.8 (85.7 to 96.9) | 0.907 (0.851 to 0.955) |
   | Crowded, inconclusive | 29 | 68 | 89.7 (79.3 to 100.0) | 92.6 (85.3 to 98.5) | 0.903 (0.833 to 0.955) |
   | Rest, inconclusive | 217 | 30 | 96.3 (93.3 to 98.6) | 83.3 (70.0 to 96.7) | 0.915 (0.818 to 0.985) |

   - What the verdicts mean here: 291 of the 326 signals called planet are planets, and 136 of the 151 called not planet are not.
   - Seen after the scoring, so an observation and not a tested result: 28 of the 35 non-planets called planet are larger than 8 Earth radii (median of the 35: 15), with almost no centroid shift, the model's strongest feature. They look like large companions of the target star itself. The non-planets of the forward test differ from those of training: 72% are large against 52%, and the median centroid shift is 0.15 against 0.32. They were still open in August 2024, so the easy ones may have been settled before. Conformal coverage is only promised for new signals that are like the training signals.
   - Version 3 beats version 1 for non-planets by about 7 points and pays with more uncertain verdicts. Its gain over version 2 is small overall and comes with 3 to 7 times as many uncertain verdicts.
   - Reported separately: the 5 FA of the headline, 4 covered in every version, too few to say anything. The used stars of steps 2 and 3 (7 planets, 5 FP measured): AUC 1.000, no wrong verdict. Signals without star values (2 planets, 33 FP): AUC 0.833, version 3 calls 4 FP planets. TOIs with an older label (3 planets, 4 FP, 1 FA): AUC 1.000, version 3 calls 2 FP and the FA planets.
   - The 593 headline TOIs: 526 scored, 35 without star values, 18 without 2-minute data, 14 not measured (no period in the TOI table, or no whole transit).
   - Radius ratio intervals: factors 1.10, 1.00, 1.08 and 0.98 for a measured SNR up to 20, 50, 200 and above, from 1,000 fake transits in training stars. Coverage before 67.1%, after 68.3% (65.4 to 71.2) cross-validated, and between 67.6 and 68.7% in every range. `fit_injections.csv` holds them, `frozen_rules.json` the factors, and only `forward_scores.csv` has them applied.
   - The baseline of period and depth fell from 0.763 in training to 0.595 here, so the two differences (0.191 and 0.335) do not compare directly.
   - To score new stars, use `frozen_models.joblib` and `frozen_rules.json` with scikit-learn 1.10.0.

7. **Comparison with ExoMiner++. Done: no difference found.** `PLAN_EXOMINER.md` fixed the rules before any ExoMiner++ score was read (commit `b4defe7`). `exominer_report.txt` is the full output, `exominer_matches.csv` the matching, `exominer_scores.csv` both scores of every signal. The two catalogue files (Zenodo 10.5281/zenodo.15466293) are in `data/catalogs/exominer`, not in git.
   - ExoMiner++ was trained on TOI labels of January 2024. The paper says so, and the files agree: no TOI that was open in August 2024 has a planet or FP label in its training table.
   - Matched by TIC and period: 368 of the 526 headline signals (248 of 325 planets, 120 of 201 non-planets). Large 42 of 78 and 91 of 144, grazing 21 of 33 and 67 of 98, crowded 19 of 29 and 39 of 68, rest 182 of 217 and 16 of 30.
   - Not matched: 98 on stars first observed after sector 67, the end of the catalogue, 34 on other stars without any event in it, 17 on stars with events at other periods only, 7 only at a multiple of the period, and 2 FP that carry a training label (EB, NTP). They differ: fewer sectors and transits in both classes, and the unmatched planets are larger (median 7.4 against 2.5 Earth radii), deeper and on longer periods. Our AUC is 0.897 on them and 0.935 on the matched ones, so the comparison holds for the better observed signals only.

   | Matched signals | Planets | FP + FA | Ours | ExoMiner++ | Ours minus ExoMiner++ |
   |---|---|---|---|---|---|
   | AUC, all | 248 | 120 | 0.935 (0.904 to 0.962) | 0.947 (0.923 to 0.967) | -0.012 (-0.037 to 0.012) |
   | AUC, large, inconclusive | 42 | 91 | 0.928 (0.884 to 0.964) | 0.905 (0.840 to 0.955) | 0.023 (-0.036 to 0.090) |
   | AUC, other, inconclusive | 206 | 29 | 0.926 (0.832 to 0.992) | 0.936 (0.874 to 0.979) | -0.009 (-0.061 to 0.031) |

   | Called correctly at 0.5, percent | n | Ours | ExoMiner++ | Ours minus ExoMiner++ |
   |---|---|---|---|---|
   | Planets, all | 248 | 95.6 (93.1 to 97.9) | 92.7 (89.2 to 95.8) | 2.8 (-1.2 to 6.9) |
   | Non-planets, all | 120 | 77.5 (70.0 to 84.9) | 78.3 (70.8 to 85.7) | -0.8 (-8.3 to 6.7) |
   | Planets, large, inconclusive | 42 | 92.9 (83.3 to 100.0) | 85.7 (73.8 to 95.2) | 7.1 (-4.8 to 19.0) |
   | Non-planets, large, inconclusive | 91 | 75.8 (66.3 to 84.6) | 81.3 (73.1 to 89.0) | -5.5 (-14.6 to 3.3) |
   | Planets, other, inconclusive | 206 | 96.1 (93.3 to 98.6) | 94.2 (90.9 to 97.1) | 1.9 (-2.0 to 6.0) |
   | Non-planets, other, inconclusive | 29 | 82.8 (69.0 to 96.6) | 69.0 (51.7 to 82.8) | 13.8 (0.0 to 27.6) |

   - No interval leaves out zero. That is not proof that the models are equal: a true AUC gap of up to about 0.04 in favour of ExoMiner++ fits the data. Adding the 2 signals with a training label, or keeping only stars without any event in the training table, changes nothing that matters.
   - Not an even contest: our model learned from labels up to August 2024 and saw all sectors on disk, ExoMiner++ had labels up to January 2024 and sectors up to 67, but also Kepler data. Both facts about ours help us.
   - Conformal versions 1 and 2 on ExoMiner++: skipped. Only 26 planets (39 at the very most) and 34 non-planets were settled between January and August 2024, and 50 of each were required.
   - Of the 91 matched large non-planets, ours calls 22 planets, ExoMiner++ 17, and both the same 11. The notes are from ExoFOP (26 December 2026) unless a paper is named. SEB1 means a radial velocity orbit of one visible star that matches the transits, so the companion is a star or brown dwarf:

   | TOI | TIC | Radius, Earth | Ours | ExoMiner++ | What it turned out to be |
   |---|---|---|---|---|---|
   | 587.01 | 294090620 | 15.2 | 0.97 | 0.95 | Companion at the brown dwarf and star boundary (Grieves et al. 2021, arXiv 2107.03480: 77 to 98 Jupiter masses for its five objects) |
   | 3122.01 | 61117473 | 13.8 | 0.65 | 0.91 | Very low mass star, 101.5 Jupiter masses (arXiv 2501.09795); SEB1 |
   | 1312.01 | 405904232 | 13.3 | 0.94 | 0.99 | SEB1 |
   | 1637.01 | 286355915 | 17.5 | 0.84 | 0.73 | SEB1, strong secondary eclipse |
   | 3542.01 | 16187321 | 14.7 | 0.92 | 0.95 | SEB1 |
   | 4000.01 | 283015592 | 22.1 | 0.67 | 0.69 | SEB1 |
   | 5966.01 | 404610583 | 12.2 | 0.91 | 0.86 | SEB1, variable host |
   | 679.01 | 308050066 | 16.9 | 0.93 | 0.72 | Radial velocities vary too much for a planet (SB1), no mass found |
   | 4279.01 | 407146536 | 15.8 | 0.54 | 0.76 | The signal comes from another star, TIC 1104064500 |
   | 2492.01 | 282498590 | 18.0 | 0.84 | 0.73 | FP, no reason given |
   | 3799.01 | 373614579 | 14.9 | 0.89 | 0.92 | FP, no reason given |

   - So 8 of the 11 are stars or brown dwarfs that really cross the target star. They are about as big as Jupiter, so the light curve alone can hardly tell them from giant planets. Radial velocities did.

8. **One command, tested from start to finish. Done.** `PLAN_END_TO_END.md` was committed with the code before either test (commit `52de86b`). `end_to_end_report.txt` is the full output, `end_to_end_forward.csv` has one row per TOI, `end_to_end_random.csv` the signals of the random stars. Nothing was tuned.
   - **Test 1, forward-test stars.** Only the TIC number goes in. 551 of the 569 stars have data. TOIs with a period below 13 days, `headline = True`, with 95% intervals:

   | TOIs | n | Found at the right period, % | Right verdict among those found, % | Right from start to finish, % | Uncertain | Wrong | Not measured |
   |---|---|---|---|---|---|---|---|
   | All | 483 | 89.9 (87.2 to 92.4) | 79.0 (74.9 to 82.7) | 71.0 (66.9 to 74.9) | 42 | 47 | 2 |
   | Planets | 263 | 91.6 (87.8 to 95.0) | 91.3 (87.4 to 94.4) | 83.7 (78.7 to 88.1) | 14 | 6 | 1 |
   | FP + FA | 220 | 87.7 (83.1 to 91.8) | 63.7 (56.8 to 70.5) | 55.9 (49.3 to 62.4) | 28 | 41 | 1 |

   - Of the 49 not found, 8 have the right period below SNR 7.1 and 13 were found at a third, half, double or triple period. Another 98 TOIs on stars with data have no period or one of 13 days or more, so the search cannot find them. 30 of the 41 false positives called planet-like are above 8 Earth radii and carry the mass warning.
   - The same stars gave 186 signals above SNR 7.1 that are at the period of no TOI, 83 of them at a third, half, double or triple period of one. 52 of the 186 are called planet-like.
   - The stars used in steps 2 and 3: 11 of 11 found, 10 right, 1 uncertain. TOIs with an older label: 3 of 4 found, 1 right.
   - Not a fresh test of the model, because step 6 scored these signals already.
   - **Test 2, 200 random stars** that are neither TOIs nor catalogued binaries, out of 586,073. 3 were unusable (the trend reaches zero in every sector), 197 were searched, with a median of 2 sectors. 46 signals above SNR 7.1, 0.23 per star, 18 of them repeats of a stronger one. 27 stars, 13.7% (8.6 to 18.8), have at least one. Verdicts: 41 not planet-like, 4 uncertain, **1 planet-like**, which is 0.5% of the stars (0.0 to 1.5).
   - The planet-like one, to be checked by eye: TIC 18478843, 0.783 d, SNR 8.5, 86 ppm (`end_to_end_planet_like/`). It looks like a false alarm: the dip lasts 45% of the orbit, and the fit puts the orbit at the surface of the star.
   - **Below SNR 7.1 there is no verdict.** `run_star` now shows "no verdict: signal too weak". When the tests were run it still gave one, and `end_to_end_report.txt` counts them. The best weak signal of the other 170 stars was called planet-like 35 times. That is noise: the model never learned what noise looks like, only planets and false positives.
   - **One bug, one rerun.** The first run of test 1 blanked the row of a signal that could not be measured when another signal of the star could: 5 rows on 4 stars. Those 4 stars were run again after the fix. First result (`end_to_end_report_first.txt`): 432 instead of 434 of 483 found, and the same 343 right (71.0%). Test 2 had been started with the bug, was stopped before its results were read, and was run again from the start.
   - Known weakness, not changed: cutting out the other signals can leave too little data to measure a good one. TOI 1472.01 (planet, SNR 21) was lost this way, because three weaker signals of 0.4 and 0.8 days were cut out first. In all, 15 of 711 signals on the forward-test stars could not be measured.
   - **The 52 planet-like signals at the period of no TOI, by cause** (`src/explain_signals.py`, `end_to_end_extra_signals.csv`, `end_to_end_extra_report.txt`). The test: cut out the known transits and see whether the dip is still there. The rules were fixed first; 7 of the 12 signals they left over were then sorted by hand (`by_hand` in the table):

   | Cause | Signals |
   |---|---|
   | Multiple or fraction of a known period, or built from some of its transits. Mostly half the period of a planet beyond the 13 days of the search | 39 |
   | A published planet or another TOI: TOI-1839 c, TOI-406 c, HD 110067 b, and TOI 261.02, whose listed period is ambiguous | 4 |
   | Leftover beside a masked transit (TOI 4294.01) | 1 |
   | Variability of the star (as strong bumps, or the rotation period) | 0 |
   | Already reported by [github.com/eumemic/exoplanets](https://github.com/eumemic/exoplanets) (October 2026) | 2 |
   | Half of a 14.216-day signal reported by [github.com/eumemic/exoplanets](https://github.com/eumemic/exoplanets) (October 2026) | 1 |
   | Unexplained | 5 |

   - **None of these signals is claimed as a discovery, and none is called a planet.** The 8 signals that the other causes do not cover were compared on 26 December 2026 with [github.com/eumemic/exoplanets](https://github.com/eumemic/exoplanets) (October 2026, an independent TESS search) and with the TOI and community candidate (CTOI) lists of ExoFOP. That repository reported 3 of them before us and has a 4th in a follow-up table. ExoFOP lists none of the 8. Plots are in `end_to_end_extra_plots/`:

   | TIC | Signal | Period, days | SNR | Depth, ppm | Cause | What the data show |
   |---|---|---|---|---|---|---|
   | 124573851 | 2 | 9.529 | 8.4 | 480 | Already reported by [github.com/eumemic/exoplanets](https://github.com/eumemic/exoplanets) | 10 dips of similar depth in 4 sectors; TOI-669 b is on this star |
   | 72668830 | 3 | 2.001 | 9.4 | 305 | Already reported by [github.com/eumemic/exoplanets](https://github.com/eumemic/exoplanets) | 76 shallow dips; two open candidates on this star |
   | 39516274 | 2 | 7.108 | 7.3 | 230 | Half of a 14.216-day signal reported by [github.com/eumemic/exoplanets](https://github.com/eumemic/exoplanets) | Alternate dips are 353 ± 28 and 61 ± 38 ppm deep: every other dip is not significant |
   | 317597583 | 2 | 4.574 | 8.3 | 164 | Unexplained | 53 very shallow dips; two stars in the pixel. The follow-up table of [github.com/eumemic/exoplanets](https://github.com/eumemic/exoplanets) has the same period, not as a candidate: a star 10 arcsec away could cause the dip |
   | 164767175 | 3 | 5.839 | 7.9 | 236 | Unexplained | 22 shallow dips; two planets on this star |
   | 359271092 | 2 | 2.427 | 7.4 | 89 | Unexplained | 65 very shallow dips; crowded field |
   | 9989136 | 3 | 12.163 | 8.8 | 1194 | Unexplained | Looks like an artefact: 2 ragged dips, none at the other times; variable star |
   | 189013222 | 1 | 9.882 | 7.2 | 2119 | Unexplained | Looks like an artefact: depths differ by more than 10 times; variable star |

   - The alternate dips of TIC 39516274, measured again on the binned light curve of this pipeline: 315 ± 25 and 38 ± 32 ppm. The search stops at 13 days, so it could only find half of the 14.216 days.
   - Star values come from the TESS Input Catalog, not from the TOI table. The interval factors of step 6 are applied to the radius ratio, and through it to the planet radius.

9. **Test on other data: TESS full-frame, Kepler and K2. Done.** `PLAN_NEW_DATA.md` was committed with the code and the drawn samples before any of these stars was run (commit `6eacf3b`). Models, thresholds, groups and rules are those of steps 2 to 6, and the 151 newer TOIs stay locked. `new_data_report.txt` is the full output, `new_data_groups.csv` has every split, `new_data_results.csv` one row per target. Nothing was tuned.
   - **The input step** (`src/ingestion/other_data.py`) turns the light curves of the missions into the table of the 2-minute data. Quarter or campaign becomes the sector. Centroids are counted in TESS pixels. Every Kepler and K2 signal gets the warning "judge was trained on TESS data only".
   - **The time bin** is the larger of 10 minutes and the slowest cadence of the star, in search, noise, fit and features. Slower than 30 minutes stops with "unsupported cadence".
   - **2-minute results did not change:** 100 stars of step 8 (50 forward, 50 random) were run again, and all 5,371 values of their 131 signals are the same.
   - **Results.** Shares are of all targets with data, so a missed target is never right. 95% intervals:

   | Sample | Planets, FP | Found, % | Right, % | Uncertain, % | Wrong, % | Right among those found, % | AUC |
   |---|---|---|---|---|---|---|---|
   | TESS full-frame, also has 2-minute data | 100, 100 | 93.0 (89.5 to 96.5) | 68.0 (61.0 to 74.0) | 13.0 (8.5 to 17.5) | 12.0 (7.5 to 16.5) | 73.1 (66.7 to 79.0) | 0.896 (0.847 to 0.938) |
   | TESS full-frame only | 1, 137 | 85.5 (79.7 to 91.3) | 79.7 (73.2 to 86.2) | 2.2 (0.0 to 5.1) | 2.2 (0.0 to 4.3) | 93.2 (88.1 to 97.5) | too few planets |
   | Kepler | 150, 150 | 87.7 (83.7 to 91.3) | 74.7 (69.7 to 79.7) | 5.0 (2.7 to 7.7) | 5.3 (3.0 to 8.0) | 85.2 (80.6 to 89.4) | 0.972 (0.954 to 0.987) |
   | Kepler without the "not transit-like" FP | 150, 119 | 92.6 (89.6 to 95.5) | 79.2 (74.3 to 84.0) | 5.6 (3.0 to 8.6) | 5.9 (3.3 to 8.9) | 85.5 (80.7 to 89.6) | 0.970 (0.951 to 0.985) |
   | K2 | 75, 75 | 54.7 (46.0 to 62.7) | 46.7 (38.7 to 54.0) | 5.3 (2.0 to 9.3) | 2.0 (0.0 to 4.7) | 85.4 (76.8 to 92.7) | 0.972 (0.938 to 0.997) |

   | Sample | Planets found, % | Planets right, % | FP found, % | FP right, % | Fit over published radius ratio, median | Within 10%, % | Published value in our 68% interval, % |
   |---|---|---|---|---|---|---|---|
   | TESS full-frame, also has 2-minute data | 95.0 (90.0 to 99.0) | 84.0 (77.0 to 91.0) | 91.0 (85.0 to 96.0) | 52.0 (42.0 to 62.0) | 1.001 (0.994 to 1.013), n = 87 | 87.4 (79.3 to 94.3) | 59.8 (49.4 to 70.1) |
   | Kepler | 96.7 (93.3 to 99.3) | 84.7 (78.7 to 90.0) | 78.7 (71.3 to 84.7) | 64.7 (56.7 to 72.0) | 1.001 (0.988 to 1.010), n = 144 | 78.5 (71.5 to 84.7) | 47.2 (39.6 to 55.6) |
   | K2 | 45.3 (34.7 to 56.0) | 40.0 (29.3 to 50.7) | 64.0 (53.3 to 74.7) | 53.3 (42.7 to 65.3) | 1.032 (1.003 to 1.046), n = 34 | 73.5 (58.8 to 88.2) | 50.0 (32.4 to 67.6) |

   - **By depth** (below 0.1%, 0.1 to 1%, above 1%), found and right in %. All splits, also by period, brightness and star type, are in the report; a `*` there marks a share of fewer than 20 targets, too small to judge:

   | Sample | Below 0.1% | 0.1 to 1% | Above 1% |
   |---|---|---|---|
   | TESS full-frame, also has 2-minute data | n = 62: 91.9, 85.5 | n = 91: 91.2, 59.3 | n = 47: 97.9, 61.7 |
   | TESS full-frame only | n = 58: 79.3, 77.6 | n = 73: 90.4, 82.2 | n = 7: too small to judge |
   | Kepler | n = 151: 89.4, 72.8 | n = 86: 90.7, 86.0 | n = 52: 90.4, 73.1 |
   | K2 | n = 46: 43.5, 34.8 | n = 49: 61.2, 49.0 | n = 45: 68.9, 66.7 |

   - **Full-frame against 2-minute, the same 200 stars, all sectors:** found +1.0 points (-1.5 to +3.5), right -0.5 (-5.5 to +4.0), uncertain +4.5 (+0.5 to +9.0), wrong -3.0 (-7.0 to +1.5), AUC -0.009 (-0.039 to 0.020). 155 of the 182 measured with both have the same verdict. Only 60 of the stars have the same sectors in both: found 0.0, right -3.3 (-10.0 to +3.3), uncertain +6.7 (+1.7 to +13.3).
   - **K2 is weak in the search: 68 of 150 targets were missed.** The roll of the spacecraft every 5.9 hours, which the light curves of the mission still contain, is the strongest signal in 26 of the 68 (24 when counted within 1% of a multiple of the roll, as in the first version of this file). That is the largest single cause, but not most of the misses. All causes are in the EVEREST part below.
   - **The samples cannot be ranked against each other.** They are spread evenly over depth, period, brightness and star type, their false positives are of different kinds, and the AUC only counts what was found and measured (81 of 150 for K2). `tess_both` is not a fresh test of the model: the forward test was used up in steps 6 to 8.
   - **The radius check cannot show whether our 68% intervals are too narrow or too wide.** The published values have errors too, and often come from the same light curves. A second check combines both errors, and counts a difference below the root of the sum of their squares. Expected are 68% for independent errors, and more for the same data:

   | Sample | Published value in our 68% interval, % | Agree within both errors, % |
   |---|---|---|
   | TESS full-frame, also has 2-minute data | 59.8 (49.4 to 70.1), n = 87 | 74.1 (64.7 to 82.4), n = 85 |
   | Kepler | 47.2 (39.6 to 55.6), n = 144 | 80.6 (73.6 to 86.8), n = 144 |
   | K2 | 50.0 (32.4 to 67.6), n = 34 | 68.8 (50.0 to 84.4), n = 32 |

   - Not found: 18 of the 37 Kepler targets, 11 of 68 for K2 and 13 of 34 for TESS full-frame were found at a third, half, double or triple period. Found but not measured: 8 Kepler targets, 2 TESS, 1 K2.
   - **Batches** of 2-minute stars on disk, 6 processes, on a laptop with 15 GB:

   | List | Time | Time per star | Peak memory, all processes |
   |---|---|---|---|
   | 1 star (a slow one) | 289 s | 289 s | 0.7 GB |
   | 10 stars | 426 s | 42.6 s | 4.5 GB |
   | 100 stars | 867 s | 8.7 s | 6.4 GB |
   | 100 stars, stopped after 50 and started again | 432 + 503 s | 9.3 s | 6.1 GB |

   - A short list waits for its slowest star: a single star takes 40 s at the median and 550 s at most. One process needs at most 0.8 GB. Kepler stars take 212 s each at the median, up to 33 minutes, because they have about 17 quarters.
   - The stopped and restarted list gave the same tables as the run without a stop. So did the 15 stars of the crash test, stopped during the downloads. A list with a duplicate, a star that does not exist, two stars without data, a blank line and a line of text finished, with a reason for every bad line.
   - **Bugs found by these runs and fixed.** Campaign 19 of K2 stores missing data as a flux of 0, which stopped 5 stars (`3a8be07`). Those 5 were run again and none of their targets was found, so the first and the second K2 result are the same in every number. An error of the archive while listing Kepler files stopped a whole list (`7f2174a`). The archive refused 32 star lookups at once (`5629aad`). In the report, the comparison on the same sectors read the sector from the wrong place in the file name and stopped, and shares of fewer than 20 targets had no mark; no number changed.
   - The Kepler archive was often unavailable (error 503): 57 stars failed in the first pass and 44 in the second, all at the download, and all worked in the third.
   - Known and not changed: a signal that cannot be measured gives short technical reasons, once "Weights sum to zero" for a K2 signal.
   - Only one settled planet has full-frame but no 2-minute data, so `tess_ffi_only` tests false positives alone.

   **K2 again, with EVEREST 2.0 light curves.** Decided after seeing the K2 result; the numbers above stay the main result. The note in `PLAN_NEW_DATA.md` was committed before the run (`b70fd9a`), and the code of the comparison before its results were read (`5c715fe`). Everything frozen stayed frozen. `new_data_everest_report.txt` is the full output, `new_data_everest.csv` has both versions of every target.
   - **Input:** `FCOR` flux, EVEREST's flags 23 (bad) and 24 (missing) dropped, its outlier flag 25 kept because transits get it too. Centroids and CROWDSAP from the files of the mission, joined by cadence number.
   - **EVEREST does not correct for the light of neighbouring stars, PDCSAP does.** Its apertures are larger, so the CROWDSAP of the mission does not describe them. What the median of `FCOR` has above the median of PDCSAP, which is the light of the star alone, is subtracted. In 14 of 148 stars less than 80% of the light in the aperture comes from the star, in 4 less than 10%. The CROWDSAP feature and the "crowded" warning do not know this.
   - **Stars without EVEREST data:** EPIC 211919555 (campaign 16) and EPIC 245978988 (campaign 19, which EVEREST lacks). The other 148 are compared, 74 planets and 74 false positives:

   | | Mission | EVEREST | Paired difference |
   |---|---|---|---|
   | Found, % | 55.4 (47.3 to 63.5) | 76.4 (69.6 to 82.4) | +20.9 (+12.8 to +29.7) |
   | Right, % | 47.3 (39.2 to 54.7) | 55.4 (47.3 to 62.9) | +8.1 (-2.0 to +18.2) |
   | Uncertain, % | 5.4 (2.0 to 9.5) | 5.4 (2.0 to 9.5) | 0.0 (-4.1 to +4.1) |
   | Wrong, % | 2.0 (0.0 to 4.7) | 5.4 (2.0 to 8.8) | +3.4 (0.0 to +6.8) |
   | Planets found, % | 45.9 (35.1 to 56.8) | 93.2 (86.5 to 98.6) | +47.3 (+35.1 to +59.5) |
   | Planets right, % | 40.5 (29.7 to 51.4) | 85.1 (75.7 to 93.2) | +44.6 (+32.4 to +56.8) |
   | FP found, % | 64.9 (54.1 to 75.7) | 59.5 (48.6 to 70.3) | -5.4 (-13.5 to +4.1) |
   | FP right, % | 54.1 (43.2 to 64.9) | 25.7 (16.2 to 36.5) | -28.4 (-40.5 to -16.2) |
   | AUC, all measured by that version | 0.972 (0.938 to 0.997), 34 and 47 | 0.919 (0.828 to 0.984), 69 and 29 | not the same targets |
   | AUC, the 58 measured by both | 0.953 (0.893 to 0.995) | 0.943 (0.858 to 0.996) | -0.010 (-0.061 to +0.035) |
   | Fit over published radius ratio, median, 33 planets measured by both | 1.032 | 1.002 | -0.030 (-0.048 to 0.000) |
   | The same, within 10%, % | 72.7 | 81.8 | +9.1 (-9.1 to +27.3) |

   - **Better for planets:** of the 40 missed with mission data, EVEREST finds 36. One found with mission data is lost.
   - **Worse for false positives:** 15 of the 44 found could not be measured, against 1 of 48, and 14 of these 15 were right with mission data. The main reason is flag 23, which EVEREST also sets inside deep eclipses: 11 targets lose more than half of their transit cadences this way, all of them false positives, and 9 of these could not be measured. This was seen on a crash-test star before the run and written into the plan. The rule was not changed, so what another choice of flags would give is not known.
   - **Why targets were missed.** One cause each, the first that fits, in this order:

   | Cause | Mission, all 150 | Mission, the 148 | EVEREST, the 148 | By chance, mission and EVEREST |
   |---|---|---|---|---|
   | Strongest signal within 0.01 d of a multiple of 0.2452 d, the roll | 26 | 26 | 3 | 4.1 and 2.4 |
   | No signal above SNR 7.1 | 18 | 16 | 6 | |
   | A third, half, double or triple of the period | 9 | 9 | 17 | 0.8 and 0.6 |
   | Other | 15 | 15 | 9 | |
   | All misses | 68 | 66 | 35 | |

   - With EVEREST the roll is down to what chance gives. It finds more planets than the 26 roll cases alone explain, so the noise of the roll probably also hides weak transits without being the strongest signal itself. This test cannot separate that from other differences, such as the larger apertures.
   - **One bug, one rerun.** Campaign 0 of the mission files stores missing PDCSAP as 0. The EVEREST reader took this for the brightness of the star and subtracted all light, so 3 stars failed (EPIC 202059377, 202126887, 202126888). Only they were run again. First result (`new_data_everest_report_first.txt`): found 75.0 instead of 76.4%, right 54.7 instead of 55.4%, uncertain and wrong the same.

## Inputs

- Light curves: SPOC 2-minute files (have), and since step 9 also TESS-SPOC full-frame, Kepler, K2 and EVEREST files.
- Star radius, mass, temperature and gravity: in the TOI table, or the TESS Input Catalog for new stars.
- Target pixel files: needed later for the neighbour-star test (not downloaded).

Start from SPOC light curves, not raw camera images. Turning images into light curves is a separate project, and NASA already does it.

## What the output can contain

- From the light curve: period, mid-transit time, depth, duration, planet-to-star radius ratio, impact parameter, inclination, scaled orbit size.
- Adding star properties: planet radius, orbit size, equilibrium temperature, stellar flux received.
- Not available from TESS light curves in general: planet mass, density and confirmation. Those need follow-up, usually radial velocities.
- Call the output "candidates", never "confirmed planets".
- Grazing transits (impact parameter near 1) have poorly determined radii. Report the wide interval.
