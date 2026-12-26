# Plan for the forward test (step 6)

Written and committed, with the frozen models, before any light curve of the forward test was searched, fitted or scored with this method. After the scoring nothing in this file, in the models, thresholds, groups or exclusions changes. If a bug forces another run, both results are reported, with the reason.

## Data

- **Headline set:** the rows of `toi_labels.csv` (SHA-256 38f40021f7edaee20e2196499319230ac649c16be3940a7ab9fc48e09abdd5e0) with `headline = True`: 593 TOIs on 552 stars, open in the TOI table of August 2024 and settled on 25 December 2026. Planet means CP or KP (341). Not planet means FP (246) or FA (6). FA count as non-planets in the headline, as in training, and are also shown alone.
- **Left out of the headline:**
  1. TOIs whose star has no SPOC 2-minute data (3 planets, 15 FP): never scored.
  2. TOIs that cannot be measured: no period in the TOI table, no whole transit, too little data between the transits, or a failed fit. Never scored, counted by class and reason.
  3. TOIs still without star radius or gravity after the TESS Input Catalog: scored, reported separately.
- **Reported separately, never in the headline:** the 13 TOIs of stars used in steps 2 and 3, and the 8 TOIs that were settled in August 2024 already but share a star with the forward test.
- **Not touched:** the 151 TOIs announced after August 2024.

## Steps, all with frozen code

1. `measure_signals.py process forward`: preprocess the light curves again, so that sectors whose trend reaches zero are dropped.
2. `stars forward`, `search forward`, `measure forward`: the same search, fit and 11 features as in training. A signal the search misses is measured at the period of the TOI table.
3. `confidence.py sizes`: print the group sizes. A group with fewer than 50 planets or fewer than 50 non-planets is inconclusive: its numbers are shown, but no conclusion is drawn from them.
4. `confidence.py score`: once. It refuses to run a second time.

A crash or bug found before step 4 may be repaired, because no score has been seen. It is reported.

## Models

- Score: the mean of the 50 gradient-boosted models of the cross-validation of step 5 (10 folds, 5 ways to cut), in `frozen_models.joblib` (SHA-256 48aacb440c82739c12375517a356075607b4616b87fce0a9befa451e024a25c9). Baseline: the mean of 50 models that get only period and depth, made the same way.
- Probability: logistic curve on the log-odds of the score, fitted to the out-of-fold scores of the 1,687 training signals with star values (953 planets, 734 non-planets).
- Known small mismatch: an out-of-fold score is the mean of 5 models, a score of a new star the mean of 50. The rehearsal below includes this effect.
- Everything is in `frozen_rules.json`: curve, thresholds, interval scales.

## Verdicts

Conformal, at 90% coverage. A class is possible when the signal does not look more improbable for it than the 90% quantile of the training signals of that class. One possible class gives the verdict planet or not planet. Two possible classes, or none, give uncertain.

| Version | Thresholds |
|---|---|
| 1 | One, from all training signals together |
| 2 | One for planets, one for non-planets |
| **3, main method** | One for planets and one for non-planets in every group. A signal in several groups gets a firm verdict only if all of its groups agree, otherwise uncertain |

Groups, from the measured values: **grazing** impact parameter above 0.8 (posterior median), **crowded** median CROWDSAP below 0.8, **large** radius above 8 Earth radii, **rest** none of the three. Without a star radius a signal counts as large, and also as rest if it is neither grazing nor crowded.

## Metrics

All 95% intervals come from 2,000 resamplings of whole stars (neighbours that show the same signal count as one star).

- AUC of the model, of period and depth alone, and the difference: headline, every group, planets against FP.
- Calibration on the headline: Brier score, mean probability against the share of planets, slope (1 is right), and the share of planets in six ranges of probability.
- For every version, by class and by group: coverage (share of signals that do not get the wrong verdict, so uncertain counts as covered) and share of uncertain verdicts.
- FP and FA separately. The two separate sets and the signals without star values: AUC and a table of verdicts, without intervals.

Read as success, fixed now: (a) the interval of the AUC difference is above zero on the headline. (b) Version 3 reaches 90% coverage, meaning its interval is not entirely below 90%, for planets and for non-planets, on the headline and in every conclusive group. (c) The interval of the calibration slope holds 1, and that of the mean probability overlaps that of the share of planets. Every part is reported, met or not.

## Radius ratio intervals

The 68% intervals of the fit are stretched by a factor that depends on the measured SNR of all transits together (single-transit SNR times the square root of their number). The factors come from 1,000 fake transits in training stars, drawn from the priors of the fit, with an expected SNR above 10. Cross-validated by star:

| Measured SNR | Fake transits | Held the truth before, % | After rescaling, % | Factor |
|---|---|---|---|---|
| All | 997 | 67.1 (64.2 to 70.1) | 68.3 (65.4 to 71.2) | |
| 0 to 20 | 176 | 63.6 (56.2 to 71.0) | 67.6 (60.2 to 74.4) | 1.10 |
| 20 to 50 | 182 | 68.1 (61.5 to 74.7) | 68.7 (62.1 to 74.7) | 1.00 |
| 50 to 200 | 251 | 64.5 (58.6 to 70.1) | 68.1 (62.5 to 73.7) | 1.08 |
| above 200 | 388 | 69.8 (65.5 to 74.2) | 68.6 (64.2 to 72.9) | 0.98 |

Three more fake transits have no measured SNR and are left out.

Forward-test intervals get these factors. They cannot be checked there, because the true radius ratios are not known. Below an SNR of 10 the first factor is an extrapolation.

## Rehearsal on the training set

A tenth of the stars held out, the other nine tenths used for the 50 models, curve and thresholds, ten times over:

| Held-out training signals | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| Planets covered | 93.2 (91.5 to 94.7) | 91.0 (89.1 to 92.7) | 95.5 (94.2 to 96.8) |
| Non-planets covered | 87.1 (84.7 to 89.4) | 90.9 (88.8 to 92.9) | 91.4 (89.4 to 93.3) |
| Planets covered, grazing | 76.4 (68.5 to 83.7) | 69.3 (61.4 to 77.0) | 91.3 (86.5 to 96.1) |
| Planets covered, crowded | 88.9 (83.6 to 93.5) | 83.7 (77.6 to 89.5) | 94.1 (90.2 to 97.8) |
| Non-planets covered, large | 84.2 (80.6 to 87.9) | 87.9 (84.6 to 91.3) | 90.8 (87.8 to 93.7) |
| FA covered | 76.3 (65.5 to 86.4) | 81.4 (70.7 to 91.4) | 76.3 (64.4 to 86.7) |
| Planets uncertain | 0.6 (0.2 to 1.2) | 1.0 (0.4 to 1.8) | 8.6 (6.9 to 10.4) |
| Non-planets uncertain | 0.5 (0.1 to 1.1) | 1.0 (0.3 to 1.8) | 8.0 (6.1 to 10.1) |

AUC 0.954 (0.944 to 0.964) against 0.767 (0.745 to 0.790), Brier score 0.074, calibration slope 1.01 (0.93 to 1.11). FA stay below 90% in every version: they are 8% of the non-planets, and no threshold is made for them.

## Software

Python 3.12.14, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, scikit-learn 1.10.0, joblib 1.6.0, astropy 8.0.3, wotan 2.1.2, batman-package 2.5.3, dynesty 3.2.0. The frozen models need this version of scikit-learn.
