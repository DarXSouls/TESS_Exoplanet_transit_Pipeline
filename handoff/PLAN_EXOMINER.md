# Plan for the comparison with ExoMiner++ (step 7)

Written and committed before any ExoMiner++ score was read. Our models, thresholds and groups are those of step 6 and do not change. Our own forward-test scores were already known from step 6, so this is a comparison and not a new test of our model.

## Source

- Zenodo record 10.5281/zenodo.15466293 (version 1.0.0, 19 May 2025), linked from nasa.github.io/ExoMiner. Paper: arXiv 2502.09790. In `data/catalogs/exominer`, not in git:
  - `unlabeled_tces.csv`, the vetting catalogue: 147,567 TCEs (events found by the SPOC pipeline), SHA-256 `e67f03cca05d46391fa391ce797df21672c78a15a33c20b82932642eef1e8792`. The score is the mean of ten models, none of which was trained on the event.
  - `labeled_tces.csv`, the training table: 57,162 TCEs, SHA-256 `8c97e5bff6019cd7bd979e7ad21423448d67299bdf47a98f8510d25db4f197b2`. Scores from 10-fold cross-validation, folds cut by star.
- **Trained on January 2024 labels: confirmed.** The paper says that the TOI table of January 2024 "was used to construct the dataset for training", and that TOIs settled later were left unlabelled. The files agree: of the TOIs still open in August 2024 none has a planet or FP label in the training table, and 13 have an automatic label (EB or NTP). Settled TOIs whose row was last changed up to 2 February 2024 are nearly all in the training table, those changed from 6 February on often are not.

## Matching

- Signals: the 526 of the headline of step 6 (325 planets, 201 non-planets).
- A TCE matches when it has the same TIC number and its period is within 1% of the TOI period (`same_period`, the rule of the whole project). Half, double and triple periods do not count as a match, because the light curve folded at another period is another signal. They are counted.
- **Several scores for one TOI:** the TCE of the longest sector run, as the authors do. Same length: the one with the highest MES (detection strength).
- **Main set:** signals whose matching TCEs are all in the vetting catalogue.
- **Left out of the main set:** signals with a matching TCE in the training table, since ExoMiner++ was trained on a label for them. They are added in a second table, with their cross-validation score if that is the longest run.
- A third table keeps only stars without any event in the training table: ExoMiner++ may have been trained on another signal of the same star, our model never was.
- Unmatched signals are counted by class, group and reason, and compared with the matched ones: median period, SNR, transits, sectors, radius, depth, our probability (rank test within each class) and our AUC.

## Metrics, on the matched signals only

- AUC of both models and the paired difference, ours minus ExoMiner++. Ours is the calibrated probability of step 6.
- Share of planets and of non-planets called correctly, and the paired difference, at the threshold of each model: ExoMiner++ calls a planet above 0.5 (published in the paper), ours above a probability of 0.5.
- For all signals, for large ones (above 8 Earth radii, our radius) and for the others. 95% intervals from 2,000 resamplings of whole stars, the same for both models. A part with fewer than 50 planets or 50 non-planets is inconclusive.
- A difference counts only if its interval leaves out zero.
- Large non-planets that both models call planet are counted and listed, with the follow-up notes of ExoFOP on what they turned out to be. The notes are read after the scoring and change nothing.

## Conformal versions 1 and 2 on ExoMiner++: skipped

They would be calibrated on TOIs that were open in January 2024 and settled by August 2024. There are 26 planets and 34 non-planets with a TCE only in the vetting catalogue and a TOI row changed since 1 February 2024. Without the condition on the date, which is an upper limit, there are 39 planets. Fewer than 50 planets in either case, so the test is skipped as agreed.

## Known differences that are not removed

- Our model learned from labels up to August 2024, ExoMiner++ up to January 2024, but with Kepler data and with other labels (binaries, noise) as well.
- ExoMiner++ saw sectors 1 to 67 at most, ours every 2-minute sector on disk.
- ExoMiner++ judges the event as the SPOC pipeline found it, ours measures it at the TOI period when our search misses it.

## Not touched

The 151 TOIs announced after August 2024.
