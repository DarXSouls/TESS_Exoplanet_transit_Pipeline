# Plan for the test of the whole pipeline (step 8)

Written and committed with the code before either test was run. The command was only tried on seven training stars and one star without data. Models, thresholds, groups and search settings are the frozen ones of steps 2 to 6. The results are reported as they come. If a bug forces another run, both results are reported, with the reason.

## The command

`python -m src.run_star <TIC>`, or `--list <file>`: download the SPOC 2-minute data, clean, search (up to 5 signals, 0.3 to 13 days), fit, features, score, version 3 verdict, one plot page per signal. Choices made where the training code gave no answer:

- Star values come from the TESS Input Catalog, never from the TOI table, because a new star has no TOI entry. Steps 5 and 6 used the TOI table first.
- A signal is measured at the period the search found. The transits of the other signals above SNR 7.1 are cut out, except signals within 1% of the same, half or double period, which can be the secondary eclipse. The transits of the signal itself always stay.
- If nothing reaches SNR 7.1, the search returns its best weak signal. It is measured too and gets a warning, but counts as no signal in both tests.
- Intervals: the radius ratio is stretched by the SNR factors of step 6, and the planet radius inherits that. Planet radius, orbit in AU and temperature also carry the catalogue errors of the star. The factors were only measured for the radius ratio, so nothing else is stretched. Temperature is for a black planet that spreads its heat evenly.
- `score` is the mean score of the 50 frozen models. The verdict comes from the frozen probability curve and thresholds.
- A star on disk is not downloaded again.

## Test 1: forward-test stars

- Stars: all 569 of the forward test (`end_to_end_forward.txt`), 18 of them without 2-minute data. Only the TIC number goes in.
- TOIs: forward-test TOIs with a period below 13 days (current TOI table) on stars with data. **Main result: those with `headline = True`**, also the ones without star values or that could not be measured in step 6. The stars used in steps 2 and 3 and the TOIs with an older label are shown separately.
- **Found:** a signal above SNR 7.1 within 1% of the TOI period (`same_period`). Of several, the strongest counts. Half, double and triple periods are not found, but counted.
- **Right verdict:** "planet-like" for CP and KP, "not planet-like" for FP and FA. "Uncertain", the opposite verdict and a signal that could not be measured are each counted on their own, and none of them is right.
- Reported: number and share found, right among those found, and right among all, by class, with 95% intervals from 2,000 resamplings of whole stars.
- This is not a fresh test of the model: step 6 scored these signals already. New are the search without a hint, the star values, and the cutting of other signals. TOIs were found by similar searches in the first place, so the share found is higher than for unknown planets.

## Test 2: 200 random stars

- Drawn once (`end_to_end_random.txt`, numpy seed 0), every star with the same chance, from all stars in the 2-minute light curve lists of the archive (sector lists of MAST), minus every star in the TOI tables of August 2024 and 25 December 2026 and in the TESS eclipsing binary catalogue. So the 151 locked TOIs cannot be in it.
- Reported: signals above SNR 7.1 per star, stars with at least one, repeats of a stronger signal, verdicts, and the number and list of planet-like signals with their plots, to be checked by eye. 95% intervals as above.
- The truth is not known. Most signals here should be false alarms or star variability, and planet-like ones are not planets until someone has checked them. Known planets that are not TOIs, and binaries missing from the catalogue, can be among the stars.

## Not touched

The 151 TOIs announced after August 2024. None is on a star of either test.
