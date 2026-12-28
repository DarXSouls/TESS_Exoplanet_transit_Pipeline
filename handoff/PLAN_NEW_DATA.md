# Plan for the test on new data (step 9)

Written and committed with the code and the drawn samples before any of these stars was run. The models, thresholds, groups, interval factors and search settings are the frozen ones of steps 2 to 6. Results are reported as they come, without tuning. If a bug forces another run, both results are reported, with the reason.

## What changed in the code

- **Input step** (`src/ingestion/other_data.py`): Kepler long cadence (`KIC`), K2 long cadence (`EPIC`) and TESS-SPOC full-frame light curves (`FFI`, by TIC number) become the table of the 2-minute data. Quarter or campaign becomes the sector, times become BTJD. All use the light curves of the missions (PDCSAP). For K2 these still contain the roll of the spacecraft every 6 hours. Special K2 light curves without it exist and are not used.
- **Quality flags:** TESS as before, every flagged cadence is dropped. Kepler and K2 flag many good cadences, so only the flags that lightkurve drops by default count.
- **Time bin:** the larger of 10 minutes and the cadence of the data, in search, noise, fit and features. A star has one bin width. A TESS star with 30-minute, 10-minute and 200-second sectors gets 30-minute bins. Data slower than 30 minutes give the error "unsupported cadence", never "no signal".
- **Centroids** of Kepler and K2 are counted in TESS pixels (3.98 / 21 arc seconds).
- **Star values** come from the TESS Input Catalog, for Kepler by KIC number, for K2 by position (the nearest star within 7 arc seconds).
- Kepler and K2 signals get the warning "judge was trained on TESS data only".
- **2-minute results must not change:** 50 forward-test stars and 50 random stars of step 8 (numpy seed 0) are run again, and every number must be the same.

## Samples

`python src/evaluate_new_data.py pick`, seed 20261228. `new_data_targets.csv` has every target, `new_data_<sample>.txt` the lists.

| Sample | Drawn from | Planets | False positives |
|---|---|---|---|
| `tess_both` | forward-test stars (`headline`) with 2-minute and full-frame data | 100 | 100 |
| `tess_ffi_only` | all settled TOIs without 2-minute data that have full-frame data | 1 | 137 |
| `kepler` | KOI table (cumulative), confirmed and false positive | 150 | 150 |
| `k2` | K2 planets and candidates table, confirmed and false positive | 75 | 75 |

- Periods from 0.5 to 13 days, one target per star.
- Spread: targets are drawn in turn from every combination of the depth, period, brightness and star type groups below. So the samples hold more rare cases than the sky does, and overall shares are not those of a typical list.
- Left out: every star within 1 arc minute of a training star, or of a TOI announced after August 2024. The 151 locked TOIs stay locked.
- Only one settled planet has full-frame data and no 2-minute data, so `tess_ffi_only` tests false positives alone and gets no AUC.
- The forward test was used up in steps 6 to 8. `tess_both` compares cadences on the same stars and is not a fresh test of the model.
- **Crash test first:** 5 more stars from each telescope (`new_data_crash_test.txt`), never in the results. Only crashes are fixed after it.

## What is reported

For each sample, with 95% intervals from 2,000 resamplings of the stars:

- **Found:** a signal above SNR 7.1 within 1% of the listed period. Half, double and triple periods are not found, but counted.
- **Right, uncertain, wrong:** as in step 8. "Planet-like" is right for a planet, "not planet-like" for a false positive. Shares are of all targets with data, so a missed target is never right. Right among those found is shown too, and planets and false positives apart.
- **AUC** of the score among the targets that were found and measured.
- **Radius ratio:** fit over published value, for planets that were found: median, share within 10%, share whose published value lies in the 68% interval. Published values: KOI table, K2 table, and the planet tables of the NASA Exoplanet Archive for TOIs.
- **Splits:** depth (below 0.1%, 0.1 to 1%, above 1%), period (0.5 to 2, 2 to 5, 5 to 13 days), star type by temperature (M below 3,900 K, K below 5,200, G below 6,000, F and hotter), brightness (TESS magnitude 10 and 12, Kepler magnitude 13 and 15 for Kepler, 11 and 13 for K2). A group under 20 targets is marked "too small to judge". An AUC needs 20 planets and 20 false positives, a radius ratio 20 planets.
- **Kepler** also without the false positives that the KOI table calls not transit-like: those are noise, which the judge never learned.
- **2-minute against full-frame** on the same stars, paired: once with all sectors of each, as a user would get them, and once only for stars with exactly the same sectors in both, which compares the cadences alone. The 2-minute results are those of step 8.

Many groups are compared, so a single group that stands out can be chance.

## Batches

2-minute stars that are on disk already, so the times leave out the download. Time is wall time over the number of stars, memory is the private memory of all processes together, read every second.

- Lists of 1, 10 and 100 stars.
- The list of 100 is stopped halfway by killing all its processes, started again, and must give the same tables as the run without a stop.
- A list with a duplicate, a star that does not exist, a star without data, a blank line and a line of text must finish, with a reason for every bad line.

## Added on 28 December 2026: K2 again, with EVEREST 2.0 light curves

**This run was decided after seeing the K2 result above** (55% found). The K2 numbers from the light curves of the mission stay the main result, and EVEREST is reported beside them, whether better or worse. This note was committed before any of the 150 stars was run on EVEREST data. The models, thresholds, rules and search settings are the same frozen ones, and the 151 newer TOIs stay locked. K2SFF is not used.

**Input** (star name `EVEREST <EPIC number>`), long cadence only:

- **Flux:** `FCOR`, the de-trended flux after EVEREST's own correction with co-trending basis vectors. It is the counterpart of PDCSAP. Nothing is fitted again and no transit is masked, so known transits can come out slightly too shallow, as the EVEREST authors warn.
- **Quality:** cadences with EVEREST's flag 23 (bad in the K2 pixel file) or 24 (missing; `FCOR` holds a made-up value there) are dropped. Flag 25 (outlier) is kept, because the authors say transits get it too and that it should not be excluded blindly in a transit search. Flag 27 (transit) is kept. The flags of the mission file are not used.
- **Centroids and CROWDSAP** come from the mission file of the same campaign, joined by cadence number. A campaign needs both files.
- **Light from neighbouring stars:** EVEREST does not correct for it, PDCSAP does. The apertures of EVEREST are larger (25 to 42 pixels against 2 to 17 on four of the five crash-test stars), so the CROWDSAP of the mission does not describe them: for EPIC 212773272 it is 0.96, but the EVEREST aperture holds 43 times the light of the star. So the correction uses the brightness of the star itself: the median of PDCSAP is the light of the star alone, and what the median of `FCOR` has above it is subtracted as light of neighbours. If `FCOR` is not above it, nothing is subtracted. This assumes that the aperture holds the whole star.
- The CROWDSAP feature and the "crowded" warning still use the value of the mission. The number of stars with less than 80% of their own light in the EVEREST aperture is reported.

**Seen on the 5 crash-test stars, before the run.** No crash, and no rule was changed:

- EVEREST sets flag 23 inside deep eclipses that the K2 file does not flag: for EPIC 211964025 on 110 of the 133 cadences in the 3.7% deep eclipses. Dropping the flag then removes the eclipse, and the signal cannot be measured. The rule stays, and the number of targets that lose more than half of their transits this way is reported.
- The neighbour in the aperture of EPIC 212773272 varies by up to 30 times the light of the star. The star ends as "failed: the trend reaches zero in every sector". A failed star counts as not found.

**Comparison:** only stars with both versions, and the stars without EVEREST data are listed. Found, right, uncertain, wrong, AUC and radius ratio side by side, with paired differences and 95% intervals from 2,000 resamplings of the stars. The paired AUC and radius ratio use the targets measured in both. The 5 crash-test stars of K2 are run first, and only crashes are fixed after them.

**Misses, counted for each version.** One cause per missed target, the first that fits:

1. The strongest signal above SNR 7.1 has a period within 0.01 days of a multiple of 0.2452 days, the roll of the spacecraft.
2. No signal above SNR 7.1.
3. A signal above SNR 7.1 at a third, half, double or triple of the listed period.
4. Other.

By chance, 2 x 0.01 / 0.2452 = 8.2% of all periods are that close to a multiple of the roll. For cause 3 the number expected by chance comes from giving every missed star the listed periods of the other missed stars.

**A second check of the radius ratio, for all telescopes.** The first check asks whether the published value lies in our 68% interval, and leaves out that the published value has an error too. The second one combines both: the difference counts as agreement if it is below the root of the sum of both squared errors, each taken on the side that faces the other value. For independent errors of the right size that is 68%. Many published values come from the same light curves, so their errors are not independent and more agreement than 68% is expected. The numbers of the first check stay.
