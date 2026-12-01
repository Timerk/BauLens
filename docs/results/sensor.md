# Sensor time series: damage detection on the LUMO lattice tower

A threshold calibrated for 1% false alarms flagged **433 of 10,056 healthy test blocks** (4.3% [2.5%, 6.3%]), and 1 of the 4 damage episodes never raised an alarm (DAM4, 1/3 bracings removed, from 2021-05-28). On average 6.5% [4.2%, 9.1%] of the damaged blocks in an episode raised an alarm.

At this operating point the detector is not usable as a damage alarm. As a ranking it does better than chance: its test AUROC was 0.723 [0.675, 0.770], so damage shifts the index, but by less than ordinary healthy variation. Healthy test blocks crossed the threshold 4.3 times as often as calibrated on January and February. In an exploratory paired comparison on the same blocks, the EOV-compensated winner ranked damaged blocks slightly better than the plain Mahalanobis reference (AUROC difference +0.033 [+0.017, +0.048], conditional on these 4 episodes), while its episode-averaged detection rate was 0.4 percentage points lower. The learned MLP EOV detector did worst in selection (best validation AUROC 0.57, against 0.90). It was fitted on blocks from August to mid-October only and likely extrapolated poorly to colder validation weather.

The detector is **Linear EOV + Mahalanobis, accel, W=36** (`f461103150a0`), selected on validation data from one tower and frozen before the test period (March 2021 to July 2021). The [candidate table](#selection-on-validation) and the [extreme-score diagnostic](#limitations) give the details.

## Data and protocol

The [LUMO](https://doi.org/10.25835/0027803) tower (Leibniz University Hannover, CC BY 3.0) is a 9 m steel lattice mast with reversible damage mechanisms that remove bracings at six levels. BauLens uses the monthly metafiles only: per 10-minute block, the mean, median and variance of 18 accelerometers, 3 base strain gauges and a base temperature sensor, plus a state code. The raw signals (about 265 GB per month) and the meteorological data (password on request) are not used, so modal frequencies cannot be identified here.

Blocks marked corrupted (59) or unclassified (0) and blocks with invalid statistics (0) in the development files were dropped. All partitions are contiguous in time and every validation or test block is later than the blocks its model was fitted on ([ADR 0006](../adr/0006-sensor-evaluation-protocol.md)). Training opens only the monthly files before 2021-03-01 and records their SHA-256 digests; evaluation checks them and is the only step that reads test files.

| Partition | From | To | Blocks | Healthy | Damaged | Days |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Selection fit (healthy) | 2020-08-01 | 2020-10-09 | 9960 | 9960 | 0 | 70 |
| Selection validation | 2020-10-13 | 2021-02-28 | 19055 | 14951 | 4104 | 134 |
| Final fit (healthy) | 2020-08-01 | 2020-12-31 | 17161 | 17161 | 0 | 122 |
| Threshold calibration (healthy) | 2021-01-01 | 2021-02-28 | 7750 | 7750 | 0 | 54 |
| Test | 2021-03-01 | 2021-07-31 | 21710 | 10056 | 11654 | 153 |

Validation damage: DAM6, 3/3 bracings removed, from 2020-10-13; DAM4, 3/3 bracings removed, from 2020-11-09. Test damage: DAM3, 3/3 bracings removed, from 2021-03-18; DAM6, 1/3 bracings removed, from 2021-05-04; DAM4, 1/3 bracings removed, from 2021-05-28; DAM3, 1/3 bracings removed, from 2021-06-25.

- **Features.** Per block, the log variance of each accelerometer minus the mean log variance of all 18 (`accel`), optionally with the three strain gauges relative to the same level (`accel_strain`). Removing the mean level cancels the wind excitation and keeps how vibration energy is distributed over height and direction.
- **Detectors**, fitted on healthy blocks only: `Mahalanobis` (Ledoit-Wolf covariance, baseline); `Linear EOV` and `MLP EOV` first predict each feature from base temperature and excitation level (degree-2 least squares or a small MLP) and score the residuals.
- **Decision.** The causal rolling median of the block score over the last W usable blocks (W ∈ {1, 6, 36}) is compared with the 99% quantile of the same statistic on healthy calibration blocks. Damage labels never set a threshold.
- **Selection.** Highest mean detection rate over the validation damage episodes at the validation-healthy threshold. The winner was refitted on the final fit and its threshold set on January and February 2021.
- **Uncertainty.** 95% percentile intervals from 2000 bootstrap resamples of (UTC day, state) units within each state, threshold fixed.
- **Protocol history.** The [ADR history](../adr/0006-sensor-evaluation-protocol.md#history) states what Git records: the protocol was committed before the formal candidate search, together with a feasibility score on development data, and the descriptive addendum followed selection. Git does not record when the test period was first scored offline. "Scored once" below refers to the reported frozen run.

## Limitations

- **One structure, one year.** Results describe this tower and these damage scenarios (bracing removal). They do not transfer to bridges, buildings or concrete members.
- **Few damage episodes.** The test has 4 episodes and validation two; each is one contiguous period, so detection rates are dominated by the weather in those weeks.
- **Statistics, not signals.** Ten-minute variances lose frequency content. Methods based on natural frequencies or mode shapes from the raw data are likely more sensitive, especially to single-bracing damage.
- **Optimistic intervals.** Neighbouring days share weather, so day units are not independent; selection used only all-bracing damage (DAM6, DAM4).
- **Labels are taken as given.** State codes come from the dataset's metafiles; blocks around interventions may be mislabelled by minutes.
- **Wind and air temperature are unmeasured covariates here** (the meteorological data require a password); only base temperature and the vibration level itself are used.
- **Block-count window.** The decision window holds the last 36 usable blocks, nominally 6 h. Dropped blocks and data gaps stretch it: 415 of 21710 test windows spanned more than 6 h, at most 12 h 30 min. Gaps longer than 1 h are marked in the timeline.
- **Extreme scores concentrate in one channel (exploratory).** 315 test blocks had an unrolled block score above 10 times the threshold (151 healthy, 164 damaged; March 2021: 11, April 2021: 2, May 2021: 8, June 2021: 59, July 2021: 235). In 209 of them the largest absolute standardised residual was `shape_accel03y` (median |z| 6.3, next `shape_accel02y` 1.3). The alarm uses the rolling median, and only 39 of the 433 healthy alarm blocks were extreme on the same row, so this does not explain the false alarms. It is a lead for checking that sensor or its mounting, not a demonstrated fault.

## Selection on validation

Threshold per candidate: 99% quantile on validation-healthy blocks, so the validation false-alarm rate is 1% by construction. Detection rate per episode and AUROC on validation blocks; the selected row is in bold.

| Detector | Features | W | Detected: DAM6, 3/3 bracings removed, from 2020-10-13 | Detected: DAM4, 3/3 bracings removed, from 2020-11-09 | Mean | AUROC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mahalanobis | `accel` | 1 | 0.5% | 0.1% | 0.3% | 0.755 |
| Mahalanobis | `accel` | 6 | 1.0% | 0.1% | 0.6% | 0.795 |
| Mahalanobis | `accel` | 36 | 2.0% | 0.0% | 1.0% | 0.860 |
| Mahalanobis | `accel_strain` | 1 | 0.5% | 0.2% | 0.3% | 0.802 |
| Mahalanobis | `accel_strain` | 6 | 1.1% | 0.0% | 0.6% | 0.844 |
| Mahalanobis | `accel_strain` | 36 | 2.5% | 0.0% | 1.2% | 0.893 |
| Linear EOV + Mahalanobis | `accel` | 1 | 0.6% | 0.1% | 0.3% | 0.815 |
| Linear EOV + Mahalanobis | `accel` | 6 | 1.1% | 0.0% | 0.5% | 0.853 |
| **Linear EOV + Mahalanobis** | **`accel`** | **36** | **3.4%** | **0.0%** | **1.7%** | **0.899** |
| Linear EOV + Mahalanobis | `accel_strain` | 1 | 0.4% | 0.1% | 0.2% | 0.767 |
| Linear EOV + Mahalanobis | `accel_strain` | 6 | 0.9% | 0.0% | 0.4% | 0.804 |
| Linear EOV + Mahalanobis | `accel_strain` | 36 | 0.9% | 0.0% | 0.4% | 0.843 |
| MLP EOV + Mahalanobis | `accel` | 1 | 0.1% | 0.0% | 0.1% | 0.473 |
| MLP EOV + Mahalanobis | `accel` | 6 | 0.0% | 0.0% | 0.0% | 0.473 |
| MLP EOV + Mahalanobis | `accel` | 36 | 0.0% | 0.0% | 0.0% | 0.473 |
| MLP EOV + Mahalanobis | `accel_strain` | 1 | 0.1% | 0.0% | 0.1% | 0.557 |
| MLP EOV + Mahalanobis | `accel_strain` | 6 | 0.0% | 0.0% | 0.0% | 0.565 |
| MLP EOV + Mahalanobis | `accel_strain` | 36 | 0.0% | 0.0% | 0.0% | 0.572 |

## Test results (reported frozen run, scored once)

The reference is the pre-registered plain Mahalanobis detector with the winner's features and window, fitted and calibrated the same way. It changes no choice.

| Metric | Winner: Linear EOV + Mahalanobis, accel, W=36 | Reference: Mahalanobis, accel, W=36 |
| --- | ---: | ---: |
| Threshold (squared distance, rolled) | 39.84 | 35.75 |
| False alarms on 10,056 healthy blocks (nominal 1%) | 433, 4.3% [2.5%, 6.3%] | 552, 5.5% [3.3%, 7.9%] |
| Mean detection rate over episodes | 6.5% [4.2%, 9.1%] | 6.9% [4.4%, 9.7%] |
| AUROC, healthy vs. damaged blocks | 0.723 [0.675, 0.770] | 0.691 [0.642, 0.740] |

| Episode | Blocks | Detected (winner) | Detected (reference) | AUROC (winner / reference) | First alarm after onset (winner / reference) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DAM3, 3/3 bracings removed, from 2021-03-18 | 4694 | 1.2% [0.2%, 2.5%] | 2.8% [0.6%, 5.8%] | 0.803 / 0.744 | 12.2 d / 6.3 d |
| DAM6, 1/3 bracings removed, from 2021-05-04 | 2131 | 6.8% [1.3%, 14.2%] | 6.7% [0.5%, 14.9%] | 0.659 / 0.646 | already active¹ / already active¹ |
| DAM4, 1/3 bracings removed, from 2021-05-28 | 2408 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 0.624 / 0.610 | no alarm / no alarm |
| DAM3, 1/3 bracings removed, from 2021-06-25 | 2421 | 17.9% [11.3%, 25.9%] | 18.0% [11.2%, 26.0%] | 0.723 / 0.708 | already active¹ / already active¹ |

¹ Alarm already active at the first damaged block: the window ending there held mostly blocks from before the episode (DAM6, 1/3 bracings removed, from 2021-05-04: 35 of 36; DAM3, 1/3 bracings removed, from 2021-06-25: 35 of 36 for the winner), so this is not a detection delay.
A first alarm can also be a false alarm that happens to fall inside the episode; read it together with the detection rate and the false-alarm rate.

### Paired comparison with the reference (exploratory)

Added after review, after the frozen run. Both detectors score the same blocks, so overlapping standalone intervals say little about their difference. The paired bootstrap reuses the (UTC day, state) resamples above and recomputes both AUROCs on each. Winner minus reference: **+0.033** [+0.017, +0.048]. This is conditional on the 4 test episodes and says nothing about alarm performance, which is poor for both.

### Other false-alarm budgets (descriptive)

Added after selection, before the reported test run ([ADR 0006 addendum](../adr/0006-sensor-evaluation-protocol.md#addendum-2026-11-30-after-selection-and-before-any-test-scoring)). Thresholds are quantiles of the same January-February calibration blocks. These rows change neither the winner nor the decision rule.

| Budget | Threshold | Test false alarms | Mean detection | Detected: DAM3, 3/3 bracings removed, from 2021-03-18 | Detected: DAM6, 1/3 bracings removed, from 2021-05-04 | Detected: DAM4, 1/3 bracings removed, from 2021-05-28 | Detected: DAM3, 1/3 bracings removed, from 2021-06-25 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 39.84 | 4.3% | 6.5% | 1.2% | 6.8% | 0.0% | 17.9% |
| 5% | 23.71 | 7.9% | 16.2% | 17.4% | 12.8% | 1.0% | 33.5% |
| 10% | 17.16 | 11.9% | 28.7% | 39.2% | 22.3% | 6.6% | 46.8% |

## An interleaved threshold, for comparison

On development data only, the winner was refitted on a random 80% of the final-fit healthy blocks (13729 blocks) and its threshold set on the other, interleaved 20% (3432 blocks). That threshold (37.08) would have raised alarms on **1.6%** of the 7750 healthy January-February blocks. The chronological threshold is 39.84.

This is the outcome of an intentionally interleaved procedure, not a clean isolation of split design. 100% of the held-out decision windows included fitted rows (median 28 of 36). The chronological 1% is measured on the same rows that set its threshold, and the two fits differ in size (13729 against 17161 blocks).

## Figures

![Damage index over the year](../figures/sensor/timeline.png)

Shaded episodes: D1 DAM6, 3/3 bracings removed, from 2020-10-13; D2 DAM4, 3/3 bracings removed, from 2020-11-09; D3 DAM3, 3/3 bracings removed, from 2021-03-18; D4 DAM6, 1/3 bracings removed, from 2021-05-04; D5 DAM4, 1/3 bracings removed, from 2021-05-28; D6 DAM3, 1/3 bracings removed, from 2021-06-25. Grey ticks at the bottom of the upper panel mark gaps of more than 1 h between usable blocks.

![Test statistic by state](../figures/sensor/test_states.png)

![Healthy statistic against temperature](../figures/sensor/temperature.png)

## Not in the API or dashboard

The detector needs a stream of preceding 10-minute statistics from the same tower, and its threshold is specific to LUMO. A single-request endpoint (ADR 0005) would not be a meaningful use, so the module is run from the CLI only: `baulens data download lumo`, `baulens sensor train`, `baulens sensor evaluate`. No model is published as a release.
