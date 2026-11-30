# Sensor time series: damage detection on the LUMO lattice tower

**Linear EOV + Mahalanobis, accel, W=36** (`42794eaef025`) was selected on validation data and scored once on the test period (March 2021 to July 2021). At a threshold set for 1% false alarms on earlier healthy blocks, it alarmed on **4.3%** [2.5%, 6.3%] of healthy test blocks and detected on average **6.5%** [4.2%, 9.1%] of the blocks in the 4 test damage episodes (DAM3, 3/3 bracings removed, from 2021-03-18: 1.2%; DAM6, 1/3 bracings removed, from 2021-05-04: 6.8%; DAM4, 1/3 bracings removed, from 2021-05-28: 0.0%; DAM3, 1/3 bracings removed, from 2021-06-25: 17.9%). Test AUROC (healthy against damaged blocks) was **0.723** [0.675, 0.770].

Healthy test blocks crossed the threshold 4.3 times as often as calibrated, so the January-February calibration did not cover healthy behaviour in spring and summer. Most damaged blocks raised no alarm, so at this operating point the detector is not usable as a damage alarm. An AUROC of 0.72 shows that damage does shift the index, but by less than ordinary healthy variation. The plain Mahalanobis reference reached an AUROC of 0.691. The intervals overlap, so the test does not show that the EOV compensation helps. The learned MLP EOV detector did worst in selection (best validation AUROC 0.57, against 0.90). It was fitted on blocks from August to mid-October only and likely extrapolated poorly to colder validation weather.

## Data and protocol

The [LUMO](https://doi.org/10.25835/0027803) tower (Leibniz University Hannover, CC BY 3.0) is a 9 m steel lattice mast with reversible damage mechanisms that remove bracings at six levels. BauLens uses the monthly metafiles only: per 10-minute block, the mean, median and variance of 18 accelerometers, 3 base strain gauges and a base temperature sensor, plus a state code. The raw signals (about 265 GB per month) and the meteorological data (password on request) are not used, so modal frequencies cannot be identified here.

Blocks marked corrupted (324) or unclassified (0) and blocks with invalid statistics (1) were dropped. All partitions are contiguous in time and every validation or test block is later than the blocks its model was fitted on ([ADR 0006](../adr/0006-sensor-evaluation-protocol.md)).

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
- **Decision.** The causal rolling median of the block score over the last W blocks (W ∈ {1, 6, 36}) is compared with the 99% quantile of the same statistic on healthy calibration blocks. Damage labels never set a threshold.
- **Selection.** Highest mean detection rate over the validation damage episodes at the validation-healthy threshold. The winner was refitted on the final fit and its threshold set on January and February 2021.
- **Uncertainty.** 95% percentile intervals from 2000 bootstrap resamples of (UTC day, state) units within each state, threshold fixed.

## Limitations

- **One structure, one year.** Results describe this tower and these damage scenarios (bracing removal). They do not transfer to bridges, buildings or concrete members.
- **Few damage episodes.** The test has 4 episodes and validation two; each is one contiguous period, so detection rates are dominated by the weather in those weeks.
- **Statistics, not signals.** Ten-minute variances lose frequency content. Methods based on natural frequencies or mode shapes from the raw data are likely more sensitive, especially to single-bracing damage.
- **Optimistic intervals.** Neighbouring days share weather, so day units are not independent; selection used only all-bracing damage (DAM6, DAM4).
- **Labels are taken as given.** State codes come from the dataset's metafiles; blocks around interventions may be mislabelled by minutes.
- **Wind and air temperature are unmeasured covariates here** (the meteorological data require a password); only base temperature and the vibration level itself are used.
- **Extreme scores.** 315 test blocks scored above 10 times the threshold (151 healthy, 164 damaged; March 2021: 11, April 2021: 2, May 2021: 8, June 2021: 59, July 2021: 235). Their largest standardised deviation is in `shape_accel03y` (median |z| 6.3, next `shape_accel02y` 1.3). One sensor dominating, rather than a pattern over height, suggests a sensor or mounting fault, so alarms in those weeks are not evidence of bracing damage.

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

## Test results (scored once)

The reference is the pre-registered plain Mahalanobis detector with the winner's features and window, fitted and calibrated the same way. It changes no choice.

| Metric | Winner: Linear EOV + Mahalanobis, accel, W=36 | Reference: Mahalanobis, accel, W=36 |
| --- | ---: | ---: |
| Threshold (squared distance, rolled) | 39.84 | 35.75 |
| False alarms on 10056 healthy blocks (nominal 1%) | 4.3% [2.5%, 6.3%] | 5.5% [3.3%, 7.9%] |
| Mean detection rate over episodes | 6.5% [4.2%, 9.1%] | 6.9% [4.4%, 9.7%] |
| AUROC, healthy vs. damaged blocks | 0.723 [0.675, 0.770] | 0.691 [0.642, 0.740] |

| Episode | Blocks | Detected (winner) | Detected (reference) | AUROC (winner / reference) | First alarm after onset (winner / reference) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DAM3, 3/3 bracings removed, from 2021-03-18 | 4694 | 1.2% [0.2%, 2.5%] | 2.8% [0.6%, 5.8%] | 0.803 / 0.744 | 12.2 d / 6.3 d |
| DAM6, 1/3 bracings removed, from 2021-05-04 | 2131 | 6.8% [1.3%, 14.2%] | 6.7% [0.5%, 14.9%] | 0.659 / 0.646 | 0.0 h / 0.0 h |
| DAM4, 1/3 bracings removed, from 2021-05-28 | 2408 | 0.0% [0.0%, 0.0%] | 0.0% [0.0%, 0.0%] | 0.624 / 0.610 | no alarm / no alarm |
| DAM3, 1/3 bracings removed, from 2021-06-25 | 2421 | 17.9% [11.3%, 25.9%] | 18.0% [11.2%, 26.0%] | 0.723 / 0.708 | 0.0 h / 0.0 h |

A first alarm can be a false alarm that happens to fall inside the episode; read it together with the detection rate and the false-alarm rate.

### Other false-alarm budgets (descriptive)

Added after selection and before test scoring ([ADR 0006 addendum](../adr/0006-sensor-evaluation-protocol.md#addendum-2026-11-30-after-selection-and-before-any-test-scoring)). Thresholds are quantiles of the same January-February calibration blocks. These rows change neither the winner nor the decision rule.

| Budget | Threshold | Test false alarms | Mean detection | Detected: DAM3, 3/3 bracings removed, from 2021-03-18 | Detected: DAM6, 1/3 bracings removed, from 2021-05-04 | Detected: DAM4, 1/3 bracings removed, from 2021-05-28 | Detected: DAM3, 1/3 bracings removed, from 2021-06-25 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 39.84 | 4.3% | 6.5% | 1.2% | 6.8% | 0.0% | 17.9% |
| 5% | 23.71 | 7.9% | 16.2% | 17.4% | 12.8% | 1.0% | 33.5% |
| 10% | 17.16 | 11.9% | 28.7% | 39.2% | 22.3% | 6.6% | 46.8% |

## Why the threshold comes from later data

On development data only, the winner was refitted on a random 80% of the final-fit healthy blocks and its threshold set on the other, interleaved 20% (3432 blocks). That threshold (37.08) would have raised alarms on **1.6%** of the 7750 healthy January-February blocks, against the nominal 1%. The chronological threshold is 39.84. Interleaved blocks share weather with their fitted neighbours, so a random split underestimates how far healthy behaviour drifts.

## Figures

![Damage index over the year](../figures/sensor/timeline.png)

Shaded episodes: D1 DAM6, 3/3 bracings removed, from 2020-10-13; D2 DAM4, 3/3 bracings removed, from 2020-11-09; D3 DAM3, 3/3 bracings removed, from 2021-03-18; D4 DAM6, 1/3 bracings removed, from 2021-05-04; D5 DAM4, 1/3 bracings removed, from 2021-05-28; D6 DAM3, 1/3 bracings removed, from 2021-06-25.

![Test statistic by state](../figures/sensor/test_states.png)

![Healthy statistic against temperature](../figures/sensor/temperature.png)

## Not in the API or dashboard

The detector needs a stream of preceding 10-minute statistics from the same tower, and its threshold is specific to LUMO. A single-request endpoint (ADR 0005) would not be a meaningful use, so the module is run from the CLI only: `baulens data download lumo`, `baulens sensor train`, `baulens sensor evaluate`. No model is published as a release.
