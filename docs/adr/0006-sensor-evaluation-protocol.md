# 0006 Detect structural damage in LUMO monitoring data with a time-ordered protocol

Accepted on 2026-11-30, before the formal candidate search. See [History](#history) for what
Git records about the order of events.

BauLens had lab tables and images but no sensor time series. The sensor module asks one
question about a real structure: does a damage index computed from routine 10-minute
monitoring statistics raise an alarm when bracings are removed, while staying quiet through
a year of weather?

## Data

[LUMO](https://doi.org/10.25835/0027803) (Leibniz University Hannover, CC BY 3.0) is a
9 m steel lattice tower with 18 accelerometers at nine heights, three strain gauges and a
Pt100 temperature sensor at its base, and reversible damage mechanisms that remove bracings
at six levels. BauLens downloads the 12 monthly metafiles from August 2020 to July 2021
(about 60 MB, SHA-256 pinned in `configs/datasets.yaml`). Each row is one 10-minute block
with the mean, median and variance of every channel and a state code. Raw signals (about
265 GB per month) and the meteorological data (password on request) are not used.

Other candidates were rejected. KW51 (KU Leuven) is licensed CC BY-NC-SA 4.0. Open curing or
maturity time series with strength labels were not found under an open licence. Z24 requires
a request form.

A feasibility check before this ADR looked only at development blocks (before 2021-03-01). A
plain Mahalanobis distance on the features below separated the two all-bracing damage
episodes in autumn 2020 from healthy blocks (AUROC about 0.77 per block). No test-period
block was scored.

## Blocks, states and episodes

- Blocks with state 1 (corrupted) or 0 (unclassified) and blocks with a non-positive or
  non-finite variance are dropped from everything, including the rolling stream.
- State 2 is healthy. State 3 is damaged. An episode is a maximal run of consecutive usable
  blocks with the same damage code.
- Time is the block end time in UTC from the measurement file name.

## Features and covariates

- `accel`: for each of the 18 accelerometers, the log variance minus the mean log variance
  over all 18. Subtracting the mean removes the overall excitation (wind) level and leaves
  how vibration energy is distributed over height and direction, which damage changes.
- `accel_strain`: `accel` plus the log variance of each strain gauge minus the same mean
  accelerometer log variance (21 features).
- Covariates for compensating environmental and operational variation: mean base
  temperature and the mean accelerometer log variance (excitation level).

## Detectors

Every detector learns only from healthy blocks.

- `mahalanobis` (baseline): standardise features on the fit blocks and use the squared
  Mahalanobis distance under a Ledoit–Wolf covariance.
- `linear_eov`: regress each feature on a degree-2 polynomial of the two covariates
  (ordinary least squares), then apply `mahalanobis` to the residuals.
- `mlp_eov` (learned): the same, with a multi-output MLP regressor (two hidden layers of 32,
  L2 penalty 1e-3, early stopping on a random 10% of the fit blocks, fixed seed).

The decision statistic is the causal rolling median of the block score over the last `W`
usable blocks, `W` ∈ {1, 6, 36} (nominally 10 minutes, 1 hour, 6 hours; the window counts
blocks, so it reaches further back across dropped blocks and data gaps). It uses only the current and
earlier blocks, so no future observation enters a decision. An alarm is raised when the
statistic exceeds a threshold. The threshold is the 99th percentile of the statistic on
healthy calibration blocks, a nominal 1% false-alarm rate per block. Damage labels are never
used to set a threshold.

## Time-ordered partitions

| Stage | Window (UTC, start inclusive) | Used for |
| --- | --- | --- |
| Selection fit | 2020-08-01 to 2020-10-13, healthy only | fitting candidates for selection |
| Selection validation | 2020-10-13 to 2021-03-01 | threshold on its healthy blocks, detection on its two damage episodes |
| Final fit | 2020-08-01 to 2021-01-01, healthy only | refitting the selected configuration |
| Threshold calibration | 2021-01-01 to 2021-03-01, healthy only | the frozen threshold |
| Test | 2021-03-01 to 2021-08-01 | scored once in the reported frozen run |

Selection fit ends at the first damage block, so every validation block is later than every
block its model was fitted on. Validation covers both autumn damage episodes and a winter
that the selection fit never saw. The final fit adds autumn and early-winter healthy blocks.
Its threshold comes from later healthy blocks (January and February), not from blocks
interleaved with the fit. The test period is strictly later than all development data. It
contains one damage location never seen before (DAM3, all bracings) and three single-bracing
episodes that are smaller than anything in development.

## Selection

All 18 combinations of detector, feature set and `W` are fitted on the selection fit. For
each one, the threshold is the 99th percentile of its statistic on the selection-validation
healthy blocks. The criterion is the mean detection rate (fraction of alarmed blocks) over
the two validation damage episodes, with equal episode weights. Ties within 0.005 go to the
higher validation AUROC, then the simpler detector (`mahalanobis`, `linear_eov`, `mlp_eov`),
then the smaller `W`.

Both validation episodes remove all three bracings at one level (DAM6, DAM4). Selection
therefore favours configurations that detect large damage. It says little about the
single-bracing episodes in the test.

## Test evaluation

`baulens sensor evaluate` scores the frozen winner once. It also scores a pre-registered
reference: `mahalanobis` with the winner's feature set and `W`, fitted and calibrated the
same way. If the winner is itself `mahalanobis`, the reference is `mahalanobis` on
`accel` with `W = 1`. The reference is for context only and changes no choice. Scores are
cached per fitted artifact checksum, and later report rebuilds reuse them.

Reported on test:

- the false-alarm rate on healthy blocks at the frozen threshold
- the detection rate for each damage episode and their unweighted mean
- the AUROC of healthy against all damaged blocks, overall and per episode
- the delay from each episode's first block to its first alarm

The 95% intervals are 2.5th and 97.5th percentiles over 2,000 bootstrap resamples. Each unit
is one UTC day within one state (healthy or a given episode). Units are resampled with
replacement within each state, keeping the number of units per state. The threshold stays
fixed. Consecutive days share weather and the units are not fully independent, so the
intervals are optimistic. Delays are point values.

A leakage diagnostic runs on development data only. It refits the winner on a random 80% of
the final-fit healthy blocks and sets the threshold on the other, interleaved 20%. It then
reports the false-alarm rate that this threshold gives on the January–February healthy
blocks, next to the chronological 1%.

Test results never feed back into features, detectors, windows or thresholds. A change
informed by them needs new monitoring data for another independent claim.

## Addendum, 2026-11-30, after selection and before any test scoring

At the 1% budget, the best candidate detected 1.7% of the validation damage blocks on
average (3.4% in its better episode), although validation AUROC reached 0.90. Damage raises the typical damage index two- to
threefold, but rare healthy blocks in December to February exceed that level. To show this
trade-off, evaluation also reports test false-alarm and detection rates for the frozen winner
at 5% and 10% budgets. Their thresholds are the 95th and 90th percentiles on the same
January–February calibration blocks. These operating points are descriptive. They change
neither the winner nor the 1% decision rule.

## History

Clarified after review on 2026-11-30. No frozen choice changed.

- The initial version of this ADR (commit `aafd8f5` in PR #28) was committed before the
  formal search over the 18 candidates. It already contained the feasibility check above, a
  Mahalanobis score on development blocks only. "Before any candidate was fitted or scored"
  overstated this; "before the formal candidate search" is what Git supports.
- The addendum came with commit `06bfc75`, after selection. Git does not record when the test
  period was first scored offline, so the claim "before any test scoring" in the addendum
  title rests on the working log, not on Git. "Scored once" means once in the reported frozen
  run.
- From the review fixes on, the boundary is enforced in code. `test_start` must start a month.
  Training opens only the monthly files before it, never reads, hashes or counts a later file,
  and stores the development file digests in its metadata (`development_freeze`). Evaluation
  checks those digests and is the only step that loads test data.
- Analyses added after the frozen run are labelled exploratory where they appear: the paired
  AUROC difference against the reference, the window-span and onset counts, the extreme-score
  channel concentration and the qualifications of the interleaved-threshold comparison. They
  change no choice.
