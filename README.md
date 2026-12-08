# BauLens

[![CI](https://github.com/Timerk/BauLens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Timerk/BauLens/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Machine-learning support for concrete inspection. The strength and crack models were evaluated
on public datasets, and German inspection-report drafts on synthetic cases. English details
follow the German summary.

## Kurzfassung

[Demo-Video (1:28)](https://github.com/Timerk/BauLens/releases/download/v0.1.0/baulens-walkthrough.mp4) · [Schritt-für-Schritt-Anleitung](docs/walkthrough.md)

Bei der Prüfung von Beton kommt es darauf an, Messdaten und Oberflächenbilder auszuwerten
und die Befunde nachvollziehbar festzuhalten. BauLens schätzt die Druckfestigkeit anhand
der Betonrezeptur und des Prüfalters und gibt ein Prognoseintervall an. Ein Bildmodell klassifiziert Ausschnitte
von Betonoberflächen und zeigt mit Grad-CAM, auf welche Bildbereiche es reagiert. Das
Berichtsmodul erstellt deutschsprachige Prüfberichtsentwürfe und übernimmt Zahlen und
Befunde direkt aus den Eingabedaten. Auf den jeweiligen Testdaten lag der mittlere absolute
Fehler der Festigkeitsprognose bei **3,83 MPa**, der F1-Wert der Rissklassifikation bei
**0,9990**. Der F1-Wert stammt aus einem öffentlichen Bilddatensatz mit ähnlichen Aufnahmebedingungen.
Eine unabhängige Validierung mit Messdaten aus anderen Laboren oder mit Aufnahmen von Baustellen
steht noch aus. Ein Sensormodul sucht in einem Jahr Monitoringdaten eines Stahlgittermasts nach
Schäden. Als Schadensalarm ist es nicht brauchbar: Auf den Testdaten erkannte es 6,5 % der
Schadensblöcke bei 4,3 % Fehlalarmen. Die Anleitung zum Start der Demo steht unter [How to run](#how-to-run).

![Rissanalyse im Dashboard mit Klassifikationsschwelle, Originalbild und Grad-CAM](docs/figures/dashboard/cracks_overview.png)

## Architecture

BauLens is a portfolio project for construction-material inspection on public data. Its Python
pipelines train and evaluate the strength and crack models separately. Strength serves a
histogram gradient boosting model with split-conformal intervals and SHAP attributions. Cracks
uses a fine-tuned ResNet18, serves predictions with ONNX Runtime and produces Grad-CAM overlays.
The report module builds an inspection draft from either or both predictions. The sensor module
detects damage in structural monitoring time series and runs from the CLI only.

Shared Pydantic contracts connect the modules to FastAPI. The service loads the published model
generations on startup and verifies their files against SHA-256 manifests. If a model is missing
or fails verification, its component reports that it is unavailable while the others keep
working. The German Streamlit dashboard calls the API over HTTP. The published models and the
demo run on CPU. See the [architecture](docs/architecture.md) and [decision records](docs/adr/).

## Results at a glance

### Strength

On 86 held-out mix designs (188 measurements), test MAE was **3.83 MPa** with a 95 % stratified
mix-bootstrap interval of [3.049, 4.614]. The split-conformal interval covered every measurement
for 80/86 mixes (93.0 %) against a nominal 90 % joint per-mix target. This coverage is empirical
because the outcome-stratified test split leaves exchangeability with the calibration mixes
unestablished.

Random-row cross-validation gave an MAE 1.09 MPa lower than grouped cross-validation, with
74.9 % of validation rows sharing a mix design with a fitting row. The model underpredicted in
the 60+ MPa slice, where MAE was 7.24 MPa across 11 measurements from 4 mixes. At ages 1–7
days, MAE was 4.59 MPa and coverage was 91.1 %. The
[strength results](docs/results/strength.md) detail the split comparison, error by age and
strength, and feature attributions. The [model card](docs/model_cards/strength.md) covers
intended use and input constraints.

### Cracks

The published ResNet18 at 128 px achieved **0.9990 test F1** on 6,000 held-out patches
(95 % duplicate-group bootstrap interval [0.9982, 0.9997]). Duplicate groups stayed within
partitions, but patches from the same source photo can span them. In a synthetic low-contrast
probe (contrast × 0.3), recall dropped to 0.841. Median batch-one inference on the laptop CPU
took 6.3 ms with ONNX Runtime and 20.0 ms with PyTorch.

Training and test patches can share source photos, so the benchmark score may be optimistic.
Field performance remains untested. Full-resolution models trained later are exploratory: each
was evaluated once on the same test split, the clean F1 intervals overlap, and the default was
not changed.

The [crack results](docs/results/cracks.md) include the corruption probe, Grad-CAM examples,
ONNX parity checks and exploratory full-resolution models. The
[model card](docs/model_cards/cracks.md) describes the published default and its intended use.

### Report

The report pipeline uses a fail-closed checker for optional LLM prose. The evaluation measured
how often small local models passed it on 28 synthetic cases (CPU, Ollama 0.40.18).

The checker rejects any draft containing a detected numeral, even when the value is correct.
A fixed German lexicon also flags some restated findings and comparisons. Code
renders all numbers, comparisons and decisions from the inputs. A local model can fill only
the assessment, limitations and recommendations. A draft that fails the check gets one
corrective retry, then falls back to the template narrative if it still fails.

| Narrative source | Accepted after retry |
| --- | --- |
| qwen2.5:3b | 0 % (0 of 28) |
| llama3.2:3b | 29 % (8 of 28) |
| gemma3:4b | 11 % (3 of 28) |
| template (no LLM) | 100 % |

A hand review found only 2 of the 11 accepted narratives free of problems. On hand-labelled
sentences the narrative check flagged 4 of 9 correct sentences and passed 4 of 14 wrong ones.
**The template narrative is the default.** The LLM narrative is a labelled experimental opt-in.
With 28 synthetic cases, even zero detections are compatible with a true rate of up to about
10 %. A slot mode that let the model place code-rendered values was accepted in only 4–7 % of
cases and was removed. The [report results](docs/results/report.md) document the checker,
examples of accepted and rejected drafts, and how to reproduce the evaluation.

### Sensor

On the March to July 2021 test period, a threshold calibrated for 1 % false alarms flagged
**433 of 10,056 healthy blocks** (4.3 %, 95 % interval [2.5 %, 6.3 %]), and **one of the four
damage episodes never raised an alarm**. On average 6.5 % [4.2 %, 9.1 %] of the damaged blocks
in an episode raised one. The data come from one structure, the
[LUMO](https://doi.org/10.25835/0027803) steel lattice tower. The damage index is a Mahalanobis
distance on excitation-normalised accelerometer variances after a linear temperature and
excitation correction, using a rolling median over the last 36 usable 10-minute blocks. Selection
used autumn and winter 2020 data, the threshold came from January and February 2021, and
intervals resample (day, state) units.

As a ranking the index does better than chance: test AUROC was 0.723 [0.675, 0.770]. In an
exploratory paired comparison it ranked damaged blocks slightly better than the plain
Mahalanobis reference (AUROC difference +0.033 [+0.017, +0.048], conditional on the four
episodes), while detecting 0.4 percentage points fewer damaged blocks on average. As an alarm
neither works. The learned MLP variant did worst in selection (best validation AUROC 0.57). The
[sensor results](docs/results/sensor.md) give the [candidate table](docs/results/sensor.md#selection-on-validation),
other false-alarm budgets, and an
[extreme-score diagnostic](docs/results/sensor.md#limitations) that points to one
accelerometer as a lead to check, not a demonstrated fault.

### Document retrieval

The retrieval module answers German questions from 37 Wikipedia articles on building
materials (CC BY-SA 3.0 or 4.0 by edit date, pinned by revision). It retrieves chunks with BM25, `bge-m3`
embeddings or both, and a local model answers with citations. A fail-closed checker delivers
an answer only if every cited chunk was retrieved and every number appears in a cited chunk;
everything else becomes a refusal. The evaluation used 60 hand-written questions, 10 of them
unanswerable, and froze 42 for the test split before any tuning.

| Test split (35 answerable, 7 unanswerable) | gemma3:4b | qwen2.5:3b | llama3.2:3b |
| --- | --- | --- | --- |
| Answered, citing a gold chunk | 32 of 35 | 34 of 35 | 32 of 35 |
| Abstained on unanswerable questions | 7 of 7 | 3 of 7 | 2 of 7 |

Hybrid retrieval put a gold chunk in the top 5 for 34 of 35 test questions (recall@5 0.97),
the same as BM25 alone, so the questions are close to the retrieval ceiling. A hand review of
the 33 delivered `gemma3:4b` test answers found 26 correct, 6 partly correct (an unasked,
misattributed sentence) and 1 incorrect. The checker stopped an invented inventor and year,
but it cannot stop wrong answers built from real numbers of a neighbouring passage. That was
how the two smaller models answered unanswerable questions. The
[retrieval results](docs/results/retrieval.md) give the protocol, intervals and examples;
[ADR 0007](docs/adr/0007-document-retrieval.md) explains the corpus and tool choices.

## Limitations

- **Benchmark data.** The strength workbook lacks lab, batch, cement type and curing
  information. The crack images come from one campus with similar cameras and lighting.
  Evaluation on external or site data remains open.
- **Dependence across splits.** Rounded variants of a mix and distinct patches of one source
  photo can span partitions. The crack confidence intervals depend on duplicate groups and
  omit source-photo dependence. Each crack model was trained with one seed.
- **Scope of predictions.** The strength interval describes model uncertainty on this data.
  Characteristic strength and design values require their own procedures. The crack model
  classifies patches, and Grad-CAM provides only coarse localisation. Crack dimensions and
  causes are outside scope. The threshold maximises validation F1. Screening requires a recall target and
  representative data.
- **Scope of narrative checks.** In the recorded run, three restated findings passed the
  German lexicon because they used synonyms outside it. Passing the check gives no assurance that the prose is true or its recommendations
  are suitable. Checker v5 ([ADR 0008](docs/adr/0008-narrative-claim-check.md)), the default for
  new live narratives, bans crack-decision, training-domain and interval claims, true or false,
  and leaves those facts to code. Its rules are finite, so a claim phrased outside them passes.
  A post-hoc re-check of the recorded laptop narratives rejects 8 of the 11 that v4 accepted.
  The free-text baseline has known false negatives and is unavailable through
  the API. The local-model evaluation used synthetic cases on a laptop CPU.
- **Monitoring data.** The sensor module sees one tower, one year and 10-minute statistics, not
  raw signals or weather data. Its few damage episodes are contiguous, so its intervals are
  optimistic.

Use the outputs as decision support alongside standard specimen tests, visual inspection and
review by a qualified engineer. The dashboard and every report carry this limitation.

## How to run

### Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) to set up the locked
environment and check the CLI from the repository root.

```sh
uv sync --locked
uv run --locked baulens --help
```

### Getting the trained models

Fetch both models from the [v0.1.0 release](https://github.com/Timerk/BauLens/releases/tag/v0.1.0).
The command installs them into `artifacts/`.

```sh
uv run --locked baulens models fetch --module all
```

The command verifies the archives against [`configs/models.yaml`](configs/models.yaml) and
checks each generation's files before atomically switching its `current.json` pointer.
Use `--module strength` or `--module cracks` to install one model, or `--from <zip>` for offline
installation of a downloaded asset. The strength bundle contains a joblib (pickle) file that
can execute code when loaded. Use bundles verified against the committed manifest or ones you
packed yourself. See the [model release instructions](CONTRIBUTING.md#model-releases).

### Pipeline

To train from scratch, download the data, then run the relevant training and evaluation
targets. Without Make, run each command in the second column with `uv run --locked` from the
repository root, except for the dashboard command, which runs from `apps/dashboard`.

| Make target | Commands without Make |
| --- | --- |
| `make data` | `baulens data download all` |
| `make strength` | `baulens strength train`, `baulens strength evaluate` |
| `make cracks` | `baulens cracks train`, `baulens cracks evaluate`, `baulens cracks export`, `baulens cracks benchmark` |
| `make sensor` | `baulens sensor train`, `baulens sensor evaluate` (about 2 min on a laptop CPU) |
| `make report` | `baulens report compare` (runs live by default and requires Ollama) |
| `make api` | `baulens api serve` |
| `make dashboard` | `streamlit run app.py` (from `apps/dashboard`) |

The downloader checks the archives, the 12 LUMO metafiles (60 MB) and the 37 pinned
retrieval articles against
[`configs/datasets.yaml`](configs/datasets.yaml).
For the crack archive it uses `bsdtar` (available via `libarchive-tools` on Debian and Ubuntu)
or the Windows system `tar.exe`.

<details>
<summary>Downloading the datasets manually</summary>

1. Save the [Mendeley RAR](https://data.mendeley.com/datasets/5y9wdsg2zt/2) as
   `data/raw/cracks.rar` and the [UCI ZIP](https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip)
   as `data/raw/concrete.zip`.
2. Rerun `uv run --locked baulens data download all` to verify the archives, extract the data
   and record a checksum manifest for each extraction.

</details>

`uv run --locked baulens retrieval ask "Wie groß muss die Betondeckung mindestens sein?"`
answers one question live (needs `baulens data download documents` and Ollama); the
[retrieval reproduction commands](docs/results/retrieval.md#reproduce) re-score the recorded
runs offline.

`uv run --locked baulens report generate --input case.json` writes a single report using the
template by default. The [report reproduction commands](docs/results/report.md#reproduce)
cover live generation and offline re-scoring.

### Docker Compose

```sh
docker compose --profile demo up --build    # or: make demo
docker compose --profile live up --build    # adds Ollama for the experimental narrative
```

Both profiles mount models from `./artifacts` read-only and bind the service ports to
`127.0.0.1`. Open the [dashboard](http://localhost:8501) or [API docs](http://localhost:8000/api/v1/docs).
The `demo` profile uses the template by default and offers labelled replay for recorded cases.
The `live` profile adds Ollama and pulls `BAULENS_LLM_MODEL` (default `gemma3:4b`) into a named
volume. Live requests return 503 until the pull completes. The [walkthrough](docs/walkthrough.md)
covers the dashboard and corresponding API requests.

### Tests and checks

```sh
make all
```

This runs Ruff, strict mypy, the unit suite with coverage and the smoke suite. Tests use local
fixtures, synthetic images and mocked HTTP and run offline on CPU. See the
[contribution guide](CONTRIBUTING.md) for branch, commit and pipeline conventions.

## Engineering practices

- **CI and branch protection.** Changes go through PRs to `main` with squash merges.
  `lint`, `typecheck`, `test`, `smoke`, `docker (api)` and `docker (dashboard)` are required.
  Actions are pinned by commit SHA, checkouts omit persisted credentials and the workflow
  token is read-only.
- **Typed code.** Strict mypy covers the package and dashboard. Pydantic validates data at
  module and API boundaries. Ruff and pre-commit support local checks.
- **Reproducibility.** The dependency lock covers Linux and Windows. Run configs supply seeds,
  and the crack pipeline checks data and split digests against training. Recorded LLM replies
  are keyed by model, input, prompt and schema for offline re-scoring.
- **Evaluation discipline.** Test splits are frozen before model selection. Thresholds come
  from validation data and interval widths from calibration data. Results include leakage
  comparisons, exploratory runs and negative findings.

**AI-assisted development under review.** BauLens was built with AI coding agents. The
milestone pull requests document review rounds and follow-up changes, for example
[strength #9](https://github.com/Timerk/BauLens/pull/9) and
[cracks #10](https://github.com/Timerk/BauLens/pull/10).

## What this repository demonstrates

| Applied ML skill | Where to look |
| --- | --- |
| Tabular ML on lab measurements | Grouped validation, the leakage comparison and uncertainty estimates in [strength results](docs/results/strength.md) |
| Computer vision with transfer learning | Duplicate-aware splits, robustness tests and CPU inference in [crack results](docs/results/cracks.md) |
| Sensor time series | Time-ordered selection, causal decision rule and a negative result in [sensor results](docs/results/sensor.md) |
| Local LLM evaluation and guardrails | Structured Ollama outputs, corrective retries and replay in [report results](docs/results/report.md) |
| Retrieval over technical documents | BM25, dense and hybrid retrieval with bootstrap intervals, citation-checked answers and a frozen test split in [retrieval results](docs/results/retrieval.md) |
| Deployment and reproducibility | Verified model artefacts, typed API and the Compose demo in [architecture](docs/architecture.md) |

## Datasets and licences

BauLens uses the [UCI Concrete Compressive Strength](https://doi.org/10.24432/C5PK67) workbook
and [Concrete Crack Images for Classification](https://doi.org/10.17632/5y9wdsg2zt.2), both under
CC BY 4.0, the monthly metafiles of the [LUMO monitoring dataset](https://doi.org/10.25835/0027803)
under CC BY 3.0, and 37 German Wikipedia articles under CC BY-SA 3.0 or 4.0 (by edit date)
for the retrieval module. [DATA_LICENSES.md](DATA_LICENSES.md) and [NOTICE](NOTICE) credit
the sources, the redistributed test fixture and the dashboard example images. The full datasets are downloaded
separately. The code is under the [MIT licence](LICENSE).

The release bundles contain models trained on those datasets. The crack model starts from
torchvision's ImageNet-pretrained ResNet18 (BSD-3-Clause). Ollama downloads language model
weights separately. The [report results](docs/results/report.md#model-licences) record the
terms for the models used in the comparison.
