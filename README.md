# BauLens

[![CI](https://github.com/Timerk/BauLens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Timerk/BauLens/actions/workflows/ci.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

Machine-learning support for construction-material inspection, built as a portfolio project:

- **Strength:** concrete compressive-strength prediction from a mix design, with a prediction
  interval and SHAP attributions.
- **Cracks:** crack / no-crack classification of concrete surface patches, with Grad-CAM and
  ONNX inference.
- **Report:** German inspection-report drafts whose numbers and findings are rendered by code.
  A local LLM narrative is an evaluated, gated, experimental opt-in.

Everything runs on a CPU, behind one FastAPI service and a Streamlit dashboard, shipped with
Docker Compose.

**Demo:** a [1:28 recorded walkthrough](https://github.com/Timerk/BauLens/releases/download/v0.1.0/baulens-walkthrough.mp4)
of the dashboard ([step by step](docs/walkthrough.md)). The trained models are on the
[v0.1.0 release](https://github.com/Timerk/BauLens/releases/tag/v0.1.0).

## Why

Material testing produces decisions with consequences, often from small, heterogeneous datasets.
A model is only useful there if it states how uncertain it is, is evaluated so that it cannot
learn the test set by heart, and never puts an unverified number into a report. BauLens is an
attempt to do that end to end on public data, and to report where it falls short.

## Architecture

```mermaid
flowchart LR
    subgraph data [Public data, SHA-256 verified]
        uci[/"UCI concrete workbook<br/>CC BY 4.0"/]
        crk[/"Özgenel crack patches<br/>CC BY 4.0"/]
        cases[/"28 synthetic report cases<br/>+ recorded LLM replies"/]
    end

    subgraph modules [src/baulens]
        strength["strength<br/>HistGBM, conformal interval, SHAP"]
        cracks["cracks<br/>ResNet18, Grad-CAM, ONNX"]
        report["report<br/>code-rendered findings,<br/>checked narrative"]
    end

    schemas{{"schemas.py<br/>shared Pydantic contracts"}}
    gens[("artifacts/*/model<br/>immutable generations<br/>+ SHA-256 manifests")]

    uci --> strength
    crk --> cracks
    strength --> gens
    cracks --> gens
    strength --- schemas
    cracks --- schemas
    report --- schemas

    gens --> api["FastAPI /api/v1"]
    schemas --> api
    api --> dash["Streamlit dashboard<br/>HTTP only, no model code"]
    report --> api
    report -- "live profile" --> ollama[("Ollama<br/>gemma3:4b")]
    report -- "demo profile: replay" --> cases
```

The modules only talk through the shared schemas. The API loads each model once, verifies its
files against the generation manifest, and reports a missing or tampered model as an unavailable
component instead of failing. Details: [docs/architecture.md](docs/architecture.md) and the
[ADRs](docs/adr/).

## Results at a glance

All numbers are copied from the result pages, which also give the protocol and the caveats.

### Strength: [docs/results/strength.md](docs/results/strength.md)

Histogram gradient boosting on raw plus engineered features (`9a6c8beadf10`), evaluated on
**86 exact ingredient tuples that never appear in fitting** (188 measurements).

| Metric | Result |
| --- | --- |
| Test MAE | **3.83 MPa**, 95 % stratified mix-bootstrap CI [3.05, 4.61] |
| Test RMSE / R² | 5.17 MPa [4.12, 6.12] / 0.895 [0.868, 0.922] |
| Split-conformal interval, nominal 90 % joint per mix | covered 180/188 measurements (95.7 %) and every measurement of 80/86 mixes (93.0 %); mean width 21.71 MPa |
| Grouped vs. random-row CV MAE, fold mean ± SD (same model, seeds, grid) | 4.30 ± 0.64 vs. 3.22 ± 0.34 MPa: random rows look **1.09 MPa better**, because 74.9 % of their validation rows share a mix design with a fitting row |
| Weakest slices | 60+ MPa: 7.24 MPa MAE, underpredicted (11 measurements, 4 mixes); ages 1–7 d: 4.59 MPa MAE, 91.1 % coverage |

Exchangeability between calibration and the outcome-stratified test split is assumed, not
established, so the coverage figures are empirical results, not a guarantee.

### Cracks: [docs/results/cracks.md](docs/results/cracks.md)

ResNet18 at 128 px (M3, laptop CPU) is the **published default**. On 6,000 held-out patches,
split so that the 12,920 images (32 %) in duplicate groups never cross partitions:

| Metric | M3 ResNet18, 128 px (default) |
| --- | --- |
| Test F1 | **0.9990**, 95 % duplicate-group CI [0.9982, 0.9997]; 6 errors (2 FP, 4 FN) |
| Robustness, 2,000-patch probe | recall 0.841 at contrast × 0.3, 0.969 at brightness × 1.5; precision stays at 1.000 except at JPEG quality 10 (0.999) |
| CPU latency, batch 1, median | ONNX Runtime 6.3 ms vs. PyTorch 20.0 ms (Ryzen 7 5700U, shared load) |

Full-resolution models trained later on an RX 6800 are **exploratory**: each was evaluated once
on the same test split, the clean F1 intervals overlap, and no default was changed.

| Exploratory, 224 px | Test F1 [95 % CI] | Recall at contrast × 0.3 | ORT batch 1 (Ryzen 7 9800X3D) |
| --- | --- | --- | --- |
| ResNet18 | 0.9990 [0.9979, 0.9998] | 0.703 | 4.10 ms |
| EfficientNet-B0 | 0.9993 [0.9987, 0.9998] | 0.928 | 1.89 ms |

Near-ceiling scores here reflect one homogeneous dataset whose test patches share source photos
with training; they are not evidence of field readiness.

### Report: [docs/results/report.md](docs/results/report.md)

Code renders every number, comparison and decision. Only three narrative fields can come from
a model; they must contain no numerals and no restated findings, get one corrective retry, and
are otherwise replaced by the template narrative. On 28 synthetic cases (CPU, Ollama 0.40.18):

| Narrative source | Accepted after retry |
| --- | --- |
| qwen2.5:3b | 0 % (0 of 28) |
| llama3.2:3b | 29 % (8 of 28) |
| gemma3:4b | 11 % (3 of 28) |
| template (no LLM) | 100 % |

A hand review found only 2 of the 11 accepted narratives free of problems. On hand-labelled
sentences the narrative check still flags 4 of 9 correct sentences and passes 4 of 14 wrong ones.
**So the default report uses the template narrative**; the LLM narrative is an experimental,
labelled opt-in. With 28 cases, even zero detections are compatible with a true rate of up to
about 10 %. A slot mode, where the model placed code-rendered values, was accepted in only
4–7 % of cases and was removed.

<details>
<summary><b>Key figures</b></summary>

| | |
| --- | --- |
| ![Residuals versus prediction on held-out tuples](docs/figures/strength/residuals.png) | ![Grad-CAM on random true positives and negatives](docs/figures/cracks/gradcam_examples.png) |
| Strength: residuals on unseen tuples | Cracks: Grad-CAM on test patches (4 × 4 maps at 128 px) |
| ![Corruption probe](docs/figures/cracks/robustness.png) | ![Checker results and latency per model](docs/figures/report/model_comparison.png) |
| Cracks: synthetic corruption probe | Report: checker results and latency per model |

</details>

### Model cards

- [Strength model card](docs/model_cards/strength.md): intended use, data, evaluation,
  integration.
- [Crack model card](docs/model_cards/cracks.md): intended use, out-of-scope uses, the
  exploratory comparison, safety notes.

## Limitations

- **Public benchmark data only.** The concrete workbook (Yeh, 1998) has no lab, batch, cement
  type or curing information. The crack images come from one campus with similar cameras and
  lighting. Neither module has been tested on external or site data.
- **Optimistic test scores remain possible.** Grouping removes exact strength formulations and
  duplicate crack patches. Rounded variants of a mix and different patches of the same photo
  can still span partitions.
- **Uncertainty is empirical.** The strength interval assumes exchangeability that the split
  does not establish. It is not a characteristic strength and not a design value. Crack CIs do
  not capture source-photo dependence, and only one seed was trained per crack model.
- **Narrow outputs.** The crack model is patch-level triage. It does not localise beyond a
  coarse Grad-CAM map and measures no crack width, length or cause. Its F1-optimal threshold
  is not a screening threshold.
- **The narrative check is a finite German lexicon.** It is best effort, and the truth of the
  prose is not verified. In the recorded run, three restated findings passed through synonyms.
  The free-text mode is an evaluation baseline with known false negatives and cannot be
  requested through the API.
- **Hardware.** The LLM evaluation ran with 3–4 B models on a laptop CPU. A GPU re-run with
  larger models is planned in #16.

None of the outputs replace standard specimen testing (e.g. EN 12390-3), a visual inspection,
or review by a qualified engineer. The dashboard and every report say so.

## How to run

### Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the checkout:

```sh
uv sync --locked          # Python 3.12, CPU builds of PyTorch on Linux and Windows
uv run --locked baulens --help
```

### Getting the trained models

The trained models are published as assets of the [v0.1.0 release](https://github.com/Timerk/BauLens/releases/tag/v0.1.0),
not committed to git. Install both into `artifacts/`:

```sh
uv run --locked baulens models fetch --module all
```

`fetch` downloads the ZIPs listed in the committed [`configs/models.yaml`](configs/models.yaml)
and checks each archive's SHA-256 and generation ID against that manifest. It then verifies
every file of the generation before atomically switching `artifacts/<module>/model/current.json`.
`--module strength` or `--module cracks` installs one model, and `--from <zip>` installs a
downloaded asset offline with the same checks. The strength bundle contains a joblib (pickle)
file, which can execute code when loaded, so only install bundles that verify against the
manifest or that you packed yourself (`--trust-local-bundle`, see [CONTRIBUTING.md](CONTRIBUTING.md#model-releases)).

To train the models yourself instead, run the pipeline below. Without models the API still
starts and reports the missing components in `/health` and the dashboard.

### Pipeline

| Make target | Without Make | Notes |
| --- | --- | --- |
| `make data` | `uv run --locked baulens data download all` | verifies archive SHA-256 digests from [`configs/datasets.yaml`](configs/datasets.yaml) |
| `make strength` | `baulens strength train`, `baulens strength evaluate` | about 20 min on a laptop CPU |
| `make cracks` | `baulens cracks train`, `evaluate`, `export`, `benchmark` | about 45 min on a laptop CPU; the split is built on first use |
| `make report` | `baulens report compare` | re-runs the LLM comparison; needs Ollama |
| `make api` | `baulens api serve` | http://localhost:8000/api/v1/docs |
| `make dashboard` | `cd apps/dashboard && uv run --locked streamlit run app.py` | http://localhost:8501 |

`uv run --locked baulens report generate --input case.json` writes a single report (template
narrative by default). The [report results](docs/results/report.md#reproduce) list the other
`report` commands.

<details>
<summary>Downloading the datasets manually</summary>

The cracks archive needs a RAR-capable tar. Windows 11 includes one in System32; on Debian or
Ubuntu install `libarchive-tools` for `bsdtar`. If automatic download or extraction fails:

1. Download the `.rar` from the [Mendeley dataset page](https://data.mendeley.com/datasets/5y9wdsg2zt/2)
   and save it as `data/raw/cracks.rar`. For concrete, save the [UCI ZIP](https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip)
   as `data/raw/concrete.zip`.
2. Rerun `uv run --locked baulens data download cracks` or `... concrete`. The downloader checks
   a manually supplied archive before extraction.
3. If you extract the RAR with another tool such as 7-Zip, first compare its SHA-256
   (`Get-FileHash data/raw/cracks.rar -Algorithm SHA256` or `sha256sum data/raw/cracks.rar`)
   with the manifest. Extract into `data/raw/cracks/` so that it directly contains `Positive/`
   and `Negative/`, then rerun the downloader to validate the archive and image counts.

</details>

### Docker Compose

```sh
make demo                                  # = docker compose --profile demo up --build
docker compose --profile live up --build   # adds Ollama for the experimental LLM narrative
```

- **`demo`** runs the API and dashboard without a language model (`BAULENS_LLM_MODE=replay`).
  Reports use the template narrative. Recorded experimental narratives can be replayed for the 28
  recorded cases and are labelled "Aufgezeichnete Ausgabe – keine Live-Generierung". Live
  generation is refused with 403.
- **`live`** adds Ollama and a one-shot pull of `BAULENS_LLM_MODEL` (default `gemma3:4b`) into a
  named volume. Live requests get 503 until the pull has finished.

Both profiles need the models in `./artifacts` (run `uv run --locked baulens models fetch`
first, or train them). They are mounted read-only, and both ports are bound to `127.0.0.1`.
Images use a glibc base (`python:3.12-slim-bookworm`), because ONNX Runtime and the CPU PyTorch
wheels have no musl builds. [docs/walkthrough.md](docs/walkthrough.md), with a
[recorded video](https://github.com/Timerk/BauLens/releases/download/v0.1.0/baulens-walkthrough.mp4), is a step-by-step tour
of the demo.

### Tests and checks

```sh
make all     # ruff check, ruff format --check, mypy (strict), pytest -m "not slow" --cov, pytest -m smoke
```

The tests use local fixtures, synthetic images and mocked HTTP. They need no GPU, no Ollama and
no downloaded data.

## Engineering practices

- **CI and branch protection.** Every change goes through a pull request to `main`. `lint`,
  `typecheck`, `test`, `smoke`, `docker (api)` and `docker (dashboard)` are required checks.
  The two `docker` jobs build both images with Buildx on every PR. History is linear (squash
  merges only), and the rules also apply to admins.
  Actions are pinned by commit SHA, checkouts do not persist credentials, and the workflow
  token is read-only.
- **Typed code.** Strict mypy for the package and the dashboard. Pydantic contracts sit between
  the modules and at the API boundary. Ruff handles linting and formatting, and pre-commit hooks
  are available.
- **Reproducibility.** `uv.lock` is resolved for Linux and Windows. Seeds come from the run
  configs. Dataset archives are verified by SHA-256, and crack commands refuse to run when the
  data or split checksums differ from training. Models are published as immutable generations
  with SHA-256 manifests behind an atomically switched `current.json` pointer. LLM replies are
  recorded and keyed by a hash of model, input, prompt and schema, so the report evaluation can
  be re-scored offline.
- **Evaluation discipline.** Test splits are frozen before model selection. Thresholds and
  intervals are chosen on validation or calibration data only. Leakage comparisons are reported,
  and so are negative results (slot mode, LLM acceptance rates).
- **Licensing and attribution.** Code is MIT. Both datasets are CC BY 4.0 and cited in
  [DATA_LICENSES.md](DATA_LICENSES.md) and [NOTICE](NOTICE). Raw data are not redistributed.
  The trained weights are published as release assets. They were trained on those two CC BY 4.0
  datasets, and the crack model is fine-tuned from torchvision's ImageNet-pretrained ResNet18
  (BSD-3-Clause). The strength bundle is a joblib (pickle) file that `models fetch` verifies
  against the committed manifest before installing it. No LLM weights are redistributed, and
  the terms of the LLMs used are summarised in the
  [report results](docs/results/report.md#model-licences).
- **AI-assisted development under review.** The implementation was written by AI coding agents
  working under an orchestrating agent, one issue and feature branch per milestone. Every pull
  request went through review rounds before its squash merge. The review findings and the
  replies to them are visible on the [pull requests](https://github.com/Timerk/BauLens/pulls?q=is%3Apr).
  Design decisions are recorded in the [ADRs](docs/adr/).

## What this repository demonstrates

| Typical requirement of an applied ML / data-science role in construction research | Where to look |
| --- | --- |
| Classical ML on small tabular lab data, with honest uncertainty | Grouped nested CV, leakage comparison, split-conformal intervals, bootstrap CIs, error slices: [strength results](docs/results/strength.md), [ADR 0003](docs/adr/0003-strength-evaluation-protocol.md) |
| Domain-informed features and explainability | Water/cement and water/binder ratios, SHAP and permutation importance checked against expected directions |
| Computer vision with transfer learning | ResNet18 and EfficientNet-B0 fine-tuning, duplicate-aware splitting, calibration, corruption probe, Grad-CAM: [crack results](docs/results/cracks.md) |
| Local LLMs with guardrails | Ollama, structured outputs, fail-closed numeral and findings check, corrective retry, replay, measured acceptance rates: [report results](docs/results/report.md), [ADR 0004](docs/adr/0004-llm-pipeline.md) |
| MLOps and reproducibility | Locked environment, seeds, checksummed data and artifacts, immutable model generations, ONNX export with parity checks, CPU benchmarks, ROCm training notes ([GPU guide](docs/gpu.md)) |
| APIs and dashboards | FastAPI with upload validation, request ids, graceful degradation; Streamlit dashboard that uses only the API: [architecture](docs/architecture.md), [ADR 0005](docs/adr/0005-api-and-dashboard.md) |
| Containerisation | Multi-stage, non-root, read-only Docker images; Compose profiles with and without an LLM |
| Scientific honesty | Results pages that lead with limitations, exploratory runs kept apart from the default, documented negative results, model cards |

## Repository layout

```text
src/baulens/       strength, cracks, report, api, shared schemas, artifacts, CLI
apps/dashboard/    Streamlit dashboard (German UI)
configs/           YAML run configs; configs/smoke/ for the offline smoke tests
data/              report cases and recorded LLM replies (raw datasets are downloaded to data/raw/)
docker/            API and dashboard Dockerfiles
docs/              results, model cards, ADRs, architecture, walkthrough, figures
tests/             unit, smoke and API tests
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for branch, commit and pipeline conventions.

## Datasets and licences

BauLens uses the [UCI Concrete Compressive Strength](https://doi.org/10.24432/C5PK67) workbook
and [Concrete Crack Images for Classification](https://doi.org/10.17632/5y9wdsg2zt.2), both under
CC BY 4.0. Citations, the redistributed test fixture and the dashboard example images are listed
in [DATA_LICENSES.md](DATA_LICENSES.md) and [NOTICE](NOTICE). The code is under the
[MIT licence](LICENSE).

Author: Tim Berk (B.Sc. Applied Computer Science, Jena).
