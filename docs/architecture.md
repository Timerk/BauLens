# Architecture

BauLens has three analysis modules behind one HTTP API and a dashboard that only talks to
that API. Shared Pydantic contracts in [`src/baulens/schemas.py`](../src/baulens/schemas.py)
are the only interface between the modules.

```mermaid
flowchart LR
    user([Browser]) --> dash

    subgraph compose [Docker Compose]
        dash["dashboard<br/>Streamlit, apps/dashboard"]
        subgraph apiproc [api: FastAPI, src/baulens/api]
            routes["/api/v1 routes<br/>upload validation, request ids"]
            strength["StrengthService<br/>HistGBM + conformal interval + SHAP"]
            cracks["CrackService<br/>ResNet-18 via ONNX Runtime<br/>Grad-CAM via PyTorch"]
            report["ReportService adapter<br/>→ baulens.report"]
        end
        ollama[("ollama<br/>local LLM")]
    end

    dash -- "HTTP JSON / multipart" --> routes
    routes --> strength
    routes --> cracks
    routes --> report
    report -- "live" --> ollama
    report -- "replay" --> replays[/"data/report_replays/*.jsonl"/]

    artifacts[/"./artifacts (read-only mount)<br/>strength/model, cracks/model"/] --> strength
    artifacts --> cracks
```

- **Artifacts.** Each model directory holds immutable generations behind a `current.json`
  pointer ([`src/baulens/artifacts.py`](../src/baulens/artifacts.py)). The API resolves the
  pointer once at startup and verifies every file against the generation manifest. Weights
  are not in git: `baulens models fetch` installs the published release, or `make strength`
  and `make cracks` train them.
- **Startup.** Models load once in the FastAPI lifespan. A missing or tampered model makes
  only its component unavailable: the matching endpoints answer 503 and `GET /health`
  reports the reason and the versions of everything that did load.
- **Requests.** Inference runs in the threadpool. Each request gets an `X-Request-ID` that
  appears in the response, in error bodies and in the JSON access log (method, path,
  status, duration; no bodies or file names).
- **Dashboard.** Streamlit reads `BAULENS_API_URL` and calls the API with `httpx`. It does
  not import model code, so its image contains no PyTorch.
- **Retrieval.** The document retrieval module ([ADR 0007](adr/0007-document-retrieval.md))
  runs from the CLI only (`baulens retrieval`); the API and dashboard do not serve it.
- **Modes.** `BAULENS_LLM_MODE=live` lets the API call Ollama. `replay`, used by the
  Compose `demo` profile, refuses live requests with 403; reports then use the template
  narrative, or a recorded experimental narrative for the recorded test cases.

## Endpoints

| Method and path | Body | Response |
| --- | --- | --- |
| `GET /api/v1/health` | – | readiness and model version per component, LLM mode |
| `GET /api/v1/models` | – | versions, test metrics, training-domain ranges |
| `POST /api/v1/strength/predict` | `ConcreteMix` | `StrengthPrediction` |
| `POST /api/v1/cracks/predict?gradcam=true` | multipart `file` (JPEG/PNG ≤ 10 MB) | `CrackPrediction`, `ImageMetadata`; with `gradcam=true` an upright preview and a Grad-CAM overlay of the same size |
| `POST /api/v1/report` | `InspectionInput`, `source` (`template` default, or `live`/`replay` for the experimental LLM narrative), optional `model` | sections with their origin (code / template / LLM), labels, checks of the delivered text, rejected-candidate violations |
| `GET /api/v1/report/cases` | – | recorded test cases that `replay` can serve, with their models (default model first) |

The interactive OpenAPI documentation is served at `/api/v1/docs`.

Uploaded images must be JPEG or PNG, and the declared type must match the content. The pixel
count is checked from the header before any decoding. Images reach the model as upright
8-bit RGB: 16-bit greyscale is scaled linearly to 8 bit, transparency (alpha or a palette
transparency entry) is composited on white, and other modes are rejected with 415. The full
contract is in [`uploads.py`](../src/baulens/api/uploads.py). Error responses never contain
artifact paths or exception text; the cause is logged server-side under the request id.

## Report flow

[`report_service.py`](../src/baulens/api/report_service.py) adapts
[`baulens.report`](../src/baulens/report/) (design and evaluation in
[ADR 0004](adr/0004-llm-pipeline.md) and [report results](results/report.md)). Code renders
every finding (numbers, comparisons, decisions); only the short narrative (assessment,
limitations, recommendation) can come from a model, and only on explicit request:

| `source` | Narrative | Model call | Label in the response and dashboard |
| --- | --- | --- | --- |
| `template` (default) | template text | none | `narrative_source=template` |
| `live` | experimental, checked for numbers and findings; template if it fails, errs or runs out of time | Ollama with `BAULENS_LLM_MODEL` (default `gemma3:4b`); one slot (429 when busy); 503 until the model is pulled; every call, retries included, gets only the remaining `live_deadline_s` (240 s) budget as a wall-clock limit, and late replies are discarded | `llm_experimental` if delivered |
| `replay` | recorded experimental narrative of a recorded case; template if it failed or no recording exists | none (fresh replay client per request) | `llm_experimental` and `replayed`, "Aufgezeichnete Ausgabe – keine Live-Generierung" |

The report module's free-text mode is evaluation-only and cannot be requested through the
API. `note` is a fixed message per outcome: upstream errors (for example an Ollama error
body) are logged server-side and never returned. Checks in the response are recomputed on the delivered text; violations of a rejected
model narrative are returned separately and refer to that candidate's text.

```mermaid
sequenceDiagram
    actor U as User
    participant D as Dashboard
    participant A as API
    participant R as ReportService
    participant L as Ollama or replay file

    U->>D: run strength and crack analyses
    D->>A: POST /strength/predict, POST /cracks/predict
    A-->>D: StrengthPrediction, CrackPrediction + ImageMetadata
    U->>D: choose source, "Bericht erstellen"
    D->>A: POST /report {case: InspectionInput, source}
    alt source = live and BAULENS_LLM_MODE = replay
        A-->>D: 403 live generation disabled
    else
        A->>R: generate(request) in threadpool
        R->>R: render findings from the input (code)
        opt source = live or replay
            R->>L: narrative request (narrative mode)
            L-->>R: JSON narrative
            R->>R: check: no numbers, no restated findings
            Note over R: a narrative that fails is never delivered;<br/>the template narrative is used instead
        end
        R-->>A: ReportResponse (sections with origin, labels, checks)
        A-->>D: 200 ReportResponse
        D-->>U: findings block, narrative with source badge,<br/>replays labelled "Aufgezeichnete Ausgabe"
    end
```

Replays are keyed by the full input, so `replay` only serves the recorded cases listed by
`GET /report/cases`; the dashboard offers those instead of the user's own results.

See [ADR 0005](adr/0005-api-and-dashboard.md) for the reasons behind these choices.
