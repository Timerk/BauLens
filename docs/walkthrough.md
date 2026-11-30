# Walkthrough: the demo profile

This tour covers the Compose `demo` profile: the API and dashboard without a language model.
The steps were last checked on 2026-11-30 against a local `docker compose --profile demo` stack
with the published strength and crack generations mounted. The dashboard UI is German. The
labels below are quoted as they appear.

## Recorded walkthrough

[Video (MP4, 1:48, 3.8 MB)](https://github.com/Timerk/BauLens/releases/download/v0.1.0/baulens-walkthrough.mp4), attached to the
v0.1.0 release. It was recorded on 2026-11-30 from the `demo` profile with the published models
and sped up 1.6×, without audio. It shows, in order:

1. A strength prediction with its 90 % interval and SHAP contributions.
2. The "Breiter Riss" example image with the crack probability, the decision threshold and
   Grad-CAM.
3. A report with code-rendered findings, the template narrative, and the table of 13 checked facts.
4. The replayed gemma3:4b narrative for case PB-024, labelled "Aufgezeichnete Ausgabe – keine
   Live-Generierung" and "Replay · LLM experimentell". It is one of the two accepted narratives
   that held up in the hand review.

## 1. Start the stack

You need Docker with Compose v2 and the trained models in `./artifacts`. Install the published
[v0.1.0 models](https://github.com/Timerk/BauLens/releases/tag/v0.1.0) first, or train them
(see [Getting the trained models](../README.md#getting-the-trained-models)):

```sh
uv run --locked baulens models fetch --module all
docker compose --profile demo up --build    # or: make demo
```

The first build takes a few minutes, mostly for the API image (about 2 GB, including CPU
PyTorch for Grad-CAM). The dashboard waits until the API container reports healthy. Both ports
are bound to `127.0.0.1`. Set `BAULENS_API_PORT` or `BAULENS_DASHBOARD_PORT` if 8000 or 8501 is
taken.

- Dashboard: http://localhost:8501
- API documentation (OpenAPI): http://localhost:8000/api/v1/docs

Stop the stack with `docker compose --profile demo down`.

## 2. Health and models

The dashboard sidebar ("Systemstatus") shows one entry per component and the language-model
mode, "Sprachmodell: Demo (nur Replay)". The same information is available from the API:

```sh
curl -s http://localhost:8000/api/v1/health
```

```json
{"status": "ok", "version": "0.1.0", "llm_mode": "replay",
 "components": {
   "strength": {"ready": true, "detail": "loaded", "model_name": "Histogram GBM", "model_version": "9a6c8beadf10"},
   "cracks":   {"ready": true, "detail": "loaded (onnx)", "model_name": "resnet18", "model_version": "resnet18-20261126-93e814a"},
   "report":   {"ready": true, "detail": "template narrative by default; 28 recorded cases (167 replay records); live model gemma3:4b", ...}}}
```

A missing or tampered model does not stop the API. Its component reports `ready: false` with a
reason, its endpoints answer 503, and the other components keep working.

`GET /api/v1/models` returns the version, test metrics, interval method and training-domain
ranges of each model. The strength entry reports a test MAE of 3.83 MPa and an interval
half-width of 10.86 MPa. The crack entry reports the threshold 0.954 and the ONNX backend. The
dashboard shows the strength ranges under "Trainingsbereich des Modells".

## 3. Strength prediction with interval and SHAP

Open the **Betonrezeptur** tab, keep the example mix (380 kg/m³ cement, 95 kg/m³ slag, 185 kg/m³
water, 28 days) and click **Festigkeit prognostizieren**.

![Strength tab](figures/dashboard/strength.png)

- **Point estimate:** 51.2 MPa, labelled "Modellschätzung".
- **Interval:** 40.3 to 62.0 MPa, a 90 % split-conformal interval. The caption explains that the
  coverage holds on average over mixes like those in the training data, not for every single
  mix.
- **SHAP:** the five largest signed contributions in MPa (here water/binder ratio, age, total
  mass, water/cement ratio and water). The caption notes that they explain the model, not
  concrete technology.
- A mix outside the training range gets an explicit warning listing the affected inputs.

The same request through the API:

```sh
curl -s -X POST http://localhost:8000/api/v1/strength/predict -H 'content-type: application/json' \
  -d '{"cement":380,"blast_furnace_slag":95,"fly_ash":0,"water":185,"superplasticizer":4,"coarse_aggregate":1000,"fine_aggregate":760,"age_days":28}'
```

## 4. Crack image with Grad-CAM

Open the **Rissbild** tab. Pick one of the four example patches from the held-out test split
(CC BY 4.0, Özgenel 2019) or upload a JPEG or PNG of up to 10 MB, then click **Bild analysieren**.

![Crack tab](figures/dashboard/cracks.png)

- **Befund:** the label and P(crack). The bar marks the decision threshold of 0.954, which was
  chosen on validation data for maximum F1.
- **Grad-CAM:** the upright image as the model saw it, next to the overlay. At 128 px input the
  map has only 4 × 4 cells, so it shows roughly where the evidence is, not the crack outline.
- The caption states the limits: patch classification only, no crack width or depth.

Through the API, `gradcam=true` adds a preview and the overlay as base64 images:

```sh
curl -s -X POST "http://localhost:8000/api/v1/cracks/predict?gradcam=true" \
  -F "file=@apps/dashboard/examples/riss_06611.jpg;type=image/jpeg"
```

## 5. Report: code-rendered findings and the template narrative

Open the **Prüfbericht** tab. It takes the latest strength and crack results ("übernommen").
Keep **Vorlage (Standard, ohne Sprachmodell)** and click **Bericht erstellen**.

![Report with template narrative](figures/dashboard/report.png)

- The framed block **"Befunde · von Code aus den Eingaben"** holds the summary, the strength
  finding and the crack finding. Every number in it is rendered by code from the input. The
  marked values are also re-checked against the input; hovering shows the result and source.
- **Bewertung, Einschränkungen, Empfehlung** are the template text, marked "Vorlage". The
  header says "Vorlagenbericht", and the narrative check is reported as not needed.
- A code-inserted disclaimer closes the report: it is a draft that a qualified engineer must
  review, and it replaces neither standard testing nor an inspection on site.

The crack finding adds "liegt nahe an der Entscheidungsschwelle" only when P(crack) is within
a log-odds margin of the threshold (see the [report results](results/report.md#narrative-check)).
At P = 100 % against 95.4 %, as here, the note is omitted.

## 6. Replayed experimental narrative

Choose **Replay: aufgezeichneter LLM-Text (experimentell)**. Live generation is disabled in
this deployment, and replays exist only for the 28 recorded test cases. The dashboard therefore
offers a recorded case and model instead of your own results. Pick, for example, case `PB-013`
with `gemma3:4b`, then click **Bericht erstellen**.

![Report with replayed narrative](figures/dashboard/report_replay.png)

- The yellow badge **"Aufgezeichnete Ausgabe – keine Live-Generierung"** marks the replay above
  the report and again at the narrative ("Replay · LLM experimentell").
- The header gives the model, the recorded runtime and the check result: "LLM-Text geprüft und
  übernommen", "Prüfung des Narrativs: bestanden".
- The findings block is still code-rendered. Only the three narrative sections come from the
  model.

The check passing does not mean the text is right. This narrative says the classification
points to "eine erhöhte Anfälligkeit des Bauteils" ("increased susceptibility of the
element"), a finding phrased outside the check's lexicon. It is one of the labelled false
negatives in the [report results](results/report.md#labelled-sentences-false-positives-and-false-negatives),
and it is why the template narrative is the default.

In the API, the same request is `POST /api/v1/report` with `"source": "replay"` and
`"model": "gemma3:4b"`. The response sets `narrative_source: llm_experimental`,
`experimental: true` and `replayed: true` as separate fields. A request with `"source": "live"`
gets 403 in the demo profile. The [architecture page](architecture.md#report-flow) has the
whole flow, and the `live` profile with Ollama is described in the
[README](../README.md#docker-compose).
