# 0004 Hand-written LLM pipeline on httpx with a numeric faithfulness gate

Accepted on 2026-11-26.

## Context

The report module drafts German inspection reports from the strength and crack predictions
(`InspectionInput`). An inspection report that states a wrong number is worse than no report,
so the pipeline must guarantee that every number in a delivered draft comes from the input.
It has to run on a CPU-only laptop with small local models, be testable in CI without network
access or a running model, and be replayable in the public demo without a model server.

The pipeline needs only four things: one chat call with a JSON schema, validation of the
reply, a corrective second call, and recording of replies. There is no retrieval, no tool
use and no agent loop.

## Options

| Option | For | Against |
| --- | --- | --- |
| **Hand-written pipeline on `httpx`** (chosen) | About 150 lines for the client; full control over the request (`format`, `seed`, `num_ctx`, `keep_alive`) and over timing counters; `httpx.MockTransport` makes HTTP handling testable; no new dependency | We maintain the retry and replay logic ourselves |
| LangChain (`langchain-ollama`) | Prompt templates, output parsers and retry helpers ready-made; familiar to many readers | Large dependency tree and frequent API changes for a two-call pipeline; abstractions hide the raw request and Ollama's `eval_count`/`eval_duration`; structured-output and retry helpers would still need our own faithfulness check; not in the lockfile |
| Ollama Python client (`ollama`) | Official, thin, typed | Adds a dependency for what one `POST /api/chat` does; testing still needs a transport mock; no benefit for replay |
| llama.cpp server (OpenAI-compatible API) | Fewer layers, GBNF grammars, very good CPU performance | Model management (GGUF downloads, chat templates) by hand; Ollama already wraps llama.cpp with the same grammar-constrained decoding |
| vLLM | High throughput, batching, production serving | Needs a CUDA or ROCm GPU; this machine has neither; overkill for 28 cases |

## Decision

- **Serving:** Ollama (v0.40) on the developer machine. Models are addressed by tag
  (`qwen2.5:3b`, `llama3.2:3b`, `gemma3:4b`), so swapping models is configuration.
- **Client:** a `LLMClient` protocol (`generate(messages, schema, options) -> LLMResponse`) with
  three implementations: `OllamaClient` (httpx, `/api/chat`, structured outputs via `format`),
  `FakeClient` (scripted replies for tests, including deliberately unfaithful ones) and
  `ReplayClient` (recorded replies keyed by the SHA-256 of model, full input digest, prompt
  version, messages and schema).
- **Decoding:** temperature 0 and a fixed seed for every model, and a per-case JSON schema that
  contains exactly the report sections the case needs.
- **Facts:** one module renders every input number once, in German format and with enough
  precision (no cap) to keep the decisions the input encodes (a crack probability of
  0.4999999999 against a threshold of 0.5 renders as 49,99999999 % against 50 %).
- **Default without a language model.** The evaluation measured that 3–4 B local models do not
  yet write acceptable narratives (9 of 11 accepted ones had problems on review), so the delivered
  report defaults to code findings plus the template narrative. The LLM narrative below is an
  explicit opt-in (`narrative_source: llm`), labelled experimental; `report compare` evaluates it.
- **Narrative delivery** (final shape, decided after four review rounds of PR #11). Code renders
  every finding: numbers, units, intervals, the threshold comparison, the crack decision, the
  training-domain statement, identifiers and dates. The model writes only three short narrative
  fields (assessment, limitations, recommendations) with the facts as context. The narrative is
  checked fail closed: Unicode typography is normalised, then any numeral (including numeric
  compounds), any brace and any restated finding or comparison is a violation. A violation
  gets one corrective retry; then the template narrative is delivered. The delivered report is
  always code findings plus either the checked model narrative or the template narrative, and
  it says which.
- **Free text as an experimental baseline, not a delivery mode.** The model writes numbers and a
  best-effort checker verifies form, unit and role. Its known false negatives are strict
  `xfail` tests and listed in the results.
- **Slot mode: evaluated and removed.** Letting the model place code-rendered quantities kept
  admitting correct values in wrong places (signs before slots, intervals as contributions,
  swapped probability and threshold, identifiers as quantities), and with strict placement
  rules the small models were accepted in only 4–7 % of cases.
- **Gate:** schema validation with one bounded retry (every decoder failure counts); the mode's
  check; one corrective retry; otherwise the template text. Every outcome (rejected, invalid,
  service error, replay miss) is recorded in `ReportResult`.
- **Disclaimer:** inserted by code, never generated.

## Consequences

- The pipeline has no dependency beyond the locked stack (`httpx`, `pydantic`, `pyyaml`,
  `psutil`), and CI tests the whole generate → check → reject path offline.
- Replays make the public demo (#5) deterministic and free of model hosting, but any change to
  the prompt template, the fact rendering or the case inputs invalidates recorded replies;
  `baulens report compare` re-records them.
- Why narrative: four review rounds showed that any design in which the model writes or
  positions numbers is an open-ended attack surface for a pattern-based checker. In narrative
  mode the numbers in a delivered report are rendered by code only. The default report
  contains no model-written text; for the experimental LLM narrative the no-numbers and
  no-findings check is best effort with documented limits, and whether its prose is true is
  not verified. The check fails closed on what it knows (a finite lexicon and number
  vocabulary), at the cost of rejecting some harmless phrasing.
  [ADR 0008](0008-narrative-claim-check.md) adds checker v5 for new live narratives: a
  rule-based ban of crack-decision, training-domain and interval claims, whose facts code
  states.
- The safety property is the code-rendered findings plus the gate, not the model: a model that
  ignores the rules produces template narratives, never delivered numbers of its own.
- Moving to another server (llama.cpp server, vLLM on a GPU machine, a hosted API) means one
  new `LLMClient` implementation; prompt, checker, replays and metrics stay unchanged.
