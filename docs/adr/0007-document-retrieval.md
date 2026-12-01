# 0007 Local retrieval over German Wikipedia articles with citation-checked answers

Accepted on 2026-11-30.

## Context

A common industrial LLM application is question answering over technical documents: find
the passages that answer a question and let a model phrase an answer from them, with
sources. For construction materials this needs German text, has to run on a CPU-only laptop
(Ryzen 7 5700U, 15 GB RAM), and must not deliver answers that are not backed by the
retrieved text. The evaluation has to be reproducible in CI without network access to a
model, like the report module ([ADR 0004](0004-llm-pipeline.md)).

## Corpus

| Option | For | Against |
| --- | --- | --- |
| **German Wikipedia articles, pinned by revision** (chosen) | Clear licence (CC BY-SA 4.0, earlier edits CC BY-SA 3.0); German; the raw wikitext of a revision is immutable, so a SHA-256 pin is stable; covers concrete technology, binders, reinforcement, testing and damage; small (37 articles, 432,000 characters after cleaning) | Encyclopaedic, not normative or project text; uneven depth; editors can be wrong; share-alike applies to committed excerpts |
| Open-access German theses (university repositories) | Real research text | Checked records were CC BY-NC-ND (for example a Weimar salt-frost thesis) or had no stated licence; each licence would need checking per document; 150–300 page PDFs would dominate a 10–40 document corpus and need PDF extraction |
| Federal research reports and guidelines (BAW, BASt, DBV leaflets) | Close to practice | No open licence found for the concrete leaflets (DBV leaflets are sold, with copyright notices); licences of federal reports vary per document |
| DIN/EN standards | The actual reference texts | Copyrighted; excluded by the task |

Decision: 37 German Wikipedia articles on concrete and related building materials, each
pinned by revision ID and SHA-256 in [`configs/datasets.yaml`](../../configs/datasets.yaml),
downloaded at runtime with `baulens data download documents`, never committed. Attribution is
in [`DATA_LICENSES.md`](../../DATA_LICENSES.md) and [`NOTICE`](../../NOTICE).

## Pipeline

- **Cleaning:** `mwparserfromhell` parses the wikitext; references, templates, files,
  categories, comments, maths markup and the literature and link sections are removed,
  tables become one line per row, headings become section paths. It is the only new
  dependency, in the `retrieval` dependency group: installed by default and excluded from the
  API image with `--no-group retrieval`, so the API image does not grow.
- **Chunking:** paragraphs packed up to a character budget within a section, split at
  sentence ends (not after abbreviations such as "z. B." or "bzw."), short IDs
  `<document>#<n>` that small models can copy, and an index digest over versions, IDs and
  text hashes that keys every recording.
- **Retrieval:** BM25 (Okapi, own ~60 lines) over CISTEM-stemmed German tokens as the
  lexical baseline; dense retrieval with a local embedding model via Ollama `/api/embed`;
  hybrid as reciprocal rank fusion (k = 60), which has no weight to tune.
- **Answering:** a local 3–4 B model (Ollama, temperature 0, fixed seed) gets the top 5
  chunks of the frozen retriever and replies with `{beantwortbar, antwort, quellen}`. The
  JSON schema restricts `quellen` to the retrieved IDs.
- **Checker (fail closed):** every cited ID must be retrieved, at least one must be cited,
  every number (German format, reusing `baulens.report.numbers`) must equal a number in a
  cited chunk, and every number word, Roman numeral, date or standard reference must appear
  in a cited chunk. A failing draft gets one correction; if it fails again, the delivered
  output is a refusal. Refusals by the model are delivered as refusals.
- **Replay:** dense candidate lists are recorded per index digest, model and query; answers
  are recorded with the report module's `RecordingClient`/`ReplayClient` (key: model, input
  digest, prompt version, messages, schema). `--source replay` re-scores everything without
  Ollama; it still needs the downloaded corpus to rebuild chunks and BM25.

## Tools

| Option | Decision and reason |
| --- | --- |
| Ollama for embeddings and answers | Used: already the project's model server (ADR 0004); `/api/embed` batches inputs; models are swapped by tag |
| sentence-transformers | Not used: would add PyTorch-based model loading and a Hugging Face download path next to Ollama for the same models (bge-m3 runs in both); no accuracy gain expected for the same weights |
| LangChain (text splitters, retrievers, `langchain-ollama`) | Not used: the pipeline is a chunker, two rankers, a fusion and one structured chat call. LangChain would add `langchain-core` and its dependency tree for code that is shorter written out, would hide the raw requests that the replay keys depend on, and has no fail-closed citation checker; the checker and replay would be ours anyway |
| llama.cpp server directly | Not used: Ollama wraps llama.cpp with the same grammar-constrained JSON decoding; a direct server would mean managing GGUF files and chat templates by hand. One new `LLMClient` and `Embedder` would switch to it |
| vLLM | Not used: vLLM targets batched, high-throughput serving on GPUs, with CPU support mainly for Linux and Apple Silicon. This project runs on a Windows x86 laptop, where Ollama installs natively, serves the same quantised models one request at a time and is already the report module's server; vLLM would add WSL or a container without a benefit for this workload |
| Vector database (FAISS, Chroma, Qdrant) | Not used: about 1,000 chunks fit in a NumPy matrix; exact cosine search takes milliseconds |
| BM25 library (`rank-bm25`) | Not used: the scoring is a few lines; owning it keeps tokenisation and stemming explicit |

## Evaluation protocol

- 60 hand-written German questions (50 answerable with verbatim gold quotes, 10
  unanswerable), written from the cleaned documents before any retrieval run, and committed
  before tuning. A chunk is relevant if it contains a gold quote, so the gold set does not
  depend on the chunk size.
- Stratified split (seed 42): 18 dev, 42 test. The SHA-256 of the test questions is pinned in
  [`configs/retrieval.yaml`](../../configs/retrieval.yaml); the CLI refuses to run and a test
  fails if they change.
- Tuning on dev only: chunk size (600 or 1,200 characters), embedding model (`bge-m3`,
  `qwen3-embedding:0.6b`), retrieval method for answering, and the answer prompt. The test
  split was scored once with the frozen choices.
- Retrieval: recall@k (k = 1, 3, 5, 10) and MRR with 95 % percentile bootstrap intervals over
  questions and paired bootstrap differences between methods.
- Answers: delivered-answer rate on answerable questions, the share that cites a gold chunk,
  refusal and rejection counts, abstention on unanswerable questions (Wilson intervals), first-
  draft check pass rate, violation counts, and a hand review of the delivered answers.

## Consequences

- The corpus is reproducible and openly licensed, but it is encyclopaedic text. Results say
  how well a small local stack finds and quotes passages in such text, not how it would do
  on standards, test reports or project documents.
- The checker guarantees only what it checks: cited IDs, and numbers and numerals that occur
  in a cited chunk. It cannot tell whether a copied number answers the question or whether the
  prose is true; the hand review measures that on a sample.
- No API or dashboard integration in this milestone (see the results page); the CLI covers
  `check`, `evaluate`, `answer` and `ask`.
- The checker is versioned. v1 produced the recorded replies and the published results and is
  pinned in the config. v2, written after the review of those results, is reported only as a
  re-check of the recorded replies, because switching it into the loop would request
  corrections that were never recorded.
- Any change to the cleaner, chunker, prompt, question text or models invalidates the
  matching recordings; `--source live` re-records them.
