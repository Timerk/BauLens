# Retrieval over technical documents: results

BauLens finds passages in 37 German Wikipedia articles on building materials and lets a
small local model answer from them, citing chunk IDs. A fail-closed checker delivers an
answer only if every cited ID was retrieved and every number in the answer appears in a cited
chunk; everything else is delivered as a refusal. The architecture decision is in
[ADR 0007](../adr/0007-document-retrieval.md).

## Protocol

| | |
| --- | --- |
| Corpus | 37 German Wikipedia articles (concrete, cement, binders, reinforcement, special concretes, masonry, testing, damage), raw wikitext pinned by revision ID and SHA-256 in [`configs/datasets.yaml`](../../configs/datasets.yaml); 432,000 characters after cleaning; licence CC BY-SA 4.0 ([attribution](../../DATA_LICENSES.md)) |
| Questions | 60 German questions in [`data/retrieval/questions.yaml`](../../data/retrieval/questions.yaml), written from the cleaned documents before any retrieval run: 50 answerable, each with one or two verbatim gold quotes, and 10 unanswerable (plausible for the domain, absence checked by searching the corpus; several are near misses, for example the number of cement *works* is in the corpus but the number of sand-lime brick works is not) |
| Split | Stratified by answerability, seed 42: dev 18 (15 + 3), test 42 (35 + 7). The test portion is frozen: its SHA-256 is pinned in [`configs/retrieval.yaml`](../../configs/retrieval.yaml), and both the CLI and a test refuse a changed test set |
| Relevance | A chunk is relevant if it contains a gold quote (whitespace-normalised). Five questions accept either of two passages (the same fact in two articles); one (q26) needs two passages and counts as found if either is retrieved |
| Retrieval | BM25 (k1 1.5, b 0.75) over CISTEM-stemmed tokens; dense cosine search with `bge-m3` or `qwen3-embedding:0.6b` via Ollama; hybrid = reciprocal rank fusion of the BM25 and dense top 50 (k = 60) |
| Metrics | recall@k = share of answerable questions with a gold chunk in the top k; MRR over the top 20; 95 % percentile bootstrap intervals over questions (2,000 resamples, seed 42) and paired bootstrap differences |
| Tuning | On dev only: chunk size (600 or 1,200 characters), embedding model, method for answering and the answer prompt. The test split was scored once, with the frozen choices; the unselected embedding model is reported on test for information |
| Answering | Top 5 chunks of the frozen retriever; `gemma3:4b` (default), `qwen2.5:3b`, `llama3.2:3b` (Q4_K_M, Ollama 0.40.19); temperature 0, seed 42, `num_ctx` 4096, `num_predict` 512; JSON schema `{beantwortbar, antwort, quellen}` with `quellen` restricted to the retrieved IDs; one schema retry, one correction after a failed check, then a refusal |
| Checker | [`checker.py`](../../src/baulens/retrieval/checker.py): at least one citation, every cited ID retrieved, every number (German format, [`baulens.report.numbers`](../../src/baulens/report/numbers.py)) equal to a number in a cited chunk, English decimal points rejected, every number word, Roman numeral, date and standard reference present in a cited chunk |
| Replay | Dense rankings in `data/retrieval_replays/dense_rankings.jsonl`, answers in `data/retrieval_replays/answers/` (key: model, retrieved chunks, prompt version, messages, schema). `--source replay` re-scores without Ollama; it needs the downloaded corpus |
| Hardware | Windows 11 laptop, AMD Ryzen 7 5700U (8 cores), 15 GiB RAM, CPU only |

## Limitations

- **Small question set.** 42 test questions (35 answerable, 7 unanswerable). A recall
  difference of 10 points is about three questions; the intervals below are wide, and with 7
  unanswerable questions even 7 of 7 correct abstentions is compatible with a true rate of
  about 65 % (Wilson lower bound).
- **Questions written by the implementer.** The questions and gold quotes were written by
  the implementing agent (an AI coding assistant) from the cleaned text, not by domain
  experts or real users. They tend to reuse the wording of the source sentence, which favours
  lexical retrieval, and they are factoid questions with one short answer.
- **Encyclopaedic corpus.** Wikipedia text is not a standard, test report or project file;
  the numbers here say nothing about retrieval in those documents.
- **What the checker does not verify.** It checks cited IDs and that numbers and numerals
  occur in a cited chunk. A number copied from the wrong sentence of a cited chunk passes, and
  whether the prose answers the question or is true is not checked. The hand review covers
  that on the delivered answers, also done by the implementing agent, not by an expert.
- **Single run.** Decoding is deterministic (temperature 0, seed), so there is no run-to-run
  variance to report, but prompt wording effects were explored only on the 18 dev questions.

## Dev tuning (retrieval)

<!-- retrieval-dev:begin -->
<!-- retrieval-dev:end -->

## Test results (retrieval)

<!-- retrieval-test:begin -->
<!-- retrieval-test:end -->

![recall@k on the test split](../figures/retrieval/recall_test.png)

## Answers

<!-- answers:begin -->
<!-- answers:end -->

![Answer outcomes on the test split](../figures/retrieval/answers_test.png)

## Not included

- **API and dashboard.** Not integrated. Retrieval needs the downloaded corpus and
  either Ollama (dense queries) or recorded rankings, and the `demo` profile runs without
  both; serving recorded answers for fixed questions only would add an endpoint and a page
  without showing more than this page. The CLI (`baulens retrieval ask`) is the interface.
- **LangChain, llama.cpp server, vLLM, a vector database.** Not used; see the tool table in
  [ADR 0007](../adr/0007-document-retrieval.md).
- **Re-ranking with a cross-encoder, query rewriting, compound splitting for BM25.** Not
  tried, to keep the comparison to three methods and the runtime bounded.

## Reproduce

```bash
uv run baulens data download documents      # 37 pinned revisions, SHA-256 verified
uv run baulens retrieval check              # corpus, frozen test digest, gold quotes resolve
uv run baulens retrieval evaluate --source replay   # retrieval tables, no Ollama
uv run baulens retrieval answer --source replay     # answer tables, no Ollama
# Live (Ollama with bge-m3, qwen3-embedding:0.6b and the answer models pulled):
uv run baulens retrieval evaluate --source live
uv run baulens retrieval answer --source live
uv run baulens retrieval ask "Wie groß muss die Betondeckung mindestens sein?"
```
