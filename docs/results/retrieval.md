# Retrieval over technical documents: results

BauLens finds passages in 37 German Wikipedia articles on building materials and lets a
small local model answer from them, citing chunk IDs. A fail-closed checker delivers an
answer only if every cited ID was retrieved and every number in the answer appears in a cited
chunk; everything else is delivered as a refusal. The architecture decision is in
[ADR 0007](../adr/0007-document-retrieval.md).

## Protocol

| | |
| --- | --- |
| Corpus | 37 German Wikipedia articles (concrete, cement, binders, reinforcement, special concretes, masonry, testing, damage), raw wikitext pinned by revision ID and SHA-256 in [`configs/datasets.yaml`](../../configs/datasets.yaml); 432,000 characters after cleaning; text licensed CC BY-SA 3.0 or 4.0 by edit date: Wikipedia moved to 4.0 on 7 June 2023, and a pinned revision can contain text from both periods ([attribution](../../DATA_LICENSES.md)) |
| Questions | 60 German questions in [`data/retrieval/questions.yaml`](../../data/retrieval/questions.yaml), written from the cleaned documents before any retrieval run: 50 answerable, each with one or two verbatim gold quotes, and 10 unanswerable (plausible for the domain, absence checked by searching the corpus; several are near misses, for example the number of cement *works* is in the corpus but the number of sand-lime brick works is not) |
| Split | Stratified by answerability, seed 42: dev 18 (15 + 3), test 42 (35 + 7). The test portion is frozen: the SHA-256 of its question texts, answerability flags, reference answers and gold passages is pinned in [`configs/retrieval.yaml`](../../configs/retrieval.yaml), and both the CLI and a test refuse a changed test set. The file has one commit, made before any retrieval run |
| Relevance | A chunk is relevant if it contains a gold quote (whitespace-normalised). Five questions accept either of two passages (the same fact in two articles); one (q26) needs two passages and counts as found if either is retrieved |
| Retrieval | BM25 (k1 1.5, b 0.75) over CISTEM-stemmed tokens; dense cosine search with `bge-m3` or `qwen3-embedding:0.6b` via Ollama; hybrid = reciprocal rank fusion of the BM25 and dense top 50 (k = 60) |
| Metrics | recall@k = share of answerable questions with a gold chunk in the top k; MRR over the top 20; 95 % percentile bootstrap intervals over questions (2,000 resamples, seed 42) and paired bootstrap differences |
| Tuning | On dev only: chunk size (600 or 1,200 characters), embedding model, method for answering and the answer prompt. The test split was scored once, with the frozen choices; the unselected embedding model is reported on test for information |
| Answering | Top 5 chunks of the frozen retriever; `gemma3:4b` (default), `qwen2.5:3b`, `llama3.2:3b` (Q4_K_M, Ollama 0.40.19); temperature 0, seed 42, `num_ctx` 4096, `num_predict` 512; JSON schema `{beantwortbar, antwort, quellen}` with `quellen` restricted to the retrieved IDs; one schema retry, one correction after a failed check, then a refusal |
| Checker | v1 in [`checker.py`](../../src/baulens/retrieval/checker.py), pinned as `checker_version: 1`, produced every recorded reply and every result below: at least one citation, every cited ID retrieved, every number (German format, [`baulens.report.numbers`](../../src/baulens/report/numbers.py)) equal to a number in a cited chunk, English decimal points rejected, every number word, Roman numeral, date and standard reference present in a cited chunk. v2 (review fixes, see [Post-hoc re-check](#post-hoc-re-check-with-checker-v2)) is reported only as a re-check of the recorded replies |
| Replay | Dense rankings in `data/retrieval_replays/dense_rankings.jsonl`, answers in `data/retrieval_replays/answers/` (key: model, retrieved chunks, prompt version, messages, schema). `--source replay` re-scores without Ollama; it needs the downloaded corpus |
| Hardware | Windows 11 laptop, AMD Ryzen 7 5700U (8 cores), 15 GiB RAM, CPU only |

## Limitations

- **Small question set.** 42 test questions (35 answerable, 7 unanswerable). A recall
  difference of 10 points is about three questions; the intervals below are wide, and with 7
  unanswerable questions even 7 of 7 correct abstentions is compatible with a true rate of
  about 65 % (Wilson lower bound).
- **Questions written for this evaluation.** The questions and gold quotes were written from
  the cleaned text during development, not by domain experts or real users. They tend to
  reuse the wording of the source sentence, which favours lexical retrieval, and they are
  factoid questions with one short answer. Retrieval is therefore close to its ceiling and
  does not separate the methods well.
- **Encyclopaedic corpus.** Wikipedia text is not a standard, test report or project file;
  the numbers here say nothing about retrieval in those documents.
- **What the checker does not verify.** It checks cited IDs and that numbers and numerals
  occur in a cited chunk. A number copied from the wrong sentence of a cited chunk passes, and
  whether the prose answers the question or is true is not checked. The hand review covers
  that on a sample of delivered answers; it was done during development against the gold
  passages, not by an independent domain expert.
- **Cleaning artefacts.** Templates are removed, so chemical formulas written as templates
  disappear, and table cells with line breaks run together (for example `360340` for two
  limits of 360 and 340 N/mm²).
- **Single run.** Decoding is deterministic (temperature 0, seed), so there is no run-to-run
  variance to report, but prompt wording effects were explored only on the 18 dev questions.
- **Checker v1 has known gaps.** A review after the test run found that v1 ignores units
  ("2,5 cm" passes against a cited "2,5 mm"), matches dates and standards inside longer ones,
  reads a malformed "1.000.5" as 1000 and 5, and does not check chunk IDs written into the
  answer text. Checker v2 fixes these, but several gaps were found on test questions, so the
  published results stay those of v1. v2 is applied only to the recorded final replies. That
  re-check cannot show what would have happened with v2 in the loop, because a stricter checker
  would have asked for corrections that were never recorded.

## Headline results

- **Retrieval is near its ceiling on these questions.** On the 35 answerable test questions
  the frozen hybrid retriever (BM25 + `bge-m3`, 600-character chunks) put a gold chunk in the
  top 5 for 34 (recall@5 0.97 [0.91, 1.00], MRR 0.97 [0.92, 1.00]). BM25 alone reached the same
  recall@5 and an MRR of 0.96; the hybrid gain over BM25 is 0.02 MRR [0.00, 0.04]. The one miss
  (q48, the letter "D" in exposure classes) ranks 10th: BM25 drops one-letter tokens, and the
  embedding does not match the question to the list line. `qwen3-embedding:0.6b` was weaker on
  its own (MRR 0.87 [0.77, 0.95]) and recovered in the hybrid.
- **Delivered answers on answerable test questions:** `gemma3:4b` 33 of 35, `qwen2.5:3b` 35 of
  35 and `llama3.2:3b` 35 of 35, citing a gold chunk in 32, 34 and 32 cases.
- **Unanswerable test questions:** `gemma3:4b` abstained on 7 of 7, `qwen2.5:3b` on 3 of 7 and
  `llama3.2:3b` on 2 of 7. The checker does not prevent the wrong answers. Most copy real
  numbers from a neighbouring passage that the model cites (a 208 m span that was the record
  in 1965 given as today's world record, the elastic modulus of steel given for carbon
  reinforcement); the rest are non-answers ("not described in the excerpts") marked as
  answerable and delivered.
- **Hand review of the default model (`gemma3:4b`, all 33 delivered test answers):** 26 correct,
  6 partly correct and 1 incorrect. All six partial answers have a correct core and add an
  unasked sentence that is misattributed or garbled; the incorrect one is the retrieval miss
  above.
- **What the checker caught and what it cost.** It rejected an invented inventor and year for
  the rebound hammer (q53, `gemma3:4b`, which refused after the correction) and corrected one
  more draft. It also rejected two `gemma3:4b` test answers with a correct core: q23 because the
  model wrote footnote markers such as "[1]" into the text (a false rejection; checker v2 accepts
  it), and q45 because the model wrote the chunk ID `zement#19`, which was not retrieved, for a
  fact from the cited `zement#15` (v2 still rejects it, as an unretrieved citation).

## Dev tuning (retrieval)

On dev, BM25 and every hybrid setup put a gold chunk in the top 5 for all 15 answerable
questions, as did dense `bge-m3` at both chunk sizes; only dense `qwen3-embedding:0.6b` at 600
characters missed one (14 of 15). Dev recall therefore barely separates the setups. The
choices were made on MRR and fixed before the test split was scored: 600-character chunks
(dense `bge-m3` MRR 0.90 against 0.85 at 1,200 characters, and shorter answer prompts),
`bge-m3` (dense MRR 0.90 against 0.83 for `qwen3-embedding:0.6b`) and hybrid retrieval for
answering (MRR 0.93, the highest with `bge-m3`). These are differences of one or two questions
out of 15, so the choices are weakly informed.

<!-- retrieval-dev:begin -->
_Generated by `baulens retrieval evaluate --source replay` on 2026-12-01 from recorded dense rankings (replay); cleaner `wikitext-v1`, chunker `paragraph-v1`, Windows 11._

| Split | Chunks | Method | Questions | recall@1 | recall@3 | recall@5 | recall@10 | MRR |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | 600 chars | BM25 | 15 | 0.87 [0.67, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.92 [0.80, 1.00] |
| dev | 600 chars | dense (bge-m3) | 15 | 0.80 [0.60, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.90 [0.80, 1.00] |
| dev | 600 chars | hybrid (bge-m3) | 15 | 0.87 [0.67, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.93 [0.83, 1.00] |
| dev | 600 chars | dense (qwen3-embedding:0.6b) | 15 | 0.73 [0.47, 0.93] | 0.93 [0.80, 1.00] | 0.93 [0.80, 1.00] | 1.00 [1.00, 1.00] | 0.83 [0.68, 0.97] |
| dev | 600 chars | hybrid (qwen3-embedding:0.6b) | 15 | 0.93 [0.80, 1.00] | 0.93 [0.80, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.95 [0.84, 1.00] |
| dev | 1200 chars | BM25 | 15 | 0.87 [0.67, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.92 [0.80, 1.00] |
| dev | 1200 chars | dense (bge-m3) | 15 | 0.73 [0.47, 0.93] | 0.93 [0.80, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.85 [0.72, 0.97] |
| dev | 1200 chars | hybrid (bge-m3) | 15 | 0.87 [0.67, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.93 [0.83, 1.00] |
| dev | 1200 chars | dense (qwen3-embedding:0.6b) | 15 | 0.73 [0.53, 0.93] | 0.87 [0.67, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.82 [0.64, 0.96] |
| dev | 1200 chars | hybrid (qwen3-embedding:0.6b) | 15 | 0.87 [0.67, 1.00] | 0.93 [0.80, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.92 [0.80, 1.00] |

| Chunks | Paired difference (dev) | Δ recall@5 | Δ MRR |
| --- | --- | ---: | ---: |
| 600 chars | dense (bge-m3) − BM25 | 0.00 [0.00, 0.00] | -0.02 [-0.13, 0.10] |
| 600 chars | hybrid (bge-m3) − BM25 | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.03] |
| 600 chars | hybrid (bge-m3) − dense (bge-m3) | 0.00 [0.00, 0.00] | 0.03 [-0.07, 0.13] |
| 600 chars | dense (qwen3-embedding:0.6b) − BM25 | -0.07 [-0.20, 0.00] | -0.09 [-0.23, 0.07] |
| 600 chars | hybrid (qwen3-embedding:0.6b) − BM25 | 0.00 [0.00, 0.00] | 0.02 [-0.06, 0.13] |
| 600 chars | hybrid (qwen3-embedding:0.6b) − dense (qwen3-embedding:0.6b) | 0.07 [0.00, 0.20] | 0.11 [0.00, 0.24] |
| 1200 chars | dense (bge-m3) − BM25 | 0.00 [0.00, 0.00] | -0.07 [-0.22, 0.07] |
| 1200 chars | hybrid (bge-m3) − BM25 | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.03] |
| 1200 chars | hybrid (bge-m3) − dense (bge-m3) | 0.00 [0.00, 0.00] | 0.08 [-0.05, 0.22] |
| 1200 chars | dense (qwen3-embedding:0.6b) − BM25 | 0.00 [0.00, 0.00] | -0.11 [-0.27, 0.07] |
| 1200 chars | hybrid (qwen3-embedding:0.6b) − BM25 | 0.00 [0.00, 0.00] | -0.01 [-0.12, 0.12] |
| 1200 chars | hybrid (qwen3-embedding:0.6b) − dense (qwen3-embedding:0.6b) | 0.00 [0.00, 0.00] | 0.10 [0.00, 0.21] |
<!-- retrieval-dev:end -->

## Test results (retrieval)

<!-- retrieval-test:begin -->
_Generated by `baulens retrieval evaluate --source replay` on 2026-12-01 from recorded dense rankings (replay); cleaner `wikitext-v1`, chunker `paragraph-v1`, Windows 11._

| Split | Chunks | Method | Questions | recall@1 | recall@3 | recall@5 | recall@10 | MRR |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| test | 600 chars | BM25 | 35 | 0.94 [0.86, 1.00] | 0.97 [0.91, 1.00] | 0.97 [0.91, 1.00] | 0.97 [0.91, 1.00] | 0.96 [0.89, 1.00] |
| test | 600 chars | dense (bge-m3) | 35 | 0.94 [0.86, 1.00] | 0.97 [0.91, 1.00] | 0.97 [0.91, 1.00] | 1.00 [1.00, 1.00] | 0.96 [0.90, 1.00] |
| test | 600 chars | hybrid (bge-m3) | 35 | 0.97 [0.91, 1.00] | 0.97 [0.91, 1.00] | 0.97 [0.91, 1.00] | 1.00 [1.00, 1.00] | 0.97 [0.92, 1.00] |
| test | 600 chars | dense (qwen3-embedding:0.6b) | 35 | 0.80 [0.66, 0.91] | 0.91 [0.80, 1.00] | 0.94 [0.86, 1.00] | 1.00 [1.00, 1.00] | 0.87 [0.77, 0.95] |
| test | 600 chars | hybrid (qwen3-embedding:0.6b) | 35 | 0.94 [0.86, 1.00] | 0.97 [0.91, 1.00] | 0.97 [0.91, 1.00] | 1.00 [1.00, 1.00] | 0.96 [0.89, 1.00] |

| Chunks | Paired difference (test) | Δ recall@5 | Δ MRR |
| --- | --- | ---: | ---: |
| 600 chars | dense (bge-m3) − BM25 | 0.00 [0.00, 0.00] | 0.00 [-0.04, 0.05] |
| 600 chars | hybrid (bge-m3) − BM25 | 0.00 [0.00, 0.00] | 0.02 [0.00, 0.04] |
| 600 chars | hybrid (bge-m3) − dense (bge-m3) | 0.00 [0.00, 0.00] | 0.01 [0.00, 0.04] |
| 600 chars | dense (qwen3-embedding:0.6b) − BM25 | -0.03 [-0.09, 0.00] | -0.09 [-0.19, -0.01] |
| 600 chars | hybrid (qwen3-embedding:0.6b) − BM25 | 0.00 [0.00, 0.00] | 0.00 [-0.06, 0.04] |
| 600 chars | hybrid (qwen3-embedding:0.6b) − dense (qwen3-embedding:0.6b) | 0.03 [0.00, 0.09] | 0.09 [0.03, 0.16] |
<!-- retrieval-test:end -->

![recall@k on the test split](../figures/retrieval/recall_test.png)

Questions whose first gold chunk is not at rank 1 with the frozen chunking: hybrid `bge-m3`
q10 (rank 2) and q17 (2) on dev and q48 (10) on test; BM25 additionally q42 (2), and q48 at 14.

## Answers

### Dev tuning (prompt)

The answer prompt was chosen on the 18 dev questions with `gemma3:4b` before any test question
was answered. The criterion, fixed before the comparison, was the number of correct outcomes:
answered with a gold chunk cited on answerable questions, abstained on unanswerable ones.

| Prompt | Answered and cites gold (15 answerable) | Abstained (3 unanswerable) | Correct outcomes |
| --- | ---: | ---: | ---: |
| [`answer_v1`](../../src/baulens/retrieval/prompts/answer_v1.yaml) (selected) | 15 | 1 | 16 of 18 |
| [`answer_v2`](../../src/baulens/retrieval/prompts/answer_v2.yaml): only the asked material or class, no additions | 8 | 2 | 10 of 18 |

`answer_v2` refused 7 answerable questions: stricter wording traded seven answers for one more
abstention, a negative result. Dev also exposed a checker false positive: the "³" of "C³"
directly after a letter was not found in the cited chunk. It is fixed, and the recorded
`answer_v1` replies are re-scored with the fixed checker, which turns one dev rejection into an
answer. Both rows come from `baulens retrieval answer --model gemma3:4b --split dev --prompt
<name>`.

### Frozen prompt, both splits


<!-- answers:begin -->
_Generated by `baulens retrieval answer` on 2026-12-01, re-scored offline from the recorded replies in `data/retrieval_replays/answers/`; prompt `answer-v1+a617d8cb`, checker v1, hybrid retrieval, top 5 chunks of 600 chars, embedding `bge-m3`, index `2d85b63f646e`; intervals are 95 % Wilson intervals._

| Model | Split | Gold chunk in context | Answered (answerable) | Answered and cites gold | Refused / rejected / failed (answerable) | Abstained (unanswerable) | First draft passes check | Calls per question | Latency median / p95 (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gemma3:4b | dev | 15/15 (100% [80%, 100%]) | 15/15 (100% [80%, 100%]) | 15/15 (100% [80%, 100%]) | 0 / 0 / 0 | 1/3 (33% [6%, 79%]) | 17/17 (100% [82%, 100%]) | 1.00 | 24 / 33 |
| gemma3:4b | test | 34/35 (97% [85%, 99%]) | 33/35 (94% [81%, 98%]) | 32/35 (91% [78%, 97%]) | 0 / 2 / 0 | 7/7 (100% [65%, 100%]) | 32/36 (89% [75%, 96%]) | 1.10 | 22 / 31 |
| qwen2.5:3b | dev | 15/15 (100% [80%, 100%]) | 14/15 (93% [70%, 99%]) | 14/15 (93% [70%, 99%]) | 0 / 1 / 0 | 1/3 (33% [6%, 79%]) | 16/18 (89% [67%, 97%]) | 1.11 | 18 / 23 |
| qwen2.5:3b | test | 34/35 (97% [85%, 99%]) | 35/35 (100% [90%, 100%]) | 34/35 (97% [85%, 99%]) | 0 / 0 / 0 | 3/7 (43% [16%, 75%]) | 39/41 (95% [84%, 99%]) | 1.05 | 15 / 22 |
| llama3.2:3b | dev | 15/15 (100% [80%, 100%]) | 14/15 (93% [70%, 99%]) | 13/15 (87% [62%, 96%]) | 1 / 0 / 0 | 0/3 (0% [0%, 56%]) | 17/18 (94% [74%, 99%]) | 1.06 | 17 / 20 |
| llama3.2:3b | test | 34/35 (97% [85%, 99%]) | 35/35 (100% [90%, 100%]) | 32/35 (91% [78%, 97%]) | 0 / 0 / 0 | 2/7 (29% [8%, 64%]) | 40/40 (100% [91%, 100%]) | 1.00 | 16 / 24 |

Violations in first answering drafts (a draft can have several):

| Model | Split | no_citation | unsupported_number |
| --- | --- | ---: | ---: |
| gemma3:4b | dev | 0 | 0 |
| gemma3:4b | test | 0 | 9 |
| qwen2.5:3b | dev | 0 | 4 |
| qwen2.5:3b | test | 1 | 2 |
| llama3.2:3b | dev | 0 | 2 |
| llama3.2:3b | test | 0 | 0 |

Hand review of delivered answers:

| Model | Split | Delivered answers | Reviewed | Correct | Partly correct | Incorrect |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| gemma3:4b | dev | 17 | 17 | 13 | 2 | 2 |
| gemma3:4b | test | 33 | 33 | 26 | 6 | 1 |
| qwen2.5:3b | dev | 16 | 2 | 0 | 0 | 2 |
| qwen2.5:3b | test | 39 | 14 | 9 | 1 | 4 |
| llama3.2:3b | dev | 17 | 3 | 0 | 0 | 3 |
| llama3.2:3b | test | 40 | 15 | 10 | 0 | 5 |
<!-- answers:end -->

![Answer outcomes on the test split](../figures/retrieval/answers_test.png)

### Post-hoc re-check with checker v2

These rows apply checker v2 to the final recorded reply of each question; they are not a new
run and do not replace the results above. "Delivered texts that fail v2" would have been
rejected. "v1 rejections whose last draft passes v2" would have been accepted without the
correction that v1 requested. Neither column shows what a run with v2 in the loop would have
produced.

<!-- answers-recheck:begin -->
_Post-hoc re-check: checker v2 applied to the final recorded reply of each question, generated on 2026-12-01. No model was called, so corrections that the stricter checker would have requested are not reflected. These rows are not a re-run and do not replace the results above._

| Model | Split | Delivered (v1, recorded) | Delivered texts that fail v2 | v1 rejections whose last draft passes v2 | Answers to unanswerable questions passing v2 |
| --- | --- | ---: | --- | --- | ---: |
| gemma3:4b | dev | 17 | 1 (q58) | 0 (-) | 1 |
| gemma3:4b | test | 33 | 2 (q07, q41) | 1 (q23) | 0 |
| qwen2.5:3b | dev | 16 | 0 (-) | 0 (-) | 2 |
| qwen2.5:3b | test | 39 | 0 (-) | 0 (-) | 4 |
| llama3.2:3b | dev | 17 | 1 (q58) | 0 (-) | 2 |
| llama3.2:3b | test | 40 | 0 (-) | 0 (-) | 5 |
<!-- answers-recheck:end -->

On test, v2 would reject two delivered `gemma3:4b` answers, q07 and q41. Both attach a unit to
a number that the cited table gives without one, and both were reviewed as partly correct.
It would accept q23, whose source spells the unit out ("20 Newton pro Quadratmillimeter"),
but only because of the spelled-out unit aliases ("Newton pro Quadratmillimeter" as "N/mm²",
"Millimeter" as "mm" and a few more). Those aliases were added after the v2 re-check showed
q23 failing on exactly that spelling, so this result is tuned on a test question; without the
aliases v2 rejects q23 too.
On dev it would reject q58 for `gemma3:4b` and `llama3.2:3b`; both answers give the XD cover
values for the unanswerable XF4 question. v2 does not change the main weakness: all other
delivered answers to unanswerable questions still pass (test: 0, 4 and 5 of 7 for the three
models): their numbers occur with the same unit in a cited chunk, or they contain no number
at all.

**Known limits of checker v2.** It is a rule-based check of the notations listed in
[`checker.py`](../../src/baulens/retrieval/checker.py): numbers with units, dates, standard
designations, strength classes, chunk IDs and footnote markers. Numbers written in other ways
(units or spellings it does not know, values split across sentences) and claims without
numbers are not checked. Several rules were added after inspecting failures on test questions,
over three review rounds, and each round found new ways around the previous rules. Which kinds
of evasion remain is an open problem, and the check makes no claim of robustness against
answers written to get past it.

### Examples

The quoted answers are model output adapted from Wikipedia text and distributed under
CC BY-SA 4.0 ([attribution](../../DATA_LICENSES.md)).

| Question | Model | Outcome | Delivered or rejected text (shortened) |
| --- | --- | --- | --- |
| q19 Temperatur und Druck im Autoklaven (Porenbeton) | gemma3:4b | answered, correct | "Porenbeton wird im Autoklaven bei Temperaturen von 180 bis 200 °C unter Sattdampfdruck von 10 bis 12 bar gehärtet." |
| q53 Erfinder des Rückprallhammers (not in the corpus) | gemma3:4b | first draft rejected, then refused | Draft: "Der Rückprallhammer wurde von Rudolf Schmidt im Jahr 1936/1937 erfunden"; the years come from an uncited chunk on reinforcing steel |
| q53, same question | llama3.2:3b | answered, incorrect | "Rudolf Schmidt erfand den Rückprallhammer im Jahr 1936/1937." The name and years belong to the inventor of TOR reinforcing steel; the model cited that chunk, so the check passed |
| q57 E-Modul von Carbonbewehrung (not in the corpus) | qwen2.5:3b | answered, incorrect | "… von 200.000 bis 210.000 N/mm², was dem Bewehrungsstahl entspricht." (the cited chunk gives the value for steel) |
| q41 Zement, Wasser und Zuschlag für C25/30 | gemma3:4b | answered, partly correct | Correct quantities, then "Die Druckfestigkeit von Beton der Festigkeitsklasse C25/30 liegt zwischen 20 und 80 N/mm²", the general range for concrete |
| q23 Abgrenzung von UHPC | gemma3:4b | rejected, a false rejection | Correct answer with the footnote markers "[1]" and "[5]", read as unsupported numbers |

### Reading the results

- On answerable questions all three models deliver nearly every answer, because retrieval almost
  always supplies the gold chunk. The models differ in abstention and in what their answers add.
- The checker is a narrow guarantee. It stops numbers that occur in no cited chunk; on test that
  caught one invented fact. It cannot stop a wrong answer built from real numbers of the wrong
  passage, which is how most delivered answers to unanswerable questions
  went wrong.
- `gemma3:4b` was set as the default answer model in the first pipeline commit (b650107), before
  any answer was recorded, because it is the default model of the report module
  ([ADR 0004](../adr/0004-llm-pipeline.md)). No evaluation went into that choice. On test it
  was also the only model that abstained on every unanswerable question; that is an
  observation, not the reason, and with 7 unanswerable test questions the interval is wide
  (7 of 7: [65 %, 100 %]). It paid for it with one false rejection and with unasked additions.
- A next step would be an abstention signal that does not depend on the model, for example a
  minimum dense similarity, or a check that the material or class named in the question also
  appears in the cited chunk, tuned on a larger dev set.

## Model licences

The weights are not redistributed; Ollama downloads them. The answer models are those of the
report evaluation, whose terms are summarised in the [report results](report.md#model-licences).
The embedding models are [`bge-m3`](https://huggingface.co/BAAI/bge-m3) (MIT) and
[`qwen3-embedding:0.6b`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) (Apache 2.0).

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
