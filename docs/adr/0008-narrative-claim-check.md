# 0008 Narrative claim check (narrative checker v5)

Accepted on 2026-12-04.

## Context

In narrative mode ([ADR 0004](0004-llm-pipeline.md)) code renders every number and finding,
and a local model writes only the assessment, limitations and recommendations. Checker v4
rejects numerals and a lexicon of findings and comparison words in those texts. It does not
check whether the remaining prose is true. A hand review of the 11 narratives accepted on the
laptop found problems in 9 of them, for example "eine realistische Prognose", "erhebliche
Rissgefahr" and "erhöhte Anfälligkeit des Bauteils" (issue #32).

Three kinds of statement matter most, because they can contradict a code-rendered finding:
the crack decision (threshold exceeded, not reached, close to it), the training domain
(inside or outside the training range), and the prediction interval and its coverage.

## Options

| Option | For | Against |
| --- | --- | --- |
| **Rule-based claim extractor with a small German lexicon, verified against the facts** (chosen) | Deterministic and testable sentence by sentence; a correct statement ("die Nähe des Ergebnisses zur Entscheidungsgrenze erfordert eine sorgfältige Interpretation" in a near-threshold case) can stay, a wrong one is named with its reason and goes into the correction prompt | Finite patterns: a claim phrased outside them passes; negation and hedges handled by simple scope rules |
| Code-rendered decision sentences, and rejection of every model sentence that uses that vocabulary | Simplest; no polarity logic | Amounts to a larger v4 lexicon: correct and useful sentences are rejected as well, and acceptance, already 0 to 29 % for small models, drops further; it does not tell a true statement from a false one |
| LLM judge | Handles paraphrase | Not deterministic, needs a second model and its own evaluation; excluded by the issue |

## Decision

Narrative checker **v5** is v4 plus a claim check ([`claims.py`](../../src/baulens/report/claims.py)).
It runs on the same normalised text as v4.

- **Extraction.** The text is split into sentences and clauses (at `,`, `;`, `:`, dashes,
  brackets, "und", "aber", "oder", "sondern", "sowie"). Cue patterns detect a claim and its
  polarity. Most cues need context in the clause or sentence: a crack noun with a verb of
  presence, a threshold noun with a comparison verb, a training-range noun with
  "innerhalb"/"außerhalb", an interval or prediction noun with a judgment word.
- **Negation** ("nicht", "kein…", "nie") flips the claim when an odd number of negators appear
  in the clause. **Hedges** ("vermutlich", "könnte", "deutet … hin", "nicht auszuschließen")
  keep the polarity. A hedged statement of the opposite crack label is accepted only near the
  threshold. **Not asserted:** clauses opening with "ob", "falls", "wenn", "wie" or "um", generic
  "bei" phrases without an article, counterfactuals ("wäre", "würde") and questions.
- **Verification** against the `FactSheet`:
  - crack positive or negative against the label;
  - near or clear against `|logit(p) - logit(t)| < crack_near_threshold_logit_delta`;
  - inside or outside against `in_training_domain`;
  - for the interval, the nominal reading is accepted. Certainty that the true value lies
    inside, the interval called measurement uncertainty, and judgments of width, precision,
    reliability or plausibility are rejected, because no fact supports them.
  - Statements of crack or damage *risk* are always rejected, because the classifier does not
    output risk.
  - A claim about an analysis the case does not have is rejected.
- **Fail closed** within those rules: an unverifiable claim is a violation. The violation is
  reported as `kind: claim` and `status: restated`, with the claim type as `value` and the
  fact fields it was checked against.

### Versioning and the published results

- `check_narrative_text` and `check_narrative` take `version` (default 4). v5 needs the fact
  sheet. The v4 code path is unchanged.
- `report compare` always scores with v4 (`COMPARISON_NARRATIVE_CHECKER`), live or replay. The
  published GPU and laptop tables, figures and replay files re-score byte-identically. A test
  replays both runs into a copy of the results page and compares bytes.
- No generation is scored under v5. `baulens report recheck` applies v5 offline to the
  recorded final narratives that v4 accepted and writes a separately labelled section of
  [`docs/results/report.md`](../results/report.md).

### Delivery path

- `ReportConfig.narrative_checker` defaults to **5 for new live narratives** (`report generate
  --narrative llm` with a live model, API `source="live"`). A narrative v5 rejects gets the
  usual single correction, which lists the unverified claim. If the corrected draft fails
  again, the template narrative is delivered, labelled as such. `narrative_checker: 4` restores
  the old behaviour.
- **Replays keep v4**: recorded replies were corrected under v4. A stricter check would ask
  for corrections that were never recorded and turn recorded cases into replay misses.
  `generate_report` picks v4 for a `ReplayClient` unless told otherwise. The API re-checks a
  delivered narrative with the version that gated it.

## Consequences

- On the laptop recording, v5 rejects 8 of the 11 accepted narratives, the 8 that the hand
  review found risk or prediction-quality problems in. It keeps both narratives the review
  found free of problems. It misses one case whose only problem is a reference to an analysis
  the case does not have, which is outside the three claim types.
- On a labelled set written from the claim definitions before the checker, precision and
  recall are 1.00. That set was written during development and the rules were written with it
  in view, so it is not a held-out estimate. The first implementation missed 5 of 58 unit-test
  sentences written after it, which is a better indication of how the patterns generalise.
- The claim lexicon was written after reading the recorded replies. The re-check counts
  therefore describe v5 on the replies it was developed alongside.
- Limits: rule-based, German only, with no semantic understanding beyond the three claim
  types. Paraphrases outside the patterns pass. Clause splitting and negation scope are
  approximations. Some true caveats about the prediction's quality are rejected by design.
  Verdicts on safety, references to absent analyses outside these claims, and unsuitable
  recommendations are still left to the engineer's review that the disclaimer requires.
