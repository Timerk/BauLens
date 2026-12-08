# 0008 Narrative claim ban (narrative checker v5)

Accepted on 2026-12-04. Revised the same day after a code review: the live check changed from
verifying claims to banning them. Revised on 2026-12-07 after a second review: the ban was
widened to compound nouns and more words for the same claims. A held-out set, written after
the rules were frozen, was then added as the only out-of-sample estimate; no rule was
changed after it.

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
| Rule-based claim extractor, each claim verified against the facts (first version) | A correct statement can stay; a wrong one is named with its reason | Every paraphrase the rules misread is delivered as if checked; the review found several (below) |
| **Rule-based claim ban: code states the facts, any model sentence with a claim cue is rejected** (chosen) | A misread polarity, hedge, negation or clause boundary can no longer turn a wrong claim into an accepted one; simple to state and test | Also rejects correct and harmless sentences, so acceptance drops; a claim phrased outside the cues still passes |
| LLM judge | Handles paraphrase | Not deterministic, needs a second model and its own evaluation; excluded by the issue |

## Why the first version was replaced

The first version of v5 verified each claim and let correct ones through. A code review of
it found sentences that it accepted although they were wrong, or that it verified
without grounds:

- "Wie zu erwarten liegt der Rissbefund über der Entscheidungsgrenze." passed in a no-crack
  case: a clause opening with "wie" or "bei" was treated as not asserted.
- "Der Befund liegt über der Entscheidungsgrenze bei nicht idealer Beleuchtung." passed: any
  negator in the clause flipped the claim. "Es ist nicht so, dass die Mischung nicht untypisch
  ist." passed in an in-range case for the same reason.
- "Die Bildauswertung zeigt einen Riß." passed v4 and v5: "ß" was not normalised.
- "liegt über der Entscheidungsgrenze" passed at a probability equal to the threshold, and
  "… über der Entscheidungsgrenze und bleibt deutlich darunter." passed: "darunter" was not
  read as a comparison.
- "Die Schätzung kann den tatsächlichen Wert garantiert eingrenzen." passed: a modal verb
  weakened an explicit guarantee. "Die berichtete Spanne gibt die Unsicherheit der Messung an."
  passed.
- For gemma3:4b PB-011 on the GPU run, the out-of-domain flag counted as proof of a causal
  statement about the prediction's uncertainty.

Each case could be patched, but the next paraphrase would pass again, and a passing claim is
delivered under the label of a checked narrative. The live check therefore bans these claims,
and verification is kept only for describing recorded narratives.

## Decision

Narrative checker **v5** is v4 plus a claim ban ([`claims.py`](../../src/baulens/report/claims.py)).
It runs on the same normalised text as v4.

- **Ban (live).** Cue patterns for the three claim types are searched in every sentence as a
  whole, together with the words these claims are built on:
  - every noun ending in "-riss", "-risse", "-risses" or "-rissen", so compounds such as
    "Haarriss", "Netzrisse" and "Oberflächenriss" are covered, plus "Fissur", "Schwelle",
    "Entscheidungsgrenze", "Cut-off" and damage words ("beschädigt", "Schaden",
    "Schädigung");
  - the nouns for the training range and the learned data ("Trainingsdaten", "Lerndaten",
    "Ausreißer");
  - "Intervall", "Überdeckung", "Spanne", "Vertrauensbereich", "Fehlerbereich" and
    "Ungewissheit".

  Words that are claims only in context count when the sentence has such context: "positiv",
  "sicher", "zuverlässig", "eindeutig" or "jenseits" next to a word for the image
  classification ("Klassifikation", "Einstufung", "Bildprüfung", "Aufnahme", "Befund");
  "unbekannt", "neu", "üblich", "gängig", "repräsentativ" or "abgedeckt" next to the inputs or
  the model; "sicher", "exakt", "belastbar" or "eingeschlossen" next to the estimate or the
  strength value. For the ban, context is read more widely than for the audit. Context words
  count anywhere in the sentence. Nouns that only name a code-rendered finding
  ("Rissbefund", "Rissklassifikation") are not banned, so the prompt's caveats pass. Any
  match is a violation, reported as `kind: claim`, `status:
  restated`, with the claim type as `value`. Polarity, hedges, negation and truth are
  ignored, and conditions and questions are not exempt. ß and umlauts are folded ("Riß",
  "ueber"). Ambiguity resolves toward rejection: for example, "klar" next to a crack word is
  rejected even in "lässt sich klar erläutern".
- **Code states the facts.** The findings already render the decision, the side of the
  threshold, the near-threshold note, the domain statement and the interval with its nominal
  coverage. Under v5 the strength finding also carries a fixed caveat: the nominal coverage
  is no guarantee, and the true value can lie outside the interval. The prompt shows the
  findings as delivered. Replays and `report compare` (v4) are unaffected. The first
  revision added a second fixed sentence, "Für diese Eingaben extrapoliert das Modell.",
  outside the training range. It repeated the domain sentence and was removed.
- **Template wording is not verified either.** Outside the training range the domain
  sentence of the finding reads "…; die Prognose ist daher besonders unsicher". That causal
  statement is template wording kept from v4, not a measured result. The audit would treat
  the same sentence from a model as unverifiable, because the out-of-range flag does not
  measure the uncertainty. The recorded prompts and the v4 tables depend on this wording, so
  it is unchanged.
- **Audit (post hoc only).** The clause-level verification remains as a separate claim audit
  for the results page, with the review's cheap fixes:
  - a strict "über"/"überschritten" and a non-strict "erreicht";
  - "darunter"/"darüber" read against the threshold named in the sentence;
  - negation limited to the claim's own phrase, with other negators and a "dass" clause
    after a negated or denying clause making the claim unverifiable;
  - a modal verb weakening only the containment reading, never "garantiert";
  - explanations of the uncertainty by the inputs never verified;
  - no exemption for "wie", "bei", "um" or counterfactuals.

  Conditions ("wenn", "falls") together with their main clause, and indirect questions
  ("ob"), assert nothing. Risk statements, certainty, quality judgments and claims about an
  absent analysis are never verified. The audit has known gaps and gates nothing.

### Versioning and the published results

- `check_narrative_text` and `check_narrative` take `version` (default 4); the v4 code path
  is unchanged. v5 needs no fact sheet.
- `report compare` always scores with v4 (`COMPARISON_NARRATIVE_CHECKER`), live or replay.
  The published GPU and laptop tables and replay files re-score byte-identically on every
  platform. A smoke test replays both runs into a copy of the results page and compares
  its bytes by digest.
- The comparison figures are byte-identical only on the platform that rendered them
  (Windows); Agg and zlib output differs elsewhere. On every platform the test checks the
  figure structurally: the plotting call must receive exactly the metrics, subtitle and
  CPU-only flag recorded in `comparison.json`. On Windows a second test also compares the
  PNG digests.
- No generation is scored under v5. `baulens report recheck` applies v5 and the audit
  offline to the recorded final narratives that v4 accepted and writes a separately labelled
  section of [`docs/results/report.md`](../results/report.md). It writes the page only when
  the models, cases and recorded replies match the published run's `comparison.json`, and
  otherwise writes a scratch file under the artifacts directory.

### Delivery path

- `ReportConfig.narrative_checker` defaults to **5 for new live narratives** (`report generate
  --narrative llm` with a live model, API `source="live"`). A narrative v5 rejects gets the
  usual single correction, which names the banned cue and says that the fact is in the
  code-rendered findings. If the corrected draft fails again, the template narrative is
  delivered, labelled as such. `narrative_checker: 4` restores the old behaviour.
- **Replays keep v4**: recorded replies were produced and corrected under v4. Under v5 the
  prompt (findings with the fixed sentences) and the corrections differ, so the recorded
  cases would become replay misses. `generate_report` picks v4 for a `ReplayClient` unless
  told otherwise. The API re-checks a delivered narrative with the version that gated it.

## Consequences

- On the laptop recording, v5 rejects 8 of the 11 accepted narratives: the 8 in which the
  hand review found risk or prediction-quality problems. It keeps both narratives the review
  found free of problems. It misses one case whose only problem is a reference to an analysis
  the case does not have, which is outside the three claim types. On the GPU recording it
  rejects 29 of 55 (21 before the widening). These include three near-threshold statements
  that the audit verifies as true, and about four claim-free caveats or recommendations that
  only the widened ban rejects.
- Four labelled sets are reported on the results page. Three are in sample; the rules were
  written with them in view:
  - the development set, written from the claim definitions before the first checker;
  - a second set with the first review's adversarial probes and the ban semantics, written
    before the rework;
  - a third set with the second review's 35 probes and 11 claim-free sentences, committed
    before the widening and labelled for the ban only. The reworked ban caught none of its
    probes.

  On these sets recall is 1.00 only because the rules were fitted to them.
- **The only out-of-sample estimate** is the held-out set `heldout.yaml`: 33 sentences
  written after the rules were frozen at 3ee2948, without reading the rule code. It has 25
  claims and 8 claim-free sentences.

  | Claim type | Claims | Ban alone | Live gate (v4 + ban) |
  | --- | ---: | ---: | ---: |
  | crack_decision | 13 | 7 (0.54) | 9 (0.69) |
  | training_domain | 6 | 3 (0.50) | 3 (0.50) |
  | interval | 6 | 4 (0.67) | 5 (0.83) |
  | all claims | 25 | 14 (0.56) | 17 (0.68) |
  | claim-free, passed | 8 | 8 (1.00) | 7 (0.88) |

  On new wording, the live gate caught about two thirds of the claims. v4 rejects three
  claims the ban misses: "oberhalb der Schranke", "Spalt … detektiert" and "90 Prozent". The
  one claim-free sentence the gate rejects ("nach 28 Tagen") fails v4's numeral rule, not
  the ban. The page lists the eight missed claims verbatim. No rule was changed after the set
  was added, and a test pins both the set and a digest of the rules; changing the rules
  makes these numbers in-sample, and the page must then say so.
- The ban rejects correct and harmless sentences by design, so live acceptance under v5 will
  be lower than under v4. No new generation was scored to measure it.
- Limits: rule-based, German only, three claim types. A claim phrased outside the cues
  passes the ban. English words in the German prose are not matched ("Ein crack ist
  sichtbar" passes). The claim lexicon was written after reading the recorded replies. Verdicts
  on safety, references to absent analyses outside these claims, and unsuitable
  recommendations are still left to the engineer's review that the disclaimer requires.
