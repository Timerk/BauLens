"""Post-hoc re-check of recorded narratives with narrative checker v5 (ADR 0008).

The published comparison is scored with checker v4. This module replays each model's recorded
narrative replies exactly as the comparison does (v4, so the recorded correction paths are
followed) and takes the final narrative of every case v4 *accepted*. On it, it runs

- the live check of checker v5 (v4 plus the claim ban), which says whether the narrative
  would have been delivered under v5, and
- the claim audit, which verifies each claim against the facts of the case and so says
  how many of the banned claims were actually wrong.

No model is called and no v4 number changes. The result is a separately labelled section of
``docs/results/report.md``; it is published only for the configuration, cases and replies of
the published run (:func:`publication_mismatch`).
"""

import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from baulens.config import ReportConfig
from baulens.paths import project_path
from baulens.report.claims import CLAIM_TYPES, ClaimType
from baulens.report.compare import (
    RECORDING_MANIFEST,
    RecordedComparison,
    _input_digests,
    _reply_digests,
)
from baulens.report.facts import build_facts
from baulens.report.generate import generate_report
from baulens.report.labelled import (
    CLAIM_SEMANTICS,
    ClaimSemantics,
    claim_set_summary,
    evaluate_claim_set,
    load_claim_set,
)
from baulens.report.metrics import TEMPLATE_ROW
from baulens.report.narrative import (
    COMPARISON_NARRATIVE_CHECKER,
    LATEST_NARRATIVE_CHECKER,
    audit_claim_text,
    check_narrative,
)
from baulens.report.replay import ReplayClient
from baulens.report.schemas import NARRATIVE_SECTIONS
from baulens.schemas import InspectionInput

CLAIM_SET_PATH = Path("data/report_claims/labelled.yaml")
REVIEW_SET_PATH = Path("data/report_claims/review_round1.yaml")
REVIEW2_SET_PATH = Path("data/report_claims/review_round2.yaml")
# Written after the rules were frozen. Never tune a cue, context pattern or lexicon on it:
# its results are the only out-of-sample estimate, and a test pins its digest.
HELDOUT_SET_PATH = Path("data/report_claims/heldout.yaml")
_CLAIM_TYPE: dict[str, ClaimType] = {name: name for name in CLAIM_TYPES}


class BanHit(BaseModel):
    """The cues the claim ban finds in one accepted v4 narrative."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    case_id: str
    cues: list[tuple[ClaimType, str]]


class AuditFinding(BaseModel):
    """A claim the audit could not verify against the facts of the case."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    case_id: str
    claim: ClaimType
    section: str
    text: str
    reason: str


class RecheckRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    cases: int
    replay_misses: int
    accepted_v4: int
    rejected_v5: list[str]
    """Case ids of accepted v4 narratives that checker v5 (the ban) rejects."""
    rejected_by_type: dict[ClaimType, int]
    """Cases with at least one banned claim of the type (a case can count for several)."""
    audit_unverified: list[str]
    """Case ids with at least one claim the audit could not verify."""
    audit_verified: int
    """Claims the audit verified against the facts."""


class Recheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rows: list[RecheckRow]
    ban_hits: list[BanHit]
    audit_findings: list[AuditFinding]


def recheck_recorded(config: ReportConfig, cases: Sequence[InspectionInput]) -> Recheck:
    """Re-check every accepted recorded narrative of ``config``'s models (ban and audit)."""
    directory = project_path(config.replay_dir)
    rows: list[RecheckRow] = []
    hits: list[BanHit] = []
    findings: list[AuditFinding] = []
    for model in config.models:
        client = ReplayClient.from_directory(directory, model)
        accepted = misses = verified = 0
        rejected: list[str] = []
        unverified_cases: list[str] = []
        by_type = dict.fromkeys(CLAIM_TYPES, 0)
        for case in cases:
            result = generate_report(
                case,
                client,
                config,
                narrative_source="llm",
                mode="narrative",
                narrative_checker=COMPARISON_NARRATIVE_CHECKER,
            )
            misses += result.status == "replay_miss"
            if result.status != "accepted" or result.candidate is None:
                continue
            sections = result.candidate.draft.sections()
            narrative = {name: sections[name] for name in NARRATIVE_SECTIONS if name in sections}
            accepted += 1
            banned = [
                check
                for check in check_narrative(narrative, version=LATEST_NARRATIVE_CHECKER).checks
                if check.kind == "claim"
            ]
            if banned:
                rejected.append(case.case_id)
                for claim_type in {_CLAIM_TYPE[check.value or ""] for check in banned}:
                    by_type[claim_type] += 1
                hits.append(
                    BanHit(
                        model=model,
                        case_id=case.case_id,
                        cues=[(_CLAIM_TYPE[check.value or ""], check.text) for check in banned],
                    )
                )
            sheet = build_facts(
                case, crack_near_threshold_logit_delta=config.crack_near_threshold_logit_delta
            )
            audited = [
                check
                for name, text in narrative.items()
                for check in audit_claim_text(text, sheet, section=name).checks
            ]
            verified += sum(check.status == "ok" for check in audited)
            wrong = [check for check in audited if check.status != "ok"]
            if wrong:
                unverified_cases.append(case.case_id)
            findings += [
                AuditFinding(
                    model=model,
                    case_id=case.case_id,
                    claim=_CLAIM_TYPE[check.value or ""],
                    section=check.section,
                    text=check.text,
                    reason=check.reason,
                )
                for check in wrong
            ]
        rows.append(
            RecheckRow(
                model=model,
                cases=len(cases),
                replay_misses=misses,
                accepted_v4=accepted,
                rejected_v5=rejected,
                rejected_by_type=by_type,
                audit_unverified=unverified_cases,
                audit_verified=verified,
            )
        )
    return Recheck(rows=rows, ban_hits=hits, audit_findings=findings)


def recheck_block(recheck: Recheck, config_path: Path) -> str:
    """The Markdown block for the results page."""
    config_name = config_path.as_posix()
    lines = [
        f"_Post-hoc re-check by `baulens report recheck --config {config_name}`: checker v5 "
        "(v4 plus the claim ban) and the claim audit, applied offline to the recorded final "
        "narrative of every case that checker v4 accepted. No new generations; the v4 table "
        "is unchanged._",
        "",
        "| Model | Accepted under v4 | Rejected by v5 | Crack decision | Training domain | "
        "Interval | Audit: cases with an unverified claim | Audit: verified claims |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in recheck.rows:
        counts = " | ".join(str(row.rejected_by_type[claim]) for claim in CLAIM_TYPES)
        lines.append(
            f"| {row.model} | {row.accepted_v4} | {len(row.rejected_v5)} | {counts} | "
            f"{len(row.audit_unverified)} | {row.audit_verified} |"
        )
    misses = sum(row.replay_misses for row in recheck.rows)
    if misses:
        lines += ["", f"Replay misses: {misses} (excluded)."]
    if recheck.ban_hits:
        lines += ["", "Banned cues (model, case: cue and claim type):", ""]
        lines += [
            f"- {hit.model} {hit.case_id}: "
            + ", ".join(f"„{text}“ ({claim})" for claim, text in dict.fromkeys(hit.cues))
            for hit in recheck.ban_hits
        ]
    if recheck.audit_findings:
        lines += [
            "",
            "Audit, claims not verified (model, case, section, claim type: cue, reason):",
            "",
        ]
        lines += [
            f"- {f.model} {f.case_id}, {f.section}, {f.claim}: „{f.text}“, {f.reason}"
            for f in recheck.audit_findings
        ]
    return "\n".join(lines) + "\n"


# (path, description, semantics); the third set labels only the ban
CLAIM_SETS: tuple[tuple[Path, str, tuple[ClaimSemantics, ...]], ...] = (
    (
        CLAIM_SET_PATH,
        "written from the claim definitions during development, before the first checker",
        CLAIM_SEMANTICS,
    ),
    (
        REVIEW_SET_PATH,
        "a code review's adversarial probes plus sentences for the ban semantics, written "
        "before the rework",
        CLAIM_SEMANTICS,
    ),
    (
        REVIEW2_SET_PATH,
        "a second code review's probes plus claim-free sentences that must pass, written before "
        "the ban was widened; labelled for the ban only",
        ("ban", "gate"),
    ),
)


def _rate(hits: int, total: int) -> str:
    return f"{hits} / {total} ({hits / total:.2f})" if total else "0 / 0"


def heldout_block(path: Path = HELDOUT_SET_PATH) -> str:
    """Recall per claim type and the clean pass rate on the held-out set, ban and live gate,
    with every missed claim and every rejected claim-free sentence verbatim."""
    full = project_path(path)
    data = load_claim_set(full)
    ban = {row.claim: row for row in evaluate_claim_set(full, "ban")}
    gate = {row.claim: row for row in evaluate_claim_set(full, "gate")}
    clean = sum(not s.violation("ban") for s in data.sentences)
    lines = [
        f"`{path.as_posix()}` ({len(data.sentences)} sentences; written after the rules were "
        "frozen, without reading the rule code; **the only out-of-sample estimate**):",
        "",
        "| Claim type | Claims | Ban alone: caught (recall) | Live gate (v4 + ban): caught "
        "(recall) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for claim, row in ban.items():  # the claim types, then "all"
        positives = row.true_positives + len(row.false_negatives)
        lines.append(
            f"| {claim} | {positives} | {_rate(row.true_positives, positives)} | "
            f"{_rate(gate[claim].true_positives, positives)} |"
        )
    lines.append(
        f"| claim-free, passed | {clean} | "
        f"{_rate(clean - len(ban['all'].false_positives), clean)} | "
        f"{_rate(clean - len(gate['all'].false_positives), clean)} |"
    )
    missed_by_gate = gate["all"].false_negatives
    lines += ["", "Claims the live gate misses:", ""]
    lines += [f"- „{text}“" for text in missed_by_gate]
    lines += ["", "Claims the ban alone misses but checker v4 rejects:", ""]
    lines += [f"- „{text}“" for text in ban["all"].false_negatives if text not in missed_by_gate]
    if gate["all"].false_positives:
        lines += ["", "Claim-free sentences the live gate rejects:", ""]
        lines += [
            f"- „{text}“ ({'ban' if text in ban['all'].false_positives else 'checker v4'})"
            for text in gate["all"].false_positives
        ]
    return "\n".join(lines) + "\n"


def claim_set_block() -> str:
    """Precision and recall of the ban, the live gate and the audit on the in-sample labelled
    sets, then the held-out set."""
    parts = ["**In sample** (the rules were written with these sets in view):\n"]
    for path, title, semantics in CLAIM_SETS:
        full = project_path(path)
        results = {name: evaluate_claim_set(full, name) for name in semantics}
        count = len(load_claim_set(full).sentences)
        parts.append(f"`{path.as_posix()}` ({count} sentences; {title}):\n")
        parts.append(claim_set_summary(results))
    parts.append("**Held out** (no rule was changed after this set was written):\n")
    parts.append(heldout_block())
    return "\n".join(parts)


def render_blocks(text: str, blocks: dict[str, str]) -> str | None:
    """Replace each ``<!-- name:begin -->…<!-- name:end -->`` block; None if one is missing."""
    for name, block in blocks.items():
        begin, end = f"<!-- {name}:begin -->", f"<!-- {name}:end -->"
        pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
        matches = list(pattern.finditer(text))
        if len(matches) != 1:
            return None
        start, stop = matches[0].span()
        text = f"{text[:start]}{begin}\n{block.strip()}\n{end}{text[stop:]}"
    return text


def recheck_marker(config: ReportConfig) -> str:
    return f"recheck-v5:{config.results_section or 'default'}"


def publication_mismatch(config: ReportConfig, cases: Sequence[InspectionInput]) -> str | None:
    """Why a re-check of ``config`` must not go on the results page, or None if it may.

    The page's re-check section belongs to the published run: the models, cases and recorded
    replies must be the ones its ``comparison.json`` records.
    """
    path = project_path(config.replay_dir) / RECORDING_MANIFEST
    if not path.is_file():
        return f"no published run ({path.name} missing in {config.replay_dir.as_posix()})"
    recorded = RecordedComparison.model_validate_json(path.read_bytes())
    published = list(
        dict.fromkeys(row.model for row in recorded.metrics if row.model != TEMPLATE_ROW)
    )
    if list(config.models) != published:
        return f"models {list(config.models)} differ from the published run {published}"
    if recorded.inputs != _input_digests(cases):
        return "the cases differ from the published run"
    if recorded.reply_digests != _reply_digests(config):
        return "the recorded replies differ from the published run"
    return None


def scratch_path(config: ReportConfig) -> Path:
    """Where a re-check that may not be published is written instead."""
    name = recheck_marker(config).replace(":", "-")
    return project_path(config.artifacts_dir) / "recheck" / f"{name}.md"
