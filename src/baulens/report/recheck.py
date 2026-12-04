"""Post-hoc re-check of recorded narratives with narrative checker v5 (ADR 0008).

The published comparison is scored with checker v4. This module replays each model's recorded
narrative replies exactly as the comparison does (v4, so the recorded correction paths are
followed), takes the final narrative of every case v4 *accepted* and runs the v5 check on it.
No model is called and no v4 number changes; the result is a separately labelled section of
``docs/results/report.md``.
"""

import re
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from baulens.config import ReportConfig
from baulens.paths import project_path
from baulens.report.claims import CLAIM_TYPES, ClaimType
from baulens.report.facts import build_facts
from baulens.report.generate import generate_report
from baulens.report.labelled import claim_set_summary, evaluate_claim_set
from baulens.report.narrative import (
    COMPARISON_NARRATIVE_CHECKER,
    LATEST_NARRATIVE_CHECKER,
    check_narrative,
)
from baulens.report.replay import ReplayClient
from baulens.report.schemas import NARRATIVE_SECTIONS
from baulens.schemas import InspectionInput

CLAIM_SET_PATH = Path("data/report_claims/labelled.yaml")
_CLAIM_TYPE: dict[str, ClaimType] = {name: name for name in CLAIM_TYPES}


class RecheckFinding(BaseModel):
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
    """Case ids of accepted v4 narratives that v5 rejects."""
    rejected_by_type: dict[ClaimType, int]
    """Cases with at least one unverified claim of the type (a case can count for several)."""
    verified_claims: int
    """Claims in the accepted narratives that v5 verified against the facts."""


class Recheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rows: list[RecheckRow]
    findings: list[RecheckFinding]


def recheck_recorded(config: ReportConfig, cases: Sequence[InspectionInput]) -> Recheck:
    """Re-check every accepted recorded narrative of ``config``'s models with checker v5."""
    directory = project_path(config.replay_dir)
    rows: list[RecheckRow] = []
    findings: list[RecheckFinding] = []
    for model in config.models:
        client = ReplayClient.from_directory(directory, model)
        accepted = misses = verified = 0
        rejected: list[str] = []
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
            sheet = build_facts(
                case, crack_near_threshold_logit_delta=config.crack_near_threshold_logit_delta
            )
            checked = check_narrative(narrative, version=LATEST_NARRATIVE_CHECKER, sheet=sheet)
            claims = [check for check in checked.checks if check.kind == "claim"]
            verified += sum(check.status == "ok" for check in claims)
            unverified = [check for check in claims if check.status != "ok"]
            if not unverified:
                continue
            rejected.append(case.case_id)
            for claim_type in {_CLAIM_TYPE[check.value or ""] for check in unverified}:
                by_type[claim_type] += 1
            findings += [
                RecheckFinding(
                    model=model,
                    case_id=case.case_id,
                    claim=_CLAIM_TYPE[check.value or ""],
                    section=check.section,
                    text=check.text,
                    reason=check.reason,
                )
                for check in unverified
            ]
        rows.append(
            RecheckRow(
                model=model,
                cases=len(cases),
                replay_misses=misses,
                accepted_v4=accepted,
                rejected_v5=rejected,
                rejected_by_type=by_type,
                verified_claims=verified,
            )
        )
    return Recheck(rows=rows, findings=findings)


def recheck_block(recheck: Recheck, config_path: Path) -> str:
    """The Markdown block for the results page."""
    config_name = config_path.as_posix()
    lines = [
        f"_Post-hoc re-check by `baulens report recheck --config {config_name}`: narrative "
        "checker v5 applied offline to the recorded final narrative of every case that "
        "checker v4 accepted. No new generations; the v4 table is unchanged._",
        "",
        "| Model | Accepted under v4 | Rejected by v5 | Crack decision | Training domain | "
        "Interval | Verified claims |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in recheck.rows:
        counts = " | ".join(str(row.rejected_by_type[claim]) for claim in CLAIM_TYPES)
        lines.append(
            f"| {row.model} | {row.accepted_v4} | {len(row.rejected_v5)} | {counts} | "
            f"{row.verified_claims} |"
        )
    misses = sum(row.replay_misses for row in recheck.rows)
    if misses:
        lines += ["", f"Replay misses: {misses} (excluded)."]
    if recheck.findings:
        lines += ["", "Unverified claims (model, case, claim type: cue, reason):", ""]
        lines += [
            f"- {f.model} {f.case_id}, {f.claim}: „{f.text}“, {f.reason}" for f in recheck.findings
        ]
    return "\n".join(lines) + "\n"


def claim_set_block() -> str:
    rows = evaluate_claim_set(project_path(CLAIM_SET_PATH))
    return claim_set_summary(rows)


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
