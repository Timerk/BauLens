"""Answer a question from retrieved chunks and deliver only answers that pass the checker.

The model gets the question and the top retrieved chunks with their IDs and replies with a
JSON object ``{"beantwortbar": bool, "antwort": str, "quellen": [chunk IDs]}``. The JSON
schema restricts ``quellen`` to the retrieved IDs, so a grammar-constrained server cannot
emit another ID; the checker verifies it anyway, because a replayed or differently served
reply carries no such guarantee.

Policy (fail closed): one schema retry, then ``invalid``. A refusal (``beantwortbar`` false)
is delivered as a refusal. An answer must pass :func:`baulens.retrieval.checker.check_answer`;
otherwise the model gets one correction listing the violations, and if that fails too the
delivered output is a refusal (``rejected``). Errors and replay misses are refusals as well.
Nothing that failed a check is ever delivered as an answer.
"""

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from string import Template
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from baulens.config import RetrievalConfig
from baulens.report.clients import GenerationOptions, LLMClient, LLMError
from baulens.report.prompting import ChatMessage
from baulens.report.replay import (
    RecordingClient,
    ReplayClient,
    ReplayMissError,
    request_key,
)
from baulens.retrieval.checker import AnswerCheck, check_answer, describe
from baulens.retrieval.chunking import Chunk

MAX_ANSWER_CHARS = 1200
REFUSAL = "Keine belegte Antwort: Die gefundenen Textstellen beantworten die Frage nicht."
REJECTED = (
    "Keine belegte Antwort: Der Antwortentwurf enthielt Angaben, die sich nicht auf die "
    "zitierten Textstellen stützen."
)
UNAVAILABLE = "Keine Antwort: Das Sprachmodell war nicht verfügbar."

AnswerStatus = Literal["answered", "refused", "rejected", "invalid", "error", "replay_miss"]


class AnswerDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    beantwortbar: bool
    antwort: str = Field(max_length=MAX_ANSWER_CHARS)
    quellen: list[str] = Field(max_length=20)


class DraftError(ValueError):
    """The reply is not a valid answer object."""


@dataclass(frozen=True)
class AnswerPrompt:
    version: str
    digest: str
    system: str
    user: str
    excerpt: str
    schema_retry: str
    correction: str

    @property
    def prompt_version(self) -> str:
        return f"{self.version}+{self.digest[:8]}"


@cache
def load_prompt(name: str = "answer_v1") -> AnswerPrompt:
    raw = resources.files("baulens.retrieval").joinpath("prompts", f"{name}.yaml").read_bytes()
    data = yaml.safe_load(raw.decode("utf-8"))
    return AnswerPrompt(
        version=str(data["version"]),
        digest=hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
        system=str(data["system"]).strip(),
        user=str(data["user"]).strip(),
        excerpt=str(data["excerpt"]),
        schema_retry=str(data["schema_retry"]).strip(),
        correction=str(data["correction"]).strip(),
    )


def answer_schema(chunk_ids: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "beantwortbar": {"type": "boolean"},
            "antwort": {"type": "string", "maxLength": MAX_ANSWER_CHARS},
            "quellen": {
                "type": "array",
                "items": {"type": "string", "enum": list(chunk_ids)},
                "maxItems": len(chunk_ids),
            },
        },
        "required": ["beantwortbar", "antwort", "quellen"],
        "additionalProperties": False,
    }


def initial_messages(
    question: str, contexts: Sequence[Chunk], prompt: AnswerPrompt
) -> list[ChatMessage]:
    excerpts = "\n\n".join(
        Template(prompt.excerpt).substitute(id=chunk.id, heading=chunk.heading, text=chunk.text)
        for chunk in contexts
    )
    user = Template(prompt.user).substitute(question=question.strip(), excerpts=excerpts)
    return [
        ChatMessage(role="system", content=prompt.system),
        ChatMessage(role="user", content=user),
    ]


def parse_answer(text: str) -> AnswerDraft:
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise DraftError(f"kein gültiges JSON ({error.__class__.__name__})") from error
    if not isinstance(data, dict):
        raise DraftError("JSON-Objekt erwartet")
    try:
        draft = AnswerDraft.model_validate(data)
    except ValidationError as error:
        details = "; ".join(
            f"{'.'.join(str(part) for part in item['loc'])}: {item['msg']}"
            for item in error.errors()
        )
        raise DraftError(details) from error
    return draft.model_copy(update={"antwort": draft.antwort.strip()})


def first_call_key(
    model: str, question: str, contexts: Sequence[Chunk], prompt: AnswerPrompt
) -> str:
    """Replay key of the first model call for this question, computed without a model."""
    return request_key(
        model,
        initial_messages(question, contexts, prompt),
        answer_schema([chunk.id for chunk in contexts]),
        input_sha256=input_sha256(question, contexts),
        prompt_version=prompt.prompt_version,
    )


def input_sha256(question: str, contexts: Sequence[Chunk]) -> str:
    """Key of the answering input: the question and the exact retrieved chunks, in order."""
    payload = {"question": question, "contexts": [[c.id, c.sha256] for c in contexts]}
    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Attempt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["initial", "schema_retry", "correction"]
    reply: str
    draft: AnswerDraft | None = None
    error: str | None = None
    check: AnswerCheck | None = None


class AnswerResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: str
    question: str
    model: str
    source: str
    prompt_version: str
    checker_version: int = 1
    input_sha256: str
    retrieved: list[str]
    status: AnswerStatus
    delivered: str
    """The answer text if ``answered``, otherwise a fixed refusal message."""
    citations: list[str] = Field(default_factory=list)
    attempts: list[Attempt] = Field(default_factory=list)
    calls: int = 0
    latency_s: float = 0.0
    eval_count: int = 0
    note: str | None = None

    @property
    def first_check(self) -> AnswerCheck | None:
        """Check of the first schema-valid answering draft (``None`` if the model refused)."""
        for attempt in self.attempts:
            if attempt.check is not None:
                return attempt.check
        return None

    @property
    def model_answer(self) -> str | None:
        """Last answer text the model wrote (also for rejected drafts), for review."""
        for attempt in reversed(self.attempts):
            if attempt.draft is not None and attempt.draft.beantwortbar:
                return attempt.draft.antwort
        return None


def generation_options(config: RetrievalConfig) -> GenerationOptions:
    return GenerationOptions(
        temperature=config.temperature,
        seed=config.seed,
        max_tokens=config.max_tokens,
        num_ctx=config.num_ctx,
    )


def answer_question(
    question_id: str,
    question: str,
    contexts: Sequence[Chunk],
    client: LLMClient,
    config: RetrievalConfig,
    prompt: AnswerPrompt | None = None,
) -> AnswerResult:
    prompt = prompt or load_prompt(config.prompt_template)
    digest = input_sha256(question, contexts)
    if isinstance(client, ReplayClient | RecordingClient):
        client.begin_case(question_id, digest, prompt.prompt_version)
    by_id = {chunk.id: chunk for chunk in contexts}
    schema = answer_schema(list(by_id))
    options = generation_options(config)
    messages = initial_messages(question, contexts, prompt)
    result = AnswerResult(
        question_id=question_id,
        question=question,
        model=client.model,
        source=client.source,
        prompt_version=prompt.prompt_version,
        checker_version=config.checker_version,
        input_sha256=digest,
        retrieved=list(by_id),
        status="error",
        delivered=UNAVAILABLE,
    )
    schema_retries = corrections = 0
    kind: Literal["initial", "schema_retry", "correction"] = "initial"
    while True:
        started = time.perf_counter()
        try:
            response = client.generate(messages, schema, options)
        except ReplayMissError as error:
            result.status, result.note = "replay_miss", str(error)
            return result
        except LLMError as error:
            result.status, result.note = "error", str(error)
            return result
        result.calls += 1
        result.latency_s += response.latency_s or (time.perf_counter() - started)
        result.eval_count += response.eval_count or 0
        messages = [*messages, ChatMessage(role="assistant", content=response.text)]
        try:
            draft = parse_answer(response.text)
        except DraftError as error:
            result.attempts.append(Attempt(kind=kind, reply=response.text, error=str(error)))
            if schema_retries >= config.max_schema_retries:
                result.status, result.delivered = "invalid", REJECTED
                return result
            schema_retries += 1
            kind = "schema_retry"
            messages.append(
                ChatMessage(
                    role="user",
                    content=Template(prompt.schema_retry).substitute(error=str(error)),
                )
            )
            continue
        if not draft.beantwortbar:
            result.attempts.append(Attempt(kind=kind, reply=response.text, draft=draft))
            result.status, result.delivered = "refused", REFUSAL
            return result
        check = check_answer(draft.antwort, draft.quellen, by_id, version=config.checker_version)
        result.attempts.append(Attempt(kind=kind, reply=response.text, draft=draft, check=check))
        if check.passed:
            result.status, result.delivered = "answered", draft.antwort
            result.citations = list(dict.fromkeys(draft.quellen))
            return result
        if corrections >= config.max_correction_retries:
            result.status, result.delivered = "rejected", REJECTED
            return result
        corrections += 1
        kind = "correction"
        violations = "\n".join(f"- {line}" for line in describe(check))
        messages.append(
            ChatMessage(
                role="user", content=Template(prompt.correction).substitute(violations=violations)
            )
        )
