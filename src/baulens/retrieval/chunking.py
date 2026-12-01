"""Split cleaned documents into chunks with stable, short IDs.

Chunks never cross a section boundary. Within a section, paragraphs are packed greedily up to
``max_chars``; a paragraph longer than that is split at sentence ends (a single sentence
longer than ``max_chars`` at the last space before the limit). A trailing chunk shorter than
``min_chars`` is merged into its predecessor if the result stays below
``1.5 * max_chars``.

The ID is ``<document id>#<n>`` with ``n`` counting chunks in document order from 1, for
example ``beton#12``. Short IDs are easier for small models to cite verbatim. Together with
the pinned revision, :data:`CHUNKER_VERSION` and the chunk settings they are stable;
:func:`index_digest` fingerprints the whole chunk set, so recorded rankings and replies
are only reused for the exact same chunks.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

from baulens.retrieval.corpus import CLEANER_VERSION, LEAD_SECTION, Document

CHUNKER_VERSION = "paragraph-v1"
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+(?=[A-ZÄÖÜ0-9„(])")
_ABBREVIATIONS = frozenset(
    {"bzw", "ca", "vgl", "usw", "etc", "sog", "ggf", "inkl", "evtl", "max", "min", "mind"}
    | {"nr", "abb", "kap", "bd", "jh", "jhd", "chr", "mio", "mrd", "dr", "prof", "st", "zzgl"}
)


def _sentences(paragraph: str) -> list[str]:
    """Split at sentence ends, but not after abbreviations, initials or ordinal numbers."""
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(paragraph):
        words = paragraph[start : match.start()].split()
        last = words[-1].rstrip(".!?…").lower() if words else ""
        if len(last) <= 1 or last.isdigit() or last in _ABBREVIATIONS:
            continue
        sentences.append(paragraph[start : match.start()])
        start = match.end()
    return [*sentences, paragraph[start:]]


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str
    text: str

    @property
    def heading(self) -> str:
        return self.title if self.section == LEAD_SECTION else f"{self.title} \u2013 {self.section}"

    @property
    def indexed_text(self) -> str:
        """Text that is embedded and indexed: the heading gives a chunk its topic."""
        return f"{self.heading}\n{self.text}"

    @cached_property
    def sha256(self) -> str:
        return hashlib.sha256(self.indexed_text.encode("utf-8")).hexdigest()


def _hard_split(sentence: str, max_chars: int) -> list[str]:
    parts = []
    while len(sentence) > max_chars:
        cut = sentence.rfind(" ", 0, max_chars)
        cut = cut if cut > 0 else max_chars
        parts.append(sentence[:cut].strip())
        sentence = sentence[cut:].strip()
    return [*parts, sentence] if sentence else parts


def _units(paragraph: str, max_chars: int) -> list[str]:
    """Pieces of a paragraph, each at most ``max_chars`` long."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    units: list[str] = []
    current = ""
    for sentence in _sentences(paragraph):
        for piece in _hard_split(sentence, max_chars):
            if current and len(current) + 1 + len(piece) > max_chars:
                units.append(current)
                current = piece
            else:
                current = f"{current} {piece}" if current else piece
    if current:
        units.append(current)
    return units


def _pack(paragraphs: Sequence[str], max_chars: int, min_chars: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for paragraph in paragraphs:
        for unit in _units(paragraph, max_chars):
            if current and len(current) + 2 + len(unit) > max_chars:
                pieces.append(current)
                current = unit
            else:
                current = f"{current}\n\n{unit}" if current else unit
    if current:
        if (
            pieces
            and len(current) < min_chars
            and len(pieces[-1]) + 2 + len(current) <= (1.5 * max_chars)
        ):
            pieces[-1] = f"{pieces[-1]}\n\n{current}"
        else:
            pieces.append(current)
    return pieces


def chunk_document(document: Document, *, max_chars: int, min_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in document.sections:
        for text in _pack(section.paragraphs, max_chars, min_chars):
            chunks.append(
                Chunk(
                    id=f"{document.id}#{len(chunks) + 1}",
                    doc_id=document.id,
                    title=document.title,
                    section=section.path,
                    text=text,
                )
            )
    return chunks


def chunk_corpus(documents: Sequence[Document], *, max_chars: int, min_chars: int) -> list[Chunk]:
    if min_chars >= max_chars:
        raise ValueError("min_chars must be smaller than max_chars")
    return [
        chunk
        for document in documents
        for chunk in chunk_document(document, max_chars=max_chars, min_chars=min_chars)
    ]


def index_digest(chunks: Sequence[Chunk]) -> str:
    """Fingerprint of the chunk set: versions, IDs and text digests in order."""
    payload = {
        "cleaner": CLEANER_VERSION,
        "chunker": CHUNKER_VERSION,
        "chunks": [[chunk.id, chunk.sha256] for chunk in chunks],
    }
    canonical = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
