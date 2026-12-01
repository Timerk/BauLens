"""Turn revision-pinned wikitext into clean sections of plain German text.

The cleaner keeps running prose, list items and table rows (one row per line, cells joined
by ``|``) and removes what a reader of the rendered article would not see as body text:
references and footnotes, files and categories, templates (infoboxes, navigation, citation
templates), comments, maths markup and the link and literature sections. Section headings
become a path such as ``Eigenschaften > Druckfestigkeit``.

The output depends only on the input bytes and :data:`CLEANER_VERSION`, so chunk IDs built
from it are stable for a pinned revision.
"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import mwparserfromhell
from mwparserfromhell.nodes import Comment, Heading, Tag, Text, Wikilink
from mwparserfromhell.wikicode import Wikicode

from baulens.data.download import (
    DatasetError,
    DocumentCorpusSpec,
    document_path,
    verify_checksum,
)

CLEANER_VERSION = "wikitext-v1"
LEAD_SECTION = "Einleitung"

_DROPPED_TAGS = frozenset(
    {"ref", "references", "gallery", "math", "chem", "ce", "timeline", "imagemap", "score"}
)
_DROPPED_LINK_PREFIXES = ("datei:", "file:", "bild:", "image:", "kategorie:", "category:")
_SKIPPED_SECTIONS = frozenset(
    {
        "literatur",
        "weblinks",
        "einzelnachweise",
        "siehe auch",
        "anmerkungen",
        "quellen",
        "fußnoten",
        "weiterführende literatur",
        "normen und richtlinien",
    }
)
_EMPTY_BRACKETS = re.compile(r"\(\s*[,;]?\s*\)|\[\s*\]")
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([,.;:!?)])")
_SPACE_AFTER_PAREN = re.compile(r"\([ \t]+")
_SPACES = re.compile(r"[ \t\u00a0\u2009\u202f]+")
_BLANK_LINES = re.compile(r"\n\s*\n+")


@dataclass(frozen=True)
class Section:
    path: str
    """Heading path, for example ``Eigenschaften > Druckfestigkeit``; the lead is
    :data:`LEAD_SECTION`."""
    paragraphs: tuple[str, ...]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    revision: int
    url: str
    sections: tuple[Section, ...]

    @property
    def text(self) -> str:
        return "\n\n".join(p for section in self.sections for p in section.paragraphs)


def _drop_noise(code: Wikicode) -> None:
    for node in code.filter(recursive=True):
        drop = False
        if isinstance(node, Comment):
            drop = True
        elif isinstance(node, Tag):
            drop = str(node.tag).strip().lower() in _DROPPED_TAGS
        elif isinstance(node, Wikilink):
            drop = str(node.title).strip().lower().startswith(_DROPPED_LINK_PREFIXES)
        if drop:
            try:
                code.remove(node)
            except ValueError:  # already removed together with its parent
                continue


def _cell_text(cell: Tag) -> str:
    return " ".join(cell.contents.strip_code(normalize=True, collapse=True).split())


def _flatten_tables(code: Wikicode) -> None:
    """Replace each table by one line per row with ``|`` between the cells."""
    tables = [node for node in code.filter_tags(recursive=True) if str(node.tag).lower() == "table"]
    for table in reversed(tables):  # inner tables first
        lines: list[str] = []
        for node in table.contents.filter_tags(recursive=False):
            tag = str(node.tag).lower()
            if tag == "caption":
                lines.append(_cell_text(node))
            elif tag == "tr":
                cells = [
                    _cell_text(cell)
                    for cell in node.contents.filter_tags(recursive=False)
                    if str(cell.tag).lower() in {"td", "th"}
                ]
                if any(cells):
                    lines.append(" | ".join(cells))
        try:
            code.replace(table, Text("\n\n" + "\n".join(lines) + "\n\n"))
        except ValueError:
            continue


def _tidy(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    lines = []
    for line in text.split("\n"):
        line = _SPACES.sub(" ", line)
        line = _EMPTY_BRACKETS.sub("", line)
        line = _SPACE_AFTER_PAREN.sub("(", line)
        line = _SPACE_BEFORE_PUNCT.sub(r"\1", line)
        lines.append(_SPACES.sub(" ", line).strip())
    return "\n".join(lines)


def _paragraphs(code: Wikicode) -> tuple[str, ...]:
    text = _tidy(code.strip_code(normalize=True, collapse=True))
    paragraphs = []
    for block in _BLANK_LINES.split(text):
        block = block.strip()
        # A paragraph needs a word of at least three letters; leftovers such as "|" or a
        # stray caption fragment are dropped.
        if block and re.search(r"[A-Za-zÄÖÜäöüß]{3}", block):
            paragraphs.append(block)
    return tuple(paragraphs)


def clean_wikitext(wikitext: str) -> list[Section]:
    """Split wikitext into heading paths and plain-text paragraphs."""
    code = mwparserfromhell.parse(wikitext.replace("\r\n", "\n"))
    _drop_noise(code)
    _flatten_tables(code)
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    for section in code.get_sections(flat=True, include_lead=True):
        headings = section.filter_headings(recursive=False)
        if headings and section.nodes and isinstance(section.nodes[0], Heading):
            heading = headings[0]
            title = " ".join(heading.title.strip_code().split()) or "Abschnitt"
            while stack and stack[-1][0] >= heading.level:
                stack.pop()
            stack.append((heading.level, title))
            section = Wikicode(section.nodes[1:])
            path = " > ".join(name for _, name in stack)
        else:
            path = LEAD_SECTION
        if any(name.lower() in _SKIPPED_SECTIONS for _, name in stack) and path != LEAD_SECTION:
            continue
        paragraphs = _paragraphs(section)
        if paragraphs:
            sections.append(Section(path=path, paragraphs=paragraphs))
    return sections


def load_corpus(spec: DocumentCorpusSpec, directory: Path) -> list[Document]:
    """Read, verify and clean every document of the manifest from ``directory``, in ID order.

    Raises :class:`FileNotFoundError` for a missing file and
    :class:`baulens.data.download.DatasetError` for a file whose SHA-256 differs from the
    manifest.
    """
    documents = []
    for document_id, document in sorted(spec.documents.items()):
        path = document_path(directory, document_id)
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} is missing; run `baulens data download documents` first"
            )
        # The download verified the file; verify again, since it may have changed since.
        if not verify_checksum(path, document.sha256):
            raise DatasetError(
                f"SHA-256 mismatch for {path.name} (revision {document.revision}); move it "
                "aside and run `baulens data download documents`"
            )
        sections = clean_wikitext(path.read_text(encoding="utf-8"))
        documents.append(
            Document(
                id=document_id,
                title=document.title,
                revision=document.revision,
                url=spec.page_url(document),
                sections=tuple(sections),
            )
        )
    return documents
