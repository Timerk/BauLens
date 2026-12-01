from pathlib import Path

import httpx
import pytest
from retrieval_helpers import DOCUMENTS, fixture_bytes, fixture_documents, write_manifest

from baulens.data.download import DatasetError, DocumentCorpusSpec, download_dataset
from baulens.retrieval.chunking import chunk_corpus, index_digest
from baulens.retrieval.corpus import LEAD_SECTION, clean_wikitext
from baulens.retrieval.lexical import BM25Index, cistem, tokenize


def _transport(requests: list[str]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        assert request.headers["User-Agent"].startswith("corpus-download/")
        revision = int(request.url.params["oldid"])
        document_id = list(DOCUMENTS)[revision - 1001]
        return httpx.Response(200, content=fixture_bytes(document_id))

    return httpx.MockTransport(respond)


def test_download_documents_verifies_and_reuses(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path / "datasets.yaml")
    requests: list[str] = []
    client = httpx.Client(transport=_transport(requests))

    path = download_dataset("documents", raw_dir=tmp_path, manifest_path=manifest, client=client)
    assert sorted(p.name for p in path.glob("*.wiki")) == [f"{d}.wiki" for d in DOCUMENTS]
    assert len(requests) == 3

    (path / "lehmputz.wiki").write_text("edited", encoding="utf-8")
    download_dataset("documents", raw_dir=tmp_path, manifest_path=manifest, client=client)
    assert len(requests) == 4  # only the changed file is fetched again
    assert (path / "lehmputz.wiki").read_bytes() == fixture_bytes("lehmputz")


def test_download_documents_rejects_a_changed_revision(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path / "datasets.yaml", sha_override={"lehmputz": "0" * 64})
    client = httpx.Client(transport=_transport([]))
    with pytest.raises(DatasetError, match="SHA-256 mismatch for lehmputz"):
        download_dataset("documents", raw_dir=tmp_path, manifest_path=manifest, client=client)
    assert not (tmp_path / "documents" / "lehmputz.wiki").exists()


def test_page_url_names_the_revision() -> None:
    spec = DocumentCorpusSpec.model_validate(
        {
            "kind": "documents",
            "licence": "CC BY-SA 4.0",
            "url_template": "https://de.wikipedia.org/w/index.php?oldid={revision}&action=raw",
            "page_url_template": "https://de.wikipedia.org/w/index.php?title={title}&oldid={revision}",
            "documents": {
                "beton": {"title": "Selbstverdichtender Beton", "revision": 7, "sha256": "a" * 64}
            },
        }
    )
    document = spec.documents["beton"]
    assert spec.url(document).endswith("oldid=7&action=raw")
    assert "title=Selbstverdichtender_Beton&oldid=7" in spec.page_url(document)


def test_cleaner_keeps_prose_and_tables_and_drops_noise() -> None:
    sections = clean_wikitext(fixture_bytes("estrichbeton").decode("utf-8"))
    paths = [section.path for section in sections]
    assert paths == [
        LEAD_SECTION,
        "Herstellung",
        "Herstellung > Nachbehandlung",
        "Eigenschaften",
    ]
    text = "\n".join(p for section in sections for p in section.paragraphs)
    assert "Estrichbeton ist ein fiktiver Baustoff" in text
    assert "Zement, Gesteinskörnungen und Wasser" in text  # link labels kept
    assert "Druckfestigkeit | 30 N/mm²" in text  # one table row per line
    for removed in ("Erfundene Quelle", "Infobox", "Bild, das nicht", "Kategorie", "Beispiel"):
        assert removed not in text


def test_comments_are_removed() -> None:
    sections = clean_wikitext(fixture_bytes("lehmputz").decode("utf-8"))
    assert all("Kommentar" not in p for s in sections for p in s.paragraphs)


def test_chunks_have_stable_ids_and_respect_limits(tmp_path: Path) -> None:
    documents = fixture_documents(tmp_path)
    chunks = chunk_corpus(documents, max_chars=120, min_chars=30)
    assert chunks[0].id == "estrichbeton#1"
    assert next(c.id for c in chunks if c.doc_id == "lehmputz") == "lehmputz#1"
    assert all(len(c.text) <= 180 for c in chunks)  # 1.5 x max after a merge at most
    again = chunk_corpus(fixture_documents(tmp_path), max_chars=120, min_chars=30)
    assert index_digest(chunks) == index_digest(again)
    assert index_digest(chunk_corpus(documents, max_chars=300, min_chars=30)) != index_digest(
        chunks
    )
    # "z. B." and "bzw." do not end a sentence.
    assert any("z. B. in einem erfundenen Merkblatt" in c.text for c in chunks)
    assert any("bzw. mit Folie abgedeckt" in c.text for c in chunks)


def test_chunker_rejects_inverted_limits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="min_chars"):
        chunk_corpus(fixture_documents(tmp_path), max_chars=100, min_chars=100)


@pytest.mark.parametrize(
    "forms",
    [
        ("Beton", "Betone", "Betons", "Betonen"),
        ("Festigkeit", "Festigkeiten"),
        ("Prüfung", "Prüfungen"),
        ("gemischt", "mischt"),
    ],
)
def test_cistem_conflates_inflections(forms: tuple[str, ...]) -> None:
    assert len({cistem(form) for form in forms}) == 1


def test_cistem_folds_umlauts_and_keeps_short_words() -> None:
    assert cistem("Größe") == cistem("grosse")
    assert cistem("Zug") == "zug"


def test_tokenize_drops_stopwords_and_keeps_numbers() -> None:
    assert tokenize("Die Festigkeit von 1.450 °C und 0,45") == ["festigkei", "1450", "0,45"]


def test_bm25_prefers_the_matching_document() -> None:
    index = BM25Index.build(
        ["a", "b", "c"],
        ["Zement und Wasser", "Lehmputz aus Lehm und Sand", "Ziegelsplitt im Recyclingbeton"],
    )
    assert index.search("Woraus besteht Lehmputz?", 3)[0][0] == "b"
    assert index.search("Glas", 3) == []
    with pytest.raises(ValueError, match="differ"):
        BM25Index.build(["a"], [])
