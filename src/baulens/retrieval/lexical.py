"""BM25 over German text with the CISTEM stemmer.

CISTEM (Weissweiler and Fraser, 2017, "Developing a Stemmer for German Based on a
Comparative Analysis of Publicly Available Stemmers") is a short rule-based stemmer that
scored best among the published German stemmers in its authors' comparison. It is
implemented here from the paper in its case-insensitive variant. BM25 uses the Okapi
weighting with the non-negative IDF ``ln(1 + (N - df + 0.5) / (df + 0.5))``.

German compounds ("Betondruckfestigkeit") are not split, so a query word that appears in
a document only inside a compound does not match. This is a known weakness of the lexical
baseline and one reason to compare it with dense retrieval.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

_TOKEN = re.compile(r"[0-9]+(?:[.,][0-9]+)*|[^\W\d_]+", re.UNICODE)
_DOUBLE = re.compile(r"(.)\1")
_STAR = re.compile(r"(.)\*")

STOPWORDS = frozenset(
    (
        "aber",
        "alle",
        "allem",
        "allen",
        "aller",
        "alles",
        "als",
        "also",
        "am",
        "an",
        "ander",
        "andere",
        "anderem",
        "anderen",
        "anderer",
        "anderes",
        "auch",
        "auf",
        "aus",
        "bei",
        "beim",
        "bin",
        "bis",
        "bist",
        "da",
        "damit",
        "dann",
        "das",
        "dass",
        "dem",
        "den",
        "denn",
        "der",
        "des",
        "dessen",
        "die",
        "dies",
        "diese",
        "diesem",
        "diesen",
        "dieser",
        "dieses",
        "doch",
        "dort",
        "du",
        "durch",
        "ein",
        "eine",
        "einem",
        "einen",
        "einer",
        "eines",
        "er",
        "es",
        "etwa",
        "euch",
        "für",
        "gegen",
        "hat",
        "hatte",
        "hätte",
        "ich",
        "ihm",
        "ihn",
        "ihr",
        "im",
        "in",
        "ins",
        "ist",
        "ja",
        "je",
        "jede",
        "jedem",
        "jeden",
        "jeder",
        "jedes",
        "kann",
        "kein",
        "keine",
        "können",
        "man",
        "mit",
        "muss",
        "nach",
        "nicht",
        "noch",
        "nur",
        "ob",
        "oder",
        "ohne",
        "sehr",
        "sein",
        "seine",
        "sich",
        "sie",
        "sind",
        "so",
        "solche",
        "sollte",
        "sowie",
        "über",
        "um",
        "und",
        "uns",
        "unter",
        "vom",
        "von",
        "vor",
        "war",
        "waren",
        "was",
        "weil",
        "welche",
        "welchem",
        "welchen",
        "welcher",
        "welches",
        "wenn",
        "wer",
        "werden",
        "wie",
        "wird",
        "wo",
        "wurde",
        "wurden",
        "zu",
        "zum",
        "zur",
        "zwischen",
        "bzw",
        "z",
        "b",
        "ca",
    )
)


def cistem(word: str) -> str:
    """Stem one lower-cased German word (case-insensitive CISTEM)."""
    word = word.lower().replace("ü", "u").replace("ö", "o").replace("ä", "a").replace("ß", "ss")
    if word.startswith("ge") and len(word) >= 6:
        word = word[2:]
    word = word.replace("sch", "$").replace("ei", "%").replace("ie", "&")
    word = _DOUBLE.sub(r"\1*", word)
    while len(word) > 3:
        if len(word) > 5 and word[-2:] in {"em", "er", "nd"}:
            word = word[:-2]
        elif word[-1] in "tesn":
            word = word[:-1]
        else:
            break
    word = _STAR.sub(r"\1\1", word)
    return word.replace("$", "sch").replace("%", "ei").replace("&", "ie")


def tokenize(text: str) -> list[str]:
    """Lower-case word and number tokens without stopwords; words are stemmed."""
    tokens = []
    for match in _TOKEN.finditer(text.lower()):
        token = match.group()
        if token[0].isdigit():
            tokens.append(token.replace(".", ""))
        elif token not in STOPWORDS and len(token) > 1:
            tokens.append(cistem(token))
    return tokens


@dataclass(frozen=True)
class BM25Index:
    """Okapi BM25 over pre-tokenised documents."""

    ids: tuple[str, ...]
    term_counts: tuple[Counter[str], ...]
    lengths: tuple[int, ...]
    document_frequency: Counter[str]
    k1: float = 1.5
    b: float = 0.75

    @classmethod
    def build(
        cls, ids: Sequence[str], texts: Sequence[str], *, k1: float = 1.5, b: float = 0.75
    ) -> "BM25Index":
        if len(ids) != len(texts):
            raise ValueError("ids and texts differ in length")
        counts = tuple(Counter(tokenize(text)) for text in texts)
        frequency: Counter[str] = Counter()
        for count in counts:
            frequency.update(count.keys())
        return cls(
            ids=tuple(ids),
            term_counts=counts,
            lengths=tuple(sum(count.values()) for count in counts),
            document_frequency=frequency,
            k1=k1,
            b=b,
        )

    def scores(self, query: str) -> list[float]:
        terms = set(tokenize(query))
        total = len(self.ids)
        mean_length = (sum(self.lengths) / total) if total else 0.0
        scores = [0.0] * total
        for term in terms:
            df = self.document_frequency.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            for index, count in enumerate(self.term_counts):
                tf = count.get(term, 0)
                if tf:
                    norm = 1 - self.b + self.b * self.lengths[index] / mean_length
                    scores[index] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return scores

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        """Best ``limit`` chunks; ties keep index order so rankings are deterministic."""
        scored = [(score, index) for index, score in enumerate(self.scores(query)) if score > 0]
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [(self.ids[index], score) for score, index in scored[:limit]]
