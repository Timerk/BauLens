"""Text embeddings from a local Ollama model, with an on-disk cache and a test double."""

import hashlib
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np
import numpy.typing as npt

from baulens.report.clients import LLMError

Matrix = npt.NDArray[np.float32]


class Embedder(Protocol):
    @property
    def model(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> Matrix: ...


class OllamaEmbedder:
    """``POST /api/embed`` with a batch of inputs; returns one row per text."""

    def __init__(
        self,
        host: str,
        model: str,
        *,
        timeout_s: float = 600.0,
        keep_alive: str = "10m",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._model = model
        self._keep_alive = keep_alive
        self._http = httpx.Client(
            base_url=host.rstrip("/"), timeout=httpx.Timeout(timeout_s), transport=transport
        )

    @property
    def model(self) -> str:
        return self._model

    def close(self) -> None:
        self._http.close()

    def embed(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        payload = {
            "model": self._model,
            "input": list(texts),
            "truncate": True,
            "keep_alive": self._keep_alive,
        }
        try:
            response = self._http.post("/api/embed", json=payload)
        except httpx.HTTPError as error:
            raise LLMError(f"Ollama embedding request failed: {error}") from error
        if response.status_code != httpx.codes.OK:
            raise LLMError(f"Ollama returned HTTP {response.status_code}: {response.text[:300]}")
        try:
            data = response.json()
        except ValueError as error:
            raise LLMError("Ollama returned an undecodable embedding response") from error
        rows = data.get("embeddings") if isinstance(data, dict) else None
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise LLMError("Ollama embedding response has the wrong number of rows")
        try:
            matrix = np.asarray(rows, dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise LLMError("Ollama embedding response is not a numeric matrix") from error
        if matrix.ndim != 2 or matrix.size == 0 or not np.isfinite(matrix).all():
            raise LLMError("Ollama embedding response is not a finite matrix")
        return matrix


class HashEmbedder:
    """Deterministic bag-of-words vectors for tests: shared words give similar vectors."""

    def __init__(self, dimensions: int = 64, *, model: str = "hash") -> None:
        self._dimensions = dimensions
        self._model = model
        self.calls = 0

    @property
    def model(self) -> str:
        return self._model

    def embed(self, texts: Sequence[str]) -> Matrix:
        self.calls += 1
        matrix = np.zeros((len(texts), self._dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                digest = hashlib.sha256(word.strip(".,;:!?()„“").encode()).digest()
                matrix[row, digest[0] % self._dimensions] += 1.0
        return matrix


def normalize_rows(matrix: Matrix) -> Matrix:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1.0, norms)).astype(np.float32)


def text_key(prefix: str, text: str) -> str:
    return hashlib.sha256(f"{prefix}\x00{text}".encode()).hexdigest()


class EmbeddingCache:
    """Embeddings per model in ``<dir>/<model>.npz``, keyed by the SHA-256 of prefix and text.

    The cache lives under ``artifacts/`` and is never committed; it only saves recomputation.
    """

    def __init__(self, directory: Path, model: str) -> None:
        self.path = directory / f"{model.replace(':', '_').replace('/', '_')}.npz"
        self._vectors: dict[str, npt.NDArray[np.float32]] = {}
        if self.path.exists():
            with np.load(self.path) as data:
                keys = [str(key) for key in data["keys"]]
                self._vectors = dict(zip(keys, data["vectors"].astype(np.float32), strict=True))

    def __len__(self) -> int:
        return len(self._vectors)

    def save(self) -> None:
        if not self._vectors:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self._vectors)
        partial = self.path.with_suffix(".tmp.npz")
        np.savez(partial, keys=np.array(keys), vectors=np.stack([self._vectors[k] for k in keys]))
        partial.replace(self.path)

    def embed(
        self,
        embedder: Embedder,
        texts: Sequence[str],
        *,
        prefix: str = "",
        batch_size: int = 16,
        progress: Callable[[str], None] | None = None,
    ) -> Matrix:
        """Embed ``prefix + text`` for every text, computing only the uncached ones."""
        keys = [text_key(prefix, text) for text in texts]
        missing = [index for index, key in enumerate(keys) if key not in self._vectors]
        started = time.perf_counter()
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            vectors = embedder.embed([prefix + texts[index] for index in batch])
            for index, vector in zip(batch, vectors, strict=True):
                self._vectors[keys[index]] = vector
            if progress is not None:
                done = min(start + batch_size, len(missing))
                rate = done / max(time.perf_counter() - started, 1e-9)
                eta = math.ceil((len(missing) - done) / rate) if rate else 0
                progress(f"{embedder.model}: embedded {done}/{len(missing)} (eta {eta} s)")
        if missing:
            self.save()
        if not keys:
            return np.zeros((0, 0), dtype=np.float32)
        return np.stack([self._vectors[key] for key in keys]).astype(np.float32)
